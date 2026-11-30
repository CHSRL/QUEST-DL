"""
Memory-light, time-aware data pipeline for QuestDL.

* Streamflow is converted to mm/day (area-normalised) and optionally
  sqrt / log transformed, so large and small catchments are comparable.
* Inputs are standardised with statistics from the training period only.
* Windows are cut lazily from per-station arrays (no giant [N, T, F] copies),
  which makes long look-back windows (e.g. 365 days) and training on every
  available day feasible.
* Train / validation / test are separated in TIME for every station.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader, RandomSampler

from QuestDL.preprocessing.adapters import AREA_COL
from QuestDL.preprocessing.preprocessing import (
    Preprocessor,
    Default_dyn_vars,
    Default_stat_vars,
)

EXTRA_STAT_VARS = ["p_mean", "pet_mean", "aridity_p_pet"]
STAT_LOG_COLS = (AREA_COL, "total_storage")
DYN_LOG_COLS = ("prcp(mm/day)",)
DISCHARGE_TO_M3S = {"m3s": 1.0, "cfs": 0.0283168466, "l_s": 0.001, "m3_day": 1 / 86400.0}   # to m3/s


# Scalers (same transform / inverse_transform interface as QuestDL.data)
class TargetScaler:
    """mm/day -> (optional sqrt/log1p) -> z-score, and back. NaN-safe."""

    def __init__(self, mode: str = "sqrt", eps: float = 1e-6):
        if mode not in ("none", "sqrt", "log"):
            raise ValueError("target transform must be 'none', 'sqrt' or 'log'")
        self.mode = mode
        self.eps = eps
        self.mean = 0.0
        self.std = 1.0

    def _fwd(self, y):
        y = np.clip(y, 0, None)
        if self.mode == "sqrt":
            return np.sqrt(y)
        if self.mode == "log":
            return np.log1p(y)
        return y

    def _inv(self, t):
        t = np.clip(t, 0, None)
        if self.mode == "sqrt":
            return np.square(t)
        if self.mode == "log":
            return np.expm1(t)
        return t

    def fit(self, y):
        t = self._fwd(np.asarray(y, dtype=np.float64))
        t = t[np.isfinite(t)]
        self.mean = float(t.mean())
        self.std = float(t.std())
        return self

    def transform(self, y):
        t = self._fwd(np.asarray(y, dtype=np.float64))
        return ((t - self.mean) / (self.std + self.eps)).astype(np.float32)

    def inverse_transform(self, z):
        t = np.asarray(z, dtype=np.float64) * (self.std + self.eps) + self.mean
        return self._inv(t)


class IdentityScaler:
    def transform(self, x):
        return x

    def inverse_transform(self, x):
        return x


# Loading
def all_basins(datapath):
    df = pd.read_csv(f"{datapath}/attributes_csv/camels_ind_name.csv")
    return sorted(df["river_basin"].dropna().unique().tolist())


def gauge_basins(datapath):
    """{gauge_id (str): river basin} for every CAMELS-IND gauge."""
    df = pd.read_csv(f"{datapath}/attributes_csv/camels_ind_name.csv")
    return {str(g): str(b) for g, b in zip(df["gauge_id"], df["river_basin"])}


def load_region(datapath, basins, dyn_vars=None, static_vars=None):
    """
    Load observations, forcings and static attributes for one or more basins.

    Returns
    -------
    observed, forcings : dict {gauge_id(str): DataFrame}
    static : DataFrame indexed by gauge_id (str)
    basin_of : dict {gauge_id(str): basin name}
    """
    dyn_vars = list(dyn_vars or Default_dyn_vars)
    static_vars = list(static_vars or (Default_stat_vars + EXTRA_STAT_VARS))
    if "cwc_area" not in static_vars:
        static_vars.append("cwc_area")      # CAMELS-IND column; CamelsIndAdapter renames it to AREA_COL

    pp = Preprocessor(datapath, use_clustering=False)
    observed, forcings, basin_of, statics = {}, {}, {}, []

    for basin in basins:
        CID = pp.river_basin(basin)
        if not CID:
            print(f"Warning: basin '{basin}' not found - skipped")
            continue
        obs = pp.compile_observations(CID)
        frc = pp.compile_forcings(CID, dyn_vars)
        stat = pp.compile_static(CID, static_vars)
        stat.index = stat.index.astype(str)
        for g in CID:
            g = str(g)
            if g in obs and g in frc and g in stat.index:
                observed[g] = obs[g]
                forcings[g] = frc[g]
                basin_of[g] = basin
        statics.append(stat.loc[[str(g) for g in CID if str(g) in basin_of]])

    static = pd.concat(statics, axis=0)
    static = static[~static.index.duplicated(keep="first")]
    return observed, forcings, static, basin_of


def to_monthly(df, min_days=25):
    """Daily table -> monthly mean of each column, labelled by month end. A month needs >= min_days valid days.
    Means of daily rates (mm/day for water fluxes) keep forcings and flow in the same units as the daily model."""
    g = df.groupby(df.index.to_period("M"))
    out = g.mean()
    out[g.count() < min_days] = np.nan
    out.index = out.index.to_timestamp(how="end").normalize()
    return out


def build_frames(observed, forcings, static, dyn_vars, discharge_unit="m3s", log_dyn_vars=DYN_LOG_COLS,
                 timestep="daily", min_days=25):
    """Per-station raw arrays: dyn [T, F+2], y in mm/day [T], area, dates.
    timestep='monthly': one row per month (mean daily rate); the two seasonal inputs use the month."""
    frames = {}
    for g in observed:
        area = float(static.loc[g, AREA_COL]) if g in static.index else np.nan
        if not np.isfinite(area) or area <= 0:
            print(f"Skipping {g}: invalid catchment area")
            continue

        f = forcings[g][dyn_vars].astype("float32")
        q = observed[g].iloc[:, 0].rename("q")
        df = f.join(q, how="left")
        if timestep == "monthly":
            df = to_monthly(df, min_days)
        elif timestep != "daily":
            raise ValueError("timestep must be 'daily' or 'monthly'")

        dyn = df[dyn_vars].to_numpy(dtype=np.float32).copy()
        for c in log_dyn_vars:
            if c in dyn_vars:
                j = dyn_vars.index(c)
                dyn[:, j] = np.log1p(np.clip(dyn[:, j], 0, None))

        if timestep == "monthly":
            ang = 2 * np.pi * (df.index.month.to_numpy() - 0.5) / 12
        else:
            ang = 2 * np.pi * df.index.dayofyear.to_numpy() / 365.25
        dyn = np.concatenate(
            [dyn, np.sin(ang)[:, None].astype(np.float32), np.cos(ang)[:, None].astype(np.float32)],
            axis=1,
        )

        qv = df["q"].to_numpy(dtype=np.float64).copy()
        qv[qv < 0] = np.nan
        if discharge_unit in DISCHARGE_TO_M3S:
            y = (qv * DISCHARGE_TO_M3S[discharge_unit] * 86.4 / area).astype(np.float32)  # -> mm/day
        elif discharge_unit == "mm_day":
            y = qv.astype(np.float32)
        else:
            raise ValueError(f"discharge_unit must be one of {['mm_day'] + list(DISCHARGE_TO_M3S)}")

        frames[g] = {
            "dates": df.index.to_numpy(),
            "dyn": dyn,
            "y": y,
            "area": area,
        }
    return frames


# Scaling
class Normalizer:
    """Fits on the training period of the training stations only."""

    def __init__(self, frames, static, train_gids, train_end, target_transform="sqrt",
                 target_scaling="pooled", min_gauge_days=100, log_static_vars=STAT_LOG_COLS):
        if target_scaling not in ("pooled", "gauge"):
            raise ValueError("target_scaling must be 'pooled' or 'gauge'")
        te = np.datetime64(train_end)
        rows, ys = [], []
        for g in train_gids:
            m = frames[g]["dates"] <= te
            d = frames[g]["dyn"][m]
            rows.append(d[~np.isnan(d).any(axis=1)])
            yy = frames[g]["y"][m]
            ys.append(yy[np.isfinite(yy)])
        D = np.concatenate(rows, axis=0)
        self.dyn_mean = D.mean(axis=0).astype(np.float32)
        self.dyn_std = (D.std(axis=0) + 1e-6).astype(np.float32)
        self.target = TargetScaler(target_transform).fit(np.concatenate(ys))

        # per-gauge target scaling: each gauge uses its own mean / std (training period only);
        # gauges with too little or constant data fall back to the pooled scaler
        self.target_scaling = target_scaling
        self.gauge_targets = {}
        if target_scaling == "gauge":
            for g in frames:
                yy = frames[g]["y"][frames[g]["dates"] <= te]
                yy = yy[np.isfinite(yy)]
                if len(yy) >= min_gauge_days:
                    s = TargetScaler(target_transform).fit(yy)
                    if s.std > 1e-3:
                        self.gauge_targets[g] = s

        S = static.copy()
        for c in log_static_vars:
            if c in S.columns:
                S[c] = np.log1p(S[c].clip(lower=0))
        self.stat_cols = list(S.columns)
        tr = S.loc[list(train_gids)]
        self.stat_median = tr.median()
        S = S.fillna(self.stat_median)
        tr = S.loc[list(train_gids)]
        self.stat_mean = tr.mean()
        self.stat_std = tr.std().replace(0, 1.0).fillna(1.0) + 1e-6
        self.static_n = ((S - self.stat_mean) / self.stat_std).astype(np.float32)

    def target_for(self, gid):
        """Target scaler of one gauge (the pooled scaler unless target_scaling='gauge')."""
        return self.gauge_targets.get(gid, self.target)

    def station_arrays(self, frame, gid=None):
        dyn_n = ((frame["dyn"] - self.dyn_mean) / self.dyn_std).astype(np.float32)
        y_n = self.target_for(gid).transform(frame["y"])
        return dyn_n, y_n


# Windows
def valid_window_ends(dyn_n, y_n, window):
    T = len(y_n)
    if T < window:
        return np.array([], dtype=np.int64)
    bad = np.isnan(dyn_n).any(axis=1).astype(np.int64)
    cs = np.concatenate([[0], np.cumsum(bad)])
    ends = np.arange(window - 1, T)
    nbad = cs[ends + 1] - cs[ends + 1 - window]
    ok = (nbad == 0) & np.isfinite(y_n[ends])
    return ends[ok]


def period_of(dates, train_end, val_end):
    p = np.full(len(dates), 2, dtype=np.int8)
    p[dates <= np.datetime64(val_end)] = 1
    p[dates <= np.datetime64(train_end)] = 0
    return p


class WindowDataset(Dataset):
    """Lazy windows. Yields ((x_dyn [T,F], x_stat [S]), y [1])."""

    def __init__(self, dyn_list, y_list, stat_array, sid, end, window):
        self.dyn = dyn_list
        self.y = y_list
        self.stat = stat_array
        self.sid = np.asarray(sid, dtype=np.int64)
        self.end = np.asarray(end, dtype=np.int64)
        self.w = int(window)

    def __len__(self):
        return len(self.sid)

    def __getitem__(self, i):
        s, e = self.sid[i], self.end[i]
        x = torch.from_numpy(self.dyn[s][e - self.w + 1: e + 1])
        st = torch.from_numpy(self.stat[s])
        y = torch.tensor([self.y[s][e]], dtype=torch.float32)
        return (x, st), y


class Region:
    """Holds normalised station arrays and the window index for all stations."""

    def __init__(self, frames, norm, gids, window, train_end, val_end):
        self.gids = list(gids)
        self.window = window
        self.norm = norm
        self.frames = frames
        self.dyn, self.y, self.ends, self.period, self.dates = [], [], [], [], []
        for g in self.gids:
            d, y = norm.station_arrays(frames[g], g)
            e = valid_window_ends(d, y, window)
            self.dyn.append(d)
            self.y.append(y)
            self.ends.append(e)
            self.dates.append(frames[g]["dates"][e])
            self.period.append(period_of(frames[g]["dates"][e], train_end, val_end))
        self.stat = np.stack([norm.static_n.loc[g].to_numpy(dtype=np.float32) for g in self.gids])
        self.index = {g: i for i, g in enumerate(self.gids)}

    @property
    def n_dyn(self):
        return self.dyn[0].shape[1]

    @property
    def n_stat(self):
        return self.stat.shape[1]

    def dataset(self, gids, periods=None, max_windows=None, seed=0):
        sid, end = [], []
        for g in gids:
            i = self.index[g]
            m = np.ones(len(self.ends[i]), dtype=bool) if periods is None else np.isin(self.period[i], periods)
            sid.append(np.full(m.sum(), i))
            end.append(self.ends[i][m])
        sid = np.concatenate(sid)
        end = np.concatenate(end)
        if max_windows is not None and len(sid) > max_windows:
            sel = np.random.default_rng(seed).choice(len(sid), max_windows, replace=False)
            sel.sort()
            sid, end = sid[sel], end[sel]
        return WindowDataset(self.dyn, self.y, self.stat, sid, end, self.window)

    def station_dataset(self, gid):
        i = self.index[gid]
        return WindowDataset(
            self.dyn, self.y, self.stat,
            np.full(len(self.ends[i]), i), self.ends[i], self.window,
        )


def make_loaders(region, train_gids, batch_size, samples_per_epoch=None,
                 val_samples=None, seed=0, num_workers=0):
    train_ds = region.dataset(train_gids, periods=[0])
    # A last batch of one window has no variance, which makes the NSE loss explode (NaN weights for the rest of
    # the training), so such a batch is dropped (one random window per epoch for the training set).
    drop_train = len(train_ds) % batch_size == 1
    val_ds = region.dataset(train_gids, periods=[1], max_windows=val_samples, seed=seed)
    if samples_per_epoch is not None and samples_per_epoch < len(train_ds):
        gen = torch.Generator().manual_seed(seed)
        sampler = RandomSampler(train_ds, replacement=True, num_samples=int(samples_per_epoch), generator=gen)
        train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=sampler, num_workers=num_workers,
                                  drop_last=int(samples_per_epoch) % batch_size == 1)
    else:
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers,
                                  drop_last=drop_train)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers,
                            drop_last=len(val_ds) % batch_size == 1)
    print(f"Training windows: {len(train_ds):,} | validation windows: {len(val_ds):,}")
    return train_loader, val_loader


# Prediction helpers
def predict_loader(model, loader):
    """Deterministic forward pass; returns normalised predictions [N]."""
    model.model.eval()
    outs = []
    with torch.no_grad():
        for batch in loader:
            X, _ = model._unpack_batch(batch)
            X = model.to_device(X)
            out = model.model(*X) if isinstance(X, (list, tuple)) else model.model(X)
            if isinstance(out, tuple):
                out = out[0]
            outs.append(out.detach().cpu().numpy().reshape(-1))
    return np.concatenate(outs) if outs else np.array([])


def predict_ensemble(models, dataset, batch_size=256):
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    preds = np.stack([predict_loader(m, loader) for m in models], axis=0)
    return preds.mean(axis=0)
