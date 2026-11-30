"""Data adapters: how QuestDL reads a data set.

QuestRun never reads files itself. It asks an adapter for the gauges, their daily flow, forcings and
catchment attributes. Three kinds are available:

    "camels_ind"      the CAMELS-IND folder layout (CAMELS_IND_Catchments_Streamflow_Sufficient)
    "generic"         any set of CSV files, with column names, units and file names set by `data_schema`
    DataAdapter       your own subclass, passed as data_format=MyAdapter(...)

What every adapter returns from load():
    observed   {gauge_id: DataFrame with one flow column, daily DatetimeIndex}
    forcings   {gauge_id: DataFrame, one column per forcing variable, daily DatetimeIndex}
    static     DataFrame indexed by gauge_id; contains the column AREA_COL (km2) and any attribute columns
    group_of   {gauge_id: group name}   (a river basin, a region, a country, ... any label)

Groups are what `basin_name`, `train_basins` and "ALL" refer to in QuestRun. A data set without groups is
one group.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

AREA_COL = "area_km2"          # internal name of the catchment area (km2) in the static table
_AREA_TO_KM2 = {"km2": 1.0, "m2": 1e-6, "ha": 0.01, "mi2": 2.589988, "acre": 0.00404686}


class DataFormatError(ValueError):
    """Invalid data folder or schema."""


# helpers
def read_dates(df, where, date_col=None, date_format=None):
    """Index a table by date: a named date column, 'date', or year/month/day columns."""
    cols = {c.lower(): c for c in df.columns}
    if date_col is not None:
        if date_col not in df.columns:
            raise DataFormatError(f"{where}: date column '{date_col}' not found (columns: {list(df.columns)[:8]}).")
        idx, drop = pd.to_datetime(df[date_col], errors="coerce", format=date_format), [date_col]
    elif "date" in cols:
        idx, drop = pd.to_datetime(df[cols["date"]], errors="coerce", format=date_format), [cols["date"]]
    elif {"year", "month", "day"} <= set(cols):
        idx = pd.to_datetime(df[[cols["year"], cols["month"], cols["day"]]], errors="coerce")
        drop = [cols["year"], cols["month"], cols["day"]]
    else:
        raise DataFormatError(f"{where}: needs a date column (set data_schema['date_col']), a 'date' column, "
                              "or year, month, day columns.")
    if idx.isna().any():
        raise DataFormatError(f"{where}: {int(idx.isna().sum())} dates could not be read.")
    out = df.drop(columns=drop)
    out.index = pd.DatetimeIndex(idx, name="Date")
    if out.index.duplicated().any():
        raise DataFormatError(f"{where}: duplicate dates found.")
    return out.sort_index()


def zscore_table(A, gids, features, log_features=()):
    """Features of the given gauges, log-transformed where listed, filled with the median and z-scored.
    Used to form clusters (the features need not be model inputs)."""
    bad = [f for f in features if f not in A.columns]
    if bad:
        raise KeyError(f"cluster_features {bad} not found. Available: {sorted(A.columns)}")
    X = A.reindex([str(g) for g in gids])[list(features)].astype(float)
    X.index = list(gids)
    for col in X.columns:
        if col in log_features and X[col].min() >= 0:
            X[col] = np.log1p(X[col])
    X = X.fillna(X.median())
    X = X.loc[:, X.std() > 0]
    return ((X - X.mean()) / X.std()).astype(np.float32)


# interface
class DataAdapter:
    """Base class. Subclass it to read any data set; implement the methods marked (required)."""

    name = "adapter"
    log_dyn_vars = ()            # forcing columns log1p-transformed before scaling (e.g. precipitation)
    log_static_vars = (AREA_COL,)   # static columns log1p-transformed before scaling (skewed ones)
    log_cluster_features = (AREA_COL,)

    def __init__(self, data_dir=None):
        self.data_dir = Path(data_dir).expanduser() if data_dir is not None else None

    # (required) ---------------------------------------------------------------
    def gauge_groups(self, label=None):
        """{gauge_id (str): group name} for every gauge."""
        raise NotImplementedError

    def load(self, groups, dyn_vars=None, static_vars=None, label=None):
        """Return observed, forcings, static, group_of for the gauges of `groups` (see module docstring)."""
        raise NotImplementedError

    def default_dyn_vars(self):
        raise NotImplementedError

    # optional -----------------------------------------------------------------
    def groups(self, label=None):
        return sorted(set(self.gauge_groups(label).values()))

    def default_static_vars(self):
        return []

    def coordinates(self, gids):
        """DataFrame indexed by gauge_id with columns lat, lon (for maps)."""
        raise DataFormatError("this data set has no coordinates")

    def attribute_table(self, gids, features):
        """z-scored table of any catchment attributes, used to form clusters."""
        raise NotImplementedError("this adapter does not provide cluster features; pass cluster_features=None "
                                  "to cluster on the model's static attributes")

    def check(self):
        """Print a short summary of what was found; raise DataFormatError when unusable."""
        gg = self.gauge_groups()
        print(f"Data          {self.data_dir}")
        print(f"Gauges        {len(gg)}, groups: {self.groups()[:10]}")
        return True


# CAMELS-IND
class CamelsIndAdapter(DataAdapter):
    name = "camels_ind"
    log_dyn_vars = ("prcp(mm/day)",)
    log_static_vars = (AREA_COL, "total_storage")
    log_cluster_features = (AREA_COL, "cwc_area", "total_storage", "res_store_sum", "num_dams", "q_mean",
                            "reservoir_index", "p_mean", "pet_mean")

    def gauge_groups(self, label=None):
        df = pd.read_csv(self.data_dir / "attributes_csv" / "camels_ind_name.csv")
        return {str(g): str(b) for g, b in zip(df["gauge_id"], df["river_basin"])}

    def groups(self, label=None):
        df = pd.read_csv(self.data_dir / "attributes_csv" / "camels_ind_name.csv")
        return sorted(df["river_basin"].dropna().unique().tolist())

    def default_dyn_vars(self):
        from QuestDL.preprocessing.preprocessing import Default_dyn_vars
        return list(Default_dyn_vars)

    def default_static_vars(self):
        from QuestDL.preprocessing.preprocessing import Default_stat_vars
        from QuestDL.processing.windows import EXTRA_STAT_VARS
        return [AREA_COL if v == "cwc_area" else v for v in Default_stat_vars + EXTRA_STAT_VARS]

    def load(self, groups, dyn_vars=None, static_vars=None, label=None):
        from QuestDL.processing.windows import load_region
        sv = None if static_vars is None else ["cwc_area" if v == AREA_COL else v for v in static_vars]
        observed, forcings, static, group_of = load_region(self.data_dir, groups, dyn_vars, sv)
        static = static.rename(columns={"cwc_area": AREA_COL})
        return observed, forcings, static, group_of

    def _attributes(self):
        parts = []
        for f in sorted((self.data_dir / "attributes_csv").glob("camels_ind_*.csv")):
            if f.name.endswith("_name.csv"):
                continue
            d = pd.read_csv(f).set_index("gauge_id")
            d.index = d.index.astype(str)
            parts.append(d.apply(pd.to_numeric, errors="coerce"))
        A = pd.concat(parts, axis=1)
        return A.loc[:, ~A.columns.duplicated()]

    def attribute_table(self, gids, features):
        return zscore_table(self._attributes(), gids, features, self.log_cluster_features)

    def coordinates(self, gids):
        A = self._attributes()
        out = A.reindex([str(g) for g in gids])[["cwc_lat", "cwc_lon"]].copy()
        out.columns = ["lat", "lon"]
        return out


# generic CSV tables
DEFAULT_SCHEMA = dict(
    attributes_file="attributes.csv",   # one row per gauge
    id_col="gauge_id",
    area_col="area_km2",
    area_unit="km2",                    # km2 | m2 | ha | mi2 | acre
    group_col="basin",                  # optional: column that groups gauges (basin, region, country, ...)
    lat_col="lat",
    lon_col="lon",
    streamflow_file="streamflow.csv",   # date + one column per gauge ...
    streamflow_dir=None,                # ... or a folder with one <gauge_id>.csv per gauge
    flow_col=None,                      # flow column in those per-gauge files (None: the only column)
    forcings_dir="forcings",            # one <gauge_id>.csv per gauge: date + one column per forcing
    date_col=None,                      # None: 'date' or year/month/day columns
    date_format=None,                   # e.g. "%d/%m/%Y"; None: ISO / automatic
    static_cols=None,                   # None: every numeric column of the attributes file
    log_dyn_vars=None,                  # forcing columns to log1p (e.g. precipitation)
    log_static_vars=None,               # static columns to log1p (area is always included)
)


class TableAdapter(DataAdapter):
    """CSV tables with configurable file names, column names and area unit (see DEFAULT_SCHEMA)."""

    name = "generic"

    def __init__(self, data_dir, schema=None):
        super().__init__(data_dir)
        unknown = set(schema or {}) - set(DEFAULT_SCHEMA)
        if unknown:
            raise DataFormatError(f"Unknown data_schema key(s) {sorted(unknown)}. Valid keys: {list(DEFAULT_SCHEMA)}")
        self.s = {**DEFAULT_SCHEMA, **(schema or {})}
        if self.s["area_unit"] not in _AREA_TO_KM2:
            raise DataFormatError(f"area_unit must be one of {list(_AREA_TO_KM2)}")
        self.log_dyn_vars = tuple(self.s["log_dyn_vars"] or ())
        self.log_static_vars = (AREA_COL,) + tuple(self.s["log_static_vars"] or ())
        self.log_cluster_features = self.log_static_vars
        self._attrs = None

    # attributes ---------------------------------------------------------------
    def _attributes(self):
        if self._attrs is not None:
            return self._attrs
        s = self.s
        f = self.data_dir / s["attributes_file"]
        if not f.exists():
            raise DataFormatError(f"Missing {f}: one row per gauge with '{s['id_col']}' and '{s['area_col']}'. "
                                  "Other file or column names: pass data_schema={...}.")
        df = pd.read_csv(f, dtype={s["id_col"]: str})
        for need in (s["id_col"], s["area_col"]):
            if need not in df.columns:
                raise DataFormatError(f"{f.name} needs a '{need}' column (found: {list(df.columns)}). "
                                      "Set data_schema to your column names.")
        df[s["id_col"]] = df[s["id_col"]].str.strip()
        if df[s["id_col"]].duplicated().any():
            raise DataFormatError(f"{f.name}: gauge ids must be unique.")
        area = pd.to_numeric(df[s["area_col"]], errors="coerce")
        if area.isna().any() or (area <= 0).any():
            raise DataFormatError(f"{f.name}: '{s['area_col']}' must be a positive number for every gauge.")
        df = df.set_index(s["id_col"])
        df[AREA_COL] = area.values * _AREA_TO_KM2[s["area_unit"]]
        self._attrs = df
        return df

    def _reserved(self):
        s = self.s
        return {s["id_col"], s["area_col"], AREA_COL, s["group_col"], s["lat_col"], s["lon_col"]}

    def _group(self, label=None):
        a = self._attributes()
        gc = self.s["group_col"]
        if gc and gc in a.columns:
            return a[gc].astype(str)
        return pd.Series(str(label or "all"), index=a.index)

    def gauge_groups(self, label=None):
        return {str(k): v for k, v in self._group(label).items()}

    def groups(self, label=None):
        a = self._attributes()
        gc = self.s["group_col"]
        return sorted(a[gc].dropna().astype(str).unique().tolist()) if gc and gc in a.columns else []

    def default_dyn_vars(self):
        d = self.data_dir / self.s["forcings_dir"]
        files = sorted(d.glob("*.csv"))
        if not files:
            raise DataFormatError(f"No forcing files in {d}: expected one <gauge_id>.csv per gauge.")
        return list(read_dates(pd.read_csv(files[0], nrows=5), files[0].name, self.s["date_col"], self.s["date_format"]).columns)

    def default_static_vars(self):
        a = self._attributes()
        if self.s["static_cols"] is not None:
            return list(self.s["static_cols"])
        return [c for c in a.columns if c not in self._reserved() and pd.api.types.is_numeric_dtype(a[c])]

    def coordinates(self, gids):
        a, s = self._attributes(), self.s
        if s["lat_col"] not in a.columns or s["lon_col"] not in a.columns:
            raise DataFormatError(f"{s['attributes_file']} has no '{s['lat_col']}'/'{s['lon_col']}' columns")
        out = a.reindex([str(g) for g in gids])[[s["lat_col"], s["lon_col"]]].copy()
        out.columns = ["lat", "lon"]
        return out

    def attribute_table(self, gids, features):
        A = self._attributes()
        A = A[[c for c in A.columns if pd.api.types.is_numeric_dtype(A[c])]]
        return zscore_table(A, gids, features, self.log_cluster_features)

    # flow ----------------------------------------------------------------------
    def _flows(self, gauges):
        s = self.s
        if s["streamflow_dir"]:
            d = self.data_dir / s["streamflow_dir"]
            out = {}
            for g in gauges:
                f = d / f"{g}.csv"
                if not f.exists():
                    continue
                t = read_dates(pd.read_csv(f), f.name, s["date_col"], s["date_format"])
                col = s["flow_col"] or (t.columns[0] if len(t.columns) == 1 else None)
                if col is None or col not in t.columns:
                    raise DataFormatError(f"{f.name}: set data_schema['flow_col'] (columns: {list(t.columns)}).")
                out[g] = t[[col]].apply(pd.to_numeric, errors="coerce").rename(columns={col: "q"})
            return out
        f = self.data_dir / s["streamflow_file"]
        if not f.exists():
            raise DataFormatError(f"Missing {f}. Use data_schema['streamflow_file'] or ['streamflow_dir'].")
        q = read_dates(pd.read_csv(f), f.name, s["date_col"], s["date_format"])
        q.columns = [str(c).strip() for c in q.columns]
        return {g: q[[g]].apply(pd.to_numeric, errors="coerce").rename(columns={g: "q"}) for g in gauges if g in q.columns}

    def load(self, groups, dyn_vars=None, static_vars=None, label=None):
        s = self.s
        attrs = self._attributes()
        group = self._group(label)
        dyn_vars = list(dyn_vars or self.default_dyn_vars())
        static_vars = list(static_vars) if static_vars is not None else self.default_static_vars()
        static_vars = [v for v in static_vars if v != AREA_COL]
        missing = [c for c in static_vars if c not in attrs.columns]
        if missing:
            raise DataFormatError(f"static_vars not in {s['attributes_file']}: {missing}")
        want = set(map(str, groups))
        wanted = [g for g in attrs.index if group[g] in want]
        if not wanted:
            raise DataFormatError(f"No gauges for {list(groups)}. Values of '{s['group_col']}': {sorted(set(group))[:15]}")
        flows = self._flows(wanted)
        observed, forcings, group_of = {}, {}, {}
        for g in wanted:
            ff = self.data_dir / s["forcings_dir"] / f"{g}.csv"
            if g not in flows:
                print(f"  skipped {g}: no streamflow found"); continue
            if not ff.exists():
                print(f"  skipped {g}: {s['forcings_dir']}/{g}.csv not found"); continue
            f = read_dates(pd.read_csv(ff), ff.name, s["date_col"], s["date_format"])
            bad = [c for c in dyn_vars if c not in f.columns]
            if bad:
                raise DataFormatError(f"{s['forcings_dir']}/{g}.csv is missing columns {bad}")
            forcings[g] = f[dyn_vars].apply(pd.to_numeric, errors="coerce")
            observed[g] = flows[g]
            group_of[g] = group[g]
        if not observed:
            raise DataFormatError("No gauge has streamflow, forcings and attributes together. Check the gauge ids.")
        gl = list(observed)
        static = attrs.loc[gl, static_vars].apply(pd.to_numeric, errors="coerce")
        static[AREA_COL] = attrs.loc[gl, AREA_COL].astype(float)
        return observed, forcings, static, group_of

    def check(self):
        a = self._attributes()
        dyn, stat = self.default_dyn_vars(), self.default_static_vars()
        obs, frc, static, group_of = self.load(self.groups() or ["all"], label="all")
        print(f"Data folder   {self.data_dir}")
        print(f"Gauges        {len(a)} in attributes, {len(obs)} usable")
        print(f"Groups        {sorted(set(group_of.values()))[:10]}")
        print(f"Forcings      {len(dyn)}: {dyn}")
        print(f"Static        {len(stat)}: {stat}  (+ area)")
        for g in list(obs)[:3]:
            o = obs[g].iloc[:, 0]
            print(f"  {g:<12} {o.index.min().date()} .. {o.index.max().date()}  {int(o.notna().sum())} flow days")
        return True


def get_adapter(data_format, data_dir, schema=None):
    """Resolve data_format ('camels_ind', 'generic' or a DataAdapter) to an adapter instance."""
    if isinstance(data_format, DataAdapter):
        if data_format.data_dir is None and data_dir is not None:
            data_format.data_dir = Path(data_dir).expanduser()
        return data_format
    if data_format == "camels_ind":
        return CamelsIndAdapter(data_dir)
    if data_format == "generic":
        return TableAdapter(data_dir, schema)
    raise ValueError("data_format must be 'camels_ind', 'generic' or a DataAdapter instance")
