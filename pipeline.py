"""QuestRun: one experiment as a chain of steps.

    load_data -> setup -> train -> evaluate -> save_results -> plot

Keywords are keys of QuestDL.config.CONFIG. Aliases: epochs, model, lr, tag, basin.
"""
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import warnings
warnings.filterwarnings("ignore", category=UserWarning)

import time
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from QuestDL.config import CONFIG as DEFAULT_CONFIG
from QuestDL.preprocessing.preprocessing import Preprocessor
from QuestDL.preprocessing.adapters import get_adapter, CamelsIndAdapter, AREA_COL
from QuestDL.processing.windows import (
    gauge_basins, build_frames, Normalizer, Region, make_loaders,
    predict_ensemble, IdentityScaler)
from QuestDL.processing.initiate_model import initiate_model, MODEL_REGISTRY
from QuestDL.processing.train_model import train_model
from QuestDL.post_processing import run_report as rr
from QuestDL.post_processing.metrics import compute_all_metrics

PERIOD_NAMES = {0: "Train", 1: "Validation", 2: "Test"}
METRIC_COLS = ["nse", "log_nse", "kge", "r2", "pbias", "fhv", "flv", "rmse", "mae"]
ALIASES = {"epochs": "n_epochs", "model": "model_name", "lr": "learning_rate",
           "tag": "run_tag", "basin": "basin_name", "group": "basin_name", "train_groups": "train_basins"}
DATA_KEYS = ("basin_name", "train_basins", "window", "train_end", "val_end", "target_transform",
             "target_scaling", "holdout_target", "exclude_gauges", "data_end", "dyn_vars", "static_vars", "data_dir", "data_format", "discharge_unit",
             "gauges", "train_on", "train_scope", "timestep", "min_days", "data_schema", "log_dyn_vars", "log_static_vars")


def cluster_table(datapath, gids, features):
    """Z-scored table of any CAMELS-IND attributes (climate, hydrology, soil, land, anthropogenic, ...)
    for the given gauges, used only to form clusters (not as model inputs).
    For other data use the adapter's attribute_table()."""
    return CamelsIndAdapter(datapath).attribute_table(gids, features)


def find_gauge(data_dir, gauge):
    """Resolve a CAMELS-IND station number (leading zeros ignored). Returns (gauge_id, basin)."""
    lookup = gauge_basins(Path(data_dir).expanduser())
    key = lambda x: str(x).strip().lstrip("0") or "0"
    hits = {g: b for g, b in lookup.items() if key(g) == key(gauge)}
    if not hits:
        raise ValueError(f"Gauge {gauge!r} not found. Example ids: {list(lookup)[:5]}")
    g, b = next(iter(hits.items()))
    print(f"  gauge {gauge} -> id {g} in basin {b}")
    return g, b


def apply_quality_options(frames, exclude=None, data_end=None, keep=()):
    """Drop excluded gauges and cut every series after data_end. Gauges in `keep` must survive."""
    key = lambda x: str(x).strip().lstrip("0") or "0"
    drop = {key(g) for g in (exclude or [])}
    clash = [g for g in keep if key(g) in drop]
    if clash:
        raise ValueError(f"Gauge(s) {clash} are in exclude_gauges and cannot be evaluated.")
    out, cut = {}, 0
    end = np.datetime64(data_end) if data_end else None
    for g, f in frames.items():
        if key(g) in drop:
            continue
        if end is not None:
            m = f["dates"] <= end
            if not m.all():
                cut += 1
                f = {**f, "dates": f["dates"][m], "dyn": f["dyn"][m], "y": f["y"][m]}
            if m.sum() == 0:
                continue
        out[g] = f
    if drop or end is not None:
        print(f"  Quality control: {len(frames) - len(out)} gauge(s) removed"
              + (f", data cut at {data_end} for {cut} gauge(s)" if end is not None else ""))
    return out


class QuestRun:
    """One experiment: data, model, training, evaluation, outputs."""

    def __init__(self, **options):
        self.cfg = dict(DEFAULT_CONFIG)
        self._set(options)
        self.data = self.clusters = self.models = None
        self.needed, self.loss_paths = [], {}
        self.station_metrics = self.predictions = self.summary = None
        self._t0 = time.time()
        self._data_cfg = None

    def fork(self, **options):
        """Copy of the run that shares the loaded data."""
        if self.data is None:
            self.load_data()
        other = QuestRun.__new__(QuestRun)
        other.__dict__.update(self.__dict__)
        other.cfg = dict(self.cfg)
        other.clusters = other.models = None
        other.needed, other.loss_paths = [], {}
        other.station_metrics = other.predictions = other.summary = None
        other._t0 = time.time()
        other._set(options)
        return other

    # configuration
    def _set(self, options):
        options = {ALIASES.get(k, k): v for k, v in options.items()}
        unknown = set(options) - set(DEFAULT_CONFIG)
        if unknown:
            raise KeyError(f"Unknown option(s): {sorted(unknown)}. Valid keys are listed in QuestDL/config.py")
        self.cfg.update(options)

    def _check_folders(self):
        """Require data_dir, results_dir and model_dir."""
        hints = {"data_dir": 'model.load_data(data_dir="/path/to/data", ...)',
                 "results_dir": 'QuestRun(results_dir="/path/to/results", ...)',
                 "model_dir": 'QuestRun(model_dir="/path/to/models", ...)'}
        missing = [k for k in hints if not self.cfg.get(k)]
        if missing:
            raise ValueError("Folder(s) not set: " + ", ".join(f"'{k}'" for k in missing) + "\n" +
                             "\n".join(f"  {hints[k]}" for k in missing))
        d = Path(self.cfg["data_dir"]).expanduser()
        if not d.is_dir():
            raise FileNotFoundError(f"Data folder not found: {d}\n"
                                    "  Check the path given as data_dir in load_data(...).")

    @property
    def result_dir(self):
        return Path(self.cfg["results_dir"]) / self.cfg["basin_name"]

    def _dir(self, explicit, cfg_key, default):
        """Resolve an output folder: argument, then config key, then default."""
        d = explicit if explicit is not None else self.cfg.get(cfg_key)
        return Path(d).expanduser() if d is not None else Path(default)

    def _pick(self, explicit, path, cfg_key, sub):
        if explicit is not None:
            return Path(explicit).expanduser()
        if path is not None:
            return Path(path).expanduser() / sub
        if self.cfg.get(cfg_key) is not None:
            return Path(self.cfg[cfg_key]).expanduser()
        return self.result_dir / sub

    def _paths(self, cluster, seed):
        c = self.cfg
        base = Path(c["model_dir"]) / c["basin_name"] / c["run_tag"]
        stem = f"{c['model_name']}_Epoch{c['n_epochs']}_{c['run_tag']}_c{cluster}_s{seed}"
        return str(base / "Model_path" / f"{stem}.pt"), str(base / "Loss_path" / f"{stem}.csv")

    def _get_model(self, seed=0):
        import torch
        c = self.cfg
        torch.manual_seed(seed)
        keys = ["d_model", "nhead", "num_layers", "dim_feedforward", "dropout", "learning_rate",
                "weight_decay", "lr_scheduler", "lr_patience", "early_stopping_patience",
                "initial_forget_bias", "progress_bar", "hidden_size", "tcn_kernel", "tcn_levels"]
        hp = {k: c[k] for k in keys}
        if c.get("device") not in (None, "auto"):
            hp["device"] = c["device"]
        hp.update(hidden_dim=c["hidden_size"], loss=c["loss"])
        r = self.data["region"]
        return initiate_model(c["model_name"], hp, {"n_dyn": r.n_dyn, "n_stat": r.n_stat})

    # data
    _SCOPES = ("group", "all", "holdout", "gauge")

    def _apply_scope(self):
        """Translate train_scope into the detailed options it stands for."""
        c = self.cfg
        sc = c["train_scope"]
        if sc is None:
            return
        if sc not in self._SCOPES:
            raise ValueError(f"train_scope must be one of {self._SCOPES} (or None)")
        if sc == "gauge" and not c["gauges"]:
            raise ValueError("train_scope='gauge' needs gauges=[...]: the gauges to train and evaluate on.")
        c["train_on"] = "gauge" if sc == "gauge" else "basin"
        c["holdout_target"] = sc == "holdout"
        if sc in ("all", "holdout"):
            c["train_basins"] = "ALL"
        elif sc == "group":
            c["train_basins"] = None
        if sc == "holdout" and c["target_scaling"] == "gauge":
            c["target_scaling"] = "pooled"

    def load_data(self, **options):
        """Load observations, forcings and attributes; build windows and scalers."""
        self._set(options)
        self._check_folders()
        c = self.cfg
        datapath = Path(c["data_dir"]).expanduser()
        adapter = get_adapter(c["data_format"], datapath, c["data_schema"])
        self._apply_scope()
        if c["train_on"] not in ("basin", "gauge"):
            raise ValueError("train_on must be 'basin' (train on the gauge's whole basin) or 'gauge' (this gauge only)")

        # gauges: evaluate only these stations
        wanted = c["gauges"]
        if wanted is not None and not isinstance(wanted, (list, tuple, set)):
            wanted = [wanted]
        basin = c["basin_name"]
        if wanted:
            lookup = adapter.gauge_groups(basin)
            key = lambda x: str(x).strip().lstrip("0") or "0"
            by_key = {key(g): (g, b) for g, b in lookup.items()}
            missing = [w for w in wanted if key(w) not in by_key]
            if missing:
                raise ValueError(f"Gauge(s) not found in the data: {missing}. Example ids: {list(lookup)[:5]}")
            wanted = [by_key[key(w)][0] for w in wanted]
            basins_of = sorted({lookup[g] for g in wanted})
            if len(basins_of) > 1:
                raise ValueError(f"The gauges belong to different basins {basins_of}. Give gauges from one basin, "
                                 "or run once per basin.")
            basin = self.cfg["basin_name"] = basins_of[0]
            print(f"Loading data for gauge{'s' if len(wanted) > 1 else ''} {', '.join(wanted)} ({basin}) ...")
        else:
            print(f"Loading data for {basin} ...")

        dyn_vars = list(c["dyn_vars"] or adapter.default_dyn_vars())
        train_basins = c["train_basins"] or [basin]
        if train_basins == "ALL":
            train_basins = adapter.groups(basin) or [basin]
        if basin not in train_basins:
            train_basins = list(train_basins) + [basin]

        observed, forcings, static, basin_of = adapter.load(train_basins, dyn_vars, c["static_vars"], label=basin)
        log_dyn = tuple(c["log_dyn_vars"]) if c["log_dyn_vars"] is not None else tuple(adapter.log_dyn_vars)
        log_static = (tuple(c["log_static_vars"]) + (AREA_COL,)) if c["log_static_vars"] is not None \
            else tuple(adapter.log_static_vars)
        if c["timestep"] not in ("daily", "monthly"):
            raise ValueError("timestep must be 'daily' or 'monthly'")
        frames = build_frames(observed, forcings, static, dyn_vars, c["discharge_unit"], log_dyn,
                              c["timestep"], c["min_days"])
        frames = apply_quality_options(frames, c["exclude_gauges"], c["data_end"], keep=wanted or ())
        if wanted:
            target_gids = [g for g in frames if str(g) in set(map(str, wanted))]
            absent = [w for w in wanted if str(w) not in frames]
            if absent:
                raise ValueError(f"Gauge(s) {absent} have no usable data (streamflow, forcings and area are all needed).")
            if c["train_on"] == "gauge":
                frames = {g: frames[g] for g in target_gids}
                if c["holdout_target"]:
                    raise ValueError("holdout_target=True needs other gauges to train on; use train_on='basin'.")
        else:
            target_gids = [g for g in frames if basin_of[g] == basin]
        static = static.loc[[g for g in static.index if g in frames]]
        train_gids = ([g for g in frames if g not in target_gids] if c["holdout_target"]
                      else list(frames.keys()))
        if c["target_scaling"] == "gauge" and c["holdout_target"]:
            raise ValueError("target_scaling='gauge' uses each gauge's own flow statistics, so it cannot "
                             "be combined with holdout_target=True (ungauged evaluation).")
        norm = Normalizer(frames, static, train_gids, train_end=c["train_end"],
                          target_transform=c["target_transform"], target_scaling=c["target_scaling"],
                          log_static_vars=log_static,
                          min_gauge_days=100 if c["timestep"] == "daily" else 24)
        region = Region(frames, norm, list(frames.keys()), c["window"], c["train_end"], c["val_end"])
        self.data = dict(datapath=datapath, adapter=adapter, frames=frames, static=static, basin_of=basin_of, norm=norm,
                         region=region, target_gids=target_gids, train_gids=train_gids,
                         scaler_y=norm.target, areas={g: frames[g]["area"] for g in frames})
        self._data_cfg = {k: c[k] for k in DATA_KEYS}
        self.clusters = self.models = None
        return self

    # model / clusters
    def setup(self, **options):
        """Set model and training options; build clusters if requested."""
        if self.data is None:
            self.load_data()
        self._set(options)
        c, d = self.cfg, self.data
        if any(c[k] != self._data_cfg[k] for k in DATA_KEYS):
            raise ValueError("Data options changed after load_data(); pass them to load_data() instead "
                             "(basin_name, train_basins, window, train_end, val_end, target_transform, ...).")
        if c["model_name"] not in MODEL_REGISTRY:
            raise ValueError(f"Unknown model '{c['model_name']}'. Choose from {list(MODEL_REGISTRY)}")

        rr.print_config(c, c["basin_name"], c["model_name"], c["run_tag"])
        rr._kv("Folders", f"data    {c['data_dir']}")
        rr._kv("", f"models  {c['model_dir']}")
        rr._kv("", f"results {c['results_dir']}")
        rr.print_data_stats(d["region"], d["frames"], d["norm"], list(d["target_gids"]), d["basin_of"],
                            d["static"], c["train_end"], c["val_end"])
        if len(d["train_gids"]) != len(d["target_gids"]):
            rr._kv("Training", f"regional model on {len(d['train_gids'])} gauges from "
                               f"{len({d['basin_of'][g] for g in d['train_gids']})} basins (evaluation: {c['basin_name']} only)")
        self.clusters = self._make_clusters()
        self.needed = sorted({self.clusters["cluster_of"][g] for g in d["target_gids"]})
        self.loss_paths = {f"c{k}-s{s}": self._paths(k, s)[1]
                           for k in self.needed for s in range(c["n_seeds"])}
        self.models = None
        return self

    def _make_clusters(self):
        c, d = self.cfg, self.data
        frames, train_gids = d["frames"], d["train_gids"]
        out = dict(cluster_of={g: 0 for g in frames}, X=None, labels=None, gids=None)
        if c["use_clusters"] and c["cluster_map"]:
            gids = list(frames.keys())
            cm = {str(k): int(v) for k, v in c["cluster_map"].items()}
            absent = [g for g in gids if str(g) not in cm]
            if absent:
                raise ValueError(f"cluster_map has no cluster for gauge(s) {absent}.")
            cof = {g: cm[str(g)] for g in gids}
            labels = np.array([cof[g] for g in gids])
            rr._kv("Clustering", f"fixed cluster_map │ k = {len(set(cof.values()))}")
            out.update(cluster_of=cof, X=d["norm"].static_n.loc[gids].to_numpy(), labels=labels, gids=gids)
        elif c["use_clusters"]:
            gids = list(frames.keys())
            if len(gids) < 2 * max(2, c["min_cluster_gauges"] if not c["n_clusters"] else 1):
                raise ValueError(f"Only {len(gids)} gauge(s) are loaded, too few to cluster. "
                                 "Use use_clusters=False, or train on more gauges (train_on='basin', train_basins='ALL').")
            k_min, k_max = (c["k_min"], c["k_max"]) if not c["n_clusters"] else (c["n_clusters"],) * 2
            if c["cluster_features"]:
                sn = d["adapter"].attribute_table(gids, c["cluster_features"])
            else:
                sn = d["norm"].static_n.loc[gids]
                if c["cluster_features"]:
                    bad = [f for f in c["cluster_features"] if f not in sn.columns]
                    if bad:
                        raise KeyError(f"cluster_features {bad} not found. Available: {list(sn.columns)}")
                    sn = sn[list(c["cluster_features"])]
            feats = list(sn.columns)
            res, X, best_k, _ = Preprocessor(d["datapath"]).kmeans_clustering(
                sn, k_min, k_max, c["seed"])
            rr._kv("Clustering", f"{len(feats)} features ({', '.join(feats)}) │ k = {best_k}")
            labels = np.asarray(res[best_k]["labels"])
            cof = {g: int(l) for g, l in zip(gids, labels)}
            # merge clusters with too few training gauges
            n_train = pd.Series([cof[g] for g in train_gids]).value_counts()
            small = [k for k in set(cof.values()) if n_train.get(k, 0) < c["min_cluster_gauges"]]
            large = [k for k in set(cof.values()) if k not in small]
            if small and large:
                cent = {k: X[labels == k].mean(axis=0) for k in large}
                for i, g in enumerate(gids):
                    if cof[g] in small:
                        cof[g] = int(min(large, key=lambda k: np.linalg.norm(X[i] - cent[k])))
                print(f"  merged small clusters {small} into larger ones (min {c['min_cluster_gauges']} gauges)")
                labels = np.array([cof[g] for g in gids])
            elif small:
                cof, labels = {g: 0 for g in frames}, np.zeros(len(gids), dtype=int)
            out.update(cluster_of=cof, X=X, labels=labels, gids=gids)
        rr.print_cluster_stats(out["cluster_of"], d["basin_of"], frames, c["basin_name"])
        return out

    # training
    @staticmethod
    def _check_trained(hist, where):
        """Stop at once if the loss never became finite: no model was saved, and an old file at the same
        path would otherwise be evaluated as if it were this run's model."""
        if not np.isfinite(hist["best_val_loss"]) or hist["best_epoch"] < 0:
            raise RuntimeError(f"Training diverged ({where}): the loss became NaN or infinite, so no model was saved. "
                               "Try a smaller learning_rate or a different seed, and check the data for extreme values.")

    def train(self):
        """Train one model per cluster and seed."""
        if self.clusters is None:
            self.setup()
        c, d = self.cfg, self.data
        for k in self.needed:
            gl = [g for g in d["train_gids"] if self.clusters["cluster_of"][g] == k] or list(d["train_gids"])
            for seed in range(c["n_seeds"]):
                model_path, _ = self._paths(k, seed)
                if not c["train_model"]:
                    if not Path(model_path).is_file():
                        raise FileNotFoundError(f"Trained model not found: {model_path}")
                    continue
                tgt = [g for g in d["target_gids"] if g in set(gl)]
                if c["finetune"]:
                    if not tgt:
                        raise ValueError("finetune=True needs evaluated gauges in the training set "
                                         "(not compatible with train_scope='holdout').")
                    if len(tgt) == len(gl):
                        print("  note: finetune has no effect because the model already trains on the evaluated gauges only")
                pre_path = str(Path(model_path).with_name(Path(model_path).stem + "_pretrain.pt")) \
                    if c["finetune"] else model_path
                rr.print_header(f"TRAINING  cluster {k} │ seed {seed} │ {len(gl)} gauges"
                                + ("  (stage 1: all gauges)" if c["finetune"] else ""))
                t0 = time.time()
                train_loader, val_loader = make_loaders(
                    d["region"], gl, c["batch_size"], samples_per_epoch=c["samples_per_epoch"],
                    val_samples=c["val_samples"], seed=c["seed"] + seed, num_workers=c["num_workers"])
                model = self._get_model(c["seed"] + seed)
                print(f"  {model.count_parameters():,} parameters │ device: {model.device}")
                hist = train_model(model, train_loader, val_loader, n_epochs=c["n_epochs"],
                                   clip_grad_norm=c["clip_grad_norm"], model_path=pre_path,
                                   loss_path=self.loss_paths[f"c{k}-s{seed}"])
                self._check_trained(hist, f"cluster {k}, seed {seed}")
                print(f"  → best val loss {hist['best_val_loss']:.4f} at epoch {hist['best_epoch']} "
                      f"({(time.time() - t0) / 60:.1f} min)")
                if c["finetune"]:
                    rr.print_header(f"FINE-TUNING  cluster {k} │ seed {seed} │ {len(tgt)} gauges")
                    t0 = time.time()
                    tl, vl = make_loaders(
                        d["region"], tgt, c["batch_size"], samples_per_epoch=c["samples_per_epoch"],
                        val_samples=c["val_samples"], seed=c["seed"] + seed, num_workers=c["num_workers"])
                    model = self._get_model(c["seed"] + seed)
                    model.load(pre_path)
                    model.config["learning_rate"] = c["finetune_lr"]
                    for grp in model.optimizer.param_groups:
                        grp["lr"] = c["finetune_lr"]
                    model.scheduler = model.prepare_scheduler(model.optimizer)
                    ft_loss = str(Path(self.loss_paths[f"c{k}-s{seed}"]).with_name(
                        Path(self.loss_paths[f"c{k}-s{seed}"]).stem + "_finetune.csv"))
                    hist = train_model(model, tl, vl, n_epochs=c["finetune_epochs"],
                                       clip_grad_norm=c["clip_grad_norm"], model_path=model_path, loss_path=ft_loss)
                    self._check_trained(hist, f"fine-tuning, cluster {k}, seed {seed}")
                    print(f"  → best val loss {hist['best_val_loss']:.4f} at epoch {hist['best_epoch']} "
                          f"({(time.time() - t0) / 60:.1f} min)")
        self.models = None          # evaluate() reloads the trained weights
        return self

    def _load_models(self):
        if self.models is None:
            self.models = {}
            for k in self.needed:
                ms = []
                for seed in range(self.cfg["n_seeds"]):
                    m = self._get_model(self.cfg["seed"] + seed)
                    m.load(self._paths(k, seed)[0])
                    ms.append(m)
                self.models[k] = ms
        return self.models

    # evaluation
    def evaluate(self):
        """Predict target gauges and compute metrics per period."""
        if self.clusters is None:
            self.setup()
        c, d = self.cfg, self.data
        models = self._load_models()
        region, frames = d["region"], d["frames"]
        rr.print_header("EVALUATION")
        rows, preds = [], {}
        for gid in tqdm(d["target_gids"], desc="  gauges", unit="gauge", ncols=80, leave=False):
            i = region.index[gid]
            ds = region.station_dataset(gid)
            if len(ds) == 0:
                continue
            k = self.clusters["cluster_of"][gid]
            pred_mm = d["norm"].target_for(gid).inverse_transform(predict_ensemble(models[k], ds, c["batch_size"]))
            area, ends, period = d["areas"][gid], region.ends[i], region.period[i]
            obs_q = frames[gid]["y"][ends] * area / 86.4          # m3/s
            sim_q = pred_mm * area / 86.4
            preds[gid] = pd.DataFrame({
                "Date": pd.to_datetime(region.dates[i]), "Observed_Streamflow": obs_q,
                "Predicted_Streamflow": sim_q, "Period": [PERIOD_NAMES[p] for p in period]})
            for p, pname in PERIOD_NAMES.items():
                mk = period == p
                rows.append({"Basin": c["basin_name"], "Cluster": k, "Station": gid, "Dataset": pname,
                             "n_days": int(mk.sum()), **compute_all_metrics(obs_q[mk], sim_q[mk])})
        sm = pd.DataFrame(rows)

        summ = []
        for cl_id, g in [("All", sm)] + list(sm.groupby("Cluster")):
            s = g.groupby("Dataset")[METRIC_COLS].median().reindex(list(PERIOD_NAMES.values()))
            s["frac_nse_gt_0.5"] = g.groupby("Dataset")["nse"].apply(lambda x: (x > 0.5).mean())
            s["frac_nse_lt_0"] = g.groupby("Dataset")["nse"].apply(lambda x: (x < 0).mean())
            s["n_stations"] = g.groupby("Dataset")["nse"].count()
            s.insert(0, "Cluster", cl_id)
            s.insert(0, "Basin", c["basin_name"])
            summ.append(s.reset_index())
        self.station_metrics, self.predictions = sm, preds
        self.summary = pd.concat(summ, ignore_index=True)
        rr.print_results(sm)
        return self

    # outputs
    def save_results(self, path=None, predictions_dir=None, metrics_dir=None,
                     save_predictions=None, save_metrics=None, save_config=None):
        """Write predictions, metrics and run settings.

        path: parent of Predictions/ and Metrics/. predictions_dir, metrics_dir override it.
        """
        if self.station_metrics is None:
            self.evaluate()
        c = self.cfg
        flag = lambda arg, key: c[key] if arg is None else arg
        # precedence: explicit folder, path, config key, default
        pdir = self._pick(predictions_dir, path, "predictions_dir", "Predictions")
        mdir = self._pick(metrics_dir, path, "metrics_dir", "Metrics")
        tail = f"{c['n_epochs']}_{c['run_tag']}"
        rr.print_header("SAVED")
        if flag(save_predictions, "save_predictions"):
            pdir.mkdir(parents=True, exist_ok=True)
            for gid, df in self.predictions.items():
                df.to_csv(pdir / f"{c['model_name']}_Gauge_{gid}_Predicted_Observed_{tail}.csv", index=False)
            print(f"  predictions : {len(self.predictions)} files  →  {pdir}")
        if flag(save_metrics, "save_metrics"):
            mdir.mkdir(parents=True, exist_ok=True)
            self.station_metrics.to_csv(mdir / f"{c['model_name']}_StationWiseMetrics_{tail}.csv", index=False)
            self.summary.to_csv(mdir / f"{c['model_name']}_combined_{c['n_epochs']}_metrics_{c['run_tag']}.csv",
                                index=False)
            print(f"  metrics     : 2 tables  →  {mdir}")
            if flag(save_config, "save_config"):
                import json
                with open(mdir / f"{c['model_name']}_settings_{tail}.json", "w") as fh:
                    json.dump(c, fh, indent=2, default=str)
                print(f"  settings    : 1 file    →  {mdir}")
        return self

    def plot(self, path=None, which=None, fmt=None, dpi=None, show=None):
        """Save figure sheets (which: overview, performance, diagnostics, clusters) to path."""
        if self.station_metrics is None:
            self.evaluate()
        c, d, cl = self.cfg, self.data, self.clusters
        latlon = None
        try:
            latlon = d["adapter"].coordinates(d["target_gids"])
            latlon.index = latlon.index.astype(str)
        except Exception as exc:
            print("  (gauge coordinates unavailable:", exc, ")")
        fig_dir = self._dir(path, "figures_dir", self.result_dir / c["model_name"] / c["run_tag"] / "Figures")
        which = c["figures"] if which is None else which
        if isinstance(which, str):
            which = [which]
        rr.make_all_figures(
            fig_dir, c["show_figures"] if show is None else show, d["region"], list(d["frames"].keys()),
            d["target_gids"], cl["cluster_of"], cl["X"], cl["gids"], cl["labels"], self.loss_paths,
            self.station_metrics, self.predictions, d["areas"], d["static"], latlon,
            c["train_end"], c["val_end"], title=f"{c['basin_name']} | {c['model_name']} | {c['run_tag']}",
            which=which, dpi=c["fig_dpi"] if dpi is None else dpi,
            fmt=c["fig_format"] if fmt is None else fmt)
        if c["plot_gauge"] is not None:
            from QuestDL.post_processing.plotting import plot_all_models_for_gauge
            try:
                plot_all_models_for_gauge(result_dir=Path(c["results_dir"]), basin_name=c["basin_name"],
                                          cluster_id=0, gauge_id=c["plot_gauge"], n_epochs=c["n_epochs"],
                                          total_samples=c["run_tag"])
            except Exception as exc:
                print("  model comparison plot skipped:", exc)
        return self

    def uncertainty(self, period="test"):
        """MC-dropout uncertainty on the test period (period="test") or on the whole record (period="all": training,
        validation and test; files go to MC_Dropout_all, so the test-period files are kept)."""
        from QuestDL.processing.uncertainty_ import run_mc_uncertainty, calculate_p_r_factor
        from QuestDL.post_processing.plotting import plot_all_gauges
        if self.clusters is None:
            self.setup()
        c, d, W = self.cfg, self.data, self.cfg["window"]
        models = self._load_models()
        region, frames = d["region"], d["frames"]
        base = self.result_dir / c["model_name"] / c["run_tag"]
        sub, results = ("MC_Dropout" if period == "test" else "MC_Dropout_all"), {}
        for k in self.needed:
            Xd, Xs, Y, D = {}, {}, {}, {}
            for gid in [g for g in d["target_gids"] if self.clusters["cluster_of"][g] == k]:
                i = region.index[gid]
                te = (region.period[i] == 2) if period == "test" else np.ones(len(region.period[i]), dtype=bool)
                ends = region.ends[i][te]
                if len(ends) == 0:
                    continue
                Xd[gid] = np.stack([region.dyn[i][e - W + 1: e + 1] for e in ends])
                Xs[gid] = np.repeat(region.stat[i][None, :], len(ends), axis=0)
                Y[gid] = frames[gid]["y"][ends].reshape(-1, 1)
                D[gid] = region.dates[i][te]
            for gid in Xd:                      # one call per gauge: each can have its own target scaler
                results.update(run_mc_uncertainty(
                    models[k][0], {gid: Xd[gid]}, {gid: Xs[gid]}, {gid: Y[gid]}, {gid: D[gid]},
                    IdentityScaler(), IdentityScaler(), d["norm"].target_for(gid),
                    self._paths(k, 0)[0], n_samples=c["mc_samples"], save_dir=base / sub))
        pr = calculate_p_r_factor(results)
        (base / sub).mkdir(parents=True, exist_ok=True)
        pr.to_csv(base / sub / "P_R_Factor(MC_Uncertainty).csv", index=False)
        print(pr)
        try:
            if period != "test":
                raise RuntimeError("plots are made for the test period only")
            plot_all_gauges(results, c["model_name"], start_date=c["plot_start"],
                                              end_date=c["plot_end"], save_dir=base / "Plots" / "MC")
        except Exception as exc:
            print("  MC plots skipped:", exc)
        return self

    def aleatoric(self, n_samples=None, scale=None, period="test"):
        """Input (aleatoric) uncertainty on the test period (period="test") or on the whole record (period="all", written
        to Aleatoric_all): perturb the meteorological forcings, predict again, and
        take the 5th to 95th percentile of the runs. Writes <model>/<run_tag>/Aleatoric/<gauge>_aleatoric.csv (same
        columns as the MC-dropout files) and P_R_Factor(Aleatoric).csv."""
        from QuestDL.processing.uncertainty_ import perturb_dyn, calculate_p_r_factor
        from QuestDL.post_processing.plotting import plot_all_gauges
        if self.clusters is None:
            self.setup()
        c, d = self.cfg, self.data
        n = int(n_samples or c["aleatoric_samples"])
        scale = float(c["aleatoric_scale"] if scale is None else scale)
        models = self._load_models()
        region, frames, norm, adapter = d["region"], d["frames"], d["norm"], d["adapter"]
        dyn_vars = list(c["dyn_vars"] or adapter.default_dyn_vars())
        log_vars = set(c["log_dyn_vars"]) if c["log_dyn_vars"] is not None else set(adapter.log_dyn_vars)
        monthly = c["timestep"] == "monthly"
        base = self.result_dir / c["model_name"] / c["run_tag"]
        out_dir = base / ("Aleatoric" if period == "test" else "Aleatoric_all")
        out_dir.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(c["aleatoric_seed"])
        rr.print_header("ALEATORIC UNCERTAINTY")
        results = {}
        for gid in d["target_gids"]:
            i = region.index[gid]
            te = (region.period[i] == 2) if period == "test" else np.ones(len(region.period[i]), dtype=bool)
            if not te.any():
                continue
            k = self.clusters["cluster_of"][gid]
            scaler = norm.target_for(gid)
            predict = lambda reg: np.asarray(scaler.inverse_transform(
                predict_ensemble(models[k], reg.station_dataset(gid), c["batch_size"]))).reshape(-1)
            runs = []
            for _ in tqdm(range(n), desc=f"  {gid}", unit="run", ncols=80, leave=False):
                fr = dict(frames[gid])
                fr["dyn"] = perturb_dyn(frames[gid]["dyn"], frames[gid]["dates"], dyn_vars, log_vars, rng, monthly, scale)
                p = predict(Region({gid: fr}, norm, [gid], c["window"], c["train_end"], c["val_end"]))
                if len(p) != len(te):
                    raise RuntimeError(f"Gauge {gid}: perturbed windows differ from the original ({len(p)} vs {len(te)}).")
                runs.append(np.clip(p[te], 0, None))
            runs = np.stack(runs)
            df = pd.DataFrame(runs.T, columns=[f"run_{j + 1}" for j in range(n)])
            df["mean"] = runs.mean(axis=0)
            df["std"] = runs.std(axis=0)
            df["lower_ci"] = np.maximum(np.percentile(runs, 5, axis=0), 0)
            df["upper_ci"] = np.percentile(runs, 95, axis=0)
            df["observed"] = frames[gid]["y"][region.ends[i][te]]
            df["predicted"] = np.clip(predict(region)[te], 0, None)
            df["date"] = pd.to_datetime(region.dates[i][te])
            df = df.set_index("date")
            df.to_csv(out_dir / f"{gid}_aleatoric.csv")
            results[gid] = {"dataframe": df}
        pr = calculate_p_r_factor(results)
        pr.to_csv(out_dir / "P_R_Factor(Aleatoric).csv", index=False)
        print(pr)
        try:
            if period != "test":
                raise RuntimeError("plots are made for the test period only")
            plot_all_gauges(results, c["model_name"], start_date=c["plot_start"], end_date=c["plot_end"],
                            save_dir=base / "Plots" / "Aleatoric")
        except Exception as exc:
            print("  aleatoric plots skipped:", exc)
        return self

    # convenience
    saveresults = save_results

    def run_all(self):
        """Run all steps."""
        self.setup().train().evaluate().save_results().plot()
        if self.cfg["run_mc_dropout"]:
            self.uncertainty()
        if self.cfg["run_aleatoric"]:
            self.aleatoric()
        return self.done()

    def done(self):
        rr.print_done((time.time() - self._t0) / 60,
                      f"{Path(self.cfg['results_dir']).name}/{self.cfg['basin_name']}")
        return self
