"""
End-of-run reporting for QuestDL: console statistics and summary figures.

All figures are written to ``fig_dir`` as PNG and (optionally) shown.
Every function is defensive: a failing figure prints a message and the
run continues.
"""

from __future__ import annotations

import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.ticker

import matplotlib.pyplot as plt

PERIODS = ["Train", "Validation", "Test"]

# soft palette: cream paper, lavender, pastel blue, salmon, light gray (+ sage, butter, mauve)
CREAM, PAPER, MIST, MUTED, INK = "#FFFFFF", "#FFFFFF", "#D6D6D6", "#8A8497", "#3F3A4F"
LAVENDER, BLUE, SALMON = "#B3A3D8", "#9DC3E6", "#F0A294"
SALMON_D, BLUE_D, LAVENDER_D = "#E0766A", "#6B9AC8", "#8C79BF"
CAT = ["#9DC3E6", "#F0A294", "#B3A3D8", "#A8CDB3", "#F2D9A0", "#C9A3B8", "#8FB8B3", "#D6B79C",
       "#C9D6A3", "#E9B7CF"]
COLORS = {"Train": LAVENDER, "Validation": BLUE, "Test": SALMON}


_FIG_COUNT = [0]
_FIG_NAMES = []


def _finish(fig, path, show):
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    _FIG_COUNT[0] += 1
    if show:
        plt.show()
    else:
        plt.close(fig)


def _safe(fn):
    def wrapper(*a, **k):
        try:
            with plt.rc_context(_rc()):
                return fn(*a, **k)
        except Exception:
            print(f"  [figure skipped: {fn.__name__}]")
            traceback.print_exc(limit=2)
    wrapper.__name__ = fn.__name__
    return wrapper


# Console statistics
WIDTH = 74


def print_header(title):
    """Section banner:  ── TITLE ─────────────"""
    print("\n── " + str(title) + " " + "─" * max(3, WIDTH - len(str(title)) - 4))


def _kv(label, value):
    print(f"  {label:<13}{value}")


def print_config(cfg, basin, model, tag):
    print("\n" + "═" * WIDTH)
    print(f"  QUEST-DL   {basin}  │  {model}  │  run '{tag}'")
    print("═" * WIDTH)
    tb = cfg["train_basins"] or [basin]
    tb = "ALL basins" if tb == "ALL" else (basin if list(tb) == [basin] else f"{len(tb)} basins")
    _kv("Data", f"window {cfg['window']} d │ target {cfg['target_transform']} │ train on {tb}"
                f"{' (target held out)' if cfg['holdout_target'] else ''}")
    _kv("Split", f"train ≤ {cfg['train_end']} │ val ≤ {cfg['val_end']} │ test after")
    _kv("Model", f"{model} │ hidden {cfg['hidden_size']} │ dropout {cfg['dropout']}")
    _kv("Training", f"{cfg['n_epochs']} epochs (stop after {cfg['early_stopping_patience']} w/o gain) │ "
                    f"batch {cfg['batch_size']} │ lr {cfg['learning_rate']:g}")
    _kv("", f"{cfg['samples_per_epoch']} windows/epoch │ seeds {cfg['n_seeds']}"
            f"{' │ clusters ON' if cfg['use_clusters'] else ''}")


def print_data_stats(region, frames, norm, gids, basin_of, static, train_end, val_end):
    print_header("DATA")
    rows = []
    for g in gids:
        i = region.index[g]
        p = region.period[i]
        d = region.dates[i]
        rows.append({
            "gauge": g, "basin": basin_of.get(g, ""),
            "area_km2": frames[g]["area"],
            "windows": len(p),
            "train": int((p == 0).sum()), "val": int((p == 1).sum()), "test": int((p == 2).sum()),
            "first": str(d[0])[:10] if len(d) else "-",
            "last": str(d[-1])[:10] if len(d) else "-",
            "zero_flow_%": 100 * float(np.mean(frames[g]["y"][np.isfinite(frames[g]["y"])] <= 1e-4)),
        })
    df = pd.DataFrame(rows)
    _kv("Gauges", f"{len(df)}  ({', '.join(sorted(df.basin.unique()))})")
    _kv("Windows", f"{df.windows.sum():,} total │ train {df.train.sum():,} │ "
                   f"val {df['val'].sum():,} │ test {df.test.sum():,}")
    _kv("Area", f"{df.area_km2.min():,.0f} – {df.area_km2.max():,.0f} km²  (median {df.area_km2.median():,.0f})")
    _kv("Zero-flow", f"median {df['zero_flow_%'].median():.1f}% │ max {df['zero_flow_%'].max():.1f}%")
    if getattr(norm, "target_scaling", "pooled") == "gauge":
        _kv("Target", f"{norm.target.mode} │ scaled per gauge ({len(norm.gauge_targets)} gauges)")
    else:
        _kv("Target", f"{norm.target.mode} │ mean {norm.target.mean:.3f} │ std {norm.target.std:.3f}")
    _kv("Inputs", f"{region.n_dyn} dynamic │ {len(norm.stat_cols)} static")
    n_no_test, n_no_val = int((df.test == 0).sum()), int((df['val'] == 0).sum())
    if n_no_test or n_no_val:
        _kv("Warning", f"{n_no_test} gauge(s) without test windows, {n_no_val} without validation windows")
    return df


def print_cluster_stats(cluster_of, basin_of, frames, target_basin):
    df = pd.DataFrame({
        "gauge": list(cluster_of.keys()),
        "cluster": list(cluster_of.values()),
        "basin": [basin_of[g] for g in cluster_of],
        "area": [frames[g]["area"] for g in cluster_of]})
    out = df.groupby("cluster").agg(
        n_gauges=("gauge", "count"),
        n_target=("basin", lambda s: int((s == target_basin).sum())),
        n_basins=("basin", "nunique"),
        median_area=("area", "median")).round(0)
    if len(out) == 1:
        _kv("Clusters", "none - one model for all gauges")
    else:
        print_header("CLUSTERS")
        print(f"  {'cluster':<9}{'gauges':>7}{'target':>8}{'basins':>8}{'median km²':>13}")
        for c, r in out.iterrows():
            print(f"  {c!s:<9}{int(r.n_gauges):>7}{int(r.n_target):>8}{int(r.n_basins):>8}{r.median_area:>13,.0f}")
    return out


def print_epoch(epoch, n_epochs, train_loss, val_loss, best, best_epoch, lr, secs, metric=None):
    v = f"{val_loss:.4f}" if val_loss is not None else "  -   "
    star = " ★" if best_epoch == epoch else ""
    m = f" {metric}" if metric else ""
    return (f"  epoch {epoch:>3}/{n_epochs:<3}│ train{m} {train_loss:.4f} │ val{m} {v} │ "
            f"best{m} {best:.4f} (ep {best_epoch}) │ lr {lr:.1e} │ {secs:.0f}s{star}")


def _fmt(v, nd=2):
    return "  n/a" if v is None or not np.isfinite(v) else f"{v:.{nd}f}"


def print_results(station_metrics):
    print_header("RESULTS  (median over gauges)")
    groups = [("ALL", station_metrics)]
    if station_metrics.Cluster.nunique() > 1:
        groups += list(station_metrics.groupby("Cluster"))
    for cl, d in groups:
        n = d.Station.nunique()
        if len(groups) > 1:
            print(f"\n  Cluster {cl}  ({n} gauges)")
        else:
            print(f"  {n} gauges")
        print(f"  {'':<12}{'NSE':>7}{'logNSE':>8}{'KGE':>7}{'R²':>7}{'PBIAS%':>9}{'FHV%':>8}{'NSE>0.5':>9}")
        for per in PERIODS:
            x = d[d.Dataset == per]
            if x.empty:
                continue
            m = x[["nse", "log_nse", "kge", "r2", "pbias", "fhv"]].median()
            good = f"{int((x.nse > 0.5).sum())}/{int(x.nse.notna().sum())}"
            print(f"  {per:<12}{_fmt(m.nse):>7}{_fmt(m.log_nse):>8}{_fmt(m.kge):>7}{_fmt(m.r2):>7}"
                  f"{_fmt(m.pbias, 1):>9}{_fmt(m.fhv, 1):>8}{good:>9}")
    t = station_metrics[station_metrics.Dataset == "Test"].dropna(subset=["nse"]).sort_values("nse")
    if len(t):
        print()
        if len(t) <= 6:
            _kv("Test NSE", "  ".join(f"{r.Station}: {r.nse:.2f}" for r in t.itertuples()))
        else:
            _kv("Worst test", "  ".join(f"{r.Station}: {r.nse:.2f}" for r in t.head(5).itertuples()))
            _kv("Best test", "  ".join(f"{r.Station}: {r.nse:.2f}" for r in t.tail(5).iloc[::-1].itertuples()))


def print_done(minutes, out_name):
    print("\n" + "═" * WIDTH)
    print(f"  Done in {minutes:.1f} min  │  outputs in '{out_name}' (models, metrics, predictions, figures)")
    print("═" * WIDTH)


# Figures : multi-panel sheets in a soft serif style
#   01_overview     data availability, training curves, (clusters)
#   02_performance  metric CDFs, obs-vs-sim, period / cluster box plots
#   03_diagnostics  hydrographs + flow-duration, yearly bias, map, NSE vs attribute
#   04_clusters     one column of panels per cluster (only when clusters are used)
from cycler import cycler
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.gridspec import GridSpec

METRICS = [("nse", "NSE", (-1, 1)), ("kge", "KGE", (-1, 1)),
           ("log_nse", "log-NSE", (-1, 1)), ("pbias", "PBIAS (%)", (-100, 100))]

CMAP_AVAIL = LinearSegmentedColormap.from_list("avail", ["#F6F1E7", "#D5CBEA", "#9D8CC9"])
CMAP_BIAS = LinearSegmentedColormap.from_list("bias", [BLUE_D, "#BBD5EC", "#F7F3EA", "#F6BDB2", SALMON_D])
CMAP_SCORE = LinearSegmentedColormap.from_list("score", [SALMON_D, "#F6D5C4", "#F7F3EA", "#BBD5EC", LAVENDER_D])
CMAP_HEX = LinearSegmentedColormap.from_list("hexa", ["#E6DDF4", "#C6D9EE", "#A797D3", "#6F5DA3"])


def _rc():
    import logging
    logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
    return {
        "font.family": "serif",
        "font.serif": ["Georgia", "Palatino", "Palatino Linotype", "Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "dejavuserif",
        "figure.facecolor": CREAM, "savefig.facecolor": CREAM,
        "axes.facecolor": PAPER, "axes.edgecolor": MIST, "axes.labelcolor": INK,
        "axes.titlecolor": INK, "axes.titlesize": 11, "axes.titleweight": "bold",
        "axes.titlelocation": "left", "axes.titlepad": 8, "axes.labelsize": 9.5,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": "#E8E8E8", "grid.linewidth": 0.7, "axes.axisbelow": True,
        "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
        "text.color": INK, "legend.frameon": False, "legend.fontsize": 8,
        "axes.prop_cycle": cycler(color=CAT),
        "figure.titlesize": 15, "figure.titleweight": "bold",
    }


def _panel(ax, fn, *a, **k):
    """Draw one panel; a failure leaves a note in that panel instead of killing the sheet."""
    try:
        fn(ax, *a, **k)
    except Exception as exc:
        ax.clear()
        ax.set_xticks([])
        ax.set_yticks([])
        ax.text(0.5, 0.5, f"{fn.__name__[3:]}\nnot available\n({type(exc).__name__})",
                ha="center", va="center", transform=ax.transAxes, fontsize=8, color=MUTED)


_FIG_OPTS = {"dpi": 140, "fmt": "png"}


def _sheet(fig, path, show):
    path = Path(path).with_suffix("." + _FIG_OPTS["fmt"].lstrip("."))
    fig.savefig(path, dpi=_FIG_OPTS["dpi"], bbox_inches="tight")
    _FIG_COUNT[0] += 1
    _FIG_NAMES.append(path.name)
    if show:
        plt.show()
    else:
        plt.close(fig)


def _cbar(ax, im, label):
    cb = ax.figure.colorbar(im, ax=ax, pad=0.02)
    cb.set_label(label, color=INK)
    cb.outline.set_visible(False)
    cb.ax.tick_params(colors=MUTED, labelsize=8)
    return cb


def _box(ax, data, colors, labels):
    bp = ax.boxplot(data, patch_artist=True, showmeans=True, widths=0.55,
                    medianprops=dict(color=INK, lw=1.4),
                    meanprops=dict(marker="D", markerfacecolor="white", markeredgecolor=INK, markersize=4),
                    whiskerprops=dict(color=MUTED), capprops=dict(color=MUTED),
                    flierprops=dict(marker="o", markersize=3, markerfacecolor=MIST, markeredgecolor="none"))
    ax.set_xticklabels(labels)
    for patch, c in zip(bp["boxes"], colors):
        patch.set_facecolor(c)
        patch.set_edgecolor(MUTED)
        patch.set_alpha(0.95)
    return bp


def _no_grid(ax):
    ax.grid(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_visible(False)


def _accent(ax, color):
    """Coloured bar on top of a panel (used to label cluster columns)."""
    ax.spines["top"].set_visible(True)
    ax.spines["top"].set_color(color)
    ax.spines["top"].set_linewidth(3.5)


# panels
def _p_clusters(ax, X, labels, gids, target_gids):
    from sklearn.decomposition import PCA
    X = np.asarray(X)
    pc = PCA(n_components=2).fit(X)
    Z = pc.transform(X)
    labels = np.asarray(labels)
    tset = set(target_gids)
    is_t = np.array([g in tset for g in gids])
    for k, c in enumerate(np.unique(labels)):
        m = labels == c
        col = CAT[k % len(CAT)]
        ax.scatter(Z[m & ~is_t, 0], Z[m & ~is_t, 1], s=26, alpha=0.7, color=col, edgecolor="white",
                   linewidth=0.5, label=f"Cluster {c}")
        ax.scatter(Z[m & is_t, 0], Z[m & is_t, 1], s=130, edgecolor=INK, linewidth=0.8, marker="*", color=col)
    ax.set_xlabel(f"PC1 ({100 * pc.explained_variance_ratio_[0]:.0f}%)")
    ax.set_ylabel(f"PC2 ({100 * pc.explained_variance_ratio_[1]:.0f}%)")
    ax.set_title("Catchment clusters  (stars = target-basin gauges)")
    ax.legend(fontsize=7.5)


def _p_cluster_bar(ax, labels, gids, target_gids):
    labels = np.asarray(labels)
    is_t = np.array([g in set(target_gids) for g in gids])
    n_all = pd.Series(labels).value_counts().sort_index()
    n_t = pd.Series(labels[is_t]).value_counts().reindex(n_all.index).fillna(0)
    ax.bar(n_all.index.astype(str), n_all.values, color=MIST, label="all gauges", width=0.6)
    ax.bar(n_t.index.astype(str), n_t.values, color=[CAT[i % len(CAT)] for i in range(len(n_t))],
           label="target basin", width=0.6)
    ax.set_ylim(0, n_all.max() * 1.3)
    ax.set_xlabel("Cluster")
    ax.set_ylabel("Gauges")
    ax.set_title("Gauges per cluster")
    ax.legend()


def _p_availability(ax, region, gids, cluster_of, train_end, val_end):
    years = np.arange(1980, 2021)
    M = np.zeros((len(gids), len(years)))
    for r, g in enumerate(gids):
        d = pd.to_datetime(region.dates[region.index[g]])
        if len(d):
            cnt = pd.Series(1, index=d).groupby(d.year).sum()
            for y, v in cnt.items():
                if 1980 <= y <= 2020:
                    M[r, y - 1980] = v / 365.0
    order = np.argsort([cluster_of.get(g, 0) for g in gids], kind="stable")
    im = ax.imshow(M[order], aspect="auto", cmap=CMAP_AVAIL, vmin=0, vmax=1,
                   extent=[1979.5, 2020.5, len(gids) - 0.5, -0.5])
    for yr, lab in [(pd.Timestamp(train_end).year, "train | val"), (pd.Timestamp(val_end).year, "val | test")]:
        ax.axvline(yr + 0.5, color=INK, ls=(0, (4, 3)), lw=1)
        ax.text(yr + 0.5, 1.005, lab, transform=ax.get_xaxis_transform(), fontsize=7.5, color=MUTED,
                va="bottom", ha="center")
    multi = len(set(cluster_of.get(g, 0) for g in gids)) > 1
    if len(gids) <= 30:
        ax.set_yticks(range(len(gids)))
        ax.set_yticklabels([f"{gids[i]}" + (f" (c{cluster_of.get(gids[i], 0)})" if multi else "")
                            for i in order], fontsize=7.5)
    else:
        ax.set_ylabel(f"{len(gids)} gauges" + (" (sorted by cluster)" if multi else ""))
    ax.set_title("Usable windows per year")
    _no_grid(ax)
    _cbar(ax, im, "fraction of year")


def _p_training(ax, loss_paths):
    paths = {k: v for k, v in loss_paths.items() if Path(v).is_file()}
    if not paths:
        raise FileNotFoundError("no loss files")
    for i, (k, p) in enumerate(paths.items()):
        d = pd.read_csv(p)
        col = CAT[i % len(CAT)]
        ax.plot(d.epoch, d.train_loss, color=col, lw=2, label=f"{k} train")
        ax.plot(d.epoch, d.val_loss, color=col, lw=2, ls=(0, (4, 2)), label=f"{k} validation")
        b = d.val_loss.idxmin()
        ax.scatter(d.epoch[b], d.val_loss[b], color=col, edgecolor=INK, zorder=3, s=45)
    ax.set_xlabel("Epoch")
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    ax.set_ylabel("loss (standardised target)")
    ax.set_yscale("log")
    ax.set_title("Training curves  (dot = best epoch)")
    ax.legend(fontsize=7, ncol=2)


def _p_cdf(ax, sm, m, lab, lim, legend=False):
    for p in PERIODS:
        v = np.sort(sm.loc[sm.Dataset == p, m].dropna().values)
        if len(v):
            ax.plot(v, np.arange(1, len(v) + 1) / len(v), lw=2.2, label=f"{p} (n={len(v)})", color=COLORS[p])
    ax.set_xlim(*lim)
    ax.set_xlabel(lab)
    ax.set_ylabel("CDF over gauges")
    if m in ("nse", "kge", "log_nse"):
        ax.axvline(0, color=MUTED, lw=0.9)
    if legend:
        ax.legend()


def _p_hexbin(ax, pred_frames, areas, per):
    lim = (1e-3, 1e3)
    o, s = [], []
    for g, d in pred_frames.items():
        d = d[d.Period == per]
        o.append(d.Observed_Streamflow.values * 86.4 / areas[g])
        s.append(d.Predicted_Streamflow.values * 86.4 / areas[g])
    o, s = np.concatenate(o), np.concatenate(s)
    m = np.isfinite(o) & np.isfinite(s)
    o, s = np.clip(o[m], lim[0], None), np.clip(s[m], lim[0], None)
    ax.hexbin(o, s, xscale="log", yscale="log", gridsize=60, bins="log", cmap=CMAP_HEX, mincnt=1)
    ax.plot(lim, lim, color=SALMON_D, ls=(0, (4, 3)), lw=1.3)
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_title(f"{per}  (n={len(o):,})")
    ax.set_xlabel("Observed (mm/day)")
    ax.set_ylabel("Simulated (mm/day)")


def _p_box_period(ax, sm, m="nse", lab="NSE", lim=(-1, 1)):
    data = [sm.loc[sm.Dataset == p, m].dropna().clip(*lim).values for p in PERIODS]
    _box(ax, data, [COLORS[p] for p in PERIODS], PERIODS)
    ax.axhline(0, color=MUTED, lw=0.9)
    ax.set_ylabel(lab + " (clipped)")
    ax.set_title(f"{lab} by period")


def _p_box_cluster(ax, sm, m, lab):
    t = sm[sm.Dataset == "Test"].dropna(subset=[m])
    cl = sorted(t.Cluster.unique())
    data = [t.loc[t.Cluster == c, m].clip(-1, 1).values for c in cl]
    _box(ax, data, [CAT[k % len(CAT)] for k in range(len(cl))],
         [f"C{c}\n(n={len(d)})" for c, d in zip(cl, data)])
    ax.axhline(0, color=MUTED, lw=0.9)
    ax.set_ylabel(lab + " (test, clipped)")
    ax.set_title(f"Test {lab} by cluster")


def _p_hydro(ax, pred_frames, sm_test, rank_lab, g, cluster_of, n_years, first, compact=False):
    import matplotlib.dates as mdates
    d = pred_frames[g]
    d = d[d.Period == "Test"].set_index("Date").iloc[-365 * n_years:]
    nse_v = sm_test.set_index("Station").loc[g, "nse"]
    ax.fill_between(d.index, d.Observed_Streamflow, color=BLUE, alpha=0.35, lw=0)
    ax.plot(d.index, d.Observed_Streamflow, color=BLUE_D, lw=1.1, label="Observed")
    ax.plot(d.index, d.Predicted_Streamflow, color=SALMON_D, lw=1.1, label="Simulated")
    multi = len(set(cluster_of.values())) > 1
    cl = f" · cluster {cluster_of.get(g, 0)}" if multi else ""
    if compact:
        ax.set_title(f"{rank_lab} test gauge {g}{cl}\nNSE {nse_v:.2f} · last {n_years} y of test")
    else:
        ax.set_title(f"{rank_lab} test gauge {g}{cl}  ·  NSE {nse_v:.2f}  ·  last {n_years} y of test")
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.set_ylabel("Q (m³/s)")
    if first:
        ax.legend(loc="upper right")


def _p_fdc(ax, pred_frames, g, first):
    d = pred_frames[g]
    d = d[d.Period == "Test"]
    for col, c, lb in [("Observed_Streamflow", BLUE_D, "Observed"), ("Predicted_Streamflow", SALMON_D, "Simulated")]:
        v = np.sort(d[col].dropna().values)[::-1]
        ax.plot(100 * np.arange(1, len(v) + 1) / (len(v) + 1), v + 1e-3, color=c, lw=2, label=lb)
    ax.set_yscale("log")
    ax.set_title("Flow duration curve (test)")
    ax.set_xlabel("Exceedance (%)")
    if first:
        ax.legend()


def _p_bias(ax, pred_frames, train_end, val_end):
    years = np.arange(1980, 2021)
    gids = list(pred_frames.keys())
    M = np.full((len(gids), len(years)), np.nan)
    for r, g in enumerate(gids):
        d = pred_frames[g]
        for y, x in d.groupby(d.Date.dt.year):
            if len(x) >= 200 and x.Observed_Streamflow.sum() > 0:
                M[r, y - 1980] = 100 * (x.Predicted_Streamflow.sum() / x.Observed_Streamflow.sum() - 1)
    keep = ~np.all(np.isnan(M), axis=1)
    M, gids = M[keep], [g for g, k in zip(gids, keep) if k]
    im = ax.imshow(np.clip(M, -100, 100), aspect="auto", cmap=CMAP_BIAS, vmin=-100, vmax=100,
                   extent=[1979.5, 2020.5, len(gids) - 0.5, -0.5])
    ax.axvline(pd.Timestamp(train_end).year + 0.5, color=INK, ls=(0, (4, 3)), lw=1)
    ax.axvline(pd.Timestamp(val_end).year + 0.5, color=INK, ls=(0, (4, 3)), lw=1)
    if len(gids) <= 30:
        ax.set_yticks(range(len(gids)))
        ax.set_yticklabels(gids, fontsize=7.5)
    else:
        ax.set_ylabel(f"{len(gids)} gauges")
    ax.set_title("Annual volume bias  (salmon = over, blue = under)")
    _no_grid(ax)
    _cbar(ax, im, "bias (%)")


def _p_map(ax, sm, latlon, cluster_of):
    t = sm[sm.Dataset == "Test"].dropna(subset=["nse"]).set_index("Station")
    ll = latlon.reindex(t.index).dropna()
    if ll.empty:
        raise ValueError("no coordinates")
    sc = ax.scatter(ll.iloc[:, 1], ll.iloc[:, 0], c=t.loc[ll.index, "nse"].clip(-1, 1), cmap=CMAP_SCORE,
                    vmin=-1, vmax=1, s=70, edgecolor=INK, linewidth=0.6)
    _cbar(ax, sc, "Test NSE")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title("Test NSE by location")


def _p_attr(ax, sm, static):
    t = sm[sm.Dataset == "Test"].dropna(subset=["nse"]).set_index("Station")
    cols = [c for c in ["area_km2", "aridity_p_pet", "total_storage", "p_mean", "slope_mean"] if c in static.columns] or list(static.columns[:1])
    c = cols[0]
    x = static.reindex(t.index)[c].values.astype(float)
    ax.scatter(x, t.nse.clip(-1, 1), s=34, alpha=0.85, color=LAVENDER, edgecolor=INK, linewidth=0.4)
    if c in ("area_km2", "total_storage"):
        ax.set_xscale("log")
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel(c)
    ax.axhline(0, color=MUTED, lw=0.9)
    ax.yaxis.tick_right()
    ax.set_title(f"Test NSE (clipped) vs {c}")


# sheets
@_safe
def sheet_overview(fig_dir, show, region, target_gids, cluster_of, cluster_X, cluster_gids,
                   cluster_labels, loss_paths, train_end, val_end, title):
    has_cl = cluster_X is not None
    fig = plt.figure(figsize=(17, 10.5 if has_cl else 5.8))
    gs = GridSpec(2 if has_cl else 1, 12, figure=fig, height_ratios=[5, 4.5] if has_cl else None,
                  hspace=0.4, wspace=1.3, top=0.90)
    _panel(fig.add_subplot(gs[0, :8]), _p_availability, region, target_gids, cluster_of, train_end, val_end)
    _panel(fig.add_subplot(gs[0, 8:]), _p_training, loss_paths)
    if has_cl:
        _panel(fig.add_subplot(gs[1, :8]), _p_clusters, cluster_X, cluster_labels, cluster_gids, target_gids)
        _panel(fig.add_subplot(gs[1, 8:]), _p_cluster_bar, cluster_labels, cluster_gids, target_gids)
    fig.suptitle(f"{title}   ·   data & training", y=0.97)
    _sheet(fig, Path(fig_dir) / "01_overview.png", show)


@_safe
def sheet_performance(fig_dir, show, sm, pred_frames, areas, title):
    multi = sm.Cluster.nunique() > 1
    fig = plt.figure(figsize=(17, 13 if multi else 9))
    gs = GridSpec(3 if multi else 2, 12, figure=fig, hspace=0.42, wspace=1.5, top=0.92)
    for j, (m, lab, lim) in enumerate(METRICS):
        _panel(fig.add_subplot(gs[0, 3 * j:3 * j + 3]), _p_cdf, sm, m, lab, lim, legend=(j == 0))
    for j, per in enumerate(PERIODS):
        _panel(fig.add_subplot(gs[1, 3 * j:3 * j + 3]), _p_hexbin, pred_frames, areas, per)
    _panel(fig.add_subplot(gs[1, 9:]), _p_box_period, sm)
    if multi:
        for j, (m, lab) in enumerate([("nse", "NSE"), ("kge", "KGE"), ("log_nse", "log-NSE")]):
            _panel(fig.add_subplot(gs[2, 4 * j:4 * j + 4]), _p_box_cluster, sm, m, lab)
    fig.suptitle(f"{title}   ·   performance", y=0.97)
    _sheet(fig, Path(fig_dir) / "02_performance.png", show)


@_safe
def sheet_diagnostics(fig_dir, show, sm, pred_frames, static, latlon, cluster_of,
                      train_end, val_end, title, n_years=4):
    t = sm[sm.Dataset == "Test"].dropna(subset=["nse"]).sort_values("nse")
    if len(t) == 0:
        return
    if len(t) >= 3:
        picks = [("Worst", t.iloc[0].Station), ("Median", t.iloc[len(t) // 2].Station),
                 ("Best", t.iloc[-1].Station)]
    elif len(t) == 2:
        picks = [("Worst", t.iloc[0].Station), ("Best", t.iloc[-1].Station)]
    else:
        picks = [("Selected", t.iloc[0].Station)]
    n = len(picks)
    fig = plt.figure(figsize=(17, 4.2 * n + 3.2))
    gs = GridSpec(n + 1, 12, figure=fig, height_ratios=[1] * n + [1.25], hspace=0.55, wspace=2.6,
                  top=0.93 if n >= 3 else 0.89)
    for r, (lab, g) in enumerate(picks):
        _panel(fig.add_subplot(gs[r, :9]), _p_hydro, pred_frames, t, lab, g, cluster_of, n_years, r == 0)
        _panel(fig.add_subplot(gs[r, 9:]), _p_fdc, pred_frames, g, r == 0)
    _panel(fig.add_subplot(gs[n, :6]), _p_bias, pred_frames, train_end, val_end)
    if latlon is not None:
        _panel(fig.add_subplot(gs[n, 6:9]), _p_map, sm, latlon, cluster_of)
    if len(t) >= 3:
        _panel(fig.add_subplot(gs[n, 9:]), _p_attr, sm, static)
    fig.suptitle(f"{title}   ·   diagnostics", y=0.97)
    _sheet(fig, Path(fig_dir) / "03_diagnostics.png", show)


@_safe
def sheet_clusters(fig_dir, show, sm, pred_frames, areas, cluster_of, title, n_years=3):
    """One column of panels per cluster: NSE CDFs, test obs-vs-sim, median-gauge hydrograph + FDC."""
    cl = sorted(sm.Cluster.unique())
    if len(cl) < 2:
        return
    n = len(cl)
    fig = plt.figure(figsize=(4.8 * n + 1.2, 14))
    gs = GridSpec(4, n, figure=fig, hspace=0.6, wspace=0.38, top=0.90)
    for j, k in enumerate(cl):
        smk = sm[sm.Cluster == k]
        gids = set(smk.Station)
        pk = {g: d for g, d in pred_frames.items() if g in gids}
        col = CAT[j % len(CAT)]
        test = smk[smk.Dataset == "Test"].dropna(subset=["nse"]).sort_values("nse")
        med = f"{test.nse.median():.2f}" if len(test) else "n/a"
        ax = fig.add_subplot(gs[0, j])
        _panel(ax, _p_cdf, smk, "nse", "NSE", (-1, 1), legend=(j == 0))
        ax.set_title(f"Cluster {k}  ·  {len(gids)} gauges\nmedian test NSE {med}")
        _accent(ax, col)
        _panel(fig.add_subplot(gs[1, j]), _p_hexbin, pk, areas, "Test")
        if len(test):
            g = test.iloc[len(test) // 2].Station
            _panel(fig.add_subplot(gs[2, j]), _p_hydro, pk, test, "Median", g, cluster_of, n_years, j == 0,
                   compact=True)
            _panel(fig.add_subplot(gs[3, j]), _p_fdc, pk, g, j == 0)
    fig.suptitle(f"{title}   ·   per-cluster results", y=0.96)
    _sheet(fig, Path(fig_dir) / "04_clusters.png", show)


def make_all_figures(fig_dir, show, region, gids, target_gids, cluster_of, cluster_X, cluster_gids,
                     cluster_labels, loss_paths, station_metrics, pred_frames, areas, static,
                     latlon, train_end, val_end, title="QUEST-DL",
                     which=("overview", "performance", "diagnostics", "clusters"), dpi=140, fmt="png"):
    fig_dir = Path(fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    _FIG_COUNT[0] = 0
    _FIG_NAMES.clear()
    _FIG_OPTS.update(dpi=dpi, fmt=fmt)
    which = [w.lower() for w in (which or [])]
    if "overview" in which:
        sheet_overview(fig_dir, show, region, target_gids, cluster_of, cluster_X, cluster_gids,
                       cluster_labels, loss_paths, train_end, val_end, title)
    if "performance" in which:
        sheet_performance(fig_dir, show, station_metrics, pred_frames, areas, title)
    if "diagnostics" in which:
        sheet_diagnostics(fig_dir, show, station_metrics, pred_frames, static, latlon, cluster_of,
                          train_end, val_end, title)
    if "clusters" in which:
        sheet_clusters(fig_dir, show, station_metrics, pred_frames, areas, cluster_of, title)
    print_header("FIGURES")
    print(f"  {_FIG_COUNT[0]} figure sheet(s) saved: {', '.join(_FIG_NAMES) or '-'}  →  {fig_dir}")
    return fig_dir
