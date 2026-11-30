"""Compare evaluated QuestRun objects: summary tables and a ranked figure sheet."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

from QuestDL.post_processing import run_report as rr

PERIODS = rr.PERIODS
SUMMARY_COLS = ["nse", "log_nse", "kge", "r2", "pbias", "fhv", "rmse", "mae"]


def _sm(run):
    return run.station_metrics if hasattr(run, "station_metrics") else run


# tables
def summary_table(runs):
    """Median metrics over gauges, one row per model x period."""
    rows = []
    for name, run in runs.items():
        sm = _sm(run)
        for per in PERIODS:
            x = sm[sm.Dataset == per]
            if x.empty:
                continue
            r = {"Model": name, "Dataset": per, "n_stations": int(x.Station.nunique())}
            r.update({c: float(x[c].median()) for c in SUMMARY_COLS if c in x})
            r["frac_nse_gt_0.5"] = float((x.nse > 0.5).mean())
            rows.append(r)
    return pd.DataFrame(rows)


def cluster_table(runs, metric="nse"):
    """Median TEST metric per model (rows) and cluster (columns)."""
    out = {}
    for name, run in runs.items():
        t = _sm(run)
        t = t[t.Dataset == "Test"]
        out[name] = t.groupby("Cluster")[metric].median()
    return pd.DataFrame(out).T.sort_index(axis=1)


def print_ranking(tbl):
    t = tbl[tbl.Dataset == "Test"].sort_values("nse", ascending=False)
    rr.print_header("MODEL COMPARISON  (median over gauges, test period)")
    print(f"  {'':<2}{'model':<16}{'NSE':>7}{'KGE':>7}{'logNSE':>8}{'PBIAS%':>9}{'NSE>0.5':>9}")
    for i, (_, r) in enumerate(t.iterrows()):
        print(f"  {'★ ' if i == 0 else '  '}{r['Model']:<16}{r['nse']:>7.2f}{r['kge']:>7.2f}{r['log_nse']:>8.2f}"
              f"{r['pbias']:>9.1f}{r['frac_nse_gt_0.5']:>9.2f}")


# panels
def _colors(names):
    return {n: rr.CAT[i % len(rr.CAT)] for i, n in enumerate(names)}


def _pc_box(ax, runs, col):
    names = list(runs)
    data = [_sm(runs[n]).query("Dataset == 'Test'").nse.dropna().clip(-1, 1).values for n in names]
    rr._box(ax, data, [col[n] for n in names], names)
    ax.axhline(0, color=rr.MUTED, lw=0.9)
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    ax.set_ylabel("Test NSE (clipped)")
    ax.set_title("Test NSE by model")


def _pc_cdf(ax, runs, col):
    for n, run in runs.items():
        v = np.sort(_sm(run).query("Dataset == 'Test'").nse.dropna().values)
        if len(v):
            ax.plot(v, np.arange(1, len(v) + 1) / len(v), lw=2.2, color=col[n], label=n)
    ax.axvline(0, color=rr.MUTED, lw=0.9)
    ax.set_xlim(-1, 1)
    ax.set_xlabel("Test NSE")
    ax.set_ylabel("CDF over gauges")
    ax.set_title("Distribution of test NSE")
    ax.legend(fontsize=7, ncol=2)


def _pc_heat(ax, tbl):
    t = tbl[tbl.Dataset == "Test"].set_index("Model")
    cols = [c for c in ["nse", "kge", "log_nse", "r2"] if c in t]
    M = t[cols].to_numpy(dtype=float)
    im = ax.imshow(M, aspect="auto", cmap=rr.CMAP_SCORE, vmin=min(0, np.nanmin(M)), vmax=1)
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(["NSE", "KGE", "log-NSE", "R²"][:len(cols)])
    ax.set_yticks(range(len(t)))
    ax.set_yticklabels(t.index)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=8, color=rr.INK)
    ax.set_title("Median test metrics")
    rr._no_grid(ax)
    rr._cbar(ax, im, "score")


def _pc_bars(ax, tbl, names):
    w = 0.26
    x = np.arange(len(names))
    for k, per in enumerate(PERIODS):
        v = [tbl[(tbl.Model == n) & (tbl.Dataset == per)].nse.median() for n in names]
        ax.bar(x + (k - 1) * w, v, w, color=rr.COLORS[per], label=per)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=30, ha="right")
    ax.axhline(0, color=rr.MUTED, lw=0.9)
    ax.set_ylabel("median NSE")
    ax.set_title("Train / validation / test NSE  (gap = over-fitting)")
    ax.legend(ncol=3)


def _pc_overlay(ax, runs, col, gauge, n_years=3):
    names = [n for n, r in runs.items() if hasattr(r, "predictions") and gauge in r.predictions]
    first = runs[names[0]].predictions[gauge]
    d = first[first.Period == "Test"].set_index("Date").iloc[-365 * n_years:]
    ax.fill_between(d.index, d.Observed_Streamflow, color=rr.BLUE, alpha=0.35, lw=0)
    ax.plot(d.index, d.Observed_Streamflow, color=rr.INK, lw=1.4, label="Observed")
    for n in names:
        p = runs[n].predictions[gauge]
        p = p[p.Period == "Test"].set_index("Date").iloc[-365 * n_years:]
        ax.plot(p.index, p.Predicted_Streamflow, color=col[n], lw=1.1, alpha=0.95, label=n)
    import matplotlib.dates as mdates
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.set_ylabel("Q (m³/s)")
    ax.set_title(f"All models on gauge {gauge}  ·  last {n_years} y of test")
    ax.legend(ncol=min(len(names) + 1, 5), fontsize=7.5, loc="upper right")


def _pc_cluster_heat(ax, runs):
    T = cluster_table(runs)
    M = T.to_numpy(dtype=float)
    im = ax.imshow(M, aspect="auto", cmap=rr.CMAP_SCORE, vmin=min(0, np.nanmin(M)), vmax=1)
    ax.set_xticks(range(T.shape[1]))
    ax.set_xticklabels([f"Cluster {c}" for c in T.columns])
    ax.set_yticks(range(T.shape[0]))
    ax.set_yticklabels(T.index)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=8, color=rr.INK)
    ax.set_title("Median test NSE per cluster")
    rr._no_grid(ax)
    rr._cbar(ax, im, "NSE")


# entry point
def compare_models(runs, path, title="QUEST-DL", gauge=None, fmt="png", dpi=140, show=False):
    """runs: {name: evaluated QuestRun}. path: output folder (required). gauge: gauge for the hydrograph."""
    if path is None:
        raise ValueError("compare_models(): 'path' (output folder) must be given explicitly.")
    runs = {n: r for n, r in runs.items() if r is not None and _sm(r) is not None and len(_sm(r))}
    if len(runs) < 2:
        raise ValueError("compare_models() needs at least two evaluated models.")
    out = Path(path).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    names = list(runs)
    col = _colors(names)

    tbl = summary_table(runs)
    tbl.to_csv(out / "model_comparison_summary.csv", index=False)
    multi = any(_sm(r).Cluster.nunique() > 1 for r in runs.values())
    if multi:
        cluster_table(runs).to_csv(out / "model_comparison_by_cluster.csv")
    print_ranking(tbl)

    # gauge for the overlay: median average test NSE across models
    with_pred = [r for r in runs.values() if hasattr(r, "predictions") and r.predictions]
    if gauge is None and with_pred:
        t = pd.concat([_sm(r).query("Dataset == 'Test'")[["Station", "nse"]] for r in with_pred])
        m = t.groupby("Station").nse.mean().dropna().sort_values()
        gauge = m.index[len(m) // 2] if len(m) else None

    rows = [1, 1] + ([0.9] if with_pred and gauge else []) + ([0.8] if multi else [])
    with plt.rc_context(rr._rc()):
        fig = plt.figure(figsize=(17, 4.4 * sum(rows)))
        gs = GridSpec(len(rows), 12, figure=fig, height_ratios=rows, hspace=0.62, wspace=1.6, top=0.93)
        rr._panel(fig.add_subplot(gs[0, :6]), _pc_box, runs, col)
        rr._panel(fig.add_subplot(gs[0, 6:]), _pc_cdf, runs, col)
        rr._panel(fig.add_subplot(gs[1, :5]), _pc_heat, tbl)
        rr._panel(fig.add_subplot(gs[1, 5:]), _pc_bars, tbl, names)
        r = 2
        if with_pred and gauge:
            rr._panel(fig.add_subplot(gs[r, :]), _pc_overlay, runs, col, gauge)
            r += 1
        if multi:
            rr._panel(fig.add_subplot(gs[r, :]), _pc_cluster_heat, runs)
        fig.suptitle(f"{title}   ·   model comparison", y=0.97)
        fpath = out / f"model_comparison.{fmt.lstrip('.')}"
        fig.savefig(fpath, dpi=dpi, bbox_inches="tight")
        plt.show() if show else plt.close(fig)
    rr.print_header("COMPARISON SAVED")
    print(f"  model_comparison.{fmt}, model_comparison_summary.csv"
          f"{', model_comparison_by_cluster.csv' if multi else ''}  →  {out}")
    return tbl
