"""Join local profiling with accuracy -> Pareto tables/figures (accuracy vs per-sample latency and vs model size).

Latency/size come from results/profiling/profiling_summary.csv (one representative series per dataset:
NAB nyc_taxi D=1, SMAP P-1 D=25, SMD machine-1-1 D=38; MSL was not profiled). Accuracy is the dataset-level mean
AUC-PR / range-F1 (fixed) from results/metrics/table_main_clean.csv (clean data, no adaptation).
Latency is for this Python/PyTorch/sklearn/river implementation on one laptop CPU, single thread: a RELATIVE
comparison, not an MCU number; energy is not measured.

    python -m src.analysis.profiling_report
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]


def pareto_mask(cost: np.ndarray, acc: np.ndarray) -> np.ndarray:
    """True where no other point is at least as cheap AND at least as accurate (and strictly better in one)."""
    ok = np.ones(len(cost), bool)
    for i in range(len(cost)):
        dom = (cost <= cost[i]) & (acc >= acc[i]) & ((cost < cost[i]) | (acc > acc[i]))
        ok[i] = not dom.any()
    return ok


def summarize() -> pd.DataFrame:
    """Median over the independent profiling repeats -> results/profiling/profiling_summary.csv."""
    d = pd.read_csv(ROOT / "results" / "profiling" / "profiling.csv")
    g = d.groupby(["dataset", "detector", "tier"])
    m = g.agg(n_feat=("n_features", "first"), bytes=("model_bytes", "first"), params=("n_params", "first"),
              macs=("macs_per_sample", "first"), med=("lat_median_us", "median"), p95=("lat_p95_us", "median"),
              rss=("rss_stream_growth_mb", "median"), tm_kb=("tracemalloc_peak_kb", "median"),
              refit=("refit_overhead_us_per_sample", "median"), thr=("thr_overhead_us_per_sample", "median")).round(1)
    m.to_csv(ROOT / "results" / "profiling" / "profiling_summary.csv")
    return m.reset_index()


def main():
    prof = summarize()
    prof["config"] = np.where(prof.tier == "none", prof.detector, prof.detector + "/" + prof.tier)
    acc = pd.read_csv(ROOT / "results" / "metrics" / "table_main_clean.csv")
    j = acc.merge(prof[["dataset", "config", "med", "p95", "bytes", "params", "macs", "refit", "thr"]], on=["dataset", "config"])
    rows = []
    for ds, g in j.groupby("dataset"):
        g = g.copy()
        for m in ("auc_pr_mean", "range_f1_fixed_mean"):
            g[f"pareto_latency_{m}"] = pareto_mask(g.med.values, g[m].values)
            g[f"pareto_size_{m}"] = pareto_mask(g.bytes.values, g[m].values)
        rows.append(g)
    out = pd.concat(rows)
    out.to_csv(ROOT / "results" / "metrics" / "pareto_accuracy_footprint.csv", index=False)

    fig_dir = ROOT / "figures"
    ds_list = sorted(out.dataset.unique())
    for xcol, xlabel, fname in (("med", "median per-sample latency (us, log)", "pareto_auc_vs_latency.png"),
                                ("bytes", "model size (bytes, log)", "pareto_auc_vs_bytes.png")):
        fig, axs = plt.subplots(1, len(ds_list), figsize=(4.2 * len(ds_list), 3.6), squeeze=False)
        for ax, ds in zip(axs[0], ds_list):
            g = out[out.dataset == ds]
            ax.scatter(g[xcol], g.auc_pr_mean, s=18)
            for _, r in g.iterrows():
                ax.annotate(r.config, (r[xcol], r.auc_pr_mean), fontsize=6, xytext=(3, 3), textcoords="offset points")
            front = g[g[f"pareto_{'latency' if xcol == 'med' else 'size'}_auc_pr_mean"]].sort_values(xcol)
            ax.step(front[xcol], front.auc_pr_mean, where="post", color="k", lw=0.8)
            ax.set_xscale("log"); ax.set_xlabel(xlabel); ax.set_ylabel("AUC-PR (clean, no adaptation)"); ax.set_title(ds)
        fig.suptitle("Accuracy vs footprint; black line = Pareto front (one laptop CPU, single thread; relative only)")
        fig.tight_layout(); fig.savefig(fig_dir / fname, dpi=150); plt.close(fig)
    print(out.groupby("dataset").apply(lambda g: g[g.pareto_latency_auc_pr_mean].config.tolist()).to_string())
    print(out.groupby("dataset").apply(lambda g: g[g.pareto_size_auc_pr_mean].config.tolist()).to_string())


if __name__ == "__main__":
    main()
