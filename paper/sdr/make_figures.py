"""Paper-sized figures for the SDR submission, drawn from results/metrics/*.csv.

Run from the repo root:  python paper/sdr/make_figures.py
Writes paper/sdr/fig/{tau,pareto,drift}.pdf (vector) and .png.
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
MET = ROOT / "results" / "metrics"
OUT = Path(__file__).resolve().parent / "fig"
OUT.mkdir(exist_ok=True)

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9,
    "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8,
    "axes.spines.top": False, "axes.spines.right": False,
    "pdf.fonttype": 42,
})
BLUE, ORANGE, GREY = "#1f5fa8", "#d1601f", "#777777"


def rows(name):
    with open(MET / name, newline="") as f:
        return list(csv.DictReader(f))


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


# ---- Fig 1: rank agreement between readings/metrics (Kendall tau, entity-bootstrap CI, 7 detectors) ----
def fig_tau():
    data = rows("bootstrap_tau_sdr.csv")
    order = ["msl", "smap", "smd", "nab"]
    series = [("F2 AUC-PR vs fixed PA-F1", "AUC-PR vs fixed-threshold PA-F1", ORANGE),
              ("F1 point vs event accuracy", "point vs event accuracy (TS 23.288 formula)", BLUE)]
    fig, ax = plt.subplots(figsize=(3.5, 2.5))
    for k, (key, label, col) in enumerate(series):
        for i, ds in enumerate(order):
            r = next(x for x in data if x["dataset"] == ds and x["analysis"].startswith(key))
            t, lo, hi = float(r["tau"]), float(r["ci_lo"]), float(r["ci_hi"])
            y = i + (k - 0.5) * 0.28
            ax.plot([lo, hi], [y, y], color=col, lw=1.6)
            ax.plot(t, y, "o", color=col, ms=5, label=label if i == 0 else None)
    ax.axvline(0, color="k", lw=0.8)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([d.upper() for d in order])
    ax.invert_yaxis()
    ax.set_xlim(-1.05, 1.05)
    ax.set_xlabel("Kendall " + chr(0x3c4) + " between detector rankings")
    ax.legend(loc="upper center", bbox_to_anchor=(0.4, 1.3), frameon=False, ncol=1)
    ax.grid(axis="x", alpha=0.25)
    save(fig, "tau")


# ---- Fig 2: accuracy vs latency (Pareto), grouped by detector family ------------
def fig_pareto():
    data = rows("pareto_accuracy_footprint.csv")
    fam = {  # config -> (label, colour, marker)
        "static_z": ("static_z (no learning)", "#111111", "*"),
        "ewma": ("EWMA", "#2a9d8f", "s"),
        "ewma_slow": ("slow EWMA", "#8ab17d", "s"),
        "hst": ("Half-Space Trees", "#9b59b6", "D"),
        "window_iforest": ("window iForest", GREY, "X"),
    }
    def style(cfg):
        if cfg in fam:
            return fam[cfg]
        if cfg.startswith("quant_ae"):
            return ("autoencoder (int8)", ORANGE, "o")
        return ("conv forecaster (int8)", BLUE, "^")
    sets = [("smap", "SMAP"), ("smd", "SMD"), ("nab", "NAB")]  # MSL was not profiled
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.0), sharex=True)
    seen = {}
    for ax, (ds, title) in zip(axes, sets):
        pts = [r for r in data if r["dataset"] == ds and r["med"] not in ("", None)]
        for r in pts:
            cfg = r["config"]
            lab, col, mk = style(cfg)
            x, y = float(r["med"]), float(r["auc_pr_mean"])
            h = ax.scatter(x, y, c=col, marker=mk, s=70 if mk == "*" else 26,
                           edgecolors="white", linewidths=0.4, zorder=3)
            seen.setdefault(lab, h)
        ax.set_xscale("log")
        ax.set_title(title)
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("AUC-PR")
    axes[1].set_xlabel("median latency per sample (µs, log scale)")
    fig.legend(seen.values(), seen.keys(), loc="lower center", ncol=7, fontsize=6.5,
               frameon=False, bbox_to_anchor=(0.5, -0.1), handletextpad=0.2, columnspacing=0.9)
    fig.tight_layout(w_pad=0.8)
    save(fig, "pareto")


# ---- Fig 3: synthetic drift, change vs clean, pooled, with CI --------------------
def fig_drift():
    data = rows("bootstrap_drift_degradation.csv")
    pooled = [r for r in data if r["dataset"].startswith("POOLED")]
    cfgs = ["ewma", "ewma_slow", "static_z", "hst", "quant_ae/tiny", "tiny_seq/tiny", "window_iforest"]
    names = {"ewma": "EWMA", "ewma_slow": "slow EWMA", "static_z": "static_z", "hst": "HS-Trees",
             "quant_ae/tiny": "autoencoder", "tiny_seq/tiny": "forecaster", "window_iforest": "iForest"}
    kinds = [("mean", "mean shift", BLUE), ("variance", "variance shift", ORANGE)]
    fig, axes = plt.subplots(1, 2, figsize=(3.5, 2.7), sharey=True)
    for ax, (metric, title) in zip(axes, [("auc_pr", "AUC-PR"), ("pa_f1_fixed", "fixed-threshold PA-F1")]):
        for k, (kind, label, col) in enumerate(kinds):
            for i, c in enumerate(cfgs):
                r = next(x for x in pooled if x["config"] == c and x["kind"] == kind and x["metric"] == metric)
                y = i + (k - 0.5) * 0.3
                e, lo, hi = float(r["estimate"]), float(r["ci_lo"]), float(r["ci_hi"])
                ax.plot([lo, hi], [y, y], color=col, lw=1.4)
                ax.plot(e, y, "o", color=col, ms=3.8, label=label if i == 0 else None)
        ax.axvline(0, color="k", lw=0.8)
        ax.set_title(title, fontsize=8.5)
        ax.set_xlim(-0.17, 0.03)
        ax.set_xticks([-0.10, 0])
        ax.set_xticklabels(["−0.10", "0"])
        ax.tick_params(axis="x", labelsize=8)
        ax.grid(axis="x", alpha=0.25)
    axes[0].set_yticks(range(len(cfgs)))
    axes[0].set_yticklabels([names[c] for c in cfgs], fontsize=8)
    axes[0].invert_yaxis()
    fig.supxlabel("change vs clean data (synthetic drift)", fontsize=8.5, y=0.02)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.55, 1.03))
    fig.tight_layout(rect=(0, 0.04, 1, 0.93), w_pad=0.6)
    save(fig, "drift")


if __name__ == "__main__":
    fig_tau()
    fig_pareto()
    fig_drift()
    print("wrote", sorted(p.name for p in OUT.iterdir()))
