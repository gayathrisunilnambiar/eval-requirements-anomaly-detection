"""Entity-bootstrap confidence intervals for the rank correlations quoted in the SDR paper (7 detector configs).

  F1: Kendall tau (tau-a, as in standard_accuracy.py) between the 'point' and the 'event' reading of
      correct-over-total accuracy, from results/metrics/standard_accuracy.csv (seed 0, fixed threshold q=0.99).
  F2: Kendall tau between AUC-PR and fixed-threshold PA-F1 on the same 7 configs (16 KB tier for learned models,
      clean data, no adaptation, mean over 3 seeds), from results/metrics/metrics.csv.  This avoids the near-duplicate
      size-cap variants that the 11-config version of bootstrap.py includes.

Resampling unit: entities within a dataset (paired across detectors), 2000 resamples, RNG seed 7, percentile 95% CI.
Output: results/metrics/bootstrap_tau_sdr.csv

    python -m src.analysis.bootstrap_tau_sdr
"""
from __future__ import annotations
import csv
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

OUT = "results/metrics/bootstrap_tau_sdr.csv"
B = 2000
CFG7 = [("ewma", "none"), ("ewma_slow", "none"), ("static_z", "none"), ("hst", "none"), ("window_iforest", "none"),
        ("quant_ae", "tiny"), ("tiny_seq", "tiny")]


def tau_a(x, y) -> float:
    c = d = 0
    for i, j in combinations(range(len(x)), 2):
        s = np.sign(x[i] - x[j]) * np.sign(y[i] - y[j])
        c += s > 0
        d += s < 0
    return (c - d) / (len(x) * (len(x) - 1) / 2)


def boot(a: np.ndarray, b: np.ndarray, rng) -> tuple[float, float, float, float, float]:
    """a, b: entities x configs. Returns tau on full sample, 95% CI, P(tau<0)."""
    n = a.shape[0]
    est = tau_a(a.mean(0), b.mean(0))
    ts = []
    for _ in range(B):
        idx = rng.integers(0, n, n)
        ts.append(tau_a(a[idx].mean(0), b[idx].mean(0)))
    ts = np.array(ts)
    return est, float(np.percentile(ts, 2.5)), float(np.percentile(ts, 97.5)), float(np.mean(ts < 0)), float(spearmanr(a.mean(0), b.mean(0)).correlation)


def main() -> None:
    rng = np.random.default_rng(7)
    rows = []
    sa = pd.read_csv("results/metrics/standard_accuracy.csv")
    cfgs = [c if t == "none" else f"{c}/{t}" for c, t in CFG7]
    for ds, g in sa.groupby("dataset"):
        pt = g.pivot(index="entity", columns="config", values="point_acc")[cfgs].dropna().to_numpy()
        ev = g.pivot(index="entity", columns="config", values="event_acc")[cfgs].dropna().to_numpy()
        n = min(len(pt), len(ev))
        e, lo, hi, p, rho = boot(pt[:n], ev[:n], rng)
        rows.append({"analysis": "F1 point vs event accuracy", "dataset": ds, "n_entities": n,
                     "tau": e, "ci_lo": lo, "ci_hi": hi, "p_tau_negative": p, "spearman": rho})
    m = pd.read_csv("results/metrics/metrics.csv")
    m = m[(m.adapt == "none") & (m.drift == "clean")]
    keep = pd.concat([m[(m.detector == d) & (m.budget_tier == t)] for d, t in CFG7])
    keep = keep.assign(config=np.where(keep.budget_tier == "none", keep.detector, keep.detector + "/" + keep.budget_tier))
    per = keep.groupby(["dataset", "entity", "config"])[["auc_pr", "pa_f1_fixed"]].mean().reset_index()
    for ds, g in per.groupby("dataset"):
        au = g.pivot(index="entity", columns="config", values="auc_pr")[cfgs].dropna().to_numpy()
        pa = g.pivot(index="entity", columns="config", values="pa_f1_fixed")[cfgs].dropna().to_numpy()
        e, lo, hi, p, rho = boot(au, pa, rng)
        rows.append({"analysis": "F2 AUC-PR vs fixed PA-F1 (7 configs)", "dataset": ds, "n_entities": len(au),
                     "tau": e, "ci_lo": lo, "ci_hi": hi, "p_tau_negative": p, "spearman": rho})
    with open(OUT, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(f"{r['analysis']:38s} {r['dataset']:5s} n={r['n_entities']:3d} tau={r['tau']:+.2f} "
              f"[{r['ci_lo']:+.2f},{r['ci_hi']:+.2f}] P(tau<0)={r['p_tau_negative']:.3f} spearman={r['spearman']:+.2f}")


if __name__ == "__main__":
    main()
