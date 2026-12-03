"""Range-F1 parameter sensitivity and best-of-N inflation (SDR camera-ready, reviewer 2).

1. Parameter sensitivity.  Same setting as src/analysis/f1_variants.py (clean, seed 0, 16 KB tier, fixed threshold =
   0.99 train-score quantile, 7 detector configs, 4 datasets).  Range-F1 over the Tatbul et al. (2018) grid
   alpha (existence reward) in {0, 0.5} x recall positional bias in {flat, front, back} x cardinality gamma in {1, 1/x};
   per dataset the Kendall tau (tau-a) of the 7-config ranking against the default (alpha 0, flat, gamma 1), and the
   default's top-1 config vs each variant's.
2. Best-of-N inflation.  From results/metrics/metrics.csv (clean, no adaptation, seeds 0-2): for the two learned models
   at each size cap, (a) best seed chosen once per dataset: max over seeds of the dataset mean minus the mean over seeds;
   (b) best seed chosen per entity: mean over entities of the per-entity max minus the per-entity mean.  AUC-PR,
   fixed-threshold PA-F1 and range-F1.

Output: results/metrics/range_f1_sensitivity.csv, range_f1_sensitivity_tau.csv, best_of_n_inflation.csv.

    python -m src.analysis.range_f1_sensitivity
"""
from __future__ import annotations
import csv
import glob
import os
from collections import defaultdict
from itertools import product

import numpy as np
import pandas as pd

from src.analysis.f1_variants import CONFIGS, tau
from src.metrics.metrics import fixed_threshold, range_f1

SCORES = "results/scores"
OUT = "results/metrics"
GRID = list(product((0.0, 0.5), ("flat", "front", "back"), ("one", "reciprocal")))
DEFAULT = (0.0, "flat", "one")


def label(g) -> str:
    return f"a{g[0]:g}-{g[1]}-{'g1' if g[2] == 'one' else 'g1/x'}"


def sensitivity() -> None:
    acc = defaultdict(lambda: defaultdict(list))
    for det, tier in CONFIGS:
        cfg = det if tier == "none" else f"{det}/{tier}"
        for f in sorted(glob.glob(f"{SCORES}/*--{det}--{tier}--none--clean--s0.npz")):
            ds = os.path.basename(f).split("--")[0]
            z = np.load(f, allow_pickle=True)
            y = z["labels"].astype(int)
            if y.sum() == 0:
                continue
            p = z["scores"] > fixed_threshold(z["train_scores"], 0.99)
            for g in GRID:
                acc[(ds, cfg)][label(g)].append(range_f1(p, y, *g))
        print("done", cfg, flush=True)
    rows = [{"dataset": ds, "config": cfg, **{k: float(np.mean(v)) for k, v in m.items()}}
            for (ds, cfg), m in sorted(acc.items())]
    with open(f"{OUT}/range_f1_sensitivity.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    d = label(DEFAULT)
    with open(f"{OUT}/range_f1_sensitivity_tau.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["dataset", "variant", "tau_vs_default", "top1_default", "top1_variant"])
        for ds in sorted({r["dataset"] for r in rows}):
            S = [r for r in rows if r["dataset"] == ds]
            for g in GRID:
                v = label(g)
                t = tau([r[d] for r in S], [r[v] for r in S])
                w.writerow([ds, v, round(t, 3), max(S, key=lambda r: r[d])["config"], max(S, key=lambda r: r[v])["config"]])
                print(f"{ds:5s} {v:18s} tau {t:+.2f}")


def best_of_n() -> None:
    m = pd.read_csv(f"{OUT}/metrics.csv")
    m = m[(m.adapt == "none") & (m.drift == "clean") & (m.synthetic_drift.astype(str) == "False")
          & m.detector.isin(["quant_ae", "tiny_seq"])]
    out = []
    for (ds, det, tier), g in m.groupby(["dataset", "detector", "budget_tier"]):
        if g.seed.nunique() < 3:
            continue
        row = {"dataset": ds, "config": f"{det}/{tier}", "n_entities": g.entity.nunique()}
        for k in ("auc_pr", "pa_f1_fixed", "range_f1_fixed"):
            by_seed = g.groupby("seed")[k].mean()
            row[f"{k}_dataset_best_minus_mean"] = float(by_seed.max() - by_seed.mean())
            per_ent = g.groupby("entity")[k]
            row[f"{k}_entity_best_minus_mean"] = float((per_ent.max() - per_ent.mean()).mean())
        out.append(row)
    pd.DataFrame(out).to_csv(f"{OUT}/best_of_n_inflation.csv", index=False)
    print(pd.DataFrame(out).round(3).to_string())


if __name__ == "__main__":
    best_of_n()
    sensitivity()
