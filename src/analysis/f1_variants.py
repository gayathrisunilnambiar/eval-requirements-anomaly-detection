"""'F1' is not one number: point-wise F1, point-adjusted F1 (PA-F1) and range-based F1 at the same fixed threshold.

Per entity (clean data, no adaptation, seed 0, 16 KB tier for learned models, fixed threshold = 0.99 train-score
quantile), compute the three F1 variants, average over entities per dataset and config, and report Kendall tau (tau-a)
between the detector rankings they induce, plus the top-1 detector under each variant.
Output: results/metrics/f1_variants.csv (per dataset/config) and f1_variants_tau.csv.

    python -m src.analysis.f1_variants
"""
from __future__ import annotations
import csv
import glob
import os
from collections import defaultdict
from itertools import combinations

import numpy as np

from src.metrics.metrics import fixed_threshold, pa_f1, range_f1, _prf

SCORES = "results/scores"
OUT = "results/metrics"
CONFIGS = [("ewma", "none"), ("ewma_slow", "none"), ("static_z", "none"), ("hst", "none"), ("window_iforest", "none"),
           ("quant_ae", "tiny"), ("tiny_seq", "tiny")]


def point_f1(pred, y) -> float:
    pred, y = np.asarray(pred).astype(bool), np.asarray(y).astype(bool)
    return _prf(int((pred & y).sum()), int((pred & ~y).sum()), int((~pred & y).sum()))


def tau(x, y) -> float:
    c = d = 0
    for i, j in combinations(range(len(x)), 2):
        s = np.sign(x[i] - x[j]) * np.sign(y[i] - y[j])
        c += s > 0
        d += s < 0
    return (c - d) / (len(x) * (len(x) - 1) / 2)


def main() -> None:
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
            acc[(ds, cfg)]["point_f1"].append(point_f1(p, y))
            acc[(ds, cfg)]["pa_f1"].append(pa_f1(p, y))
            acc[(ds, cfg)]["range_f1"].append(range_f1(p, y))
    rows = [{"dataset": ds, "config": cfg, **{k: float(np.mean(v)) for k, v in m.items()}} for (ds, cfg), m in sorted(acc.items())]
    with open(f"{OUT}/f1_variants.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(f"{OUT}/f1_variants_tau.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["dataset", "a", "b", "tau"])
        for ds in sorted({r["dataset"] for r in rows}):
            S = [r for r in rows if r["dataset"] == ds]
            top = {k: max(S, key=lambda r: r[k])["config"] for k in ("point_f1", "pa_f1", "range_f1")}
            print(ds, "top-1:", top)
            for a, b in (("point_f1", "pa_f1"), ("point_f1", "range_f1"), ("pa_f1", "range_f1")):
                t = tau([r[a] for r in S], [r[b] for r in S])
                w.writerow([ds, a, b, round(t, 3)])
                print(f"   tau({a}, {b}) = {t:+.2f}")


if __name__ == "__main__":
    main()
