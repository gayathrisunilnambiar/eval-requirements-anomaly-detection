"""'Correct predictions out of all predictions' (3GPP TS 23.288 cl. 5C) under three readings of 'correct'.

TS 23.288 leaves how a prediction is judged correct to the implementation. For anomaly detection we compute, from the
saved scores only (clean data, no adaptation, fixed-threshold rule from configs/metrics.yaml), three plausible readings:

  point  : every time step is one prediction; correct if pred == label.
  pa     : same, after point adjustment (a detected event counts as fully detected).
  event  : predictions are events: a true event is correct if any alarm overlaps it; a missed event and an alarm
           segment that overlaps no true event are incorrect.  accuracy = TP / (TP + FN + FP_segments).

It also scores a trivial 'never alarm' predictor under each reading.  Output: results/metrics/standard_accuracy.csv
(per run) and standard_accuracy_summary.csv (macro over entities per dataset/config, plus Kendall tau between readings).

Usage: python -m src.analysis.standard_accuracy [--seed 0] [--q 0.99]
Non-default seed/q write files with a suffix (e.g. standard_accuracy_summary_s1_q0.99.csv).
"""
from __future__ import annotations
import argparse
import csv
import glob
import os
from collections import defaultdict

import numpy as np

from src.metrics.metrics import fixed_threshold, point_adjust, _segs_arr

SCORES = "results/scores"
OUT = "results/metrics"
CONFIGS = [  # detector, tier as they appear in score file names
    ("ewma", "none"), ("ewma_slow", "none"), ("static_z", "none"), ("hst", "none"), ("window_iforest", "none"),
    ("quant_ae", "tiny"), ("tiny_seq", "tiny"),
]


def event_accuracy(pred: np.ndarray, y: np.ndarray) -> float:
    ts, te = _segs_arr(y)
    ps, pe = _segs_arr(pred)
    Y = np.concatenate([[0], np.cumsum(y.astype(np.int64))])
    P = np.concatenate([[0], np.cumsum(pred.astype(np.int64))])
    tp = int(np.sum((P[te] - P[ts]) > 0)) if len(ts) else 0
    fn = len(ts) - tp
    fp = int(np.sum((Y[pe] - Y[ps]) == 0)) if len(ps) else 0
    denom = tp + fn + fp
    return tp / denom if denom else float("nan")


def readings(pred: np.ndarray, y: np.ndarray) -> dict[str, float]:
    yb = y.astype(bool)
    return {
        "point": float(np.mean(pred == yb)),
        "pa": float(np.mean(point_adjust(pred, yb) == yb)),
        "event": event_accuracy(pred, yb),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--q", type=float, default=0.99)
    ap.add_argument("--scores", default=SCORES, help="scores folder (e.g. results/scores_telecomts)")
    ap.add_argument("--tag", default="", help="suffix for output files, e.g. telecomts")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    sfx = ("" if (a.seed == 0 and a.q == 0.99) else f"_s{a.seed}_q{a.q}") + (f"_{a.tag}" if a.tag else "")
    rows = []
    for det, tier in CONFIGS:
        pat = f"{a.scores}/*--{det}--{tier}--none--clean--s{a.seed}.npz"
        for f in sorted(glob.glob(pat)):
            ds, ent = os.path.basename(f).split("--")[:2]
            z = np.load(f, allow_pickle=True)
            y = z["labels"].astype(np.int8)
            if y.sum() == 0:
                continue
            thr = fixed_threshold(z["train_scores"], a.q)
            pred = z["scores"] > thr
            r = readings(pred, y)
            triv = readings(np.zeros_like(pred), y)
            cfg = det if tier == "none" else f"{det}/{tier}"
            rows.append({"dataset": ds, "entity": ent, "config": cfg, "base_rate": float(y.mean()),
                         **{f"{k}_acc": v for k, v in r.items()},
                         **{f"trivial_{k}_acc": v for k, v in triv.items()}})
    with open(f"{OUT}/standard_accuracy{sfx}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    # macro over entities per dataset/config
    by = defaultdict(list)
    for r in rows:
        by[(r["dataset"], r["config"])].append(r)
    keys = ["point_acc", "pa_acc", "event_acc", "trivial_point_acc", "trivial_pa_acc", "trivial_event_acc", "base_rate"]
    summ = []
    for (ds, cfg), rs in sorted(by.items()):
        summ.append({"dataset": ds, "config": cfg, "n_entities": len(rs),
                     **{k: float(np.nanmean([r[k] for r in rs])) for k in keys}})
    with open(f"{OUT}/standard_accuracy_summary{sfx}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summ[0]))
        w.writeheader()
        w.writerows(summ)

    # Kendall tau between readings, per dataset
    from itertools import combinations

    def tau(x, y):
        n = len(x)
        c = d = 0
        for i, j in combinations(range(n), 2):
            s = np.sign(x[i] - x[j]) * np.sign(y[i] - y[j])
            c += s > 0
            d += s < 0
        return (c - d) / (n * (n - 1) / 2)

    taus = []
    for ds in sorted({s["dataset"] for s in summ}):
        S = [s for s in summ if s["dataset"] == ds]
        for a_, b_ in combinations(["point_acc", "pa_acc", "event_acc"], 2):
            taus.append({"dataset": ds, "a": a_, "b": b_,
                         "tau": tau([s[a_] for s in S], [s[b_] for s in S])})
    with open(f"{OUT}/standard_accuracy_tau{sfx}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["dataset", "a", "b", "tau"])
        w.writeheader()
        w.writerows(taus)
    print(f"{len(rows)} runs; wrote standard_accuracy*.csv in {OUT}")


if __name__ == "__main__":
    main()
