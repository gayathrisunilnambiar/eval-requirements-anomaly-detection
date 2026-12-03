"""Never-alarm and always-alarm predictors under every reading used in the SDR paper, and a collapse check.

For each entity (clean test stream) compute, for the predictor that never alarms and the one that always alarms:
point accuracy, event accuracy (TP/(TP+FN+FP_seg)), point F1, PA-F1, range-F1.  Macro-average per dataset.
Also compares, for the 7 detectors at the fixed threshold (16 KB tier, seed 0), range-F1 against point-wise F1 per
entity (max absolute difference, mean ratio) to check that range-F1 does not collapse to point-wise F1.
Output: results/metrics/trivial_predictors.csv and range_vs_point_check.csv

    python -m src.analysis.trivial_predictors
"""
from __future__ import annotations
import csv
import glob
import os
from collections import defaultdict

import numpy as np

from src.analysis.f1_variants import point_f1
from src.analysis.standard_accuracy import event_accuracy
from src.metrics.metrics import fixed_threshold, pa_f1, range_f1

SCORES = "results/scores"
OUT = "results/metrics"
CONFIGS = [("ewma", "none"), ("ewma_slow", "none"), ("static_z", "none"), ("hst", "none"), ("window_iforest", "none"),
           ("quant_ae", "tiny"), ("tiny_seq", "tiny")]


def reading(pred, y):
    return {"point_acc": float(np.mean(pred == y.astype(bool))), "event_acc": event_accuracy(pred, y.astype(bool)),
            "point_f1": point_f1(pred, y), "pa_f1": pa_f1(pred, y), "range_f1": range_f1(pred, y)}


def main() -> None:
    acc = defaultdict(lambda: defaultdict(list))
    for f in sorted(glob.glob(f"{SCORES}/*--static_z--none--none--clean--s0.npz")):
        ds = os.path.basename(f).split("--")[0]
        z = np.load(f, allow_pickle=True)
        y = z["labels"].astype(int)
        if y.sum() == 0:
            continue
        for name, pred in (("never", np.zeros(len(y), bool)), ("always", np.ones(len(y), bool))):
            for k, v in reading(pred, y).items():
                acc[(ds, name)][k].append(v)
    rows = [{"dataset": ds, "predictor": name, **{k: float(np.nanmean(v)) for k, v in m.items()}}
            for (ds, name), m in sorted(acc.items())]
    with open(f"{OUT}/trivial_predictors.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r["dataset"].ljust(5), r["predictor"].ljust(7), " ".join(f"{k}={r[k]:.3f}" for k in ("point_acc", "event_acc", "point_f1", "pa_f1", "range_f1")))
    # collapse check: range-F1 vs point-wise F1 of the detectors at the fixed threshold
    diffs = []
    for det, tier in CONFIGS:
        for f in sorted(glob.glob(f"{SCORES}/*--{det}--{tier}--none--clean--s0.npz")):
            z = np.load(f, allow_pickle=True)
            y = z["labels"].astype(int)
            if y.sum() == 0:
                continue
            p = z["scores"] > fixed_threshold(z["train_scores"], 0.99)
            if p.sum() == 0:
                continue
            diffs.append((os.path.basename(f).split("--")[0], point_f1(p, y), range_f1(p, y)))
    a = np.array([[d[1], d[2]] for d in diffs])
    print("runs with >=1 alarm:", len(a), "| mean point-F1 %.3f, mean range-F1 %.3f | share of runs with |diff|>0.02: %.2f | corr %.3f"
          % (a[:, 0].mean(), a[:, 1].mean(), np.mean(np.abs(a[:, 0] - a[:, 1]) > 0.02), np.corrcoef(a[:, 0], a[:, 1])[0, 1]))
    with open(f"{OUT}/range_vs_point_check.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["dataset", "point_f1", "range_f1"])
        w.writerows(diffs)


if __name__ == "__main__":
    main()
