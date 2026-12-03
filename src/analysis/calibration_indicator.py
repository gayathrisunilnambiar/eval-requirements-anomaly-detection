"""A measurable calibration indicator for requirement R4 of the SDR paper: the alarm-rate shift.

For each run, alarm rate = share of test steps whose score exceeds the fixed threshold (0.99 quantile of train scores).
Alarm-rate shift = alarm rate in the second half of the test stream minus alarm rate in the first half.  Synthetic drift
starts at 50 % of the test stream (see src/drift), so on clean data this is a baseline spread and on drifted data it
should move.  The indicator uses NO labels, so a network function could compute it online.

Compares clean vs mean-shift vs variance-shift runs (all drift kinds/magnitudes pooled), 27-entity drift subset, 16 KB
tier for learned models, adaptation none, seed 0.  Also reports the change in AUC-PR (clean -> drift) to show what
ranking-based accuracy sees.  Output: results/metrics/calibration_indicator.csv

    python -m src.analysis.calibration_indicator
"""
from __future__ import annotations
import csv
import glob
import os
from collections import defaultdict

import numpy as np

from src.metrics.metrics import auc_pr, fixed_threshold

SCORES = "results/scores"
CONFIGS = [("ewma", "none"), ("ewma_slow", "none"), ("static_z", "none"), ("hst", "none"), ("window_iforest", "none"),
           ("quant_ae", "tiny"), ("tiny_seq", "tiny")]


def shift(z) -> tuple[float, float]:
    s = z["scores"]
    thr = fixed_threshold(z["train_scores"], 0.99)
    h = len(s) // 2
    return float((s[h:] > thr).mean() - (s[:h] > thr).mean()), float((s > thr).mean())


def main() -> None:
    acc = defaultdict(lambda: defaultdict(list))  # (config, kind) -> metric -> values
    for det, tier in CONFIGS:
        cfg = det if tier == "none" else f"{det}/{tier}"
        for f in sorted(glob.glob(f"{SCORES}/*--{det}--{tier}--none--synthetic-*--s0.npz")):
            parts = os.path.basename(f).split("--")
            kind = parts[5].split("-")[1]  # synthetic-mean-abrupt-0.5 -> mean
            clean = f"{SCORES}/{parts[0]}--{parts[1]}--{det}--{tier}--none--clean--s0.npz"
            if not os.path.exists(clean):
                continue
            zd, zc = np.load(f, allow_pickle=True), np.load(clean, allow_pickle=True)
            yd = zd["labels"]
            if yd.sum() == 0:
                continue
            d_shift, _ = shift(zd)
            c_shift, _ = shift(zc)
            acc[(cfg, kind)]["drift_shift"].append(d_shift)
            acc[(cfg, kind)]["clean_shift"].append(c_shift)
            acc[(cfg, kind)]["d_auc"].append(auc_pr(zd["scores"], yd) - auc_pr(zc["scores"], zc["labels"]))
    rows = []
    for (cfg, kind), m in sorted(acc.items()):
        rows.append({"config": cfg, "kind": kind, "n_runs": len(m["drift_shift"]),
                     "median_alarm_rate_shift_clean": float(np.median(m["clean_shift"])),
                     "median_alarm_rate_shift_drift": float(np.median(m["drift_shift"])),
                     "median_delta_auc_pr": float(np.median(m["d_auc"])),
                     "flag10_clean": float(np.mean(np.abs(m["clean_shift"]) > 0.10)),
                     "flag10_drift": float(np.mean(np.abs(m["drift_shift"]) > 0.10)),
                     "flag05_clean": float(np.mean(np.abs(m["clean_shift"]) > 0.05)),
                     "flag05_drift": float(np.mean(np.abs(m["drift_shift"]) > 0.05))})
    with open("results/metrics/calibration_indicator.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(f"{r['config']:16s} {r['kind']:9s} n={r['n_runs']:4d} alarm-rate shift clean {r['median_alarm_rate_shift_clean']:+.3f}"
              f"  drift {r['median_alarm_rate_shift_drift']:+.3f}  dAUC-PR {r['median_delta_auc_pr']:+.3f}  flag>0.10 clean {r['flag10_clean']:.2f} drift {r['flag10_drift']:.2f}  flag>0.05 clean {r['flag05_clean']:.2f} drift {r['flag05_drift']:.2f}")


if __name__ == "__main__":
    main()
