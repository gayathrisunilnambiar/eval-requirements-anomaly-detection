"""Score-distribution drift indicator for requirement R4: two-sample KS statistic between the first and second half of the
score stream (no labels).  Compared with the alarm-rate shift of calibration_indicator.py on the same runs.

For every detector config (16 KB tier, adaptation none, seed 0) and every synthetic drift run of the 27-entity subset:
D = KS statistic(scores[:n/2], scores[n/2:]).  Threshold per detector = 95th percentile of D on the CLEAN runs of the same
detector (5 % false alarms on clean data by construction); power = share of drifted runs with D above it.
Output: results/metrics/ks_drift.csv.   python -m src.analysis.ks_drift
"""
from __future__ import annotations
import csv
import glob
import os
from collections import defaultdict

import numpy as np
from scipy.stats import ks_2samp

from src.analysis.calibration_indicator import CONFIGS, SCORES, shift


def ks_half(s: np.ndarray) -> float:
    h = len(s) // 2
    return float(ks_2samp(s[:h], s[h:]).statistic)


def main() -> None:
    res = defaultdict(lambda: {"clean": {}, "drift": [], "kind": []})
    for det, tier in CONFIGS:
        cfg = det if tier == "none" else f"{det}/{tier}"
        for f in sorted(glob.glob(f"{SCORES}/*--{det}--{tier}--none--synthetic-*--s0.npz")):
            parts = os.path.basename(f).split("--")
            clean_f = f"{SCORES}/{parts[0]}--{parts[1]}--{det}--{tier}--none--clean--s0.npz"
            if not os.path.exists(clean_f):
                continue
            zd = np.load(f, allow_pickle=True)
            if zd["labels"].sum() == 0:
                continue
            key = (parts[0], parts[1])
            if key not in res[cfg]["clean"]:
                zc = np.load(clean_f, allow_pickle=True)
                res[cfg]["clean"][key] = (ks_half(zc["scores"]), abs(shift(zc)[0]))
            res[cfg]["drift"].append((ks_half(zd["scores"]), abs(shift(zd)[0])))
            res[cfg]["kind"].append(parts[5].split("-")[1])
    rows = []
    print("config            KS thr  power(KS)   alarm-shift thr  power(alarm shift)   [5% false alarms on clean]")
    for cfg, v in res.items():
        cl = np.array(list(v["clean"].values()))
        dr = np.array(v["drift"])
        t_ks, t_as = np.quantile(cl[:, 0], 0.95), np.quantile(cl[:, 1], 0.95)
        p_ks, p_as = float(np.mean(dr[:, 0] > t_ks)), float(np.mean(dr[:, 1] > t_as))
        kind = np.array(v["kind"])
        rows.append({"config": cfg, "n_clean": len(cl), "n_drift": len(dr), "ks_threshold": t_ks, "ks_power": p_ks,
                     "ks_power_mean_shift": float(np.mean(dr[kind == "mean", 0] > t_ks)),
                     "ks_power_variance_shift": float(np.mean(dr[kind == "variance", 0] > t_ks)),
                     "alarm_shift_threshold": t_as, "alarm_shift_power": p_as})
        print(f"{cfg:16s} {t_ks:.3f}   {p_ks:.2f}        {t_as:.3f}            {p_as:.2f}")
    with open("results/metrics/ks_drift.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
