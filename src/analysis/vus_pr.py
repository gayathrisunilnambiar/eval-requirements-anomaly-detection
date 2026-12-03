"""VUS-PR (Paparrizos et al.; Liu & Paparrizos, NeurIPS 2024) on the saved score files.

Needs the TSB-AD package (pip install TSB-AD), which is NOT in requirements.txt: it was installed in a separate virtual
environment so that the main environment is unchanged.  Run it with that environment's interpreter from the repo root:

    <venv>/python -m src.analysis.vus_pr --workers 1 --stride 3   # 4 workers exhausted the paging file on the 16 GB dev machine

Scope: clean data, adaptation none, seed 0, the 7 detector configs of src/analysis/standard_accuracy.py (learned models
at the 16 KB tier).  Settings: sliding window 100 (the TSB-AD default) and 100 thresholds (the TSB-AD default is 250; a
spot check on MSL/SMD shows VUS-PR changes by <= 0.02 between 50 and 250 thresholds).  Output: results/metrics/vus_pr.csv
with per-run VUS-PR, AUC-PR (sklearn average precision) and fixed-threshold PA-F1, plus vus_pr_summary.csv and
vus_pr_tau.csv (Kendall tau between metrics over the 7 configs, per dataset).
"""
from __future__ import annotations
import argparse
import csv
import glob
import os
from itertools import combinations
from multiprocessing import Pool

import numpy as np

OUT = "results/metrics"
SCORES = "results/scores"
CONFIGS = [("ewma", "none"), ("ewma_slow", "none"), ("static_z", "none"), ("hst", "none"),
           ("window_iforest", "none"), ("quant_ae", "tiny"), ("tiny_seq", "tiny")]
WINDOW, THRE = 100, 100


def one(f: str):
    from sklearn.metrics import average_precision_score
    from TSB_AD.evaluation import basic_metrics as bm
    from src.metrics.metrics import fixed_threshold, pa_f1
    z = np.load(f, allow_pickle=True)
    y = z["labels"].astype(int)
    if y.sum() == 0:
        return None
    s = z["scores"].astype(float)
    res = bm.basic_metricor().RangeAUC_volume_opt(labels_original=y, score=s, windowSize=WINDOW, thre=THRE)
    base = os.path.basename(f).split("--")
    det, tier = base[2], base[3]
    return {"dataset": base[0], "entity": base[1], "config": det if tier == "none" else f"{det}/{tier}",
            "vus_pr": float(res[5]), "auc_pr": float(average_precision_score(y, s)),
            "pa_f1_fixed": float(pa_f1(s > fixed_threshold(z["train_scores"], 0.99), y))}


def tau(x, y):
    c = d = 0
    for i, j in combinations(range(len(x)), 2):
        v = np.sign(x[i] - x[j]) * np.sign(y[i] - y[j])
        c += v > 0
        d += v < 0
    return (c - d) / (len(x) * (len(x) - 1) / 2)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--stride", type=int, default=1, help="use every N-th entity (same entities for all configs)")
    a = ap.parse_args()
    files = []
    for det, tier in CONFIGS:
        files += sorted(glob.glob(f"{SCORES}/*--{det}--{tier}--none--clean--s0.npz"))[::a.stride]
    with Pool(a.workers) as p:
        rows = [r for r in p.imap_unordered(one, files, chunksize=4) if r]
    rows.sort(key=lambda r: (r["dataset"], r["config"], r["entity"]))
    with open(f"{OUT}/vus_pr.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summ = []
    for ds in sorted({r["dataset"] for r in rows}):
        for cfg in sorted({r["config"] for r in rows}):
            rs = [r for r in rows if r["dataset"] == ds and r["config"] == cfg]
            summ.append({"dataset": ds, "config": cfg, "n": len(rs),
                         **{k: float(np.mean([r[k] for r in rs])) for k in ("vus_pr", "auc_pr", "pa_f1_fixed")}})
    with open(f"{OUT}/vus_pr_summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summ[0]))
        w.writeheader()
        w.writerows(summ)
    with open(f"{OUT}/vus_pr_tau.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["dataset", "a", "b", "tau"])
        for ds in sorted({s["dataset"] for s in summ}):
            S = [s for s in summ if s["dataset"] == ds]
            for m1, m2 in (("vus_pr", "auc_pr"), ("vus_pr", "pa_f1_fixed"), ("auc_pr", "pa_f1_fixed")):
                w.writerow([ds, m1, m2, round(tau([s[m1] for s in S], [s[m2] for s in S]), 3)])
    print(f"{len(rows)} runs -> {OUT}/vus_pr*.csv")


if __name__ == "__main__":
    main()
