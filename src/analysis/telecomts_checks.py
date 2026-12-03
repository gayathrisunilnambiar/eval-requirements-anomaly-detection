"""Two checks on the TelecomTS jammer scenarios for the SDR paper.

1. Random alarms at matched alarm rate (Kim et al., AAAI 2022): for every detector and scenario, draw iid Bernoulli alarms
   at the detector's own alarm rate (fixed threshold, seed 0, 16 KB tier) and compute PA-F1; compare with the detector.
   Shows how much of PA-F1 is explained by alarm frequency alone.
2. Supervised sanity check: can the jamming labels be separated at all from these 16 channels?  Gradient-boosted trees on
   the raw channels plus causal 16-step rolling mean/std; (a) time split inside a scenario (first 60 % train, last 40 %
   test, 100-step gap), (b) cross-scenario (train on one application's jammer series, test on the others).  AUC-PR.

Output: results/metrics/telecomts_random_matched.csv, telecomts_supervised.csv.   python -m src.analysis.telecomts_checks
"""
from __future__ import annotations
import csv
import glob
import os

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score

from src.data import loaders
from src.metrics.metrics import fixed_threshold, pa_f1

SCORES = "results/scores_telecomts"
OUT = "results/metrics"
CONFIGS = [("ewma", "none"), ("ewma_slow", "none"), ("static_z", "none"), ("hst", "none"), ("window_iforest", "none"),
           ("quant_ae", "tiny"), ("tiny_seq", "tiny")]
ENTS = ["jammer-File", "jammer-Twitch", "jammer-YouTube"]


def random_matched() -> list[dict]:
    rng = np.random.default_rng(11)
    rows = []
    for det, tier in CONFIGS:
        for ent in ENTS:
            f = f"{SCORES}/telecomts--{ent}--{det}--{tier}--none--clean--s0.npz"
            z = np.load(f, allow_pickle=True)
            y = z["labels"].astype(int)
            p = z["scores"] > fixed_threshold(z["train_scores"], 0.99)
            r = float(p.mean())
            rnd = [pa_f1(rng.random(len(y)) < r, y) for _ in range(50)]
            rows.append({"detector": det if tier == "none" else f"{det}/{tier}", "entity": ent, "alarm_rate": r,
                         "pa_f1_detector": pa_f1(p, y), "pa_f1_random_matched": float(np.mean(rnd)),
                         "pa_f1_random_p95": float(np.percentile(rnd, 95))})
    return rows


def feats(x: np.ndarray, w: int = 16) -> np.ndarray:
    c = np.cumsum(np.vstack([np.zeros((1, x.shape[1])), x]), axis=0)
    c2 = np.cumsum(np.vstack([np.zeros((1, x.shape[1])), x ** 2]), axis=0)
    idx = np.arange(len(x))
    lo = np.maximum(idx - w + 1, 0)
    n = (idx + 1 - lo)[:, None]
    mean = (c[idx + 1] - c[lo]) / n
    var = np.maximum((c2[idx + 1] - c2[lo]) / n - mean ** 2, 0)
    return np.hstack([x, mean, np.sqrt(var)])


def supervised() -> list[dict]:
    data = {}
    for e in ENTS:
        s = loaders.load_telecomts(e)
        te = s.meta["train_end"]
        data[e] = (feats(s.values[te:].astype(np.float64)), s.labels[te:].astype(int))
    rows = []
    for e, (X, y) in data.items():  # (a) time split inside the scenario
        a, b = int(0.6 * len(y)), int(0.6 * len(y)) + 100
        m = HistGradientBoostingClassifier(max_iter=150, random_state=0).fit(X[:a], y[:a])
        rows.append({"setting": "time split within scenario", "train": e, "test": e, "prevalence": float(y[b:].mean()),
                     "auc_pr": float(average_precision_score(y[b:], m.predict_proba(X[b:])[:, 1]))})
    for e_tr in ENTS:  # (b) cross-scenario
        m = HistGradientBoostingClassifier(max_iter=150, random_state=0).fit(*data[e_tr])
        for e_te in ENTS:
            if e_te != e_tr:
                X, y = data[e_te]
                rows.append({"setting": "cross-scenario", "train": e_tr, "test": e_te, "prevalence": float(y.mean()),
                             "auc_pr": float(average_precision_score(y, m.predict_proba(X)[:, 1]))})
    return rows


def main() -> None:
    r1 = random_matched()
    with open(f"{OUT}/telecomts_random_matched.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(r1[0]))
        w.writeheader()
        w.writerows(r1)
    print("detector         entity          rate   PA-F1(det)  PA-F1(random, same rate)  random p95")
    for r in r1:
        print(f"{r['detector']:15s} {r['entity']:15s} {r['alarm_rate']:.3f}  {r['pa_f1_detector']:.3f}       {r['pa_f1_random_matched']:.3f}                    {r['pa_f1_random_p95']:.3f}")
    r2 = supervised()
    with open(f"{OUT}/telecomts_supervised.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(r2[0]))
        w.writeheader()
        w.writerows(r2)
    print()
    for r in r2:
        print(f"{r['setting']:28s} train {r['train']:14s} test {r['test']:14s} prevalence {r['prevalence']:.3f}  AUC-PR {r['auc_pr']:.3f}")


if __name__ == "__main__":
    main()
