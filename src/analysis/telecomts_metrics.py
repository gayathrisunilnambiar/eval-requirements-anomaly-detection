"""Does the proposed metric fix the TelecomTS failure mode?  (SDR camera-ready, reviewer 2)

On the three TelecomTS jammer series (Zone A training, seed 0, clean, fixed threshold = 0.99 train-score quantile, the
16 KB tier for learned models; the same setting as Table IV / src/analysis/telecomts_checks.py) compute, for each of
the 7 detectors and for random alarms at that detector's own alarm rate (50 iid draws):

  binary (at the fixed threshold): point-F1, PA-F1, range-F1 (Tatbul et al. 2018; default alpha=0, flat, gamma=1, and
  two variants: gamma=1/x and alpha=0.5), affiliation F1 (Huet et al., KDD 2022, TSB-AD implementation) and PATE-F1
  (Ghorbani et al., KDD 2024, `PATE` package, binary mode, early/delay buffers of 10 steps = 1 s).
  threshold-free (detectors only, against iid uniform random scores): AUC-PR, VUS-PR (TSB-AD, window 100, 100 thresholds).

Plus never-alarm and always-alarm.  For every binary metric: detector minus random mean, and the detector's empirical
percentile among the random draws.  Needs TSB-AD and PATE (see requirements-vus.txt); without them those columns are
skipped.  Run from the repo root with the TSB-AD environment:

    <venv>/python -m src.analysis.telecomts_metrics

Output: results/metrics/telecomts_metrics.csv (one row per series x predictor) and telecomts_metrics_summary.csv
(mean, min, max over the 3 series).
"""
from __future__ import annotations
import csv
import warnings
from collections import defaultdict

import numpy as np

from src.metrics.metrics import auc_pr, fixed_threshold, pa_f1, range_f1, _prf

warnings.filterwarnings("ignore")
SCORES = "results/scores_telecomts"
OUT = "results/metrics"
CONFIGS = [("ewma", "none"), ("ewma_slow", "none"), ("static_z", "none"), ("hst", "none"), ("window_iforest", "none"),
           ("quant_ae", "tiny"), ("tiny_seq", "tiny")]
ENTS = ["jammer-File", "jammer-Twitch", "jammer-YouTube"]
N_RANDOM, BUFFER = 50, 10

try:
    from TSB_AD.evaluation.basic_metrics import basic_metricor
    from pate.PATE_metric import PATE
    _BM = basic_metricor()
    HAVE_EXTRA = True
except ImportError:  # main environment
    HAVE_EXTRA = False


def point_f1(p, y) -> float:
    p, y = p.astype(bool), y.astype(bool)
    return _prf(int((p & y).sum()), int((p & ~y).sum()), int((~p & y).sum()))


def binary_metrics(p: np.ndarray, y: np.ndarray) -> dict:
    m = {"point_f1": point_f1(p, y), "pa_f1": pa_f1(p, y), "range_f1": range_f1(p, y),
         "range_f1_gamma_recip": range_f1(p, y, gamma="reciprocal"), "range_f1_alpha05": range_f1(p, y, alpha=0.5)}
    if HAVE_EXTRA:
        pi = p.astype(int)
        m["affiliation_f1"] = 0.0 if pi.sum() == 0 else float(_BM.metric_Affiliation(y, pi.astype(float), preds=pi))
        m["pate_f1"] = 0.0 if pi.sum() == 0 else float(PATE(y, pi, e_buffer=BUFFER, d_buffer=BUFFER, binary_scores=True))
    return m


def vus_pr(y, s) -> float:
    return float(_BM.RangeAUC_volume_opt(labels_original=y, score=s, windowSize=100, thre=100)[5])


def main() -> None:
    rng = np.random.default_rng(11)
    rows = []
    for ent in ENTS:
        y = None
        for det, tier in CONFIGS:
            z = np.load(f"{SCORES}/telecomts--{ent}--{det}--{tier}--none--clean--s0.npz", allow_pickle=True)
            y, s = z["labels"].astype(int), z["scores"].astype(float)
            p = s > fixed_threshold(z["train_scores"], 0.99)
            name = det if tier == "none" else f"{det}/{tier}"
            row = {"entity": ent, "predictor": name, "alarm_rate": float(p.mean()), "prevalence": float(y.mean()),
                   **binary_metrics(p, y), "auc_pr": auc_pr(s, y)}
            if HAVE_EXTRA:
                row["vus_pr"] = vus_pr(y, s)
            draws = defaultdict(list)
            for _ in range(N_RANDOM):
                for k, v in binary_metrics(rng.random(len(y)) < p.mean(), y).items():
                    draws[k].append(v)
            for k, v in draws.items():
                v = np.asarray(v)
                row[f"{k}_random_mean"] = float(v.mean())
                row[f"{k}_random_max"] = float(v.max())
                row[f"{k}_pctile_vs_random"] = float((v < row[k]).mean() + 0.5 * (v == row[k]).mean())
            rows.append(row)
            print(f"{ent:15s} {name:15s} PA {row['pa_f1']:.3f}/{row['pa_f1_random_mean']:.3f}  "
                  f"range {row['range_f1']:.3f}/{row['range_f1_random_mean']:.3f}"
                  + (f"  aff {row['affiliation_f1']:.3f}/{row['affiliation_f1_random_mean']:.3f}"
                     f"  pate {row['pate_f1']:.3f}/{row['pate_f1_random_mean']:.3f}  vus {row['vus_pr']:.3f}"
                     if HAVE_EXTRA else ""), flush=True)
        for name, p in (("never_alarm", np.zeros(len(y), bool)), ("always_alarm", np.ones(len(y), bool))):
            rows.append({"entity": ent, "predictor": name, "alarm_rate": float(p.mean()), "prevalence": float(y.mean()),
                         **binary_metrics(p, y)})
        # chance level of the threshold-free metrics: iid uniform scores
        ch = {"entity": ent, "predictor": "random_scores", "prevalence": float(y.mean()),
              "auc_pr": float(np.mean([auc_pr(rng.random(len(y)), y) for _ in range(N_RANDOM)]))}
        if HAVE_EXTRA:
            ch["vus_pr"] = float(np.mean([vus_pr(y, rng.random(len(y))) for _ in range(10)]))
        rows.append(ch)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(f"{OUT}/telecomts_metrics.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    summ = []
    for name in dict.fromkeys(r["predictor"] for r in rows):
        rs = [r for r in rows if r["predictor"] == name]
        out = {"predictor": name}
        for k in keys:
            if k in ("entity", "predictor"):
                continue
            v = [r[k] for r in rs if k in r]
            if v:
                out[f"{k}_mean"], out[f"{k}_min"], out[f"{k}_max"] = float(np.mean(v)), float(np.min(v)), float(np.max(v))
        summ.append(out)
    skeys = list(dict.fromkeys(k for r in summ for k in r))
    with open(f"{OUT}/telecomts_metrics_summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=skeys)
        w.writeheader()
        w.writerows(summ)
    print(f"-> {OUT}/telecomts_metrics*.csv  (TSB-AD/PATE columns: {HAVE_EXTRA})")


if __name__ == "__main__":
    main()
