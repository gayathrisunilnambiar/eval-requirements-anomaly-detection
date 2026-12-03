"""Compute metrics from saved score files -> results/metrics/metrics.csv (recomputable without rerunning models).

For each run: AUC-PR (threshold free) and PA-F1 / range-F1 at two thresholds:
- fixed rule: quantile q of the train-split scores (configs/metrics.yaml), set without test labels
- oracle:     threshold maximising that same F1 on the test labels (labeled oracle; optimistic)

    python -m src.metrics.compute [--scores results/scores] [--out results/metrics/metrics.csv]
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
from multiprocessing import Pool
from .metrics import pa_f1, range_f1, auc_pr, fixed_threshold, oracle_threshold

ROOT = Path(__file__).resolve().parents[2]


def metrics_for_run(z, q: float) -> dict:
    scores, y, tr = z["scores"].astype(np.float64), z["labels"], z["train_scores"].astype(np.float64)
    thr = fixed_threshold(tr, q)
    pred = scores > thr
    row = {"auc_pr": auc_pr(scores, y), "fixed_threshold": thr,
           "pa_f1_fixed": pa_f1(pred, y), "range_f1_fixed": range_f1(pred, y)}
    for name, fn in (("pa_f1", pa_f1), ("range_f1", range_f1)):
        t = oracle_threshold(scores, y, fn, n_candidates=100)
        row[f"{name}_oracle"] = fn(scores > t, y)
        row[f"{name}_oracle_threshold"] = t
    return row


def _one(arg):
    f, q = arg
    z = np.load(f, allow_pickle=False)
    meta = json.loads(str(z["meta"]))
    return {**meta, **metrics_for_run(z, q), "file": f.name}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--scores", default=str(ROOT / "results" / "scores"))
    p.add_argument("--out", default=str(ROOT / "results" / "metrics" / "metrics.csv"))
    args = p.parse_args()
    q = yaml.safe_load(open(ROOT / "configs" / "metrics.yaml"))["thresholds"]["fixed_rule"]["q"]
    files = sorted(Path(args.scores).glob("*.npz"))
    with Pool(args.workers) as pool:
        rows = pool.map(_one, [(f, q) for f in files], chunksize=50)
    df = pd.DataFrame(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"{len(df)} runs -> {args.out}")


if __name__ == "__main__":
    main()
