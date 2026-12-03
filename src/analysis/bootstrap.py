"""Bootstrap confidence intervals over ENTITIES for the paper's key comparisons (clean data, adapt = none).

Unit of resampling: entities within a dataset (channels / machines / series), paired across detectors (the same
resampled entities are used for every config and metric). Each entity's metric is first averaged over seeds, so seed
noise is included but is not the dominant uncertainty. B = 2000, percentile 95% intervals, fixed RNG seed.

Outputs (results/metrics/):
  bootstrap_differences.csv : config A - config B on a metric, per dataset and pooled (mean over datasets)
  bootstrap_tau.csv         : Kendall tau between two metrics' detector rankings, per dataset
  bootstrap_top1.csv        : probability that each config is the top detector, per dataset and metric

EQUIV_MARGIN is an arbitrary, stated choice: 'equivalent' means the whole 95% CI of the difference lies within
+-EQUIV_MARGIN on that metric (0.02 AUC-PR); it is not a formal equivalence test.

    python -m src.analysis.bootstrap
"""
from __future__ import annotations
from itertools import combinations
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import kendalltau

ROOT = Path(__file__).resolve().parents[2]
B = 2000
SEED = 0
EQUIV_MARGIN = 0.02
METRICS = ["auc_pr", "pa_f1_fixed", "range_f1_fixed", "pa_f1_oracle", "range_f1_oracle"]
DIFFS = [  # (A, B, metric): estimate = mean over entities of metric(A) - metric(B)
    ("static_z", "quant_ae/micro", "auc_pr"), ("static_z", "quant_ae/tiny", "auc_pr"), ("static_z", "quant_ae/large", "auc_pr"),
    ("static_z", "tiny_seq/tiny", "auc_pr"), ("static_z", "ewma_slow", "auc_pr"), ("static_z", "ewma", "auc_pr"),
    ("static_z", "hst", "auc_pr"), ("static_z", "window_iforest", "auc_pr"),
    ("ewma_slow", "ewma", "auc_pr"),
    ("quant_ae/large", "quant_ae/micro", "auc_pr"), ("tiny_seq/large", "tiny_seq/micro", "auc_pr"),
    ("ewma", "static_z", "auc_pr"), ("ewma", "static_z", "pa_f1_fixed"), ("ewma", "static_z", "range_f1_fixed"),
    ("static_z", "quant_ae/tiny", "range_f1_fixed"), ("static_z", "quant_ae/tiny", "pa_f1_fixed"),
]
TAU_PAIRS = [("auc_pr", "pa_f1_fixed"), ("auc_pr", "range_f1_fixed"), ("auc_pr", "range_f1_oracle"), ("pa_f1_fixed", "range_f1_fixed")]


def entity_table() -> dict[str, tuple[list[str], np.ndarray]]:
    d = pd.read_csv(ROOT / "results" / "metrics" / "metrics.csv")
    d = d[(d.drift == "clean") & (d.adapt == "none")].copy()
    d["config"] = np.where(d.budget_tier == "none", d.detector, d.detector + "/" + d.budget_tier)
    e = d.groupby(["dataset", "entity", "config"])[METRICS].mean().reset_index()  # mean over seeds
    out = {}
    for ds, g in e.groupby("dataset"):
        configs = sorted(g.config.unique())
        ents = sorted(g.entity.unique())
        X = np.full((len(ents), len(configs), len(METRICS)), np.nan)
        for r in g.itertuples(index=False):
            X[ents.index(r.entity), configs.index(r.config)] = [getattr(r, m) for m in METRICS]
        assert not np.isnan(X).any(), f"{ds}: some entity x config cells are missing"
        out[ds] = (configs, X)
    return out


def ci(x):
    return float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))


def main():
    rng = np.random.default_rng(SEED)
    tab = entity_table()
    rows_d, rows_t, rows_w = [], [], []
    boot_means = {}  # dataset -> (configs, B x n_cfg x n_met bootstrap means)
    for ds, (configs, X) in tab.items():
        n = len(X)
        idx = rng.integers(0, n, size=(B, n))
        boot_means[ds] = (configs, X[idx].mean(axis=1), X.mean(axis=0))
    ci_idx = {m: i for i, m in enumerate(METRICS)}
    for a, b, m in DIFFS:
        pooled_boot, pooled_est = [], []
        for ds, (configs, bm, est) in boot_means.items():
            if a not in configs or b not in configs:
                continue
            ia, ib, im = configs.index(a), configs.index(b), ci_idx[m]
            diff_b = bm[:, ia, im] - bm[:, ib, im]
            e = float(est[ia, im] - est[ib, im])
            lo, hi = ci(diff_b)
            rows_d.append(dict(dataset=ds, A=a, B=b, metric=m, n_entities=len(tab[ds][1]), estimate=e, ci_lo=lo, ci_hi=hi,
                               ci_excludes_0=bool(lo > 0 or hi < 0), equivalent_within_margin=bool(lo > -EQUIV_MARGIN and hi < EQUIV_MARGIN)))
            pooled_boot.append(diff_b); pooled_est.append(e)
        if pooled_boot:  # mean over datasets of the per-dataset differences (datasets resampled independently)
            pb = np.mean(pooled_boot, axis=0)
            lo, hi = ci(pb)
            rows_d.append(dict(dataset="POOLED(mean over datasets)", A=a, B=b, metric=m, n_entities=int(sum(len(t[1]) for t in tab.values())),
                               estimate=float(np.mean(pooled_est)), ci_lo=lo, ci_hi=hi, ci_excludes_0=bool(lo > 0 or hi < 0),
                               equivalent_within_margin=bool(lo > -EQUIV_MARGIN and hi < EQUIV_MARGIN)))
    for ds, (configs, bm, est) in boot_means.items():
        for m1, m2 in TAU_PAIRS:
            i1, i2 = ci_idx[m1], ci_idx[m2]
            taus = np.array([kendalltau(bm[k, :, i1], bm[k, :, i2])[0] for k in range(B)])
            taus = taus[~np.isnan(taus)]
            lo, hi = ci(taus)
            rows_t.append(dict(dataset=ds, metric_a=m1, metric_b=m2, tau=float(kendalltau(est[:, i1], est[:, i2])[0]),
                               ci_lo=lo, ci_hi=hi, p_tau_negative=float((taus < 0).mean())))
        for m in METRICS:
            top = np.argmax(bm[:, :, ci_idx[m]], axis=1)
            for c, k in zip(*np.unique(top, return_counts=True)):
                rows_w.append(dict(dataset=ds, metric=m, config=configs[c], p_top1=k / B))
    out = ROOT / "results" / "metrics"
    pd.DataFrame(rows_d).to_csv(out / "bootstrap_differences.csv", index=False)
    pd.DataFrame(rows_t).to_csv(out / "bootstrap_tau.csv", index=False)
    pd.DataFrame(rows_w).to_csv(out / "bootstrap_top1.csv", index=False)
    print("wrote bootstrap_differences.csv, bootstrap_tau.csv, bootstrap_top1.csv to", out)


if __name__ == "__main__":
    main()
