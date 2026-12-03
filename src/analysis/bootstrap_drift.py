"""Entity-bootstrap confidence intervals for the SYNTHETIC drift / adaptation results.

Same scheme as bootstrap.py: resample ENTITIES within each dataset (paired across detectors, adaptation modes and the
clean/drift comparison), B = 2000, percentile 95% CIs, fixed seed; pooled = mean over datasets of the per-dataset
quantity (datasets resampled independently). Each entity's value is first averaged over seeds and over the drift settings
of one kind (mean-shift: 9 settings; variance-shift: 9 settings = {abrupt, gradual} x 3 magnitudes ... see grid.yaml).
Only the drift subset of entities (every 6th entity, 27 entities) and the tiny tier of the learned models exist.

Outputs (results/metrics/), all SYNTHETIC drift:
  bootstrap_drift_degradation.csv : metric(drift) - metric(clean), adapt = none, per config, kind, dataset and pooled
  bootstrap_drift_payoff.csv      : [metric(adapt) - metric(none)] under drift, on clean data, and their difference
  bootstrap_drift_rank.csv        : Kendall tau between the clean ranking and the drift ranking of the configs (pooled)

    python -m src.analysis.bootstrap_drift
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import kendalltau

ROOT = Path(__file__).resolve().parents[2]
B = 2000
SEED = 1
M = ["auc_pr", "pa_f1_fixed", "range_f1_fixed"]
KEY = ["dataset", "entity", "config", "seed", "adapt"]


def ci(x):
    return float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))


def load():
    d = pd.read_csv(ROOT / "results" / "metrics" / "metrics.csv")
    d["config"] = np.where(d.budget_tier == "none", d.detector, d.detector + "/" + d.budget_tier)
    syn = d[d.drift != "clean"].copy()
    ents = syn[["dataset", "entity"]].drop_duplicates()
    cfgs = sorted(syn.config.unique())
    clean = d.merge(ents, on=["dataset", "entity"])
    clean = clean[(clean.drift == "clean") & clean.config.isin(cfgs)]
    syn["kind"] = syn.drift.str.split("-").str[1]
    return syn, clean[KEY + M], cfgs


def boot_stats(wide: pd.DataFrame, rng):
    """wide: index (dataset, entity), columns = statistics. Returns per-dataset estimates and bootstrap means plus
    pooled (mean over datasets) estimate and bootstrap distribution."""
    per_est, per_boot = {}, {}
    for ds, g in wide.groupby(level=0):
        X = g.to_numpy(float)
        idx = rng.integers(0, len(X), size=(B, len(X)))
        per_est[ds] = X.mean(axis=0)
        per_boot[ds] = X[idx].mean(axis=1)  # B x K
    pooled_est = np.mean(list(per_est.values()), axis=0)
    pooled_boot = np.mean(list(per_boot.values()), axis=0)
    return per_est, per_boot, pooled_est, pooled_boot, list(wide.columns)


def rows_from(per_est, per_boot, pooled_est, pooled_boot, cols, labels):
    out = []
    for k, c in enumerate(cols):
        for ds in per_est:
            lo, hi = ci(per_boot[ds][:, k])
            out.append(dict(**labels(c), dataset=ds, estimate=float(per_est[ds][k]), ci_lo=lo, ci_hi=hi,
                            ci_excludes_0=bool(lo > 0 or hi < 0)))
        lo, hi = ci(pooled_boot[:, k])
        out.append(dict(**labels(c), dataset="POOLED(mean over datasets)", estimate=float(pooled_est[k]), ci_lo=lo,
                        ci_hi=hi, ci_excludes_0=bool(lo > 0 or hi < 0)))
    return out


def main():
    rng = np.random.default_rng(SEED)
    syn, clean, cfgs = load()
    pair = syn.merge(clean, on=KEY, suffixes=("", "_clean"))
    for m in M:
        pair[m + "_d"] = pair[m] - pair[m + "_clean"]

    # 1. degradation (adapt = none), per entity: mean over seeds and over the drift settings of a kind
    deg = pair[pair.adapt == "none"].groupby(["dataset", "entity", "config", "kind"])[[m + "_d" for m in M]].mean()
    wide = deg.unstack(["config", "kind"])
    wide.columns = [(c, k, m[:-2]) for m, c, k in wide.columns]
    wide = wide[sorted(wide.columns)]
    assert not wide.isna().any().any()
    pe, pb, ppe, ppb, cols = boot_stats(wide, rng)
    out = out_deg = pd.DataFrame(rows_from(pe, pb, ppe, ppb, cols, lambda c: dict(config=c[0], kind=c[1], metric=c[2])))
    out.to_csv(ROOT / "results" / "metrics" / "bootstrap_drift_degradation.csv", index=False)

    # 2. adaptation payoff under drift, on clean data, and the difference (paired by entity and seed)
    rows = []
    base = pair[pair.adapt == "none"].set_index(["dataset", "entity", "config", "seed", "drift"])
    for a in ("periodic_refit", "adaptive_threshold"):
        x = pair[pair.adapt == a].set_index(["dataset", "entity", "config", "seed", "drift"])
        j = x.join(base, rsuffix="_none", how="inner")
        for m in M:
            j[m + "_pd"] = j[m] - j[m + "_none"]                    # payoff under drift
            j[m + "_pc"] = j[m + "_clean"] - j[m + "_clean_none"]  # payoff on clean data
            j[m + "_pv"] = j[m + "_pd"] - j[m + "_pc"]             # extra payoff because of drift
        cols_ = [m + s for m in M for s in ("_pd", "_pc", "_pv")]
        e = j.reset_index().groupby(["dataset", "entity", "config", "kind"])[cols_].mean()
        w = e.unstack(["config", "kind"])
        w.columns = [(c, k, col) for col, c, k in w.columns]
        w = w[sorted(w.columns)]
        assert not w.isna().any().any()
        pe, pb, ppe, ppb, cols = boot_stats(w, rng)
        names = {"_pd": "payoff_under_drift", "_pc": "payoff_on_clean", "_pv": "payoff_extra_due_to_drift"}
        rows += rows_from(pe, pb, ppe, ppb, cols,
                          lambda c, a=a: dict(adapt=a, config=c[0], kind=c[1], metric=c[2][:-3], quantity=names[c[2][-3:]]))
    pd.DataFrame(rows).to_csv(ROOT / "results" / "metrics" / "bootstrap_drift_payoff.csv", index=False)

    # 3. ranking stability: pooled Kendall tau between clean and drift config rankings (adapt = none)
    absd = syn[syn.adapt == "none"].groupby(["dataset", "entity", "config", "kind"])[M].mean()
    absc = clean[clean.adapt == "none"].groupby(["dataset", "entity", "config"])[M].mean()
    res = []
    for kind in ("mean", "variance"):
        for m in M:
            wd = absd.xs(kind, level="kind")[m].unstack("config")[cfgs]
            wc = absc[m].unstack("config")[cfgs].loc[wd.index]
            draws_d, draws_c, est_d, est_c = [], [], [], []
            for ds in wd.index.get_level_values(0).unique():
                Xd, Xc = wd.loc[ds].to_numpy(float), wc.loc[ds].to_numpy(float)
                idx = rng.integers(0, len(Xd), size=(B, len(Xd)))
                draws_d.append(Xd[idx].mean(axis=1)); draws_c.append(Xc[idx].mean(axis=1))
                est_d.append(Xd.mean(axis=0)); est_c.append(Xc.mean(axis=0))
            bd, bc = np.mean(draws_d, axis=0), np.mean(draws_c, axis=0)
            taus = np.array([kendalltau(bc[k], bd[k])[0] for k in range(B)])
            taus = taus[~np.isnan(taus)]
            t0 = float(kendalltau(np.mean(est_c, axis=0), np.mean(est_d, axis=0))[0])
            lo, hi = ci(taus)
            top_c = cfgs[int(np.argmax(np.mean(est_c, axis=0)))]
            top_d = cfgs[int(np.argmax(np.mean(est_d, axis=0)))]
            res.append(dict(kind=kind, metric=m, tau_clean_vs_drift=t0, ci_lo=lo, ci_hi=hi, top1_clean=top_c, top1_drift=top_d))
    pd.DataFrame(res).to_csv(ROOT / "results" / "metrics" / "bootstrap_drift_rank.csv", index=False)
    print("wrote bootstrap_drift_{degradation,payoff,rank}.csv")


if __name__ == "__main__":
    main()
