"""Aggregate metrics, rank correlation across metrics (RQ3), adaptation payoff (RQ2), figures.

Aggregation rule: per (dataset, config, adapt, drift, seed) average over entities (macro-mean), then
mean +- std over seeds. 'config' = detector + budget tier. Detectors with no seed variation (EWMA,
deterministic) have std 0. Only clean data is used for the main tables; synthetic drift rows are kept
separate and labeled synthetic.

    python -m src.analysis
"""
from __future__ import annotations
from itertools import combinations
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import kendalltau
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
METRICS = ["auc_pr", "pa_f1_fixed", "range_f1_fixed", "pa_f1_oracle", "range_f1_oracle"]


def load() -> pd.DataFrame:
    d = pd.read_csv(ROOT / "results" / "metrics" / "metrics.csv")
    d["config"] = np.where(d.budget_tier == "none", d.detector, d.detector + "/" + d.budget_tier)
    return d


def drop_incomplete(d: pd.DataFrame) -> pd.DataFrame:
    """Exclude (dataset, config) cells whose clean runs do not cover the full entity x seed x adapt grid,
    so no cell is silently averaged over fewer entities. Prints what was dropped."""
    c = d[d.drift == "clean"]
    n = c.groupby(["dataset", "config"]).size()
    full = n.groupby("dataset").transform("max")
    bad = n[n < full]
    for (ds, cfg), k in bad.items():
        print(f"WARNING incomplete cell excluded: {ds}/{cfg}: {k} of {full[(ds, cfg)]} runs (pending, e.g. Kaggle)")
    keep = set(n[n == full].index)
    return d[[(a, b) in keep or dr != "clean" for a, b, dr in zip(d.dataset, d.config, d.drift)]]


def per_seed(d: pd.DataFrame) -> pd.DataFrame:
    return d.groupby(["dataset", "config", "detector", "adapt", "drift", "seed"])[METRICS + ["model_bytes"]].mean().reset_index()


def main_table(ps: pd.DataFrame) -> pd.DataFrame:
    c = ps[(ps.drift == "clean") & (ps.adapt == "none")]
    g = c.groupby(["dataset", "config"])[METRICS + ["model_bytes"]].agg(["mean", "std"])
    g.columns = [f"{a}_{b}" for a, b in g.columns]
    return g.reset_index()


def rank_correlation(ps: pd.DataFrame):
    """Per dataset: rank configs by each metric; Kendall tau between metric pairs; top-1 per metric."""
    c = ps[(ps.drift == "clean") & (ps.adapt == "none")]
    rows, top = [], []
    for ds, g in c.groupby("dataset"):
        m = g.groupby("config")[METRICS].mean()
        for a, b in combinations(METRICS, 2):
            tau, _ = kendalltau(m[a], m[b])
            rows.append(dict(dataset=ds, metric_a=a, metric_b=b, tau=tau))
        for k in METRICS:
            top.append(dict(dataset=ds, metric=k, top1=m[k].idxmax(), rank_order=" > ".join(m[k].sort_values(ascending=False).index)))
    return pd.DataFrame(rows), pd.DataFrame(top)


def adaptation_payoff(ps: pd.DataFrame) -> pd.DataFrame:
    c = ps[ps.drift == "clean"]
    base = c[c.adapt == "none"].set_index(["dataset", "config", "seed"])[METRICS]
    out = []
    for a in ("periodic_refit", "adaptive_threshold"):
        x = c[c.adapt == a].set_index(["dataset", "config", "seed"])[METRICS]
        delta = (x - base).dropna()
        g = delta.groupby(["dataset", "config"]).mean()
        g["adapt"] = a
        out.append(g.reset_index())
    return pd.concat(out)


def rank_by_tier(ps: pd.DataFrame) -> pd.DataFrame:
    """RQ1: rank of all detectors per dataset/metric when learned detectors are at tier T
    (statistical detectors have no tier, so they are in every ranking)."""
    c = ps[(ps.drift == "clean") & (ps.adapt == "none")]
    tiers = ["micro", "tiny", "large"]
    n_det = c.detector.nunique()
    rows = []
    for ds, g in c.groupby("dataset"):
        m = g.groupby(["detector", "config"])[METRICS].mean().reset_index()
        for t in tiers:
            sel = m[m.config.str.endswith("/" + t) | ~m.config.str.contains("/")]
            if sel.detector.nunique() < n_det:  # a learned detector missing at this tier (incomplete cell)
                continue
            for k in METRICS:
                r = sel.set_index("detector")[k].rank(ascending=False)
                for det, v in r.items():
                    rows.append(dict(dataset=ds, tier=t, metric=k, detector=det, rank=int(v)))
    return pd.DataFrame(rows)


def drift_tables(d: pd.DataFrame):
    """SYNTHETIC drift. Pair every drifted run with the clean run of the same (dataset, entity, config, adapt, seed).
    degradation: metric(drift) - metric(clean) under adapt=none, macro-averaged over entities within a dataset,
    then over datasets and seeds. payoff: [metric(adapt) - metric(none)] under drift, same pairing, plus the same
    quantity on clean data, so 'payoff_vs_clean' = extra benefit of adapting that appears only because of drift."""
    key = ["dataset", "entity", "config", "seed"]
    syn = d[d.drift != "clean"].copy()
    parts = syn.drift.str.split("-", expand=True)
    syn["kind"], syn["onset"], syn["magnitude"] = parts[1], parts[2], parts[3].astype(float)
    clean = d[d.drift == "clean"][key + ["adapt"] + METRICS].rename(columns={m: m + "_clean" for m in METRICS})
    j = syn.merge(clean, on=key + ["adapt"], how="inner")
    for m in METRICS:
        j[m + "_delta"] = j[m] - j[m + "_clean"]
    grp = ["config", "kind", "onset", "magnitude"]

    def macro(df, cols, extra):
        g = df.groupby(["dataset"] + grp + extra + ["seed"])[cols].mean()  # entities -> dataset
        return g.groupby(grp + extra)[cols].mean().reset_index()          # datasets, seeds

    deg = macro(j[j.adapt == "none"], [m + "_delta" for m in METRICS], [])
    # payoff: adapt vs none under drift (paired), and same on clean
    none = j[j.adapt == "none"].set_index(key + ["kind", "onset", "magnitude"])
    pay_rows = []
    for a in ("periodic_refit", "adaptive_threshold"):
        x = j[j.adapt == a].set_index(key + ["kind", "onset", "magnitude"])
        dd = pd.DataFrame({m + "_payoff_drift": x[m] - none[m] for m in METRICS})
        dd = dd.join(pd.DataFrame({m + "_payoff_clean": x[m + "_clean"] - none[m + "_clean"] for m in METRICS})).dropna().reset_index()
        for m in METRICS:
            dd[m + "_payoff_vs_clean"] = dd[m + "_payoff_drift"] - dd[m + "_payoff_clean"]
        dd["adapt"] = a
        pay_rows.append(dd)
    pay_all = pd.concat(pay_rows)
    pcols = [c for c in pay_all.columns if "payoff" in c]
    g = pay_all.groupby(["dataset"] + grp + ["adapt", "seed"])[pcols].mean()
    pay = g.groupby(grp + ["adapt"])[pcols].mean().reset_index()
    return deg, pay


def drift_rank_stability(d: pd.DataFrame) -> pd.DataFrame:
    """SYNTHETIC drift: Kendall tau between the detector ranking on clean data and under each drift setting
    (adapt=none, same entity subset as the drift runs), plus the top-1 detector in each."""
    cfgs = sorted(set(d[d.drift != "clean"].config))
    ents = d[d.drift != "clean"][["dataset", "entity"]].drop_duplicates()
    x = d.merge(ents, on=["dataset", "entity"])
    x = x[(x.adapt == "none") & x.config.isin(cfgs)]
    M = ["auc_pr", "pa_f1_fixed", "range_f1_fixed"]
    g = x.groupby(["dataset", "config", "drift", "seed"])[M].mean().groupby(["config", "drift"])[M].mean().reset_index()
    clean = g[g.drift == "clean"].set_index("config")[M]
    rows = []
    for dr, gg in g[g.drift != "clean"].groupby("drift"):
        y = gg.set_index("config")[M]
        for m in M:
            t, _ = kendalltau(clean[m], y[m])
            rows.append(dict(drift=dr, metric=m, tau_vs_clean=t, top1_clean=clean[m].idxmax(), top1_drift=y[m].idxmax()))
    return pd.DataFrame(rows)


def drift_figures(deg: pd.DataFrame, pay: pd.DataFrame):
    fig_dir = ROOT / "figures"
    # degradation heatmap: AUC-PR delta, rows = config, cols = drift setting (SYNTHETIC)
    deg = deg.assign(setting=deg.kind + "-" + deg.onset + "-" + deg.magnitude.astype(str))
    m = deg.pivot(index="config", columns="setting", values="auc_pr_delta")
    fig, ax = plt.subplots(figsize=(11, 3.8))
    im = ax.imshow(m.values, cmap="RdBu", vmin=-np.nanmax(np.abs(m.values)), vmax=np.nanmax(np.abs(m.values)), aspect="auto")
    ax.set_xticks(range(m.shape[1]), m.columns, rotation=70, ha="right", fontsize=6)
    ax.set_yticks(range(m.shape[0]), m.index, fontsize=7)
    fig.colorbar(im, ax=ax, label="delta AUC-PR vs clean")
    ax.set_title("SYNTHETIC drift: change in AUC-PR vs clean, no adaptation")
    fig.tight_layout(); fig.savefig(fig_dir / "synthetic_drift_degradation_auc_pr.png", dpi=150); plt.close(fig)
    # payoff vs clean: mean over settings, per detector and adapt mode
    p = pay.groupby(["config", "adapt"]).auc_pr_payoff_vs_clean.mean().unstack()
    ax = p.plot.bar(figsize=(8, 3.6), rot=45)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_ylabel("extra delta AUC-PR from adapting, drift minus clean")
    ax.set_title("SYNTHETIC drift: does adaptation pay more under drift than on clean data?")
    ax.figure.tight_layout(); ax.figure.savefig(fig_dir / "synthetic_drift_adaptation_payoff_auc_pr.png", dpi=150); plt.close(ax.figure)


def figures(main: pd.DataFrame, tau: pd.DataFrame, pay: pd.DataFrame, rank_tbl: pd.DataFrame):
    fig_dir = ROOT / "figures"
    fig_dir.mkdir(exist_ok=True)
    # 1. metric fragility: tau heatmap per dataset
    ds = sorted(tau.dataset.unique())
    fig, axs = plt.subplots(1, len(ds), figsize=(4 * len(ds), 3.8), squeeze=False)
    for ax, k in zip(axs[0], ds):
        m = np.eye(len(METRICS))
        for _, r in tau[tau.dataset == k].iterrows():
            i, j = METRICS.index(r.metric_a), METRICS.index(r.metric_b)
            m[i, j] = m[j, i] = r.tau
        im = ax.imshow(m, vmin=-1, vmax=1, cmap="RdBu")
        ax.set_xticks(range(len(METRICS)), METRICS, rotation=60, ha="right", fontsize=7)
        ax.set_yticks(range(len(METRICS)), METRICS if ax is axs[0][0] else [], fontsize=7)
        ax.set_title(k)
        for i in range(len(METRICS)):
            for j in range(len(METRICS)):
                ax.text(j, i, f"{m[i, j]:.1f}", ha="center", va="center", fontsize=6)
    fig.suptitle("Kendall tau of detector-config rankings between metrics (clean data, no adaptation)")
    fig.tight_layout()
    fig.savefig(fig_dir / "metric_fragility_tau.png", dpi=150)
    plt.close(fig)
    # 2. accuracy vs model size
    fig, axs = plt.subplots(1, len(ds), figsize=(4 * len(ds), 3.4), squeeze=False)
    for ax, k in zip(axs[0], ds):
        g = main[main.dataset == k]
        ax.errorbar(g.model_bytes_mean / 1024, g.auc_pr_mean, yerr=g.auc_pr_std.fillna(0), fmt="o", capsize=2)
        for _, r in g.iterrows():
            ax.annotate(r.config, (r.model_bytes_mean / 1024, r.auc_pr_mean), fontsize=6, xytext=(3, 3), textcoords="offset points")
        ax.set_xscale("log"); ax.set_xlabel("model size (KB, log)"); ax.set_ylabel("AUC-PR"); ax.set_title(k)
    fig.suptitle("Accuracy vs model size (clean, no adaptation; size is a footprint proxy, not energy)")
    fig.tight_layout()
    fig.savefig(fig_dir / "pareto_auc_vs_size.png", dpi=150)
    plt.close(fig)
    # 2b. ranking change across tiers (AUC-PR)
    rk = rank_tbl[rank_tbl.metric == "auc_pr"]
    fig, axs = plt.subplots(1, len(ds), figsize=(3.6 * len(ds), 3.2), squeeze=False, sharey=True)
    for ax, k in zip(axs[0], ds):
        g = rk[rk.dataset == k].pivot(index="detector", columns="tier", values="rank")
        for det, row in g.iterrows():
            ax.plot(row.index, row.values, marker="o", label=det)
        ax.set_ylim(len(g) + 0.4, 0.6); ax.set_title(k); ax.set_xlabel("learned-model size tier")
    axs[0][0].set_ylabel("AUC-PR rank (1 = best)"); axs[0][-1].legend(fontsize=6)
    fig.suptitle("Detector ranking by AUC-PR as the learned models' size cap changes (clean, no adaptation)")
    fig.tight_layout(); fig.savefig(fig_dir / "ranking_by_tier_auc_pr.png", dpi=150); plt.close(fig)
    # 3. adaptation payoff in AUC-PR
    p = pay.groupby(["config", "adapt"]).auc_pr.mean().unstack()
    ax = p.plot.bar(figsize=(8, 3.6), rot=45)
    ax.axhline(0, color="k", lw=0.6); ax.set_ylabel("delta AUC-PR vs no adaptation (mean over datasets)")
    ax.set_title("Adaptation payoff, clean data (footprint/latency cost not measured yet)")
    ax.figure.tight_layout()
    ax.figure.savefig(fig_dir / "adaptation_payoff_auc_pr.png", dpi=150)
    plt.close(ax.figure)


def main():
    out = ROOT / "results" / "metrics"
    d = drop_incomplete(load())
    ps = per_seed(d)
    rank_tbl = rank_by_tier(ps)
    rank_tbl.to_csv(out / "rank_by_tier.csv", index=False)
    main_t = main_table(ps)
    tau, top = rank_correlation(ps)
    pay = adaptation_payoff(ps)
    syn = ps[ps.drift != "clean"].assign(synthetic=True)
    main_t.to_csv(out / "table_main_clean.csv", index=False)
    tau.to_csv(out / "rank_correlation_metrics.csv", index=False)
    top.to_csv(out / "rank_top1_by_metric.csv", index=False)
    pay.to_csv(out / "adaptation_payoff_clean.csv", index=False)
    syn.to_csv(out / "synthetic_drift_per_seed.csv", index=False)
    figures(main_t, tau, pay, rank_tbl)
    if (d.drift != "clean").any():
        deg, dpay = drift_tables(d)
        deg.to_csv(out / "synthetic_drift_degradation.csv", index=False)
        dpay.to_csv(out / "synthetic_drift_adaptation_payoff.csv", index=False)
        drift_figures(deg, dpay)
        drift_rank_stability(d).to_csv(out / "synthetic_drift_rank_stability.csv", index=False)
    from . import bootstrap
    bootstrap.main()
    from . import bootstrap_drift
    bootstrap_drift.main()
    if (ROOT / "results" / "profiling" / "profiling.csv").exists():
        from . import profiling_report
        profiling_report.main()
    print("wrote tables to", out, "and figures to", ROOT / "figures")


if __name__ == "__main__":
    main()
