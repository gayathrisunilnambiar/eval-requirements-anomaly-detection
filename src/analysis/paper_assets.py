"""Generate the paper's figures (PDF), tables (.tex) and every number quoted in the text (numbers.tex macros)
from results/. Nothing in the paper is typed by hand from the result files.

    python -m src.analysis.paper_assets      # writes paper/figs/*.pdf, paper/tables/*.tex, paper/numbers.tex
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "results"
OUT = ROOT / "paper"
(OUT / "figs").mkdir(parents=True, exist_ok=True)
(OUT / "tables").mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "font.size": 7,
    "axes.titlesize": 7, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6,
    "pdf.fonttype": 42, "ps.fonttype": 42, "axes.linewidth": 0.6, "lines.linewidth": 0.9,
    "axes.spines.top": False, "axes.spines.right": False,
})
DS = ["msl", "nab", "smap", "smd"]
DSN = {"msl": "MSL", "nab": "NAB", "smap": "SMAP", "smd": "SMD"}
DET = ["ewma", "ewma_slow", "static_z", "hst", "window_iforest", "quant_ae", "tiny_seq"]
DETN = {"ewma": "EWMA", "ewma_slow": "Slow EWMA", "static_z": "Static-$z$", "hst": "HS-Trees",
        "window_iforest": "Window iForest", "quant_ae": "Autoencoder", "tiny_seq": "Conv forecaster"}
COL = {"ewma": "#d95f02", "ewma_slow": "#e6ab02", "static_z": "#000000", "hst": "#7570b3",
       "window_iforest": "#a6761d", "quant_ae": "#1b9e77", "tiny_seq": "#66a61e"}


def tex(x, nd=3, plus=False):
    s = f"{abs(x):.{nd}f}"
    if x < 0 and float(s) != 0:
        return "$-$" + s
    return ("+" if plus and float(s) != 0 else "") + s


def interval(est, lo, hi, nd=3, plus=False):
    return f"{tex(est, nd, plus)} [{tex(lo, nd)}, {tex(hi, nd)}]"


N: dict[str, str] = {}  # macro name -> text


def mac(name, text):
    N[name] = str(text)


metrics = pd.read_csv(R / "metrics" / "metrics.csv")
metrics["config"] = np.where(metrics.budget_tier == "none", metrics.detector, metrics.detector + "/" + metrics.budget_tier)
main = pd.read_csv(R / "metrics" / "table_main_clean.csv")
prof = pd.read_csv(R / "profiling" / "profiling_summary.csv")
bd = pd.read_csv(R / "metrics" / "bootstrap_differences.csv")
bt = pd.read_csv(R / "metrics" / "bootstrap_tau.csv")
bdd = pd.read_csv(R / "metrics" / "bootstrap_drift_degradation.csv")
bdp = pd.read_csv(R / "metrics" / "bootstrap_drift_payoff.csv")
bdr = pd.read_csv(R / "metrics" / "bootstrap_drift_rank.csv")
POOL = "POOLED(mean over datasets)"

# ---------------------------------------------------------------- counts
clean = metrics[metrics.drift == "clean"]
syn = metrics[metrics.drift != "clean"]
ents = clean[["dataset", "entity"]].drop_duplicates()
mac("NEnt", len(ents))
for d in DS:
    mac("NEnt" + DSN[d], (ents.dataset == d).sum())
mac("NCleanRuns", f"{len(clean):,}".replace(",", "{,}"))
mac("NDriftRuns", f"{len(syn):,}".replace(",", "{,}"))
mac("NFits", f"{len(clean) // 3 + len(syn) // 36:,}".replace(",", "{,}"))
mac("NDriftEnt", syn[["dataset", "entity"]].drop_duplicates().shape[0])
mac("NDetectors", len(DET))

# ---------------------------------------------------------------- differences (clean)
def diff(a, b, m, ds=POOL):
    r = bd[(bd.A == a) & (bd.B == b) & (bd.metric == m) & (bd.dataset == ds)].iloc[0]
    return r.estimate, r.ci_lo, r.ci_hi


for nm, (a, b, m) in {"StaticAE": ("static_z", "quant_ae/tiny", "auc_pr"), "StaticSeq": ("static_z", "tiny_seq/tiny", "auc_pr"),
                      "StaticEwma": ("static_z", "ewma", "auc_pr"), "StaticSlow": ("static_z", "ewma_slow", "auc_pr"),
                      "StaticHst": ("static_z", "hst", "auc_pr"), "StaticIf": ("static_z", "window_iforest", "auc_pr"),
                      "SlowEwma": ("ewma_slow", "ewma", "auc_pr"),
                      "SizeAE": ("quant_ae/large", "quant_ae/micro", "auc_pr"), "SizeSeq": ("tiny_seq/large", "tiny_seq/micro", "auc_pr"),
                      "FlipAuc": ("ewma", "static_z", "auc_pr"), "FlipPA": ("ewma", "static_z", "pa_f1_fixed"),
                      "FlipRange": ("ewma", "static_z", "range_f1_fixed")}.items():
    mac(nm, interval(*diff(a, b, m), plus=True))
mac("StaticAENab", interval(*diff("static_z", "quant_ae/tiny", "auc_pr", "nab"), plus=True))
for d in ("msl", "smap", "smd"):
    e, lo, hi = diff("static_z", "quant_ae/tiny", "auc_pr", d)
    mac("StaticAE" + DSN[d], interval(e, lo, hi, plus=True))

# ---------------------------------------------------------------- tau
for d in DS:
    r = bt[(bt.dataset == d) & (bt.metric_a == "auc_pr") & (bt.metric_b == "pa_f1_fixed")].iloc[0]
    mac("TauPA" + DSN[d], interval(r.tau, r.ci_lo, r.ci_hi, nd=2))
    mac("PtauPA" + DSN[d], f"{r.p_tau_negative:.2f}")
r = bt[(bt.metric_a == "auc_pr") & (bt.metric_b == "range_f1_oracle")]
mac("TauRangeOracleMin", tex(r.tau.min(), 2)); mac("TauRangeOracleMax", tex(r.tau.max(), 2))

# ---------------------------------------------------------------- oracle compression
mt = main.copy()
for d in DS:
    g = mt[mt.dataset == d]
    mac("PAOracleRange" + DSN[d], f"{g.pa_f1_oracle_mean.min():.2f}--{g.pa_f1_oracle_mean.max():.2f}")
    mac("AucRange" + DSN[d], f"{g.auc_pr_mean.min():.2f}--{g.auc_pr_mean.max():.2f}")

# ---------------------------------------------------------------- profiling numbers (SMD, D = 38) and ratios
ps = prof.copy()
ps["config"] = np.where(ps.tier == "none", ps.detector, ps.detector + "/" + ps.tier)
smd = ps[ps.dataset == "smd"].set_index("config")
mac("LatStatic", f"{smd.loc['static_z', 'med']:.0f}"); mac("LatEwma", f"{smd.loc['ewma', 'med']:.0f}")
mac("LatHst", f"{smd.loc['hst', 'med']:.0f}"); mac("LatIf", f"{smd.loc['window_iforest', 'med']:,.0f}".replace(",", "{,}"))
ae = smd.loc[["quant_ae/micro", "quant_ae/tiny", "quant_ae/large"], "med"]; sq = smd.loc[["tiny_seq/micro", "tiny_seq/tiny", "tiny_seq/large"], "med"]
mac("LatAE", f"{ae.min():.0f}--{ae.max():.0f}"); mac("LatSeq", f"{sq.min():.0f}--{sq.max():.0f}")
mac("ByteStatic", f"{smd.loc['static_z', 'bytes']:.0f}")
mac("ByteAE", f"{smd.loc['quant_ae/micro', 'bytes'] / 1024:.1f}--{smd.loc['quant_ae/large', 'bytes'] / 1024:.0f}")
mac("ByteSeq", f"{smd.loc['tiny_seq/micro', 'bytes'] / 1024:.1f}--{smd.loc['tiny_seq/large', 'bytes'] / 1024:.0f}")
mac("ByteHst", f"{smd.loc['hst', 'bytes'] / 1024:.0f}"); mac("ByteIf", f"{smd.loc['window_iforest', 'bytes'] / 1024:.0f}")
mac("RefitAE", f"{smd.loc['quant_ae/tiny', 'refit']:.0f}"); mac("RefitSeq", f"{smd.loc['tiny_seq/tiny', 'refit']:.0f}")
mac("RefitHst", f"{smd.loc['hst', 'refit']:.0f}"); mac("RefitIf", f"{smd.loc['window_iforest', 'refit']:.0f}")
mac("ThrOver", f"{smd['thr'].median():.0f}")
lat_r, size_r = [], []
for ds_, g in ps.groupby("dataset"):
    s = g[g.detector == "static_z"].iloc[0]
    for _, x in g[g.detector.isin(["quant_ae", "tiny_seq"])].iterrows():
        lat_r.append(x.med / s.med); size_r.append(x.bytes / s.bytes)
mac("LatRatioMin", f"{min(lat_r):.0f}"); mac("LatRatioMax", f"{max(lat_r):.0f}")
mac("SizeRatioMin", f"{min(size_r):.0f}"); mac("SizeRatioMax", f"{max(size_r):,.0f}".replace(",", "{,}"))
grow_b, grow_l = {}, {}
for det in ("quant_ae", "tiny_seq"):
    gb, gl = [], []
    for ds_, g in ps.groupby("dataset"):
        a = g[(g.detector == det) & (g.tier == "micro")].iloc[0]
        b = g[(g.detector == det) & (g.tier == "large")].iloc[0]
        gb.append(b.bytes / a.bytes); gl.append(100 * (b.med / a.med - 1))
    grow_b[det], grow_l[det] = max(gb), max(gl)
mac("SizeGrowMax", f"{max(grow_b.values()):.0f}")
mac("LatGrowAE", f"{grow_l['quant_ae']:.0f}"); mac("LatGrowSeq", f"{grow_l['tiny_seq']:.0f}")
rep = pd.read_csv(R / "profiling" / "profiling.csv")
cv = (rep.groupby(["dataset", "detector", "tier"]).lat_median_us.std() / rep.groupby(["dataset", "detector", "tier"]).lat_median_us.mean())
mac("ProfCVMed", f"{100 * cv.median():.1f}"); mac("ProfCVMax", f"{100 * cv.max():.0f}")

# ---------------------------------------------------------------- drift numbers
dd = bdd[bdd.dataset == POOL]
def dgd(cfg, kind, m):
    r = dd[(dd.config == cfg) & (dd.kind == kind) & (dd.metric == m)].iloc[0]
    return interval(r.estimate, r.ci_lo, r.ci_hi, plus=True)
mac("DrHstPAMean", dgd("hst", "mean", "pa_f1_fixed")); mac("DrStaticPAVar", dgd("static_z", "variance", "pa_f1_fixed"))
mac("DrAEPAVar", dgd("quant_ae/tiny", "variance", "pa_f1_fixed")); mac("DrSeqPAVar", dgd("tiny_seq/tiny", "variance", "pa_f1_fixed"))
pa = dd[dd.metric == "pa_f1_fixed"]
mac("DrEwmaPAMax", f"{pa[pa.config == 'ewma'].estimate.abs().max():.3f}")
au = dd[dd.metric == "auc_pr"]
mac("DrAucMin", tex(au.estimate.min(), 3)); mac("DrAucMax", tex(au.estimate.max(), 3))
mac("DrAucVarAllExclZero", "all" if au[au.kind == "variance"].ci_excludes_0.all() else "not all")
mac("DrAucMeanAnyExclZero", "none" if not au[au.kind == "mean"].ci_excludes_0.any() else "some")
mac("DrAucWorstLo", tex(au.ci_lo.min(), 3))
mac("TauDriftMin", tex(bdr.tau_clean_vs_drift.min(), 2)); mac("TauDriftMax", tex(bdr.tau_clean_vs_drift.max(), 2))
mac("TauDriftLoMin", tex(bdr.ci_lo.min(), 2))
mac("TopSame", f"{int((bdr.top1_clean == bdr.top1_drift).sum())} of {len(bdr)}")
pp = bdp[(bdp.dataset == POOL)]
def pay(adapt, cfg, kind, m, q):
    r = pp[(pp.adapt == adapt) & (pp.config == cfg) & (pp.kind == kind) & (pp.metric == m) & (pp.quantity == q)].iloc[0]
    return interval(r.estimate, r.ci_lo, r.ci_hi, plus=True)
mac("PayIfAuc", pay("periodic_refit", "window_iforest", "variance", "auc_pr", "payoff_extra_due_to_drift"))
mac("PayAEPA", pay("periodic_refit", "quant_ae/tiny", "mean", "pa_f1_fixed", "payoff_extra_due_to_drift"))
mac("PaySeqPA", pay("periodic_refit", "tiny_seq/tiny", "mean", "pa_f1_fixed", "payoff_extra_due_to_drift"))
mac("PayIfPA", pay("periodic_refit", "window_iforest", "variance", "pa_f1_fixed", "payoff_extra_due_to_drift"))
mac("ThrHstPA", pay("adaptive_threshold", "hst", "mean", "pa_f1_fixed", "payoff_under_drift"))
a_ = pp[(pp.adapt == "adaptive_threshold") & (pp.metric == "auc_pr") & (pp.quantity == "payoff_under_drift") & pp.config.isin(["static_z", "quant_ae/tiny", "tiny_seq/tiny"])]
mac("ThrAucMin", tex(a_.estimate.min(), 2)); mac("ThrAucMax", tex(a_.estimate.max(), 2))
p_ = pp[(pp.adapt == "adaptive_threshold") & (pp.metric == "pa_f1_fixed") & (pp.quantity == "payoff_under_drift") & pp.config.isin(["static_z", "quant_ae/tiny", "tiny_seq/tiny"])]
mac("ThrPAMin", tex(p_.estimate.min(), 2)); mac("ThrPAMax", tex(p_.estimate.max(), 2))
e_ = pp[(pp.adapt == "adaptive_threshold") & (pp.metric == "pa_f1_fixed") & (pp.quantity == "payoff_extra_due_to_drift") & (pp.kind == "variance") & pp.config.isin(["static_z", "quant_ae/tiny", "tiny_seq/tiny"])]
mac("ThrExtraMin", tex(e_.estimate.min(), 2)); mac("ThrExtraMax", tex(e_.estimate.max(), 2))

# ---------------------------------------------------------------- loss check
lc = pd.read_csv(R / "metrics" / "loss_check.csv")
sm = lc[(lc.dataset == "smap") & (lc.detector == "quant_ae") & (lc.epochs == 20)].set_index("tier")
mac("LossAEMicro", f"{sm.loc['micro', 'loss_int8']:.2f}"); mac("LossAELarge", f"{sm.loc['large', 'loss_int8']:.2f}")
mac("AucAEMicroSmap", f"{sm.loc['micro', 'auc_pr']:.3f}"); mac("AucAELargeSmap", f"{sm.loc['large', 'auc_pr']:.3f}")
col = lc[(lc.dataset == "smd") & (lc.detector == "quant_ae") & (lc.tier == "micro")]
mac("CollapseSame", "identical" if np.isclose(col.loss_int8, col.trivial, rtol=1e-3).all() else "close")

# ---------------------------------------------------------------- tables
def cfgname(c):
    return c


def bestmask(vals):
    return [abs(v - max(vals)) < 5e-4 for v in vals]


rows = []
sel = {d: main[(main.dataset == d)].set_index("config") for d in DS}
cfg_for = {"ewma": "ewma", "ewma_slow": "ewma_slow", "static_z": "static_z", "hst": "hst", "window_iforest": "window_iforest",
           "quant_ae": "quant_ae/tiny", "tiny_seq": "tiny_seq/tiny"}
cols = [("auc_pr_mean", "AUC-PR"), ("range_f1_fixed_mean", "Range-F1$^\\dagger$"), ("pa_f1_fixed_mean", "PA-F1$^\\dagger$"), ("pa_f1_oracle_mean", "PA-F1$^\\ddagger$")]
body = []
vals = {(m, d): [sel[d].loc[cfg_for[k], m] for k in DET] for m, _ in cols for d in DS}
for i, k in enumerate(DET):
    cells = []
    for m, _ in cols:
        for d in DS:
            v = vals[(m, d)][i]
            cells.append(f"\\textbf{{{v:.3f}}}" if abs(v - max(vals[(m, d)])) < 5e-4 else f"{v:.3f}")
    body.append(f"{DETN[k]} & " + " & ".join(cells) + " \\\\")
head = "Detector & " + " & ".join(f"\\multicolumn{{4}}{{c}}{{{n}}}" for _, n in cols) + " \\\\\n"
sub = " & " + " & ".join(" & ".join(DSN[d] for d in DS) for _ in cols) + " \\\\\n"
(OUT / "tables" / "accuracy.tex").write_text(
    "\\begin{tabular}{l" + "cccc" * 4 + "}\n\\hline\n" + head + "\\hline\n" + sub + "\\hline\n" + "\n".join(body) + "\n\\hline\n\\end{tabular}\n")

# footprint table (SMD series, D = 38)
fr = []
def rng(cfgs, col, fmt):
    v = [smd.loc[c, col] for c in cfgs]
    return fmt(min(v)) if np.isclose(min(v), max(v), rtol=0.03) else f"{fmt(min(v))}--{fmt(max(v))}"
def kb(x): return f"{x / 1024:.1f}" if x >= 1024 else f"{x:.0f}\\,B"
tiers = lambda b: [f"{b}/micro", f"{b}/tiny", f"{b}/large"]
spec = [("EWMA", ["ewma"]), ("Slow EWMA", ["ewma_slow"]), ("Static-$z$", ["static_z"]), ("HS-Trees", ["hst"]),
        ("Window iForest", ["window_iforest"]), ("Autoencoder", tiers("quant_ae")), ("Conv forecaster", tiers("tiny_seq"))]
for nm, cs in spec:
    size = rng(cs, "bytes", lambda x: f"{x / 1024:.1f}\\,KB" if x >= 1024 else f"{x:.0f}\\,B")
    lat = rng(cs, "med", lambda x: f"{x:,.0f}".replace(",", "\\,"))
    p95 = rng(cs, "p95", lambda x: f"{x:,.0f}".replace(",", "\\,"))
    ref = rng(cs, "refit", lambda x: f"{x:.1f}" if x < 10 else f"{x:.0f}")
    fr.append(f"{nm} & {size} & {lat} & {p95} & {ref} \\\\")
(OUT / "tables" / "footprint.tex").write_text(
    "\\begin{tabular}{lrrrr}\n\\hline\nDetector & Size & Median & p95 & Refit \\\\\n & & ($\\mu$s) & ($\\mu$s) & ($\\mu$s/sample) \\\\\n\\hline\n"
    + "\n".join(fr) + "\n\\hline\n\\end{tabular}\n")


# size-cap table: bytes, latency (SMD) and AUC-PR per dataset
tr = []
for det, nm in (("quant_ae", "Autoencoder"), ("tiny_seq", "Conv forecaster")):
    for t in ("micro", "tiny", "large"):
        c = f"{det}/{t}"
        accs = " & ".join(f"{main[(main.dataset == d) & (main.config == c)].auc_pr_mean.iloc[0]:.3f}" for d in DS)
        tr.append(f"{nm} & {t} & {smd.loc[c, 'bytes'] / 1024:.1f} & {smd.loc[c, 'med']:.0f} & {accs} \\\\")
(OUT / "tables" / "tiers.tex").write_text(
    "\\begin{tabular}{llrrcccc}\n\\hline\nModel & Cap & Size & Latency & \\multicolumn{4}{c}{AUC-PR} \\\\\n"
    " & & (KB) & ($\\mu$s) & MSL & NAB & SMAP & SMD \\\\\n\\hline\n" + "\n".join(tr) + "\n\\hline\n\\end{tabular}\n")

# ---------------------------------------------------------------- figure 1: metric flip (EWMA minus Static-z)
fig, ax = plt.subplots(figsize=(3.4, 1.9))
mets = [("auc_pr", "AUC-PR"), ("range_f1_fixed", "Range-F1 (fixed thr.)"), ("pa_f1_fixed", "PA-F1 (fixed thr.)")]
mk = {"msl": "o", "nab": "s", "smap": "^", "smd": "D", POOL: "*"}
cc = {"msl": "#7570b3", "nab": "#1b9e77", "smap": "#d95f02", "smd": "#e7298a", POOL: "black"}
for yi, (m, nm) in enumerate(mets):
    for j, d in enumerate(DS + [POOL]):
        r = bd[(bd.A == "ewma") & (bd.B == "static_z") & (bd.metric == m) & (bd.dataset == d)].iloc[0]
        y = yi + (j - 2) * 0.13
        ax.errorbar(r.estimate, y, xerr=[[r.estimate - r.ci_lo], [r.ci_hi - r.estimate]], fmt=mk[d], color=cc[d],
                    ms=5 if d == POOL else 3, capsize=1.2, elinewidth=0.7,
                    label=("All (mean)" if d == POOL else DSN[d]) if yi == 0 else None)
ax.axvline(0, color="gray", lw=0.6)
ax.set_yticks(range(3), [n for _, n in mets]); ax.invert_yaxis()
ax.set_xlabel("EWMA $-$ Static-$z$ (paired difference, 95% CI)")
ax.legend(ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.22), frameon=False, handletextpad=0.1, columnspacing=0.8, fontsize=5.5)
fig.tight_layout(pad=0.3); fig.savefig(OUT / "figs" / "fig_flip.pdf"); plt.close(fig)

# ---------------------------------------------------------------- figure 2: Pareto (AUC-PR vs latency)
fig, axs = plt.subplots(1, 3, figsize=(7.1, 2.0), sharey=False)
tm = {"micro": "v", "tiny": "o", "large": "^", "none": "o"}
for ax, d in zip(axs, ["nab", "smap", "smd"]):
    pr = ps[ps.dataset == d]
    a = main[main.dataset == d].set_index("config")
    pts = []
    for _, r in pr.iterrows():
        cfg = r.config
        if cfg not in a.index:
            continue
        pts.append((r.med, a.loc[cfg, "auc_pr_mean"], r.detector, r.tier))
        ax.scatter(r.med, a.loc[cfg, "auc_pr_mean"], c=COL[r.detector], marker=tm[r.tier], s=14, linewidths=0.3, edgecolors="white")
    x = np.array([p[0] for p in pts]); y = np.array([p[1] for p in pts])
    front = [i for i in range(len(x)) if not ((x <= x[i]) & (y >= y[i]) & ((x < x[i]) | (y > y[i]))).any()]
    front = sorted(front, key=lambda i: x[i])
    ax.step(x[front], y[front], where="post", color="gray", lw=0.7, ls="--")
    ax.set_xscale("log"); ax.set_title(f"{DSN[d]} (D={int(pr.n_feat.iloc[0])})"); ax.set_xlabel("median per-sample latency ($\\mu$s, log)")
axs[0].set_ylabel("AUC-PR (clean, no adaptation)")
handles = [plt.Line2D([], [], marker="o", ls="", color=COL[k], ms=3.5, label=DETN[k].replace("$-$", "-").replace("$z$", "z")) for k in DET]
handles += [plt.Line2D([], [], marker=tm[t], ls="", color="gray", ms=3.5, label=f"{t} tier") for t in ("micro", "large")]
fig.legend(handles=handles, ncol=9, loc="lower center", bbox_to_anchor=(0.5, -0.02), frameon=False, handletextpad=0.1, columnspacing=0.7, fontsize=5.5)
fig.tight_layout(rect=(0, 0.08, 1, 1), pad=0.3); fig.savefig(OUT / "figs" / "fig_pareto.pdf"); plt.close(fig)

# ---------------------------------------------------------------- figure 3: drift degradation (pooled, with CIs)
fig, axs = plt.subplots(2, 1, figsize=(3.4, 3.1), sharex=True)
cfgs = ["ewma", "ewma_slow", "static_z", "hst", "window_iforest", "quant_ae/tiny", "tiny_seq/tiny"]
key = {c: c.split("/")[0] for c in cfgs}
for ax, (m, nm) in zip(axs, [("auc_pr", "$\\Delta$ AUC-PR"), ("pa_f1_fixed", "$\\Delta$ PA-F1 (fixed thr.)")]):
    for ki, kind in enumerate(["mean", "variance"]):
        for ci_, c in enumerate(cfgs):
            r = dd[(dd.config == c) & (dd.kind == kind) & (dd.metric == m)].iloc[0]
            x = ci_ + (ki - 0.5) * 0.28
            ax.errorbar(x, r.estimate, yerr=[[r.estimate - r.ci_lo], [r.ci_hi - r.estimate]], fmt="o" if kind == "mean" else "s",
                        color=COL[key[c]], ms=3, capsize=1.2, elinewidth=0.7, mfc=COL[key[c]] if kind == "mean" else "white")
    ax.axhline(0, color="gray", lw=0.6); ax.set_ylabel(nm)
axs[1].set_xticks(range(len(cfgs)), [DETN[key[c]].replace("Window iForest", "iForest").replace("Conv forecaster", "Conv. fcst.").replace("Autoencoder", "Autoenc.").replace("Slow EWMA", "Slow EWMA") for c in cfgs], rotation=30, ha="right")
axs[0].plot([], [], "ok", ms=3, label="mean shift"); axs[0].plot([], [], "sk", ms=3, mfc="white", label="variance shift")
axs[0].legend(loc="lower left", frameon=False, ncol=2, fontsize=5.5)
fig.tight_layout(pad=0.3); fig.savefig(OUT / "figs" / "fig_drift.pdf"); plt.close(fig)

# ---------------------------------------------------------------- numbers.tex
lines = ["% generated by src/analysis/paper_assets.py; do not edit"]
for k, v in sorted(N.items()):
    assert k.isalpha(), k
    lines.append(f"\\newcommand{{\\{k}}}{{{v}}}")
(OUT / "numbers.tex").write_text("\n".join(lines) + "\n")
print(f"wrote {len(N)} macros, 3 figures, 2 tables to {OUT}")
