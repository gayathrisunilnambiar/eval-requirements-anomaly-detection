# Paper outline (working draft)

**Venue:** MINDS @ COMSNETS 2027 (workshop co-located with COMSNETS, Bengaluru, 5-9 Jan 2027). **Rules, from the MINDS 2027 CFP PDF and the submission-guidelines screenshot you supplied:**
- **At most 6 pages in total**, including title, abstract, all figures, tables and **references**; IEEE formatting guidelines; PDF only; papers outside the size/format limits are not reviewed.
- **Double-blind:** no author names or institutions anywhere (see the anonymization checklist below).
- Original work, not published or under review elsewhere; accepted papers go to the conference proceedings and IEEE Xplore.
- **Submission system: conflicting.** The screenshot shows EDAS (https://edas.info/N35227); the CFP PDF draft still says "HOTCRP: TBA". Use the link on the live page and confirm.
- **Deadline (as told by the author on 2026-10-16, not verified by me): extended to 23 Oct 2026 AoE.** AoE = UTC-12, so 23 Oct 23:59 AoE is 24 Oct 11:59 UTC = 24 Oct 17:29 IST; submit well before that. The CFP PDF I was given predates the extension.
- **Other dates: the CFP PDF only says "xx October 2026 (AoE)"** (notification "xx December 2026", camera-ready "xx December 2026", workshop "xx January 2027"). The exact deadline is NOT in what I was given. Your plan says 16 Oct; if that is 16 Oct AoE (UTC-12), it ends at 11:59 UTC on 17 Oct, i.e. 17:29 IST on 17 Oct. **Confirm the exact date and time on the live page before relying on this.**
- Topic fit (listed in the CFP): "AI/ML for systems observability, including anomaly detection, root-cause analysis, performance diagnosis, and predictive monitoring"; "ML-driven systems using mobile phones, embedded devices, and sensor networks"; "ML for sustainable resource management in cloud and edge systems". Use this wording in the introduction.

## Anonymization checklist (double-blind)
- No names, affiliations, emails or acknowledgements; no "our previous work" sentences that identify the authors.
- Code/data links must be anonymous (an anonymous repository link, or "available on acceptance"); do not link the real repository until camera-ready.
- The Kaggle username has been scrubbed from `kaggle/README.md` and `kaggle/run_smd_tiny_seq_large.py`. `kaggle/dist/*.zip` (gitignored) still holds an older copy of the script: do not release it. Check figure and PDF metadata before submitting.

## Title options
1. *Do Anomaly Detector Rankings Survive the Edge? Accuracy, Footprint and Adaptation Under Drift* (working title; answered "mostly yes under size caps and drift, no across metrics")
2. *Cheap Baselines, Fragile Metrics: What Accuracy-Only Leaderboards Hide in Edge Anomaly Detection*

## The claim (what the evidence supports, and what it does not)
Not supported: "rankings change once memory/latency budgets and drift are imposed" (the plan's central claim). Supported:
1. **Metric choice reorders detectors far more than resource budgets or drift do.**
2. **Accuracy-only leaderboards hide that a no-learning fixed-baseline score matches the learned detectors**: statistically indistinguishable from the tiny autoencoder on MSL, SMAP and SMD (95% entity-bootstrap CI of the AUC-PR difference includes 0; pooled +0.007 [-0.000, +0.014]), better on NAB (+0.025 [+0.008, +0.044]) and better than the conv forecaster (pooled +0.043 [+0.028, +0.056]), at about a tenth of the latency and a small fraction of the footprint.
3. **Within the tested range, a size cap is not an accuracy lever and (in this implementation) not a latency lever.**
4. **Drift breaks fixed-threshold calibration, not ranking ability; adaptation adds little beyond that.**

State the negative/null results as results (plan rule). Never write "learned detectors do not learn": only "they do not beat the fixed baseline on these four datasets under these metrics".

## Abstract (draft, fill numbers at the end)
Edge anomaly-detection comparisons usually report one accuracy number per detector. We evaluate seven streaming detectors (EWMA, a slow EWMA, a no-learning fixed-baseline score, Half-Space Trees, a windowed isolation forest, and two int8-quantized learned models at three size caps) on SMAP, MSL, SMD and NAB with three metrics (PA-F1, range-F1, AUC-PR), local per-sample latency/memory profiling, three adaptation modes, and synthetic drift. [Finding 1: detector rankings differ between metrics on every dataset (e.g. Kendall tau between AUC-PR and fixed-threshold PA-F1 is negative on all four).] [Finding 2: a fixed-baseline score matches the best learned detector's AUC-PR while being ~9-12x faster and 8x to >3,000x smaller.] [Finding 3: size caps and synthetic drift barely change the ranking; drift mostly breaks fixed-threshold calibration.] We conclude with a short evaluation checklist for edge anomaly detection.

## 1. Introduction (0.5 page)
- Problem: edge deployments need accuracy, footprint and robustness to drift; benchmarks report one accuracy number, often point-adjusted F1.
- Question (RQ1-3 from the plan): does the ranking survive footprint limits, adaptation and drift; which metrics are fragile.
- Contributions (list the four claims above) + artifact: all code/results reproducible (`README.md`).

## 2. Related work (0.4 page; verified 2026-10-16 against publisher/proceedings/arXiv pages; see `paper/references.bib`)
- Point-adjustment and evaluation critiques: Kim et al. (AAAI 2022, pp. 7194-7201) show point adjustment can inflate F1 (a random score can look state of the art) **and that an untrained model performs about as well as published detectors**; Wu & Keogh (arXiv 2009.13807; IEEE TKDE, volume/year still to confirm) criticise the benchmarks themselves; Alves et al. (arXiv 2603.18985, 2026 preprint) find a PCA baseline comparable to OmniAnomaly on SMD and better without point adjustment; Tatbul et al. (NeurIPS 2018) define range-based precision/recall.
- Datasets: Hundman et al. (KDD 2018) SMAP/MSL; Su et al. (KDD 2019, pp. 2828-2837) SMD; Lavin & Ahmad (ICMLA 2015) NAB. Detectors and tools: Tan et al. (IJCAI 2011, pp. 1511-1516) HS-Trees; Liu et al. (ICDM 2008, pp. 413-422) Isolation Forest; Montiel et al. (JMLR 22(110), 2021) River.
- **Positioning (important for novelty):** "a simple or untrained baseline matches complex detectors" is already established (Kim et al. 2022; Alves et al. 2026; Wu & Keogh). Our contribution is to bring that result to the edge setting: the same finding **with footprint, per-sample latency, size caps and synthetic drift**, across four datasets with entity-level confidence intervals. Do not present the baseline result as new in itself.
- To add if space allows (not verified): TinyML/edge anomaly detection, concept-drift surveys.

## 3. Study design (1 page)
- 3.1 Data and protocol: 155 entities (54 SMAP, 27 MSL, 28 SMD, 46 NAB); dataset splits; NAB train prefix rule; duplicate SMAP P-2 handled (`docs/DECISIONS.md`).
- 3.2 Detectors (Table 1: detector, what it measures, parameters/bytes). Learned models: window 16, 20 epochs, post-training int8 weight quantization; tiers micro 6 KB / tiny 16 KB / large 128 KB (size caps; the width chosen depends on the feature count).
- 3.3 Adaptation modes: none, periodic refit (500/500), adaptive threshold (score divided by the rolling 0.9 quantile of the last 1000 scores).
- 3.4 Synthetic drift: mean shift 0.5/1/2 sd and variance x1.5/2/3, abrupt and gradual, from 50% of the test stream; labels unchanged; fixed every-6th-entity subset (27 entities), tiny tier only. **Always called synthetic.**
- 3.5 Metrics: AUC-PR; PA-F1; range-F1 (Tatbul, alpha 0, flat bias, gamma 1). Thresholds: fixed rule (0.99 quantile of train scores) and an oracle (best test-set F1, always labeled oracle). Aggregation: macro over entities, mean +- std over 3 seeds.
- 3.6 Profiling protocol: one laptop CPU (i7-13700H), single thread, fresh process per config, 300 warm-up + 3000 timed samples, 3 repeats (CV 0.7%); true per-sample streaming step; energy NOT measured (bytes/params/MACs as proxies).

## 4. Results (1.6 pages)
**4.1 Metric fragility (RQ3).** Fig 1 = `figures/metric_fragility_tau.png`; Table 2 = top-1 detector per metric and dataset (`rank_top1_by_metric.csv`).
- Kendall tau, AUC-PR vs fixed-threshold PA-F1: MSL -0.75 [-0.89, -0.35], NAB -0.49 [-0.75, -0.20], SMD -0.53 [-0.82, -0.05], SMAP -0.35 [-0.45, +0.02] (95% entity-bootstrap CIs; the SMAP interval just touches 0, 97% of resamples are negative); AUC-PR vs oracle range-F1: +0.71 to +0.93 (all CIs above 0).
- Paired EWMA minus static_z on every dataset flips sign across metrics with CIs excluding 0: pooled AUC-PR -0.200 [-0.236, -0.166], fixed PA-F1 +0.303 [+0.243, +0.358], fixed range-F1 -0.095 [-0.119, -0.073] (`bootstrap_differences.csv`). The top detector under fixed PA-F1 is EWMA/slow EWMA with probability 0.92-1.00 on MSL, SMAP and SMD (0.55 on NAB); under AUC-PR it is the autoencoder or static_z (`bootstrap_top1.csv`).
- The top detector differs between metrics on every dataset (e.g. NAB: static_z for AUC-PR, EWMA for fixed PA-F1).
- PA-F1 at the oracle threshold is nearly uninformative: 0.79-0.92 (MSL) and 0.87-0.97 (NAB) across all 11 configs, while AUC-PR spans 0.15-0.29 and 0.14-0.27.
**4.2 A fixed baseline matches learned detectors (the central surprise).** Table 3: AUC-PR of static_z vs autoencoder (tiny) vs forecaster: MSL 0.286 / 0.286 / 0.261, NAB 0.265 / 0.241 / 0.186, SMAP 0.322 / 0.317 / 0.300, SMD 0.486 / 0.487 / 0.442. The fast EWMA is far lower (0.08-0.18), and the slow EWMA recovers part of the gap (0.17-0.23). Training-loss check (`loss_check.csv`): bigger models reach clearly lower train loss but the same AUC-PR; the micro autoencoder on SMD collapsed to a constant output.
**4.3 Footprint (RQ1).** Fig 2 = `pareto_auc_vs_latency.png` (and `pareto_auc_vs_bytes.png`). Latency (median per sample): static_z ~21 us, EWMA ~30, learned 183-261 at all tiers, HST 210-280, isolation forest 2,500-2,700. Size tier changes bytes ~25x but latency by a few percent (framework overhead dominates). Accuracy effect of size (large minus micro, pooled AUC-PR): autoencoder -0.006 [-0.016, +0.005], forecaster -0.001 [-0.008, +0.005], i.e. effects larger than about 0.016 are ruled out. AUC-PR ranking identical across tiers in 24 of 28 dataset-detector cells; the only changes are the autoencoder/static_z swap for ranks 1-2 on MSL and SMD (<0.005 AUC-PR, within seed noise). static_z is the only Pareto-optimal detector on NAB and SMAP.
**4.4 Adaptation and drift (RQ2).** Fig 3 = `figures/synthetic_drift_degradation_auc_pr.png`, Fig 4 = `figures/synthetic_drift_adaptation_payoff_auc_pr.png`. All numbers are SYNTHETIC drift, 27 evenly spaced entities, pooled = mean over the 4 datasets, 95% entity-bootstrap CIs (`bootstrap_drift_*.csv`).
- **Ranking is stable under drift:** Kendall tau between the clean and the drifted detector ranking is 0.71-0.90 (CI lower bounds 0.62-0.71, upper 1.0) for AUC-PR, fixed PA-F1 and fixed range-F1, for mean-shift and variance-shift alike; the top detector is the same in all 6 kind x metric cases (autoencoder for AUC-PR, EWMA for PA-F1, static_z for range-F1).
- **AUC-PR barely moves:** drift minus clean is between -0.008 and -0.038 for every detector; for variance shifts all 7 CIs exclude 0 but none is below -0.05, for mean shifts none excludes 0.
- **Calibration breaks for fixed-baseline detectors:** fixed-threshold PA-F1 falls by 0.107 [0.073, 0.138] for Half-Space Trees under mean shift, 0.107 [0.069, 0.148] for static_z and 0.093 [0.052, 0.142] for the autoencoder under variance shift, 0.063-0.078 for the forecaster; EWMA changes by at most 0.005 (and slow EWMA by 0.010, CI includes 0). Reading: a threshold set on training data starts firing on shifted data; a moving baseline absorbs the shift.
- **Periodic refit pays little:** extra AUC-PR benefit of refitting under drift (beyond its benefit on clean data) is indistinguishable from 0 for every detector except the isolation forest under variance shift (+0.048 [0.013, 0.087]); on fixed PA-F1 the extra gain is +0.026 [0.012, 0.041] (autoencoder, mean shift), +0.047 [0.019, 0.076] (forecaster, mean shift) and +0.064 [0.009, 0.117] (isolation forest, variance shift), at an amortised cost of 18, 31 and 79 us per sample.
- **Adaptive threshold is an operating-point change, not better detection:** it lowers AUC-PR by about 0.10-0.12 for static_z, the autoencoder and the forecaster (CIs exclude 0, same on clean data) and raises fixed PA-F1 by 0.10-0.20, but most of that PA-F1 gain also appears on clean data; the extra gain due to drift appears only under variance shifts (+0.064 [0.020, 0.111] autoencoder, +0.093 [0.051, 0.135] static_z, +0.077 [0.023, 0.134] forecaster). It collapses Half-Space Trees (-0.225 [-0.349, -0.098] PA-F1).

## 5. Discussion and limitations (0.4 page)
Why a fixed baseline wins (hypothesis, not tested beyond the slow-EWMA comparison): the labeled anomalies are largely excursions from the training distribution. Limits: four datasets; window 16; one quantization scheme; fixed epochs; energy not measured; latency is Python/PyTorch on a laptop (relative, not MCU); MSL not profiled; drift is synthetic and starts mid-stream with unchanged labels; 27-entity drift subset; 12 of ~5,700 fits ran on Kaggle; dataset license checks pending; no significance tests yet.

## 6. Conclusion and recommendations (0.2 page)
Checklist for edge anomaly-detection evaluation: report AUC-PR and range-F1 next to (not only) PA-F1; label oracle thresholds; include a no-learning fixed-baseline score; report per-sample latency and size, not only accuracy; test calibration under drift, not only ranking.

## Figures and tables (budget: 4 figures, 3 tables)
| Item | Source file |
|---|---|
| Table 1 detectors and footprints | `profiling_summary.csv` |
| Fig 1 metric fragility | `figures/metric_fragility_tau.png` |
| Table 2 top-1 per metric | `results/metrics/rank_top1_by_metric.csv` |
| Table 3 accuracy by detector and dataset | `table_main_clean.csv` |
| Fig 2 Pareto | `figures/pareto_auc_vs_latency.png` |
| Fig 3-4 drift | `figures/synthetic_drift_*.png` |
| Appendix | tier ranking figure, loss check, adaptation payoff on clean data |

## Before writing (gaps)
1. ~~Read the CFP~~ done (6 pages incl. references, IEEE format, double-blind). Still to do: confirm the exact deadline/time and EDAS vs HotCRP; get the IEEE conference template.
2. ~~Bootstrap confidence intervals over entities~~ done for the clean-data comparisons (`src/analysis/bootstrap.py`) and the drift comparisons; drift/adaptation intervals are now done too (`src/analysis/bootstrap_drift.py`); still to do: a formal equivalence test if "ties" is kept (the +-0.02 margin used so far is an arbitrary, stated choice).
3. Add the Kaggle library versions to `docs/DECISIONS.md`; verify dataset licenses.
4. ~~Verify citations~~ done for the 10 in `references.bib` (Wu & Keogh volume/year, Hundman/Lavin pages, Montiel author list still TODO).
5. Optionally profile MSL, and test whether a no-learning score also matches on a detector trained with more epochs.

## If the page limit is shorter
Cut in this order: appendix material, Table 1, the loss-check paragraph, the clean-data adaptation payoff. Never cut: the metric-fragility result (RQ3), the oracle-vs-fixed threshold reporting, the static-baseline comparison.
