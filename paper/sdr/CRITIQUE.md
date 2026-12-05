# Review of the SDR draft and how it was addressed (2026-10-25)

Source: an external review supplied by the author. Status as of the current `main.tex` (6 pages, the maximum).

| # | Review point | Status | Where / how |
|---|---|---|---|
| 1 | "Doing nothing wins" is a strawman (accuracy paradox); the standard defines accuracy per Analytics ID and no definition exists for Abnormal behaviour | **Addressed** | F1 reframed as illustration of the ambiguity; paradox named; text states nobody computes it this way and that no definition exists |
| 2 | "Ranking reverses" overstated; tau over 7 detectors without CIs; SMAP/SMD CIs; near-duplicate size variants | **Addressed** | Entity-bootstrap CIs (`src/analysis/bootstrap_tau_sdr.py`); F2 re-done on 7 configs; language now "negatively correlated, weakly on some datasets"; abstract softened. F1 CI excludes zero only on MSL (stated) |
| 3 | Table II event-level denominator and "Best" selection undefined | **Addressed** | Denominator defined (TP/(TP+FN+FP_seg)); "Best" explained as after-the-fact upper envelope |
| 4 | No telecom data | **Partly addressed** | F6 adds a small real-5G check on TelecomTS (3 jammer series, one testbed): no detector beats chance, yet point-adjusted F1 reaches 0.66, and never-alarm again wins on point accuracy. Supports the ambiguity argument, supports no ranking claim; TELCO still not obtained |
| 5a | Latency ratio is PyTorch overhead | **Addressed** | Latency no longer evidence; R3 rests on bytes/MACs; caveat in F3 and Fig. 2 |
| 5b | AE is undertrained (Spearman 0.998) | **Addressed** | Reported in F3; claim limited to this training budget |
| 5c | SMAP/MSL/NAB label issues | **Addressed** (caveat) | Cited Wu & Keogh in F3 |
| 5d | 6-128 KB caps not what NWDAF/RAN deploy | **Addressed** | F4: "our caps, not values set by any standard" |
| 5e | "Statistically indistinguishable" is not equivalence | **Addressed** | Equivalence within +-0.02 (CI inside margin): MSL, SMAP, pooled yes; SMD CI [-0.024,+0.022] marginally outside; NAB static_z better |
| 6 | F5 expected; AUC-PR result needs explanation; R4 has no metric | **Addressed** | Explanation added; R4 now the label-free alarm-rate shift, measured (`src/analysis/calibration_indicator.py`) |
| 7 | R1-R5 not concrete; need draft CR text | **Addressed** | Draft text for TS 23.288 cl. 5C.1 and TS 28.105 `ModelPerformance`; states R2-R5 are generic apart from definitions |
| 8 | Rel-20/6G | **Partly** | One cited statement (Lin 2025: Rel-20 "sets the stage for 6G"); Rel-20 AI/ML item scopes **not verified** |
| 9 | TSDSI / Bharat 6G angle | **Addressed** | TSDSI July 2026 overview read: AI/ML study reports exist, none on evaluation in that list; proposed TSDSI study report |
| 10 | SA5 TS 28.105 / 28.104 | **Addressed, changed the paper** | TS 28.105 V19.6.0 read: `ModelPerformance` with free-text `performanceMetric`; routing now SA2 + SA5; TS 28.104 has no accuracy definition |
| 11 | Table I relies on third-party mirrors | **Mostly addressed** | TS 23.288, 28.105, TR 23.700-91, TR 37.817 read from primary sources. O-RAN WG2, ITU-T Y.3173, ETSI GR ENI 010 still secondary (marked) |
| 12 | Check "V19.8.0, Oct 2026" | **Verified** | ETSI PDF header reads "V19.8.0 (2026-10)"; TS 28.105 header "V19.6.0 (2026-08)" |
| 13 | Tighten the abstract | **Partly** | Rewritten and shorter, still carries several results |

## Remaining risks
1. Telecom evidence is one small check (3 series, one testbed, detectors at chance): the argument is mostly structural; reviewers from industry may still object.
2. O-RAN/ITU/ETSI rows unverified against primary documents.
3. VUS-PR on a one-in-three entity subset only; F1 tau CIs include zero on three datasets (honestly stated).
4. Rel-20 content not verified.
5. Author names and affiliation are placeholders; template is plain IEEEtran.


# Second review (2026-10-25) and how it was addressed

| Point | Status | Note |
|---|---|---|
| Lead with TS 28.105 free-text `performanceMetric`; make F2 the evidence | **Done** | Abstract and intro now open with it; new F1 shows PA-F1 ranks opposite to point-wise and range F1 (tau -0.14 to -0.81); point and range F1 agree |
| F6 should pick one job; drop "F3 uninformative" | **Done** | F6 now makes only the methodological point |
| "Assumed equivalent" training data | **Done (evidence, not assumption)** | The two scenarios' description files are identical except for the jammer line; plus a sensitivity run with Zone B and Zone C training. Result: near-chance AUC-PR in all, but the PA-F1 extreme (0.66) is the most favourable of three training choices; paper says 0.3-0.66 |
| Draft text: FP_seg undefined for chained alarms; name the metric; registry | **Done** | Alarm segment = maximal run; "event-level overlap accuracy"; SA5 informative-annex registry |
| R4 operating definition | **Done, with an honest negative** | Defined per-model against clean reference. Measured: only 3-33% of drifted runs flagged at 5% false alarms (real anomalies also move the alarm rate); a fixed 0.10 flags 7-30% of clean runs. Paper says so |
| India/TSDSI paragraph | **Done** | TSDSI study-report route; Indigenous 5G Test Bed (verified: 8 institutions incl. IIT Madras, CEWiT). Operator names (Jio/Airtel/BSNL) and the workshop moderator were not used: unverified |
| KI #17 "open since 2020" vs later studies | **Corrected and strengthened** | TR 23.700-81 V18.0.0 KI#1 (2022) says accuracy must be "meaningful, consistent, and comparable"; its conclusion defers ground truth/prediction per Analytics ID; Table I and intro now say raised in 2020 and 2022 |
| Quote solution #52 | **Done (summary)** | "adds accuracy values and per-subset requirements" |
| O-RAN WG2 primary source | **Not done** | Document number/version not found; row still marked unverified |
| TS 28.104 | **Done** | Checked: confidence indicators (confidenceScore/Degree), no accuracy definition |
| Rel-19/Rel-20 WIDs | **Partly** | SA5 Rel-20 "AI/ML management phase 3" mentioned from a third-party page; not checked for metric definitions; SA2 items not checked |
| Spearman beside Kendall; wide CIs with 7 items | **Done** | Added; one-sentence acknowledgement |
| Name the equivalence test | **Done** | CI inside +-0.02 (implies TOST at 2.5%) |
| Abstract too long / six findings | **Done** | Shortened; F3/F4 dropped from abstract |
| Fig. 1 caption | **Done** | "more negative means the rankings disagree more" |
| Anonymization / HF link | **No change needed** | The venue is single-blind (names required); the link is the public dataset page |
| "arXiv:2603 invalid" | **Review is wrong** | arXiv IDs are YYMM.NNNNN: 2603 = March 2026 (also 2603.09675, 2603.06131 appear in searches) |

Remaining risks: O-RAN row unverified; Rel-20 scope unchecked; TELCO not obtained; author placeholders.


# Third review (2026-10-25)

| Point | Status | Note |
|---|---|---|
| Draft text gameable by an always-alarm predictor | **Confirmed and fixed** | Event accuracy gives always-alarm 1.000 on all four datasets; draft text now uses range-based F1 (precision-aware), matching tolerance, ground-truth source/delay, and never-/always-alarm/no-learning references (R2). Table II shows the 1.000 |
| Where ground truth comes from; matching tolerance | **Addressed in the draft text** | One sentence on delayed and sparse ground truth (NOTE 1 on feedback); tolerance stated in the report |
| Abstract overclaims F6; add random matched-rate baseline; supervised check | **Done; result changed the framing** | Random alarms at the same rate score as high or higher than every detector (21/21). A supervised classifier on the 16 channels is also at chance (0.18-0.21 vs 0.19-0.20), so F6 (now E6) tests the metric on an undetectable signal, and says so |
| Misattributed quote in abstract | **Fixed** | The phrase is from TR 23.700-81 only |
| "Opposite" overstates; check range-F1 not collapsing to point-wise | **Fixed and checked** | "Inversely or not at all correlated" (SMAP tau -0.14). Range-F1 vs point-F1: differ by >0.02 in 38% of runs; run-level correlation 0.76 |
| Rel-20 SA5 study / TS 28.105 Rel-20 | **Checked, gap holds** | TS 28.105 V20.0.0 (2026-09): performanceMetric still a string; TR 28.882 V20.0.0 (2026-06): no accuracy/F1 definition |
| R4 weak evidence | **Reframed** | KS on scores also weak (6-32%); R4 is now a pre-deployment stress test; runtime monitoring open |
| Table I row 5: read ITU-T Y.3173 and ENI 010 | **Done** | ENI 010 uses accuracy thresholds without a computation; Y.3173: none found |
| Testbed reference: use primary page | **Not done** | Primary DoT/TEC/testbed page could not be retrieved; cites Shaastra + Telecom Review Asia and says "reported" |
| Remove "first application" | **Done** | |
| Rename findings to avoid F1 clash | **Done** | E1-E6 |
| Dataset licences | **Done (one gap)** | SMD MIT, NAB MIT-style, TelecomTS MIT; SMAP/MSL no licence file in our copy |
| SDR page limit and deadline on EDAS | **Not checkable here** | Author-supplied: 4-6 pages, 30 Oct 2026; paper is exactly 6 pages (page 6 full) |

Update after final edits: O-RAN row cut (O-RAN WG2 report stated as not reviewed), testbed claim softened to "could in principle host" with a single magazine reference, template confirmed by the author. Remaining risks: SMAP/MSL licence; TELCO not obtained; author placeholders; page 6 is full, so any addition needs a cut.


# Fourth review: SDR reviews 1-3 (accept / weak accept / accept), camera-ready (2026-12-03)

Constraints chosen by the author: stay at 6 pages, narrow O-RAN rather than strengthen it, paper edits plus a public
code/results release (no response letter).

| Rev. | Point | Status | Where / how |
|---|---|---|---|
| R2 | Validate the proposed fix (range-F1) on TelecomTS vs random and trivial baselines; add VUS-PR, affiliation | **Done; changed the recommendation** | New `src/analysis/telecomts_metrics.py`; Table II now has VUS-PR, PA-F1, range-F1, affiliation F1 (detector / same-rate random) plus random-score and always-alarm rows; PATE in text. Range-F1 and PATE remove the PA-F1 illusion (detectors ~0, level with random) but always-alarm wins range-F1 (0.318), PATE (0.348) and affiliation (0.684). VUS-PR of random scores 0.58 > every detector. Conclusion: no single metric suffices -> declared profile + margin over strongest trivial reference |
| R2 | Justify range-F1 vs VUS-PR, affiliation, PATE; declared profile vs one metric; Tatbul parameters | **Done** | Sec. VI "Why a declared profile"; R1 now "declare metric + all parameters (default range-F1, alpha=0) + threshold-free metric with chance level"; new `range_f1_sensitivity.py`: bias/cardinality keep ranking (tau 0.62-1.00), existence reward alpha=0.5 moves it (tau -0.33..+0.71). Parameters stated in Sec. IV and Table II caption |
| R2 | Metric gaming, best-of-N / seed inflation | **Done** | Best-of-3 seeds: <= 0.006 AUC-PR, 0.016 PA-F1 (0.014/0.023 per entity), in Sec. VI; R5 now "report all seeds, not the best"; draft text requires all runs |
| R2 | Map prediction unit to TS 23.288 Analytics ID / target / period / Exception Level | **Done** | E2 opens with a mapping verified against TS 23.288 V19.8.0 cl. 6.7.5.1/6.7.5.3 (threshold per Exception ID; notification "when the level ... trespasses above or below the threshold" = alarm-segment boundary); event reading labelled as constructed |
| R2 | Strengthen or narrow O-RAN | **Narrowed** | Title "...in 3GPP AI/ML Frameworks"; abstract, keywords, pdfinfo without O-RAN; intro, route and limitations say O-RAN was not reviewed and give pointers only |
| R2 | Untraceable "up to 0.66" | **Fixed** | Abstract/E6/conclusion: mean 0.48 (0.33-0.67 per series), from telecomts_metrics_summary.csv. The old "0.35-0.66" range was itself slightly off (min is 0.327) |
| R2 | Layout defects, dense tables | **Partly** | Merged bibitems split; Tables II/III (old numbering) folded into text; requirements table re-balanced. Table II is dense (resizebox) |
| R2 | Release scripts and processed results | **Published** | README "Reproducing the SDR paper" table, requirements-vus.txt, .gitignore, MIT LICENSE, DATASETS.md sources/licences; paper links https://github.com/gayathrisunilnambiar/eval-requirements-anomaly-detection in the conclusion (two redundant limitation phrases cut to stay at 6 pages) |
| R1 | Comparison with AI evaluation frameworks from other domains | **Done** | Related work "Other domains": ISO/IEC TS 4213, model cards, MLPerf Tiny |
| R1 | Limited novelty / narrow validation | **Acknowledged** | Position-paper framing kept; limitations unchanged in substance |
| R3 | Intro paragraph for Sec. IV; explicit E1-E6 -> R1-R5 structure; reference Tables I and V | **Done** | Sec. IV opening paragraph; Sec. V opening sentence pointing to the requirements table; Table I referenced in Sec. III, IV and VII; requirements table referenced in Sec. V and VI |

Space: abstract and E2/E6/Sec. VI grew; recovered by folding two tables into text, trimming Table I cells, intro
version details, E1 Spearman values, E3 latency, E5 refit/monitor detail, India paragraph, limitations, and redundant
bibliography URLs. Final: 6 pages, no overfull boxes.

Remaining risks: the new finding that always-alarm beats every detector on range-F1 for MSL/SMAP/NAB at the fixed
threshold (E2) is a stronger statement than before - double-check that you are comfortable with it; PATE buffers (10 steps) are our choice; SMAP/MSL licence still unconfirmed.


# Fifth pass: self-review of the camera-ready (2026-12-05)

| Point | Status | Where / how |
|---|---|---|
| TS 23.288 mapping has no worked example | **Done** | E2: hypothetical "Suspicion of DDoS attack" subscription, any UE, one day in 1-min slots, alarm 10:02-10:09 vs attack 10:05-10:20: point 0.990, point-adjusted 0.998, event 1.000, range-F1 0.36 (P 4/7, R 4/15). Values computed with src/metrics/metrics.py |
| gamma=1/x claim pointed to E2, which has no gamma=1/x numbers | **Fixed** | E6 now gives always-alarm 0.17 (MSL) and 0.18 (SMAP) vs at most 0.07 and 0.11 for detectors (range_f1_sensitivity.csv + always-alarm check) |
| Tatbul sensitivity only in prose | **Fixed** | Footnote in Sec. VI with per-dataset tau ranges and the CSV name |
| PATE numbers not in Table II | **Fixed** | PATE-F1 column (detector / random) and always-alarm 0.348; all 76 Table II numbers checked against telecomts_metrics_summary.csv |
| Density (R3) | **Partly** | E2 tau intervals condensed (Fig. 1 shows them); some secondary numbers dropped in E3-E5. The paper remains dense at 6 pages |
| Layout defects | **Checked** | All 6 pages rendered and inspected: no overfull boxes, floats at column/page tops, footnote and references fit. Table II font raised from 6.65 pt to 7.2 pt (shorter row labels); still below the ~8 pt of other tables |

Space: Fig. 2 regenerated at 2.0 in height with a one-row legend (same data); Sec. VI-IX and E3-E5 trimmed.
