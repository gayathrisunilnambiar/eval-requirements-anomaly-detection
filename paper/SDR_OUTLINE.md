# SDR Workshop outline (working draft, reframed from the MINDS paper)

**CFP rules (pasted by the author 2026-10-25; deadline still not given, confirm on the workshop page):**
- 4 to 6 pages including title, authors, abstract, figures, tables and references; COMSNETS formatting (check the website template); PDF; EDAS https://edas.info/N35228. Over/under size or wrong format = not reviewed.
- **Single-blind: author names and affiliations MUST be included** (the MINDS anonymization checklist does NOT apply here; the Kaggle-username scrub is still fine).
- Original work, not published or under review elsewhere. Archival: proceedings + IEEE Xplore. The MINDS deadline was missed, so there is no dual-submission conflict, but do not submit this to another venue at the same time.
- **Primary review criterion: awareness of ongoing/emerging issues in standards bodies.** The abstract, introduction and references must name the standard(s)/feature(s) analysed and give URLs to the standards documents or industry sources.
- Accepted contribution types that fit us: early-stage results linked to existing standards with potential as a future contribution to a WG/SG; opinion/position papers mixing technology and strategy.

## Working title
*Toward Standards-Grade Evaluation of Anomaly Detection for AI-Native Networks: Evidence from Edge Benchmarks*
(alt: *Evaluate Before You Standardize: Metric, Baseline and Drift Requirements for AI/ML Anomaly Detection at the Edge*)

## Thesis (one sentence)
If AI/ML anomaly detection is to be specified in network standards (analytics functions, RAN AI/ML, O-RAN xApps/rApps), the standards need evaluation rules, because current benchmark practice produces rankings that depend on the metric more than on the model, hide that a no-learning baseline matches learned detectors, and say nothing about footprint or drift.

## Topic mapping to the SDR call
- 2. Networks and Architectures: AI-RAN and intelligent resource management; native AI in radio access and core; autonomous and self-evolving networks; edge cloud and distributed computing.
- 1. Pre-standardization to Standardization: from R&D evidence to a standards contribution.
- 4. Policy and Regulations: standardisation experiences and best practices (evaluation methodology).
State plainly that the datasets are generic telemetry used as a proxy, not RAN data.

## Structure
1. **Introduction (0.5 p).** AI-native 6G puts learned detectors in standardized functions; interoperability and certification need comparable evaluation; contributions = (a) four evidence-based findings, (b) a requirements checklist, (c) a proposed path to a standards contribution.
2. **Standards context (0.7 p) - NEW.** Where evaluation rules would apply. Checked by web search on 2026-10-25 (secondary sources unless noted; fetch the primary document and confirm the version before citing):
   - **3GPP TR 37.817** (Rel-17 RAN3 study, "Study on enhancement for data collection for NR and EN-DC"): functional framework with inference in the RAN node and training in OAM; use cases network energy saving, load balancing, mobility optimization; algorithms explicitly out of scope. Sources: https://www.3gpp.org/technologies/ai-ml-nr and https://www.3gpp.org/news-events/3gpp-news/ai-ml-r3.
   - **3GPP Rel-18 work item NR_AIML_NGRAN** ("AI/ML for NG-RAN"): data-collection enhancements and signalling for those three use cases, based on TR 37.817 (initially non-split architecture; split architecture added later). Source: https://whatthespec.net/3gpp/wi/941010-nr-aiml-ngran (third-party; confirm against the 3GPP work plan/WID).
   - **3GPP TS 23.288** (5GS architecture enhancements for network data analytics, NWDAF): NWDAF split into AnLF and MTLF; Rel-19 adds model accuracy monitoring among other items. ETSI-hosted Rel-18 text: https://www.etsi.org/deliver/etsi_ts/123200_123299/123288/18.05.00_60/ts_123288v180500p.pdf. The Rel-19 text I found was a DRAFT; cite an approved version.
   - **3GPP Rel-19 direction:** a secondary overview (arXiv 2312.15174) lists Rel-19 NG-RAN AI/ML enhancements (split architecture, energy-cost prediction, etc.) and notes that LCM signalling sits mainly in the NR air-interface AI/ML item, not NG-RAN. UNCONFIRMED against 3GPP work item descriptions: do not claim a Rel-19 NG-RAN lifecycle item.
   - **O-RAN WG2 "AI/ML workflow description and requirements"**: model lifecycle (data preparation, training, deployment, inference, monitoring, retraining/termination) for the Non-RT RIC; a secondary source says no detailed interface specification exists for the lifecycle phases. Page: https://www.o-ran.org/technical-groups/wg2. Confirm the current version number from the O-RAN specifications page (not found).
   - ETSI ENI and ITU: NOT yet searched; verify or cut.
   Point: these define data collection, model lifecycle, monitoring and interfaces, and explicitly leave algorithm/detector quality out of scope (TR 37.817) or monitoring un-specified. That gap is where evaluation rules (our requirements) would plug in: model accuracy monitoring in NWDAF, performance monitoring in the O-RAN lifecycle, validation before deployment in OAM.
3. **Evidence (1.5 p).** Reuse from `OUTLINE.md` section 3-4, compressed to 3 results, each ending with the requirement it implies:
   - R1 Metric fragility (Fig 1, Table 2) -> require AUC-PR and range-F1 beside PA-F1; label oracle thresholds.
   - R2 Fixed no-learning baseline matches learned detectors (Table 3) -> require a no-learning baseline in every comparison.
   - R3 Footprint (Fig 2): size cap is not an accuracy lever; latency measured, not inferred -> require bytes, parameters and per-sample latency on a stated reference platform.
   - R4 Drift (Fig 3): breaks fixed-threshold calibration, not ranking -> require calibration-under-drift tests, labeled synthetic.
4. **Proposed evaluation profile (0.7 p) - the main contribution.** A short table: requirement, rationale, evidence, how it would be verified (conformance-test style), which body/venue it targets.
5. **Path to standards contribution (0.4 p).** Who (3GPP RAN/SA, O-RAN WG, ETSI ENI), what form (contribution/work-item input, technical report text), what is missing (RAN-specific data, MCU-class latency, energy), and a realistic roadmap. Do not overclaim any acceptance.
6. **Limitations (0.3 p).** Four generic datasets; no RAN data; window 16; one quantization scheme; laptop-CPU latency; energy not measured; drift synthetic; no standards body has endorsed this.
7. **Conclusion (0.1 p).**

## Work list (one week)
- [x] CFP rules obtained (see top). Still needed: the deadline and the COMSNETS template.
- [ ] Page budget: 4-6 pages, with names and affiliations (single-blind).
- [ ] Open the primary documents for each reference in section 2 (3GPP specs portal / ETSI PDF, O-RAN specs page) and record version/date/URL in `references.bib`. Remove any claim I cannot confirm. Abstract and intro must name the standards and give URLs.
- [ ] Search ETSI ENI and ITU-T (e.g. AI/ML-in-networks work) or drop them.
- [ ] Cut section 3 numbers down to the ones that carry each requirement; re-check every number against `docs/DECISIONS.md` and `results/metrics/` before quoting.
- [ ] Build the requirement table (section 4).
- [ ] Add author names/affiliations (single-blind). Check figure and PDF metadata anyway.
- [ ] Reuse existing figures; at most 3 figures + 2 tables.
- [ ] Final read for overclaiming; state null results as results.

## Risks
- Reviewer says evidence is not telecom: mitigated by positioning as a methodology position paper and by stating the proxy limitation upfront.
- Standards references wrong or stale: verify, or cut.
- Archival (IEEE Xplore): once accepted and published, the content counts as published; keep a longer journal version distinct.
- Primary criterion is standards awareness, and our evidence is not RAN-specific: section 2 and 5 must carry real standards content, not name-dropping.
