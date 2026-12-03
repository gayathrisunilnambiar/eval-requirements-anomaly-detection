# eval-requirements-anomaly-detection

Code, processed results and paper sources for two related workshop papers on evaluating streaming anomaly detectors:

- **SDR workshop paper (camera-ready):** *"Evaluate Before You Standardize: Evaluation Requirements for Anomaly
  Detection in 3GPP AI/ML Frameworks"* ([paper/sdr/main.pdf](paper/sdr/main.pdf)). It shows that the open metric
  definitions in 3GPP TS 28.105 and TS 23.288 change which detector looks best. It proposes a declared evaluation
  profile, reported as a margin over trivial reference predictors, plus draft clarifying text for 3GPP.
- **Edge study:** *"Do Anomaly Detector Rankings Survive the Edge? Accuracy, Footprint and Adaptation Under Drift"*
  ([paper/main.tex](paper/main.tex)). It compares seven streaming detectors under size budgets, latency/memory
  profiling, adaptation modes and synthetic drift.

[docs/DECISIONS.md](docs/DECISIONS.md) records every assumption, deviation and finding: read it before quoting a
number. [AGENT_PLAN.md](AGENT_PLAN.md) records the original scope and rules of the study. Review rounds for the SDR paper
and how each point was addressed are in [paper/sdr/CRITIQUE.md](paper/sdr/CRITIQUE.md).

## Setup

Python 3.11; developed on Windows 11, CPU only (no GPU is used anywhere).

```
pip install -r requirements.txt
```

A few scripts need the TSB-AD reference implementation (VUS-PR, affiliation F1) and PATE. Install these in a
**separate** environment, as described in [requirements-vus.txt](requirements-vus.txt).

Library versions used locally are logged in `results/profiling/env.txt`. Two Windows quirks are handled in the code:
`torch` is imported before scikit-learn/River (otherwise a DLL error), and loaders/detectors build windows lazily
because the development machine had little free RAM. If you see `MemoryError` or "paging file too small", use fewer
workers or shards.

## Data (not in the repository)

Download each dataset and place it next to `src/`. Sources and licences are in [docs/DATASETS.md](docs/DATASETS.md).

| Dataset | Folder | Source | Notes |
|---|---|---|---|
| SMAP + MSL | `SMAP-MSL/` (`labeled_anomalies.csv`, `data/data/{train,test}/*.npy`) | NASA telemetry, Hundman et al. 2018 | per channel; duplicate `P-2` row kept once |
| SMD | `SMD/ServerMachineDataset/{train,test,test_label}` | OmniAnomaly, Su et al. 2019 | 28 machines, 38 features |
| NAB | `NAB/` (`data/`, `labels/combined_windows.json`) | Numenta Anomaly Benchmark | 46 real-world series with labelled windows |
| TelecomTS | `data/telecomts/` (`raw/metrics.csv` per scenario) | Feng et al., ICML 2026 (Hugging Face) | 5G testbed KPIs with jamming labels; used in the SDR paper |

Preprocessing (common format, caching to `data/processed/`) happens automatically on first load. Split protocols are in
`docs/DECISIONS.md`: SMAP/MSL/SMD use the datasets' own train/test split; NAB uses the first 15% of each series, up to
the first labelled window; TelecomTS trains on the jammer-free scenario of the same application.

## Repository layout

```
configs/        budgets.yaml (size tiers), grid.yaml (experiment grid), metrics.yaml (fixed-threshold rule)
src/data/       loaders, common format, cache           src/adapt/      adaptation modes
src/detectors/  7 detectors, shared base class          src/drift/      synthetic drift injection
src/metrics/    PA-F1, range-F1, AUC-PR, thresholds; compute (scores -> metrics.csv)
src/runner/     grid runner (checkpointing, sharding)   src/profiling/  local latency/memory profiling
src/analysis/   tables, figures and the checks behind both papers
kaggle/         job script and instructions for the part that ran on Kaggle
results/        metrics/ (csv tables), profiling/; score files (*.npz) are not committed
figures/        edge-study figures
paper/          edge-study paper (main.tex, references.bib, generated figs/, tables/, numbers.tex)
paper/sdr/      SDR paper (main.tex, main.pdf, figure script, review log)
docs/  tests/
```

Detectors: `ewma`, `ewma_slow` (alpha 0.001), `static_z` (no-learning fixed-baseline energy score), `hst` (River
Half-Space Trees), `window_iforest`, and two learned, int8-quantized models with size tiers `micro` (6 KB), `tiny`
(16 KB) and `large` (128 KB): `quant_ae` (autoencoder) and `tiny_seq` (1D-conv forecaster). Adaptation modes: `none`,
`periodic_refit`, `adaptive_threshold`.

## Running each stage

Run every command from the repository root.

| Stage | Command | Approx. time |
|---|---|---|
| Tests | `python -m pytest` | 1-2 min |
| Score files, clean data (all detectors, all tiers) | `python -m src.runner --config configs/grid.yaml` (prints the plan; add `--yes` to run) | hours |
| Score files, synthetic drift | `python -m src.runner --drift synthetic --tiers tiny --entity-stride 6 --yes` | 1.5-3 h, 2 workers |
| Metrics from saved scores | `python -m src.metrics.compute --workers 3` | about 12 min for 35.7k runs |
| Tables + figures (+ entity-bootstrap confidence intervals) | `python -m src.analysis` | 1-2 min |
| Latency/memory profiling | `python -m src.profiling.profile --repeats 3` | about 30 min, machine idle |
| Training-loss sanity check | `python -m src.analysis.loss_check` | about 20 min |

Runner options: `--datasets`, `--detectors`, `--tiers`, `--drift clean|synthetic|all`, `--entity-stride N`,
`--limit-entities N` (smoke test), `--shard i/n` (run n processes in parallel; with the largest models use at most 2 on
a 16 GB machine), `--exclude dataset:detector:tier`, `--only-file`. Set `EDGE_AD_OUT_DIR` to write score files to
another folder. The runner never overwrites finished runs, so re-running resumes. It prints the planned grid first and
only runs with `--yes`.

One score file is written per `(dataset, entity, detector, budget_tier, adapt, drift, seed)`. Each file records the
config, the seed and a `git_commit` field. That field reads `no-git` for all runs in this study, because the
experiments ran before the code was under version control. Metrics are computed from the saved scores only, so they can
be recomputed without rerunning a model.

**Kaggle:** 12 of the roughly 5,700 model fits (SMD × `tiny_seq` × `large`, 36 score files) ran on Kaggle; everything
else, including all profiling, ran on one local machine. Torch results are not bit-identical across machines.
Instructions are in [kaggle/README.md](kaggle/README.md).

## Reproducing the SDR paper (`paper/sdr/`)

The score files are not in the repository (they are large); every step below except the first two starts from them,
and all processed results the paper quotes are in `results/metrics/*.csv`.

| Paper item | Script | Output in `results/metrics/` |
|---|---|---|
| Score files (main datasets) | `python -m src.runner --config configs/grid.yaml --yes` | `results/scores/*.npz` |
| Score files (TelecomTS, E6) | `EDGE_AD_OUT_DIR=results/scores_telecomts python -m src.runner --datasets telecomts --drift clean --yes` | `results/scores_telecomts/*.npz` |
| Per-run metrics | `python -m src.metrics.compute --workers 3` | `metrics.csv`, `metrics_telecomts*.csv` |
| E1: F1 variants, Kendall tau, Fig. 1 | `python -m src.analysis.f1_variants`, `python -m src.analysis.bootstrap_tau_sdr` | `f1_variants*.csv`, `bootstrap_tau_sdr.csv` |
| E1: VUS-PR subset | TSB-AD environment: `<venv>/python -m src.analysis.vus_pr --workers 1 --stride 3` | `vus_pr*.csv` |
| E2: readings of correct/total | `python -m src.analysis.standard_accuracy` (also `--seed`, `--q`), `python -m src.analysis.trivial_predictors` | `standard_accuracy*.csv`, `trivial_predictors.csv` |
| E3: no-learning baseline | `python -m src.analysis`, `python -m src.analysis.score_similarity` | `table_main_clean.csv`, `bootstrap_differences.csv`, `score_similarity*.csv` |
| E4: size caps, Fig. 2 | `python -m src.analysis`, `python -m src.profiling.profile --repeats 3` | `rank_by_tier.csv`, `pareto_accuracy_footprint.csv` |
| E5: drift, Fig. 3 | `python -m src.analysis.bootstrap_drift`, `python -m src.analysis.calibration_indicator`, `python -m src.analysis.ks_drift` | `bootstrap_drift_*.csv`, `calibration_indicator.csv`, `ks_drift.csv` |
| E6: TelecomTS random and supervised checks | `python -m src.analysis.telecomts_checks` | `telecomts_random_matched.csv`, `telecomts_supervised.csv` |
| E6: metrics vs random and trivial predictors, Table II | TSB-AD environment: `<venv>/python -m src.analysis.telecomts_metrics` | `telecomts_metrics*.csv` |
| Range-F1 parameter sensitivity, best-of-N (Sec. VI) | `python -m src.analysis.range_f1_sensitivity` | `range_f1_sensitivity*.csv`, `best_of_n_inflation.csv` |
| Figures | `python paper/sdr/make_figures.py` | `paper/sdr/fig/*.pdf` |
| PDF | in `paper/sdr/`: `pdflatex main` twice (references are inline) | `paper/sdr/main.pdf` |

Range-F1 (`src/metrics/metrics.py`) follows Tatbul et al. 2018. The default, used throughout both papers, has no
existence reward (alpha 0), flat positional bias and cardinality factor 1. `range_f1(pred, y, alpha=, bias=, gamma=)`
exposes the other settings.

## Reproducing the edge-study paper (`paper/`)

| Step | Command |
|---|---|
| Figures, tables and every number in the text | `python -m src.analysis.paper_assets` (writes `paper/figs`, `paper/tables`, `paper/numbers.tex`) |
| Compile (IEEE conference class, MiKTeX) | in `paper/`: `pdflatex main`, `bibtex main`, `pdflatex main` twice |

## Outputs

- `results/scores/*.npz` (not committed): raw anomaly scores, labels, train-split scores and run metadata.
- `results/metrics/metrics.csv`: per-run AUC-PR, PA-F1 and range-F1 at fixed and oracle thresholds. Oracle thresholds
  use test labels and are always labelled oracle. Derived tables include `table_main_clean.csv`,
  `rank_correlation_metrics.csv`, `rank_top1_by_metric.csv`, `rank_by_tier.csv`, `adaptation_payoff_clean.csv`,
  `synthetic_drift_*.csv` and `pareto_accuracy_footprint.csv`. They also include
  `bootstrap_{differences,tau,top1}.csv` and `bootstrap_drift_{degradation,payoff,rank}.csv`, which give 95% intervals
  from resampling entities, and `loss_check.csv`.
- `results/profiling/`: `profiling.csv` (every repeat), `profiling_summary.csv`, `env.txt` (CPU, OS, versions, protocol).
- `figures/`: metric-fragility heatmap, ranking by tier, Pareto (accuracy vs latency and vs bytes), adaptation payoff,
  and synthetic drift degradation and payoff. All drift tables and figures carry `synthetic` in their names.

Aggregation rule: average over entities within a dataset (macro), then mean ± std over seeds. Deterministic detectors
(`ewma`, `ewma_slow`, `static_z`) give identical results across seeds.

## Main findings (details and caveats in docs/DECISIONS.md)

- Detector rankings change a lot between metrics (point-adjusted F1 vs AUC-PR or range-F1), but not with the model-size
  cap or under synthetic drift.
- No single binary metric is safe against trivial predictors. PA-F1 is matched by random alarms at the same rate, and
  range-F1, PATE and affiliation F1 can be won by an always-alarm predictor. Results should therefore be reported as a
  margin over trivial references (SDR paper, E2 and E6).
- A no-learning fixed-baseline score (`static_z`) matches the learned detectors' AUC-PR on all four main datasets with
  far fewer bytes and MACs. It is the only Pareto-optimal detector on NAB and SMAP.
- Per-sample latency of the learned models is dominated by framework call overhead and barely depends on their size.
- Synthetic drift mostly breaks fixed-threshold calibration, not ranking ability; adaptation adds little.

## Known limitations

- Energy is not measured; parameters, MACs and bytes are used as proxies.
- Latencies are for this Python/PyTorch implementation on one laptop CPU core: use them for relative comparisons, not
  as microcontroller numbers. MSL was not profiled.
- The drift sweep uses a fixed every-6th-entity subset (27 entities) and the `tiny` tier only.
- The telecom evidence is one small TelecomTS check, on which no detector, not even a supervised classifier, beats
  chance.
- No licence file was found for SMAP/MSL.

## Licence

The code and processed results are MIT-licensed ([LICENSE](LICENSE)). The datasets keep their own licences (listed in
[docs/DATASETS.md](docs/DATASETS.md)) and are not redistributed here.
