# Edge anomaly detection study

Code, experiment outputs and figures for the workshop paper *"Do Anomaly Detector Rankings Survive the Edge? Accuracy,
Footprint and Adaptation Under Drift"*. [AGENT_PLAN.md](AGENT_PLAN.md) is the source of truth for scope and rules;
[docs/DECISIONS.md](docs/DECISIONS.md) records every assumption, deviation and finding (read it before quoting a number).

Seven streaming detectors are compared on SMAP, MSL, SMD and NAB under size budgets, local latency/memory profiling,
three adaptation modes and synthetic drift, with three accuracy metrics (PA-F1, range-F1, AUC-PR) at fixed and oracle
thresholds. Energy is **not** measured (parameters, MACs and bytes are proxies).

## Setup

Python 3.11, Windows 11 development machine (CPU only; no GPU is used anywhere).

```
pip install -r requirements.txt
```

Library versions used locally are logged in `results/profiling/env.txt`. Two Windows quirks are already handled in the
code: `torch` is imported before scikit-learn/River (otherwise a DLL error), and the loaders/detectors build windows
lazily because the dev machine has little free RAM. If you see `MemoryError` or "paging file too small", close other
programs and use fewer workers/shards.

## Data (not in the repo; place next to `src/`)

| Dataset | Folder | Source | Notes |
|---|---|---|---|
| SMAP + MSL | `SMAP-MSL/` (`labeled_anomalies.csv`, `data/data/{train,test}/*.npy`) | NASA telemetry, Hundman et al. 2018 | per-channel; duplicate `P-2` row kept once |
| SMD | `SMD/ServerMachineDataset/{train,test,test_label}` | OmniAnomaly, Su et al. 2019 | 28 machines, 38 features |
| NAB | `NAB/` (`data/`, `labels/combined_windows.json`) | Numenta Anomaly Benchmark | 46 real-world series with labeled windows |

Licenses/versions are **not yet verified**: see the TODO fields in [docs/DATASETS.md](docs/DATASETS.md). Preprocessing
(common format, caching to `data/processed/`) happens automatically on first load. Split protocols are in
`docs/DECISIONS.md` (SMAP/MSL/SMD: the datasets' own train/test; NAB: first 15% of the series up to the first labeled window).

## Repository layout

```
configs/    budgets.yaml (size tiers), grid.yaml (experiment grid), metrics.yaml (fixed-threshold rule)
src/data/       loaders + common format + cache        src/adapt/   adaptation modes
src/detectors/  7 detectors, shared base class         src/drift/   SYNTHETIC drift injection
src/metrics/    PA-F1, range-F1, AUC-PR, thresholds, compute (scores -> metrics.csv)
src/runner/     grid runner (checkpointing, sharding)  src/profiling/  local latency/memory profiling
src/analysis/   tables + figures (+ loss check, profiling report)
kaggle/         job script, todo list and instructions for the part that ran on Kaggle
results/        scores/ (one .npz per run), metrics/ (csv tables), profiling/
figures/  docs/  tests/  logs/  paper/ (main.tex, references.bib, generated figs/ tables/ numbers.tex)
```

Detectors: `ewma`, `ewma_slow` (alpha 0.001), `static_z` (no-learning fixed-baseline energy score), `hst` (River Half-Space
Trees), `window_iforest`, and two learned, int8-quantized models with size tiers `micro` (6 KB), `tiny` (16 KB), `large`
(128 KB): `quant_ae` (autoencoder) and `tiny_seq` (1D-conv forecaster). Adaptation modes: `none`, `periodic_refit`,
`adaptive_threshold`.

## Running each stage

| Stage | Command | Where it ran | Approx. time |
|---|---|---|---|
| Tests | `python -m pytest` | local | 1 min |
| Score files, clean data (all detectors, all tiers) | `python -m src.runner --config configs/grid.yaml` (prints the plan; add `--yes` to run) | local, except 12 SMD `tiny_seq` large-tier fits that ran on **Kaggle** | hours (see below) |
| Score files, SYNTHETIC drift | `python -m src.runner --drift synthetic --tiers tiny --entity-stride 6 --yes` | local | about 1.5-3 h, 2 workers |
| Metrics from saved scores | `python -m src.metrics.compute --workers 3` | local | about 12 min for 35.7k runs |
| Tables + figures (+ entity-bootstrap confidence intervals) | `python -m src.analysis` | local | 1-2 min |
| Latency/memory profiling | `python -m src.profiling.profile --repeats 3` | **local only** (never Kaggle) | about 30 min, keep the machine idle |
| Training-loss sanity check | `python -m src.analysis.loss_check` | local | about 20 min |
| Paper figures, tables and every number in the text | `python -m src.analysis.paper_assets` (writes `paper/figs`, `paper/tables`, `paper/numbers.tex`) | local | seconds |
| Compile the paper (IEEE conference class, MiKTeX) | in `paper/`: `pdflatex main`, `bibtex main`, `pdflatex main` twice | local | seconds |

Runner options: `--datasets`, `--detectors`, `--tiers`, `--drift clean|synthetic|all`, `--entity-stride N`,
`--limit-entities N` (smoke test), `--shard i/n` (run n processes in parallel; with the largest models use at most 2 on a
16 GB machine), `--exclude dataset:detector:tier`, `--only-file`. It never overwrites finished runs: re-running resumes.
It prints the planned grid first and only runs with `--yes`.

One scores file is written per `(dataset, entity, detector, budget_tier, adapt, drift, seed)`; each records the config,
seed and `git_commit` (`no-git` locally: there is no git repository here; the Kaggle files carry a hash set in that
environment, which is unverified). Metrics are computed from the saved scores only, so they can be recomputed without
rerunning a model.

### What ran on Kaggle

Only 12 of the roughly 5,700 model fits (5,115 clean + 558 drift): SMD x `tiny_seq` x `large` for machines 2-8, 3-1, 3-2, 3-3, 3-4, 3-7, 3-9, 3-10, 3-11
(36 score files). Instructions and the verified hand-back are in [kaggle/README.md](kaggle/README.md) and
`kaggle/returned/`. Everything else, including all profiling, ran on one local machine. Torch results are not
bit-identical across machines, so state this in the paper. The Kaggle library versions still have to be added to
`docs/DECISIONS.md`.

## Outputs

- `results/scores/*.npz`: raw anomaly scores, labels, train-split scores and run metadata. (`results/scores_superseded/`
  holds runs from a discarded tier definition; they are excluded from all analysis.)
- `results/metrics/metrics.csv`: per-run AUC-PR, PA-F1 and range-F1 at fixed and oracle thresholds (oracle thresholds use
  test labels and are always labeled oracle). Derived tables: `table_main_clean.csv`, `rank_correlation_metrics.csv`,
  `rank_top1_by_metric.csv`, `rank_by_tier.csv`, `adaptation_payoff_clean.csv`, `synthetic_drift_*.csv`,
  `pareto_accuracy_footprint.csv`, `bootstrap_{differences,tau,top1}.csv` and `bootstrap_drift_{degradation,payoff,rank}.csv` (95% intervals from resampling entities), `loss_check.csv`.
- `results/profiling/`: `profiling.csv` (every repeat), `profiling_summary.csv`, `env.txt` (CPU, OS, versions, protocol).
- `figures/`: metric-fragility heatmap, ranking by tier, Pareto (accuracy vs latency and vs bytes), adaptation payoff,
  SYNTHETIC drift degradation and payoff. All drift tables and figures carry `synthetic` in their names.

Aggregation rule: average over entities within a dataset (macro), then mean +- std over seeds. Deterministic detectors
(`ewma`, `ewma_slow`, `static_z`) have identical seeds.

## Reproducing the SDR paper (`paper/sdr/main.tex`)

*"Evaluate Before You Standardize: Evaluation Requirements for Anomaly Detection in 3GPP AI/ML Frameworks"* (SDR
workshop). The score files are not in the repository (they are large); everything below starts from them, and all
processed results the paper quotes are in `results/metrics/*.csv`. Run each command from the repository root.

| Paper item | Script | Output in `results/metrics/` |
|---|---|---|
| Score files (main datasets) | `python -m src.runner --config configs/grid.yaml --yes` | `results/scores/*.npz` |
| Score files (TelecomTS, E6) | `EDGE_AD_OUT_DIR=results/scores_telecomts python -m src.runner --datasets telecomts --drift clean --yes` (protocol in `docs/DECISIONS.md`) | `results/scores_telecomts/*.npz` |
| Per-run metrics | `python -m src.metrics.compute --workers 3` | `metrics.csv`, `metrics_telecomts*.csv` |
| E1: F1 variants, Kendall tau | `python -m src.analysis.f1_variants`, `python -m src.analysis.bootstrap_tau_sdr` | `f1_variants*.csv`, `bootstrap_tau_sdr.csv` |
| E1: VUS-PR subset | TSB-AD environment (`requirements-vus.txt`): `<venv>/python -m src.analysis.vus_pr --workers 1 --stride 3` | `vus_pr*.csv` |
| E2: readings of correct/total | `python -m src.analysis.standard_accuracy` (also `--seed`, `--q`), `python -m src.analysis.trivial_predictors` | `standard_accuracy*.csv`, `trivial_predictors.csv` |
| E3: no-learning baseline | `python -m src.analysis` (bootstrap), `python -m src.analysis.score_similarity` | `table_main_clean.csv`, `bootstrap_differences.csv`, `score_similarity*.csv` |
| E4: size caps, Fig. 2 | `python -m src.analysis`, `python -m src.profiling.profile --repeats 3` | `rank_by_tier.csv`, `pareto_accuracy_footprint.csv` |
| E5: drift, Fig. 3 | `python -m src.analysis.bootstrap_drift`, `python -m src.analysis.calibration_indicator`, `python -m src.analysis.ks_drift` | `bootstrap_drift_*.csv`, `calibration_indicator.csv`, `ks_drift.csv` |
| E6: TelecomTS random/supervised checks | `python -m src.analysis.telecomts_checks` | `telecomts_random_matched.csv`, `telecomts_supervised.csv` |
| E6: proposed metrics vs random and trivial predictors, Table II | TSB-AD environment: `<venv>/python -m src.analysis.telecomts_metrics` | `telecomts_metrics*.csv` |
| Range-F1 parameter sensitivity, best-of-N | `python -m src.analysis.range_f1_sensitivity` | `range_f1_sensitivity*.csv`, `best_of_n_inflation.csv` |
| Figures | `python paper/sdr/make_figures.py` | `paper/sdr/fig/*.pdf` |
| PDF | in `paper/sdr/`: `pdflatex main` twice (references are inline) | `paper/sdr/main.pdf` |

Range-F1 (`src/metrics/metrics.py`) follows Tatbul et al. 2018. The paper's default is no existence reward (alpha 0),
flat positional bias, cardinality factor 1; `range_f1(pred, y, alpha=, bias=, gamma=)` exposes the other settings.
Datasets must be downloaded separately: see [docs/DATASETS.md](docs/DATASETS.md).

**Licence:** the code and processed results are MIT-licensed ([LICENSE](LICENSE)); the datasets keep their own licences
(listed in `docs/DATASETS.md`) and are not redistributed here.

## Preliminary findings (details and caveats in docs/DECISIONS.md)

- Detector rankings change a lot between metrics (PA-F1 vs AUC-PR/range-F1) but not with the model-size cap or under
  synthetic drift.
- A no-learning fixed-baseline score (`static_z`) matches the learned detectors' AUC-PR on all four datasets while being
  about 9-12x faster per sample and 8x to over 3,000x smaller in bytes (depending on dataset and tier) than the learned models; it is the only Pareto-optimal detector on NAB and SMAP.
- Per-sample latency of the learned models is dominated by framework call overhead and barely depends on their size.
- Synthetic drift mostly breaks fixed-threshold calibration, not the ranking ability; adaptation gives little extra benefit.

## Known limitations

Energy is a proxy only; latencies are for this Python/PyTorch implementation on one laptop CPU (relative comparisons,
not microcontroller numbers); MSL was not profiled; the drift sweep uses a fixed every-6th-entity subset (27 entities)
and the `tiny` tier only; dataset licenses are unchecked; the `git_commit` field is not meaningful without a repo.
#   e v a l - r e q u i r e m e n t s - a n o m a l y - d e t e c t i o n 
 
 