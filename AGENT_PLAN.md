# AGENT_PLAN.md — Edge Anomaly Detection Study (MINDS @ COMSNETS 2027)

Read this file fully before writing any code. Follow it as the source of truth. If something here conflicts with a request in chat, ask before deviating.

## 1. Goal

Produce all code, experiment outputs, and figures for a short workshop paper.

**Working title:** *Do Anomaly Detector Rankings Survive the Edge? Accuracy, Footprint and Adaptation Under Drift*

**Central claim to test (not assume):** Detector rankings change once resource budgets and drift are imposed, so accuracy-only leaderboards mislead for edge deployment. If rankings turn out stable, report that as a negative result. Both outcomes are acceptable; overclaiming is not.

**Research questions**
1. RQ1: Does the accuracy ranking of streaming detectors change under fixed memory and latency budgets?
2. RQ2: Does online adaptation (periodic refit, adaptive threshold) pay for its cost, or just add footprint?
3. RQ3: Which accuracy metrics are fragile? Do conclusions flip between point-adjusted F1, range-based F1 and AUC-PR?

**Internal deadline: 13 Oct 2026** (official deadline 16 Oct; the gap is buffer, do not use it for planned work).

## 2. Hard rules

- Fix and log all random seeds. Every result file must record dataset, detector, config, seed, git commit.
- Never tune on test data. Thresholds are either (a) a fixed rule set before seeing test labels, or (b) an oracle best-F1 threshold clearly labeled as oracle. Report both.
- Do not report real energy numbers. Energy is a proxy only (parameters, MACs, memory). Say so in outputs.
- Latency and memory profiling happens **locally only**, never on Kaggle (shared, variable hardware).
- Synthetic drift must be labeled synthetic in every table, plot, and filename.
- Report negative and null results as they are. Do not drop configs that look bad.
- Keep code simple and reproducible. No frameworks beyond those listed unless approved.
- Do not download or use datasets outside Section 3 without asking.

## 3. Datasets

Core (required):
| Dataset | Notes |
|---|---|
| SMAP + MSL (NASA telemetry) | Per-channel models. Known label-quality issues; feeds RQ3. |
| SMD (Server Machine Dataset) | 28 machines, multivariate. Server metrics, not physical sensors; frame as "streaming telemetry". |
| NAB (Numenta) | Window-based labels, streaming-native. Rewards early detection. Use sensor-style series. |

Optional: N-CMAPSS, only if it is running by Oct 10 (existing preprocessing pipeline from a prior project). Drop it first if time slips.

Preprocess once to a common format (see Section 5) and cache. Check each dataset's license/version and record it in `docs/DATASETS.md`.

## 4. Detectors

Five detectors, all exposing the same streaming interface (Section 6):

1. **EWMA / z-score** baseline.
2. **Half-Space Trees** (River).
3. **Sliding-window isolation** method (streaming/windowed isolation forest variant).
4. **Small quantized autoencoder** (window input; learned).
5. **Tiny LSTM or 1D-conv** forecaster/reconstructor (learned). First to cut if time slips.

**Budget tiers** for learned detectors (2–3 tiers, define in `configs/budgets.yaml` before running anything): model size in KB and a per-sample latency cap. Statistical/River detectors get measured footprints but no tiers.

**Adaptation modes** (apply to every detector where meaningful):
- `none`
- `periodic_refit` (refit on a recent window at a fixed interval)
- `adaptive_threshold` (threshold updated online, e.g. from a rolling score quantile)

## 5. Repo layout

```
.
├── AGENT_PLAN.md
├── README.md
├── requirements.txt
├── configs/
│   ├── budgets.yaml
│   ├── grid.yaml            # full experiment grid
│   └── metrics.yaml
├── data/                    # gitignored; raw + processed
├── docs/
│   └── DATASETS.md
├── src/
│   ├── data/                # loaders, common format, caching
│   ├── detectors/           # one file per detector, shared base class
│   ├── adapt/               # adaptation modes
│   ├── drift/               # synthetic drift injection
│   ├── metrics/             # PA-F1, range-F1, AUC-PR, thresholding
│   ├── profiling/           # local latency/memory measurement
│   └── runner/              # grid runner, checkpointing, result writing
├── kaggle/                  # notebooks/scripts for Kaggle sweeps
├── results/
│   ├── scores/              # raw anomaly scores per run (parquet/npz)
│   ├── metrics/             # computed metrics (csv)
│   └── profiling/           # local profiling outputs (csv)
├── figures/
├── paper/
└── tests/
```

**Common data format:** per series, `values` (T×D float32), `labels` (T, binary), `meta` (dataset, entity/channel id, train/test split index). Training split must be anomaly-free or as provided by the dataset's standard protocol; document the choice.

## 6. Interfaces

```python
class StreamingDetector:
    name: str
    def fit(self, train: np.ndarray) -> None: ...
    def score_stream(self, test: np.ndarray, adapt: str = "none") -> np.ndarray: ...
        # returns anomaly score per timestep, same length as test
    def n_params(self) -> int: ...
    def model_bytes(self) -> int: ...
    def macs_per_sample(self) -> int | None: ...
```

Runner writes one scores file per `(dataset, entity, detector, budget_tier, adapt, drift_cfg, seed)`. Metrics are computed from saved scores in a separate step so metrics can be recomputed without rerunning models.

## 7. Metrics

Compute all of these for every run, with fixed-rule and oracle thresholds:
- Point-adjusted F1 (PA-F1)
- Range-based F1 (stricter; document the exact definition/implementation used)
- AUC-PR

Aggregate with mean and std over seeds, and over entities within a dataset (state the aggregation rule). For RQ3, compute rank correlation (e.g., Kendall tau) of detector rankings across metrics, and flag any rank flips.

Unit-test metrics on toy sequences with hand-computed answers before using them.

## 8. Synthetic drift ablation

Inject into test streams: mean shift and variance shift; abrupt and gradual; at 2–3 fixed magnitudes (in units of training std). Record injection parameters in the run key. Evaluate each adaptation mode under each drift config. Label as synthetic everywhere.

## 9. Profiling (LOCAL ONLY)

- Same machine for all detectors, single-threaded, warm-up runs first.
- Report median and p95 per-sample latency, peak memory, model bytes, params, MACs where computable.
- Log CPU model, OS, Python and library versions to `results/profiling/env.txt`.
- Present numbers as relative comparisons.

## 10. Kaggle vs local

**Kaggle** (training and scoring sweeps for learned detectors):
- Autoencoder and LSTM/conv training and scoring across datasets, seeds, budget tiers, adaptation modes. SMAP/MSL per-channel training multiplies runs.
- Workflow: preprocess locally, upload processed data as a private Kaggle Dataset, write outputs to `/kaggle/working`, **checkpoint per config** so session cutoffs lose nothing, fix seeds, download score files afterward.
- Check current session-length and GPU/quota limits before launching; shard the grid into jobs that finish well within a session.

**Local:**
- All development and debugging.
- Statistical and River detectors (CPU-light).
- All latency/memory profiling.
- Metric computation, aggregation, plots, paper.

## 11. Schedule (internal deadline Oct 13)

| Date | Deliverable |
|---|---|
| Oct 7 | Repo scaffold, requirements, dataset download, `budgets.yaml`, `grid.yaml`, check workshop CFP (page limit/format) |
| Oct 8 | Loaders + common format + caching, runner, metrics module with tests, EWMA + River detectors working |
| Oct 9 | Autoencoder + LSTM/conv, quantization, budget tiers; end-to-end smoke test on one dataset |
| Oct 10 | Launch Kaggle sweeps; run local profiling; decide on N-CMAPSS |
| Oct 11 | Drift ablation + adaptation runs complete; metrics aggregated; Pareto/ranking plots; draft methods and related work |
| Oct 12 | Analysis of RQ1–RQ3, results, discussion, limitations; full draft |
| Oct 13 | Polish, figures, references, proofread, submit/finalize PDF |

## 12. Cut order if time slips

1. Drop N-CMAPSS.
2. Drop the LSTM/conv detector.
3. Drop the third budget tier.

**Never cut:** seeds below 3 for learned detectors, the metric-fragility analysis (RQ3), or the oracle-vs-fixed threshold reporting.

## 13. Expected figures and tables

- Table: detector × dataset × metric (fixed and oracle thresholds), mean ± std.
- Pareto plots: accuracy vs model size, accuracy vs latency, per dataset.
- Ranking-change plot: detector rank under no budget vs each budget tier.
- Adaptation payoff: delta in metric vs delta in footprint/latency, per mode.
- Metric-fragility figure: rank correlation across metrics; mark rank flips.
- Drift ablation table (labeled synthetic).

## 14. Definition of done

- `python -m src.runner --config configs/grid.yaml` reproduces all score files (local for CPU detectors; Kaggle scripts documented for learned ones).
- All metrics recomputable from saved scores with one command.
- All figures regenerate from `results/` with one command.
- `README.md` documents setup, data sources, how to run each stage, and which stages ran on Kaggle vs local.
- Tests pass for metrics and data loaders.

## 15. Working style for the agent

- Work in small commits, one stage at a time; run the smoke test after each stage.
- Before starting a large run, print the planned grid size and estimated runtime and wait for confirmation.
- When something is ambiguous (metric definition, threshold rule, split protocol), state the assumption in `docs/DECISIONS.md` and continue; do not silently pick.
- Flag any result that looks too good or contradicts expectations before building on it.
