# Datasets

None of the data is in the repository. Download each dataset and place it at the local path shown. The loaders in
`src/data/` convert it to the common format and cache it on first use.

| Dataset | Local path | Source | Licence | Notes |
|---|---|---|---|---|
| SMAP + MSL | `SMAP-MSL/` (`labeled_anomalies.csv`, `data/data/{train,test}/*.npy`) | NASA telemetry, Hundman et al. 2018 (telemanom repository) | not stated in our copy (NASA data; to be confirmed) | Per-channel; known label issues (Wu and Keogh 2021) |
| SMD | `SMD/ServerMachineDataset/{train,test,test_label}` | OmniAnomaly repository, Su et al. 2019 | MIT | 28 machines, 38 features |
| NAB | `NAB/` (`data/`, `labels/combined_windows.json`) | Numenta Anomaly Benchmark repository | MIT-style (Numenta) | 46 real-world series with labelled windows |
| TelecomTS | `data/telecomts/` (`raw/metrics.csv` and `description.txt` per scenario) | Feng et al., ICML 2026; https://huggingface.co/datasets/AliMaatouk/TelecomTS | MIT (dataset card) | Jammer scenarios used as test, jammer-free Zone A stationary scenario of the same application as training; protocol in `docs/DECISIONS.md` |
