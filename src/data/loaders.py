"""Loaders for SMAP/MSL and SMD into the common Series format, with .npz caching."""
from __future__ import annotations
import ast
from pathlib import Path
import numpy as np
import pandas as pd
from .common import Series

import os

ROOT = Path(__file__).resolve().parents[2]
# Optional overrides (used on Kaggle where /kaggle/input is read-only): see kaggle/README.md
SMAP_MSL = Path(os.environ.get("EDGE_AD_SMAP_MSL_DIR", ROOT / "SMAP-MSL"))
SMD = Path(os.environ.get("EDGE_AD_SMD_DIR", ROOT / "SMD" / "ServerMachineDataset"))
CACHE = Path(os.environ.get("EDGE_AD_CACHE_DIR", ROOT / "data" / "processed"))


def _cache_path(dataset: str, entity: str) -> Path:
    return CACHE / dataset / f"{entity}.npz"


def _save(s: Series) -> None:
    p = _cache_path(s.meta["dataset"], s.meta["entity"])
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(p, values=s.values, labels=s.labels, **{f"meta_{k}": v for k, v in s.meta.items()})


def _load_cached(dataset: str, entity: str) -> Series | None:
    p = _cache_path(dataset, entity)
    if not p.exists():
        return None
    z = np.load(p, allow_pickle=False)
    meta = {k[5:]: z[k].item() for k in z.files if k.startswith("meta_")}
    return Series(z["values"], z["labels"], meta)


def _build(values_train, values_test, labels_test, dataset, entity) -> Series:
    """Concatenate train+test; labels are 0 on the train split. meta['train_end'] = split index."""
    values = np.concatenate([values_train, values_test]).astype(np.float32)
    labels = np.concatenate([np.zeros(len(values_train), np.int8), labels_test.astype(np.int8)])
    return Series(values, labels, {"dataset": dataset, "entity": entity, "train_end": len(values_train)})


def smap_msl_entities(spacecraft: str) -> list[str]:
    df = pd.read_csv(SMAP_MSL / "labeled_anomalies.csv")
    # P-2 is listed twice in labeled_anomalies.csv (different ranges); keep it once, labels from the first row
    return list(dict.fromkeys(df.loc[df.spacecraft == spacecraft, "chan_id"]))


def load_smap_msl(dataset: str, chan_id: str, use_cache: bool = True) -> Series:
    """dataset in {'smap','msl'}. Standard protocol: provided train/test split (train assumed anomaly-free)."""
    if use_cache and (s := _load_cached(dataset, chan_id)) is not None:
        return s
    df = pd.read_csv(SMAP_MSL / "labeled_anomalies.csv")
    row = df[df.chan_id == chan_id].iloc[0]
    tr = np.load(SMAP_MSL / "data" / "data" / "train" / f"{chan_id}.npy")
    te = np.load(SMAP_MSL / "data" / "data" / "test" / f"{chan_id}.npy")
    lab = np.zeros(len(te), np.int8)
    for a, b in ast.literal_eval(row.anomaly_sequences):
        lab[a:b + 1] = 1
    s = _build(tr, te, lab, dataset, chan_id)
    if use_cache:
        _save(s)
    return s


def smd_entities() -> list[str]:
    return sorted(p.stem for p in (SMD / "train").glob("machine-*.txt"))


def load_smd(machine: str, use_cache: bool = True) -> Series:
    if use_cache and (s := _load_cached("smd", machine)) is not None:
        return s
    tr = np.loadtxt(SMD / "train" / f"{machine}.txt", delimiter=",", dtype=np.float32)
    te = np.loadtxt(SMD / "test" / f"{machine}.txt", delimiter=",", dtype=np.float32)
    lab = np.loadtxt(SMD / "test_label" / f"{machine}.txt", dtype=np.int8)
    s = _build(tr, te, lab, "smd", machine)
    if use_cache:
        _save(s)
    return s


NAB_DIR = Path(os.environ.get("EDGE_AD_NAB_DIR", ROOT / "NAB"))
NAB_TRAIN_FRAC = 0.15  # NAB probationary-period convention
NAB_MIN_TRAIN_FRAC = 0.05


def nab_entities() -> list[str]:
    """Real (non-artificial) series with at least one labeled window and a usable anomaly-free train prefix."""
    import json
    w = json.loads((NAB_DIR / "labels" / "combined_windows.json").read_text())
    return sorted(k for k, v in w.items() if k.startswith("real") and v and _nab_train_end(k, w) is not None)


def _nab_frame(key: str) -> pd.DataFrame:
    return pd.read_csv(NAB_DIR / "data" / key, parse_dates=["timestamp"])


def _nab_train_end(key: str, windows: dict) -> int | None:
    df = _nab_frame(key)
    T = len(df)
    first = min(pd.Timestamp(a) for a, _ in windows[key])
    first_idx = int(np.searchsorted(df.timestamp.values, np.datetime64(first)))
    te = min(int(NAB_TRAIN_FRAC * T), first_idx)  # keep train anomaly-free
    return te if te >= NAB_MIN_TRAIN_FRAC * T else None


def load_nab(key: str, use_cache: bool = True) -> Series:
    """key like 'realKnownCause/nyc_taxi.csv'. Univariate; labels = 1 inside labeled windows."""
    import json
    entity = key.replace("/", "__").removesuffix(".csv")
    if use_cache and (s := _load_cached("nab", entity)) is not None:
        return s
    w = json.loads((NAB_DIR / "labels" / "combined_windows.json").read_text())
    df = _nab_frame(key)
    ts = df.timestamp.values
    lab = np.zeros(len(df), np.int8)
    for a, b in w[key]:
        lab[(ts >= np.datetime64(pd.Timestamp(a))) & (ts <= np.datetime64(pd.Timestamp(b)))] = 1
    te = _nab_train_end(key, w)
    if te is None:
        raise ValueError(f"{key}: no anomaly-free train prefix of >= {NAB_MIN_TRAIN_FRAC:.0%}")
    vals = df[["value"]].to_numpy(np.float32)
    s = Series(vals, lab, {"dataset": "nab", "entity": entity, "train_end": te})
    if use_cache:
        _save(s)
    return s


# ---- TelecomTS (Feng et al., ICML 2026; MIT licence; 5G testbed, 10 Hz) -------------------------------------------
TELECOMTS_DIR = Path(os.environ.get("EDGE_AD_TELECOMTS_DIR", ROOT / "data" / "telecomts"))
TELECOMTS_TRAIN_ROWS = 20000  # first rows of the anomaly-free 'normal' scenario with the same application
TELECOMTS_TRAIN_ZONE = os.environ.get("EDGE_AD_TELECOMTS_TRAIN_ZONE", "Zone_A")  # Zone_A/B/C: sensitivity of the training source
_TTS_NONFEATURE = {"timestamp", "UL_Protocol", "DL_Protocol", "Jamming"}


def telecomts_entities() -> list[str]:
    """Real over-the-air jamming scenarios, one per application (labels = the raw 'Jamming' column)."""
    return sorted(f"jammer-{p.parent.parent.name}" for p in (TELECOMTS_DIR / "anomalous" / "jammer").glob("*/raw/metrics.csv"))


def load_telecomts(entity: str, use_cache: bool = True) -> Series:
    """entity 'jammer-<App>'. Test = the jammer scenario (labels per time step). Train = first rows of the 'normal'
    stationary / Zone_A / no-congestion scenario of the same application (ASSUMPTION: its description matches the jammer
    scenario except for the jammer). Numeric channels only; channels constant in the train split are dropped."""
    use_cache = use_cache and TELECOMTS_TRAIN_ZONE == "Zone_A"  # the cache holds the Zone_A protocol only
    if use_cache and (s := _load_cached("telecomts", entity)) is not None:
        return s
    app = entity.split("-", 1)[1]
    te_df = pd.read_csv(TELECOMTS_DIR / "anomalous" / "jammer" / app / "raw" / "metrics.csv")
    tr_df = pd.read_csv(TELECOMTS_DIR / "normal" / "stationary" / TELECOMTS_TRAIN_ZONE / "no_congestion" / app / "raw" / "metrics.csv",
                        nrows=TELECOMTS_TRAIN_ROWS)
    cols = [c for c in te_df.columns if c not in _TTS_NONFEATURE and te_df[c].dtype != object]
    cols = [c for c in cols if tr_df[c].std() > 0]
    s = _build(tr_df[cols].to_numpy(np.float32), te_df[cols].to_numpy(np.float32), te_df["Jamming"].to_numpy(), "telecomts", entity)
    s.meta["n_channels"] = len(cols)
    if use_cache:
        _save(s)
    return s

