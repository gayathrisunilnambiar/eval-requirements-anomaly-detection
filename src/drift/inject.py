"""SYNTHETIC drift injection into test streams (always labeled synthetic; labels are not changed).

Drift starts at ONSET_FRAC of the test stream. abrupt: full magnitude from onset. gradual: linear
ramp from 0 to full magnitude over RAMP_FRAC of the stream, then held. Magnitudes:
- mean:     shift of `magnitude` x train std added to every feature.
- variance: deviation from the train mean is multiplied by `magnitude`.
"""
from __future__ import annotations
import numpy as np

ONSET_FRAC = 0.5
RAMP_FRAC = 0.25


def drift_name(kind: str, onset: str, magnitude: float) -> str:
    return f"synthetic-{kind}-{onset}-{magnitude:g}"


def expand(drift_cfg: list[dict]) -> list[dict]:
    """grid.yaml drift entries -> flat list of {name, kind, onset, magnitude} (clean first)."""
    out = []
    for d in drift_cfg:
        if d.get("name") == "clean":
            out.append({"name": "clean"})
            continue
        for m in d["magnitude"]:
            out.append({"name": drift_name(d["kind"], d["onset"], m), "kind": d["kind"],
                        "onset": d["onset"], "magnitude": m})
    return out


def ramp(T: int, onset: str) -> np.ndarray:
    t0 = int(ONSET_FRAC * T)
    r = np.zeros(T)
    if onset == "abrupt":
        r[t0:] = 1.0
    else:
        n = max(int(RAMP_FRAC * T), 1)
        r[t0:t0 + n] = np.linspace(0, 1, n)
        r[t0 + n:] = 1.0
    return r


def inject(test: np.ndarray, train: np.ndarray, cfg: dict) -> np.ndarray:
    """Return a drifted copy of `test` (float32). `train` provides the reference mean/std."""
    if cfg.get("name") == "clean":
        return test
    mu = train.mean(0)
    sd = train.std(0) + 1e-6
    r = ramp(len(test), cfg["onset"])[:, None]
    x = test.astype(np.float64)
    if cfg["kind"] == "mean":
        x = x + r * cfg["magnitude"] * sd
    elif cfg["kind"] == "variance":
        x = mu + (x - mu) * (1 + r * (cfg["magnitude"] - 1))
    else:
        raise ValueError(cfg["kind"])
    return x.astype(np.float32)
