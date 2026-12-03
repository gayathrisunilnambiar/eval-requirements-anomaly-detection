"""Adaptation modes shared by detectors: none, periodic_refit, adaptive_threshold.

- periodic_refit: every `REFIT_EVERY` samples a detector refits on the most recent `REFIT_WINDOW`
  samples of the test stream (causal; detector-specific, see each detector).
- adaptive_threshold: scores are divided by a rolling quantile of recent past scores, so a FIXED
  threshold on the returned score acts as an online-adapted threshold on the raw score.
"""
from __future__ import annotations
import numpy as np

MODES = ("none", "periodic_refit", "adaptive_threshold")
REFIT_EVERY = 500
REFIT_WINDOW = 500
THR_WINDOW = 1000
THR_Q = 0.9
EPS = 1e-8


def check(mode: str) -> None:
    if mode not in MODES:
        raise ValueError(f"unknown adapt mode {mode!r}; expected one of {MODES}")


def adaptive_threshold_scores(scores: np.ndarray, window: int = THR_WINDOW, q: float = THR_Q) -> np.ndarray:
    """score_t / quantile_q(scores[t-window:t]) using only past scores (causal)."""
    out = np.empty_like(scores, dtype=np.float64)
    for t in range(len(scores)):
        past = scores[max(0, t - window):t]
        ref = np.quantile(past, q) if len(past) >= 20 else np.nan
        out[t] = scores[t] / (ref + EPS) if ref == ref else scores[t]
    return out
