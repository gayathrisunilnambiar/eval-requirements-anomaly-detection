"""Static baseline (no learning): score = mean squared z-score of the last WINDOW samples vs FIXED train mean/std.

This is what a collapsed autoencoder computes; it is included so learned detectors are compared against
'distance from the training distribution'. periodic_refit re-estimates mean/std from the most recent samples
(causal); adaptive_threshold rescales scores by a rolling quantile of past scores.
"""
from __future__ import annotations
import numpy as np
from .base import StreamingDetector
from ..adapt import modes

WINDOW = 16


def _trailing_mean(e: np.ndarray, w: int) -> np.ndarray:
    c = np.concatenate([[0.0], np.cumsum(e)])
    idx = np.arange(len(e))
    lo = np.maximum(idx - w + 1, 0)
    return (c[idx + 1] - c[lo]) / (idx + 1 - lo)


class StaticZ(StreamingDetector):
    name = "static_z"

    def __init__(self, window: int = WINDOW, seed: int = 0):  # seed unused (deterministic)
        self.w = window

    def fit(self, train: np.ndarray) -> None:
        x = train.astype(np.float64)
        self.mu, self.sd = x.mean(0), x.std(0) + 1e-6
        e = (((x - self.mu) / self.sd) ** 2).mean(1)
        self.train_scores_ = _trailing_mean(e, self.w)[len(e) // 10:]

    def score_stream(self, test: np.ndarray, adapt: str = "none") -> np.ndarray:
        modes.check(adapt)
        x = test.astype(np.float64)
        mu, sd = self.mu, self.sd
        e = np.empty(len(x))
        step = modes.REFIT_EVERY if adapt == "periodic_refit" else len(x)
        for a in range(0, len(x), step):
            b = min(a + step, len(x))
            e[a:b] = (((x[a:b] - mu) / sd) ** 2).mean(1)
            if adapt == "periodic_refit" and b >= modes.REFIT_WINDOW:
                w = x[b - modes.REFIT_WINDOW:b]
                mu, sd = w.mean(0), w.std(0) + 1e-6
        s = _trailing_mean(e, self.w)
        return modes.adaptive_threshold_scores(s) if adapt == "adaptive_threshold" else s

    def n_params(self) -> int:
        return 2 * len(self.mu)

    def model_bytes(self) -> int:
        return self.n_params() * 8

    def macs_per_sample(self) -> int | None:
        return 3 * len(self.mu)
