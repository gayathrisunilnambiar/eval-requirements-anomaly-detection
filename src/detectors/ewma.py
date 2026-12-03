"""EWMA / z-score baseline: per-feature exponentially weighted mean/variance; score = max |z|."""
from __future__ import annotations
import numpy as np
from .base import StreamingDetector
from ..adapt import modes


class EWMA(StreamingDetector):
    name = "ewma"

    def __init__(self, alpha: float = 0.01, seed: int = 0):  # seed unused (deterministic)
        self.alpha = alpha

    def fit(self, train: np.ndarray) -> None:
        train = train.astype(np.float64)
        self.mu0 = train.mean(0)
        self.var0 = train.var(0) + 1e-6
        s = self._run(train, self.mu0.copy(), self.var0.copy(), modes_refit=False)
        self.train_scores_ = s[len(s) // 10:]  # drop warm-up tenth

    def _run(self, x, mu, var, modes_refit):
        a = self.alpha
        out = np.empty(len(x))
        for t in range(len(x)):
            z = (x[t] - mu) / np.sqrt(var)
            out[t] = np.abs(z).max()
            d = x[t] - mu
            mu = mu + a * d
            var = (1 - a) * (var + a * d * d)
            var = np.maximum(var, 1e-6)
            if modes_refit and t >= modes.REFIT_WINDOW and t % modes.REFIT_EVERY == 0:
                w = x[t - modes.REFIT_WINDOW:t]
                mu, var = w.mean(0), w.var(0) + 1e-6
        return out

    def score_stream(self, test: np.ndarray, adapt: str = "none") -> np.ndarray:
        modes.check(adapt)
        s = self._run(test.astype(np.float64), self.mu0.copy(), self.var0.copy(), adapt == "periodic_refit")
        return modes.adaptive_threshold_scores(s) if adapt == "adaptive_threshold" else s

    def n_params(self) -> int:
        return 2 * len(self.mu0)  # running mean and variance per feature

    def model_bytes(self) -> int:
        return self.n_params() * 8

    def macs_per_sample(self) -> int | None:
        return 6 * len(self.mu0)  # approx: z-score, two state updates per feature


class EWMASlow(EWMA):
    """EWMA with a much slower decay, so level shifts are absorbed far less (tests the 'moving baseline' explanation)."""
    name = "ewma_slow"

    def __init__(self, alpha: float = 0.001, seed: int = 0):
        super().__init__(alpha=alpha, seed=seed)
