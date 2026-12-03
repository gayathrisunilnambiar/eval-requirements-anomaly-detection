"""Sliding-window isolation forest: sklearn IsolationForest on flattened causal windows.

Score = -score_samples (higher = more anomalous). periodic_refit rebuilds the forest on the most
recent windows every REFIT_EVERY samples; scoring is chunked so each chunk only uses a past model.
"""
from __future__ import annotations
import pickle
import numpy as np
from sklearn.ensemble import IsolationForest
from .base import StreamingDetector
from ..adapt import modes


MAX_FIT = 5000


class WindowIForest(StreamingDetector):
    name = "window_iforest"

    def __init__(self, window: int = 16, n_trees: int = 50, max_samples: int = 256, seed: int = 0):
        self.w, self.n_trees, self.max_samples, self.seed = window, n_trees, max_samples, seed

    def _forest(self):
        return IsolationForest(n_estimators=self.n_trees, max_samples=self.max_samples, random_state=self.seed, n_jobs=1)

    def _z(self, x):
        return ((x.astype(np.float32) - self.mu) / self.sd).astype(np.float32)

    def _flat(self, z, lo, hi, steps=None):
        """Flattened causal windows for timesteps [lo, hi) (or the given steps) of normalised series z."""
        zp = np.concatenate([np.repeat(z[:1], self.w - 1, axis=0), z])
        steps = np.arange(lo, hi) if steps is None else steps
        return zp[steps[:, None] + np.arange(self.w)[None, :]].reshape(len(steps), -1)

    def _score(self, model, z, lo, hi):
        return np.concatenate([-model.score_samples(self._flat(z, a, min(a + 2000, hi))) for a in range(lo, hi, 2000)])

    def fit(self, train: np.ndarray) -> None:
        self.mu = train.mean(0).astype(np.float64)
        self.sd = train.std(0).astype(np.float64) + 1e-6
        z = self._z(train)
        rng = np.random.default_rng(self.seed)
        sub = np.sort(rng.choice(len(z), min(len(z), MAX_FIT), replace=False))  # cap memory; trees use 256 each anyway
        self.model = self._forest().fit(self._flat(z, 0, 0, steps=sub))
        self.train_scores_ = self._score(self.model, z, 0, len(z))[len(z) // 10:]

    def score_stream(self, test: np.ndarray, adapt: str = "none") -> np.ndarray:
        modes.check(adapt)
        z = self._z(test)
        if adapt != "periodic_refit":
            out = self._score(self.model, z, 0, len(z))
        else:
            model, out = self.model, np.empty(len(z))
            for a in range(0, len(z), modes.REFIT_EVERY):
                b = min(a + modes.REFIT_EVERY, len(z))
                out[a:b] = self._score(model, z, a, b)
                if b - modes.REFIT_WINDOW >= 0 and b < len(z):
                    model = self._forest().fit(self._flat(z, b - modes.REFIT_WINDOW, b))
        return modes.adaptive_threshold_scores(out) if adapt == "adaptive_threshold" else out

    def n_params(self) -> int:
        # split feature + threshold per tree node
        return sum(t.tree_.node_count for t in self.model.estimators_) * 2

    def model_bytes(self) -> int:
        return len(pickle.dumps(self.model))
