"""Half-Space Trees (River). Features are min-max scaled with train range and clipped to [0,1]."""
from __future__ import annotations
import pickle
import numpy as np
from .base import StreamingDetector
from ..adapt import modes


class HST(StreamingDetector):
    name = "hst"

    def __init__(self, n_trees: int = 25, height: int = 8, window_size: int = 250, seed: int = 0):
        self.n_trees, self.height, self.window_size, self.seed = n_trees, height, window_size, seed

    def _new(self):
        from river.anomaly import HalfSpaceTrees  # lazy: river is only needed for this detector
        return HalfSpaceTrees(n_trees=self.n_trees, height=self.height, window_size=self.window_size, seed=self.seed)

    def _scale(self, x):
        return np.clip((x - self.lo) / self.rng, 0.0, 1.0)

    def _dict(self, row):
        return dict(enumerate(row.tolist()))

    def fit(self, train: np.ndarray) -> None:
        self.lo = train.min(0).astype(np.float64)
        self.rng = np.maximum(train.max(0) - self.lo, 1e-6)
        self.model = self._new()
        xs = self._scale(train)
        sc = np.empty(len(xs))
        for t, row in enumerate(xs):
            d = self._dict(row)
            sc[t] = self.model.score_one(d)
            self.model.learn_one(d)
        self.train_scores_ = sc[len(sc) // 4:]  # first windows are uninformative

    def score_stream(self, test: np.ndarray, adapt: str = "none") -> np.ndarray:
        modes.check(adapt)
        xs = self._scale(test.astype(np.float64))
        model = pickle.loads(pickle.dumps(self.model))  # do not mutate the fitted model
        out = np.empty(len(xs))
        for t, row in enumerate(xs):
            d = self._dict(row)
            out[t] = model.score_one(d)
            model.learn_one(d)
            if adapt == "periodic_refit" and t >= modes.REFIT_WINDOW and t % modes.REFIT_EVERY == 0:
                model = self._new()
                for r in xs[t - modes.REFIT_WINDOW:t]:
                    model.learn_one(self._dict(r))
        return modes.adaptive_threshold_scores(out) if adapt == "adaptive_threshold" else out

    def n_params(self) -> int:
        # one split feature + threshold per internal node, one mass counter pair per node
        return self.n_trees * (2 ** (self.height + 1) - 1)

    def model_bytes(self) -> int:
        return len(pickle.dumps(self.model))
