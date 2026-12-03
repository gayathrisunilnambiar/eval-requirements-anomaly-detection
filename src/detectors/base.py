from __future__ import annotations
import numpy as np


class StreamingDetector:
    name: str = "base"
    # Scores on (the later part of) the train split, set by fit(); used for the fixed-rule threshold.
    train_scores_: np.ndarray | None = None

    def fit(self, train: np.ndarray) -> None:
        raise NotImplementedError

    def score_stream(self, test: np.ndarray, adapt: str = "none") -> np.ndarray:
        """Anomaly score per timestep, same length as test. Higher = more anomalous."""
        raise NotImplementedError

    def n_params(self) -> int:
        raise NotImplementedError

    def model_bytes(self) -> int:
        raise NotImplementedError

    def macs_per_sample(self) -> int | None:
        return None
