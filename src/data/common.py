from dataclasses import dataclass, field
import numpy as np


@dataclass
class Series:
    values: np.ndarray  # (T, D) float32
    labels: np.ndarray  # (T,) binary
    meta: dict = field(default_factory=dict)  # dataset, entity, train_end index
