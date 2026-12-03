from __future__ import annotations
import numpy as np


def make_windows(x: np.ndarray, w: int) -> np.ndarray:
    """(T, D) -> (T, w, D); window t ends at t (causal). Start is padded by repeating the first row."""
    pad = np.concatenate([np.repeat(x[:1], w - 1, axis=0), x])
    idx = np.arange(len(x))[:, None] + np.arange(w)[None, :]
    return pad[idx]
