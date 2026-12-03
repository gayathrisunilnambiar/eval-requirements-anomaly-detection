"""PA-F1, range-F1, AUC-PR and thresholding.

Range-F1 follows Tatbul et al. 2018; the default (used in all paper results unless stated) is alpha=0 (no existence
reward), flat positional bias, and cardinality factor gamma=1 (no fragmentation penalty). See docs/DECISIONS.md.
"""
from __future__ import annotations
import numpy as np


def segments(y: np.ndarray) -> list[tuple[int, int]]:
    """Half-open [start, end) runs of 1s."""
    y = np.asarray(y).astype(np.int8)
    d = np.diff(np.concatenate([[0], y, [0]]))
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def _prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return (2 * p * r / (p + r)) if p + r else 0.0


def _segs_arr(y) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(y).astype(np.int8)
    d = np.diff(np.concatenate([[0], y, [0]]))
    return np.where(d == 1)[0], np.where(d == -1)[0]


def point_adjust(pred: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Whole true segment is marked detected if any point in it is predicted (vectorised via cumsum)."""
    pred = np.asarray(pred).astype(bool)
    st, en = _segs_arr(y)
    P = np.concatenate([[0], np.cumsum(pred)])
    hit = (P[en] - P[st]) > 0
    out = pred.copy()
    for a, b in zip(st[hit], en[hit]):
        out[a:b] = True
    return out


def pa_f1(pred, y) -> float:
    pa = point_adjust(pred, y)
    y = np.asarray(y).astype(bool)
    return _prf(int((pa & y).sum()), int((pa & ~y).sum()), int((~pa & y).sum()))


def _mean_overlap(st, en, other) -> float:
    """Mean over segments [st, en) of the fraction covered by `other` (binary array)."""
    O = np.concatenate([[0], np.cumsum(np.asarray(other).astype(np.int64))])
    return float(np.mean((O[en] - O[st]) / (en - st)))


def _delta(L: int, bias: str) -> np.ndarray:
    """Positional weights delta(k, L), k = 1..L (Tatbul et al. 2018, Fig. 2)."""
    k = np.arange(1, L + 1, dtype=np.float64)
    if bias == "flat":
        return np.ones(L)
    if bias == "front":
        return L - k + 1
    if bias == "back":
        return k
    if bias == "middle":
        return np.where(k <= L / 2, k, L - k + 1)
    raise ValueError(f"unknown bias {bias!r}")


def _range_score(st, en, other, alpha: float, bias: str, gamma: str) -> float:
    """Mean over segments [st, en) of alpha*Existence + (1-alpha)*gamma(x)*positional coverage by `other`."""
    other = np.asarray(other).astype(np.int8)
    rises = np.concatenate([[0], np.cumsum(np.diff(other, prepend=0) == 1)])  # rises[i] = #segments of other starting < i
    vals = []
    for a, b in zip(st, en):
        cov = other[a:b].astype(bool)
        if not cov.any():
            vals.append(0.0)
            continue
        w = _delta(b - a, bias)
        overlap = float(w[cov].sum() / w.sum())
        # distinct overlapping segments: those starting inside [a, b) plus one already running at a
        x = int(rises[b] - rises[a]) + int(a > 0 and other[a] == 1 and other[a - 1] == 1)
        g = 1.0 if gamma == "one" else 1.0 / x
        vals.append(alpha * 1.0 + (1 - alpha) * g * overlap)
    return float(np.mean(vals))


def range_pr(pred, y, alpha: float = 0.0, bias: str = "flat", gamma: str = "one") -> tuple[float, float]:
    """Range-based precision and recall (Tatbul et al., NeurIPS 2018).

    alpha: existence reward weight in recall (precision never has one, as in the paper); bias: positional bias of recall
    (flat/front/back/middle; precision uses flat, the paper's recommendation); gamma: cardinality factor, "one" (no
    fragmentation penalty) or "reciprocal" (1/x, x = number of distinct overlapping segments), applied to both.
    """
    ps, pe = _segs_arr(pred)
    rs, re_ = _segs_arr(y)
    if len(ps) == 0 or len(rs) == 0:
        return 0.0, 0.0
    if alpha == 0.0 and bias == "flat" and gamma == "one":  # fast path; identical to the general case
        return _mean_overlap(ps, pe, y), _mean_overlap(rs, re_, pred)
    return _range_score(ps, pe, y, 0.0, "flat", gamma), _range_score(rs, re_, pred, alpha, bias, gamma)


def range_f1(pred, y, alpha: float = 0.0, bias: str = "flat", gamma: str = "one") -> float:
    prec, rec = range_pr(pred, y, alpha, bias, gamma)
    return (2 * prec * rec / (prec + rec)) if prec + rec else 0.0


def auc_pr(scores, y) -> float:
    """Average precision (same definition as sklearn.metrics.average_precision_score, ties grouped);
    implemented in numpy so metric workers do not need to import scikit-learn."""
    y = np.asarray(y).astype(np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    total = int(y.sum())
    if total == 0:
        return float("nan")
    order = np.argsort(-scores, kind="mergesort")
    s, yy = scores[order], y[order]
    last = np.concatenate([np.where(np.diff(s) != 0)[0], [len(s) - 1]])  # last index of each distinct score
    tps = np.cumsum(yy)[last]
    prec = tps / (last + 1)
    rec = tps / total
    return float(np.sum(np.diff(np.concatenate([[0.0], rec])) * prec))


def fixed_threshold(train_scores: np.ndarray, q: float = 0.99) -> float:
    """Fixed rule: quantile of scores on the (anomaly-free) train split; no test labels used."""
    return float(np.quantile(train_scores, q))


def oracle_threshold(scores, y, f1_fn=pa_f1, n_candidates: int = 200) -> float:
    """ORACLE: threshold maximising f1_fn on test labels. Must be labeled oracle in outputs."""
    cands = np.unique(np.quantile(scores, np.linspace(0.5, 0.9995, n_candidates)))
    return float(max(cands, key=lambda t: f1_fn(scores > t, y)))
