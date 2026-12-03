import numpy as np
import pytest
from src.metrics.metrics import segments, pa_f1, range_f1, auc_pr, fixed_threshold, oracle_threshold


def test_segments():
    assert segments([0, 1, 1, 0, 1]) == [(1, 3), (4, 5)]


def test_pa_f1_hand():
    y = np.array([0, 1, 1, 1, 0, 0, 1, 1, 0, 0])
    pred = np.array([0, 0, 1, 0, 1, 0, 0, 0, 0, 0])
    # PA -> pred covers 1-3; fp=1 (idx4); tp=3; fn=2 -> P=.75 R=.6 F1=2/3
    assert pa_f1(pred, y) == pytest.approx(2 / 3)


def test_range_f1_hand():
    y = np.array([0, 1, 1, 1, 1, 0, 0, 0])
    pred = np.array([0, 0, 1, 1, 0, 0, 1, 0])
    # pred segs [2,4) overlap 2/2=1, [6,7) overlap 0 -> P=.5; real [1,5) overlap 2/4 -> R=.5; F1=.5
    assert range_f1(pred, y) == pytest.approx(0.5)


def test_range_f1_perfect_and_empty():
    y = np.array([0, 1, 1, 0])
    assert range_f1(y, y) == 1.0
    assert range_f1(np.zeros(4), y) == 0.0


def test_range_f1_general_path_matches_default():
    """The parameterised code path with default settings reproduces the fast path exactly."""
    from src.metrics.metrics import _range_score, _segs_arr, _mean_overlap
    rng = np.random.default_rng(0)
    for _ in range(50):
        y = (rng.random(300) < 0.1).astype(int)
        y[100:130] = 1
        pred = (rng.random(300) < 0.15).astype(int)
        ps, pe = _segs_arr(pred)
        rs, re_ = _segs_arr(y)
        if len(ps) == 0:
            continue
        assert _range_score(ps, pe, y, 0.0, "flat", "one") == pytest.approx(_mean_overlap(ps, pe, y))
        assert _range_score(rs, re_, pred, 0.0, "flat", "one") == pytest.approx(_mean_overlap(rs, re_, pred))


def test_range_f1_params_hand():
    y = np.array([0, 1, 1, 1, 1, 0, 0, 0])
    pred = np.array([0, 1, 0, 1, 0, 0, 0, 0])
    # recall: real [1,5) covered at positions 1,3 -> flat 2/4; two distinct pred segments -> reciprocal 1/2 * 2/4
    # precision: both pred segments fully inside -> 1.0 (each has x=1)
    from src.metrics.metrics import range_pr
    assert range_pr(pred, y) == pytest.approx((1.0, 0.5))
    assert range_pr(pred, y, gamma="reciprocal") == pytest.approx((1.0, 0.25))
    # existence reward alpha=1 -> recall 1
    assert range_pr(pred, y, alpha=1.0) == pytest.approx((1.0, 1.0))
    # front bias, L=4 weights 4,3,2,1; covered k=1,3 -> (4+2)/10
    assert range_pr(pred, y, bias="front")[1] == pytest.approx(0.6)
    assert range_pr(pred, y, bias="back")[1] == pytest.approx((1 + 3) / 10)


def test_auc_pr_perfect():
    y = np.array([0, 0, 1, 1])
    assert auc_pr(np.array([.1, .2, .8, .9]), y) == pytest.approx(1.0)


def test_thresholds():
    assert fixed_threshold(np.arange(101.0), 0.9) == pytest.approx(90.0)
    y = np.array([0] * 90 + [1] * 10)
    s = np.concatenate([np.zeros(90), np.ones(10)])
    t = oracle_threshold(s, y)
    assert pa_f1(s > t, y) == 1.0
