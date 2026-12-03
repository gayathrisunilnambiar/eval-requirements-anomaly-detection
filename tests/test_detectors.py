import numpy as np
import pytest
from src.detectors import EWMA, EWMASlow, StaticZ, HST, WindowIForest, QuantAE, TinySeq


@pytest.mark.parametrize("cls", [EWMA, EWMASlow, StaticZ, HST, WindowIForest, QuantAE, TinySeq])
@pytest.mark.parametrize("adapt", ["none", "periodic_refit", "adaptive_threshold"])
def test_detector_contract(cls, adapt):
    rng = np.random.default_rng(0)
    train = rng.normal(size=(600, 3)).astype(np.float32)
    test = rng.normal(size=(1500, 3)).astype(np.float32)
    test[1000:1050] += 6
    d = cls()
    d.fit(train)
    s = d.score_stream(test, adapt)
    assert s.shape == (1500,) and np.isfinite(s).all()
    assert s[1000:1050].mean() > s[:1000].mean()
    assert d.n_params() > 0 and d.model_bytes() > 0


@pytest.mark.parametrize("cls", [QuantAE, TinySeq])
def test_budget_respected(cls):
    train = np.random.default_rng(0).normal(size=(300, 4)).astype(np.float32)
    d = cls(max_kb=8)
    d.fit(train)
    assert d.model_bytes() <= 8 * 1024 and not d.over_budget
