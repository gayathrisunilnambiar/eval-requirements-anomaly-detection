import numpy as np
from src.drift.inject import inject, expand, ramp


def test_expand_names_synthetic():
    import yaml
    cfg = yaml.safe_load(open("configs/grid.yaml"))
    names = [d["name"] for d in expand(cfg["drift"])]
    assert names[0] == "clean" and len(names) == 13
    assert all(n.startswith("synthetic-") for n in names[1:])


def test_mean_abrupt_and_variance_gradual():
    rng = np.random.default_rng(0)
    train = rng.normal(0, 2, size=(1000, 2))
    test = rng.normal(0, 2, size=(1000, 2))
    m = inject(test, train, {"name": "x", "kind": "mean", "onset": "abrupt", "magnitude": 1.0})
    assert np.allclose(m[:500], test[:500], atol=1e-5)
    assert np.allclose((m - test)[600:].mean(0), train.std(0), atol=1e-3)
    v = inject(test, train, {"name": "x", "kind": "variance", "onset": "gradual", "magnitude": 3.0})
    assert np.allclose(v[:500], test[:500], atol=1e-5)
    assert v[-200:].std() > 2.5 * test[-200:].std()
    assert ramp(100, "gradual")[-1] == 1.0
