import numpy as np
import pytest
from src.data import loaders

pytestmark = pytest.mark.skipif(not loaders.SMD.exists(), reason="data not present")


def test_smap_a1():
    s = loaders.load_smap_msl("smap", "A-1", use_cache=False)
    assert s.values.dtype == np.float32 and s.values.ndim == 2
    assert len(s.labels) == len(s.values)
    assert s.labels[: s.meta["train_end"]].sum() == 0
    assert s.labels.sum() > 0


def test_smd_shapes():
    s = loaders.load_smd("machine-1-1", use_cache=False)
    assert s.values.shape[1] == 38
    assert s.labels.sum() > 0 and s.meta["train_end"] > 0


@pytest.mark.skipif(not loaders.NAB_DIR.exists(), reason="NAB not present")
def test_nab():
    ents = loaders.nab_entities()
    assert ents and all(e.startswith("real") for e in ents)
    s = loaders.load_nab("realKnownCause/nyc_taxi.csv", use_cache=False)
    assert s.values.shape[1] == 1 and s.labels.sum() > 0
    assert s.labels[: s.meta["train_end"]].sum() == 0
