import torch  # noqa: F401  (must load before sklearn/river on Windows to avoid a DLL init error)
from .ewma import EWMA, EWMASlow
from .static_z import StaticZ
from .hst import HST
from .window_iforest import WindowIForest
from .quant_ae import QuantAE
from .tiny_seq import TinySeq

REGISTRY = {"ewma": EWMA, "ewma_slow": EWMASlow, "static_z": StaticZ, "hst": HST, "window_iforest": WindowIForest, "quant_ae": QuantAE, "tiny_seq": TinySeq}
LEARNED = {"quant_ae", "tiny_seq"}  # take a budget tier (max_kb)
