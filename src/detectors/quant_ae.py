"""Small MLP autoencoder on flattened windows with int8 weight quantization.

Hidden width is the largest candidate whose int8 size fits the budget tier (max_kb).
Score = mean squared reconstruction error of the window.
"""
from __future__ import annotations
from torch import nn
from .nn_common import WindowNNDetector, quant_bytes

WIDTHS = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512]


class _AE(nn.Module):
    def __init__(self, d_in, h):
        super().__init__()
        z = max(h // 4, 1)
        self.net = nn.Sequential(nn.Linear(d_in, h), nn.ReLU(), nn.Linear(h, z), nn.ReLU(),
                                 nn.Linear(z, h), nn.ReLU(), nn.Linear(h, d_in))

    def forward(self, x):
        return self.net(x)


class QuantAE(WindowNNDetector):
    name = "quant_ae"

    def _build(self, D, max_kb):
        best = None
        for h in WIDTHS:
            m = _AE(self.w * D, h)
            if quant_bytes(m) <= max_kb * 1024:
                best = m
        if best is None:  # smallest width already exceeds budget: use it and flag
            best = _AE(self.w * D, WIDTHS[0])
        self.over_budget = quant_bytes(best) > max_kb * 1024
        return best

    def _loss(self, model, xb):
        flat = xb.reshape(len(xb), -1)
        return ((model(flat) - flat) ** 2).mean(1)

    def macs_per_sample(self):
        return sum(m.in_features * m.out_features for m in self.model.modules() if isinstance(m, nn.Linear))
