"""Tiny 1D-conv forecaster: predicts the last sample of a window from the previous w-1 samples.

Score = squared forecast error. Channel count is the largest candidate whose int8 size fits the budget tier.
"""
from __future__ import annotations
from torch import nn
from .nn_common import WindowNNDetector, quant_bytes

CHANNELS = [2, 4, 8, 16, 32, 64, 128]


class _Conv(nn.Module):
    def __init__(self, D, c, w):
        super().__init__()
        self.net = nn.Sequential(nn.Conv1d(D, c, 3), nn.ReLU(), nn.Conv1d(c, c, 3), nn.ReLU())
        self.head = nn.Linear(c * (w - 1 - 4), D)

    def forward(self, ctx):  # ctx: (B, w-1, D)
        return self.head(self.net(ctx.transpose(1, 2)).flatten(1))


class TinySeq(WindowNNDetector):
    name = "tiny_seq"

    def _build(self, D, max_kb):
        best = None
        for c in CHANNELS:
            m = _Conv(D, c, self.w)
            if quant_bytes(m) <= max_kb * 1024:
                best = m
        if best is None:
            best = _Conv(D, CHANNELS[0], self.w)
        self.over_budget = quant_bytes(best) > max_kb * 1024
        return best

    def _loss(self, model, xb):
        return ((model(xb[:, :-1]) - xb[:, -1]) ** 2).mean(1)

    def macs_per_sample(self):
        L, macs = self.w - 1, 0
        for m in self.model.net:
            if isinstance(m, nn.Conv1d):
                L -= 2
                macs += L * m.in_channels * m.out_channels * 3
        return macs + self.model.head.in_features * self.model.head.out_features
