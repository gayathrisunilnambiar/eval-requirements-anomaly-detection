"""Shared helpers for the small learned detectors: int8 post-training weight quantization, training loop."""
from __future__ import annotations
import copy
import numpy as np
import torch
from torch import nn
from .base import StreamingDetector
from ..adapt import modes

EPOCHS = 20
REFIT_EPOCHS = 3
LR = 1e-3
BATCH = 256


def quantize_int8_(model: nn.Module) -> None:
    """Symmetric per-tensor int8 quantization of weights, in place (dequantized values kept)."""
    with torch.no_grad():
        for m in model.modules():
            if isinstance(m, (nn.Linear, nn.Conv1d)):
                w = m.weight
                scale = w.abs().max().clamp_min(1e-8) / 127.0
                m.weight.copy_(torch.round(w / scale).clamp(-127, 127) * scale)


def quant_bytes(model: nn.Module) -> int:
    """int8 weights + fp32 biases + one fp32 scale per weight tensor."""
    b = 0
    for m in model.modules():
        if isinstance(m, (nn.Linear, nn.Conv1d)):
            b += m.weight.numel() + 4 * m.bias.numel() + 4
    return b


class Win:
    """Lazy causal windows over a normalised (T, D) series; avoids materialising (T, w, D)."""

    def __init__(self, z: torch.Tensor, w: int):
        self.w = w
        self.zp = torch.cat([z[:1].repeat(w - 1, 1), z])
        self.off = torch.arange(w)

    def __len__(self):
        return len(self.zp) - self.w + 1

    def get(self, idx: torch.Tensor) -> torch.Tensor:
        return self.zp[idx[:, None] + self.off]  # (B, w, D)


class WindowNNDetector(StreamingDetector):
    """Subclasses define _build(D, max_kb) and _loss(model, xb) -> (B,) per-window loss; w is window length."""
    w = 16

    def __init__(self, max_kb: float = 64.0, seed: int = 0):
        self.max_kb, self.seed = max_kb, seed

    def _prep(self, x):
        z = (x.astype(np.float32) - self.mu) / self.sd
        return Win(torch.from_numpy(z), self.w)

    def _train(self, model, xw, epochs, lr, lo=0, hi=None):
        hi = len(xw) if hi is None else hi
        opt = torch.optim.Adam(model.parameters(), lr=lr)
        g = torch.Generator().manual_seed(self.seed)
        model.train()
        for _ in range(epochs):
            perm = lo + torch.randperm(hi - lo, generator=g)
            for i in range(0, hi - lo, BATCH):
                loss = self._loss(model, xw.get(perm[i:i + BATCH])).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
        model.eval()
        quantize_int8_(model)

    @torch.no_grad()
    def _scores(self, model, xw, lo=0, hi=None):
        model.eval()
        hi = len(xw) if hi is None else hi
        return torch.cat([self._loss(model, xw.get(torch.arange(i, min(i + 2048, hi)))) for i in range(lo, hi, 2048)]).numpy()

    def fit(self, train: np.ndarray) -> None:
        torch.manual_seed(self.seed)
        torch.set_num_threads(1)
        self.mu = train.mean(0).astype(np.float32)
        self.sd = train.std(0).astype(np.float32) + 1e-6
        self.model = self._build(train.shape[1], self.max_kb)
        xw = self._prep(train)
        self._train(self.model, xw, EPOCHS, LR)
        self.train_scores_ = self._scores(self.model, xw)[len(xw) // 10:]

    def score_stream(self, test: np.ndarray, adapt: str = "none") -> np.ndarray:
        modes.check(adapt)
        xw = self._prep(test)
        if adapt != "periodic_refit":
            out = self._scores(self.model, xw)
        else:
            model, out = copy.deepcopy(self.model), np.empty(len(xw))
            for a in range(0, len(xw), modes.REFIT_EVERY):
                b = min(a + modes.REFIT_EVERY, len(xw))
                out[a:b] = self._scores(model, xw, a, b)
                if b - modes.REFIT_WINDOW >= 0 and b < len(xw):
                    self._train(model, xw, REFIT_EPOCHS, LR * 0.5, b - modes.REFIT_WINDOW, b)
        return modes.adaptive_threshold_scores(out) if adapt == "adaptive_threshold" else out

    def n_params(self) -> int:
        return sum(p.numel() for p in self.model.parameters())

    def model_bytes(self) -> int:
        return quant_bytes(self.model)
