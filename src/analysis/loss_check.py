"""Training-loss sanity check for the learned detectors across budget tiers (RQ1 follow-up).

Question: large models score no better than micro ones. Is that because large models are undertrained
(fixed 20 epochs), because training loss itself barely differs, or because the task is easy?

For one entity per dataset, seed 0, each learned detector x tier, trains with the same loop as
nn_common (Adam, lr 1e-3, batch 256) while recording the mean training loss per epoch, and evaluates
the (int8-quantized) model at 20 epochs (what the sweep used) and at LONG epochs. Reports:
  loss_float / loss_int8 : mean train-window loss before / after int8 quantization
  trivial                : loss of a trivial predictor (zeros for the autoencoder; last value for the forecaster)
  auc_pr                 : test AUC-PR with that model
Writes results/metrics/loss_check.csv (one row per entity, detector, tier, epochs) and prints a summary.

    python -m src.analysis.loss_check
"""
from __future__ import annotations
import copy
import json
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch  # noqa: F401  (import before sklearn on Windows)
from ..detectors import REGISTRY
from ..detectors.nn_common import quantize_int8_, LR, BATCH, EPOCHS
from ..metrics.metrics import auc_pr
from ..runner.__main__ import entities, load
import yaml

ROOT = Path(__file__).resolve().parents[2]
LONG = 60
CASES = [("smap", "P-1"), ("msl", None), ("smd", "machine-1-1"), ("nab", "realKnownCause/nyc_taxi.csv")]
DETS = ["quant_ae", "tiny_seq"]
TIERS = ["micro", "tiny", "large"]


def trivial_loss(d, xw, name):
    """Mean loss of a trivial predictor on the same windows."""
    tot, n = 0.0, 0
    with torch.no_grad():
        for i in range(0, len(xw), 2048):
            xb = xw.get(torch.arange(i, min(i + 2048, len(xw))))
            if name == "quant_ae":
                l = (xb.reshape(len(xb), -1) ** 2).mean(1)  # predict 0 = the train mean (z-scored)
            else:
                l = ((xb[:, -2] - xb[:, -1]) ** 2).mean(1)  # predict the previous sample
            tot += l.sum().item(); n += len(l)
    return tot / n


def run_one(det, tier, budgets, s, epochs_eval):
    te = s.meta["train_end"]
    train, test, y = s.values[:te], s.values[te:], s.labels[te:]
    d = REGISTRY[det](seed=0, max_kb=budgets[tier]["max_model_kb"])
    torch.manual_seed(0); torch.set_num_threads(1)
    d.mu = train.mean(0).astype(np.float32); d.sd = train.std(0).astype(np.float32) + 1e-6
    model = d._build(train.shape[1], d.max_kb)
    xw, xt = d._prep(train), d._prep(test)
    triv = trivial_loss(d, xw, det)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    g = torch.Generator().manual_seed(0)
    hist, rows = [], []
    for ep in range(1, max(epochs_eval) + 1):
        model.train()
        perm = torch.randperm(len(xw), generator=g)
        tot = 0.0
        for i in range(0, len(xw), BATCH):
            idx = perm[i:i + BATCH]
            loss = d._loss(model, xw.get(idx)).mean()
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(idx)
        hist.append(tot / len(xw))
        if ep in epochs_eval:
            m = copy.deepcopy(model).eval()
            lf = float(d._scores(m, xw).mean())
            quantize_int8_(m)
            lq = float(d._scores(m, xw).mean())
            rows.append(dict(epochs=ep, loss_float=lf, loss_int8=lq, trivial=triv, model_bytes=d_bytes(m),
                             auc_pr=auc_pr(d._scores(m, xt), y), loss_epoch1=hist[0], loss_epoch5=hist[min(4, len(hist) - 1)]))
    return rows


def d_bytes(m):
    from ..detectors.nn_common import quant_bytes
    return quant_bytes(m)


def main():
    budgets = yaml.safe_load(open(ROOT / "configs" / "budgets.yaml"))["tiers"]
    out = ROOT / "results" / "metrics" / "loss_check.csv"
    all_rows = []
    for ds, e in CASES:
        e = e or entities(ds)[0]
        s = load(ds, e)
        for det in DETS:
            for tier in TIERS:
                t0 = time.time()
                for r in run_one(det, tier, budgets, s, (EPOCHS, LONG)):
                    all_rows.append(dict(dataset=ds, entity=e, detector=det, tier=tier, **r))
                print(f"{ds}/{e} {det} {tier} {time.time() - t0:.0f}s", flush=True)
                pd.DataFrame(all_rows).to_csv(out, index=False)  # checkpoint after every cell
    print("wrote", out)


if __name__ == "__main__":
    main()
