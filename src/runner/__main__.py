"""Grid runner: one scores file per (dataset, entity, detector, budget_tier, adapt, drift_cfg, seed).

Each model is fitted once per (dataset, entity, detector, tier, seed) and then scores every
(drift, adapt) combination. Existing score files are skipped (checkpointing). Metrics are computed
in a separate step. Prints the planned grid and exits unless --yes is passed.
Use --shard i/n to split the work across processes (groups are assigned by a stable hash).
"""
from __future__ import annotations
import argparse
import json
import os
import time
import zlib
from pathlib import Path
import numpy as np
import yaml
import torch  # noqa: F401  (import before sklearn/river on Windows)
from ..data import loaders
from ..detectors import REGISTRY, LEARNED
from ..drift.inject import expand, inject
from ..adapt import modes

ROOT = Path(__file__).resolve().parents[2]


def entities(dataset: str) -> list[str]:
    if dataset in ("smap", "msl"):
        return loaders.smap_msl_entities(dataset.upper())
    if dataset == "smd":
        return loaders.smd_entities()
    if dataset == "nab":
        return loaders.nab_entities()
    if dataset == "telecomts":
        return loaders.telecomts_entities()
    raise ValueError(dataset)


def load(dataset: str, entity: str):
    if dataset in ("smap", "msl"):
        return loaders.load_smap_msl(dataset, entity)
    if dataset == "smd":
        return loaders.load_smd(entity)
    if dataset == "telecomts":
        return loaders.load_telecomts(entity)
    return loaders.load_nab(entity)


def run_key(dataset, entity, det, tier, adapt, drift, seed) -> str:
    ent = entity.replace("/", "__").removesuffix(".csv")
    return f"{dataset}--{ent}--{det}--{tier}--{adapt}--{drift}--s{seed}"


def plan(cfg, args):
    """Groups: one fit each. group = (ds, entity, det, tier, seed); runs inside = (drift, adapt)."""
    datasets = args.datasets or cfg["datasets"]
    dets = [d for d in (args.detectors or cfg["detectors"]) if d in REGISTRY]
    drifts = expand(cfg["drift"])
    if args.drift == "clean":
        drifts = [d for d in drifts if d["name"] == "clean"]
    elif args.drift == "synthetic":
        drifts = [d for d in drifts if d["name"] != "clean"]
    groups = []
    for ds in datasets:
        for e in entities(ds)[:: args.entity_stride][: args.limit_entities]:
            for det in dets:
                tiers = cfg["budget_tiers"]["learned"] if det in LEARNED else cfg["budget_tiers"]["other"]
                if args.tiers and det in LEARNED:
                    tiers = [t for t in tiers if t in args.tiers]
                for tier in tiers:
                    for seed in cfg["seeds"]:
                        groups.append(((ds, e, det, tier, seed), drifts))
    if args.exclude:  # entries "dataset:detector:tier"
        ex = {tuple(x.split(":")) for x in args.exclude}
        groups = [g for g in groups if (g[0][0], g[0][2], g[0][3]) not in ex]
    if args.only_file:  # lines "dataset|entity|detector|tier|seed"
        keep = {tuple(l.strip().split("|")) for l in open(args.only_file) if l.strip()}
        groups = [g for g in groups if tuple(map(str, g[0])) in keep]
    if args.shard:
        i, n = map(int, args.shard.split("/"))
        groups = [g for g in groups if zlib.crc32("|".join(map(str, g[0])).encode()) % n == i]
    return groups


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/grid.yaml")
    p.add_argument("--datasets", nargs="*")
    p.add_argument("--detectors", nargs="*")
    p.add_argument("--tiers", nargs="*", help="restrict learned detectors to these tiers")
    p.add_argument("--drift", choices=["clean", "synthetic", "all"], default="clean")
    p.add_argument("--limit-entities", type=int, default=None, help="smoke test: first N entities per dataset")
    p.add_argument("--entity-stride", type=int, default=1, help="use every Nth entity of each dataset (sorted order); 1 = all")
    p.add_argument("--exclude", nargs="*", help="skip dataset:detector:tier combinations (e.g. smd:tiny_seq:large)")
    p.add_argument("--only-file", default=None, help="run only the fits listed in this file (dataset|entity|detector|tier|seed per line)")
    p.add_argument("--shard", default=None, help="i/n: run only hash-bucket i of n")
    p.add_argument("--yes", action="store_true", help="confirm and run")
    args = p.parse_args()
    cfg = yaml.safe_load(open(args.config if Path(args.config).exists() else ROOT / args.config))
    out = Path(os.environ["EDGE_AD_OUT_DIR"]) if os.environ.get("EDGE_AD_OUT_DIR") else ROOT / cfg["output_dir"]
    groups = plan(cfg, args)
    adapts = cfg["adapt"]

    def todo_runs(g, drifts):
        ds, e, det, tier, seed = g
        return [(d, a) for d in drifts for a in adapts if not (out / (run_key(ds, e, det, tier, a, d["name"], seed) + ".npz")).exists()]

    pending = [(g, todo_runs(g, dr)) for g, dr in groups]
    pending = [(g, r) for g, r in pending if r]
    n_all = sum(len(dr) * len(adapts) for _, dr in groups)
    n_todo = sum(len(r) for _, r in pending)
    print(f"planned runs: {n_all}; already done: {n_all - n_todo}; to run: {n_todo}; model fits needed: {len(pending)}")
    if not args.yes:
        print("Dry run. Re-run with --yes to execute.")
        return
    out.mkdir(parents=True, exist_ok=True)
    budgets = yaml.safe_load(open(ROOT / "configs" / "budgets.yaml"))["tiers"]
    commit = os.environ.get("GIT_COMMIT", "no-git")
    cache_key, s = None, None
    for i, ((ds, e, det, tier, seed), runs) in enumerate(pending):
        t0 = time.time()
        if cache_key != (ds, e):
            s, cache_key = load(ds, e), (ds, e)
        te = s.meta["train_end"]
        train, test = s.values[:te], s.values[te:]
        np.random.seed(seed)
        kw = {"max_kb": budgets[tier]["max_model_kb"]} if det in LEARNED else {}
        d = REGISTRY[det](seed=seed, **kw)
        d.fit(train)
        for dcfg, adapt in runs:
            scores = d.score_stream(inject(test, train, dcfg), adapt)
            tr = d.train_scores_
            if adapt == "adaptive_threshold":  # same transform so the fixed-rule threshold is on the same scale
                tr = modes.adaptive_threshold_scores(tr)
            meta = dict(dataset=ds, entity=e, detector=det, budget_tier=tier, adapt=adapt, drift=dcfg["name"],
                        synthetic_drift=dcfg["name"] != "clean", seed=seed, git_commit=commit, train_end=te,
                        n_params=d.n_params(), model_bytes=d.model_bytes(), macs_per_sample=d.macs_per_sample(),
                        over_budget=getattr(d, "over_budget", None), energy_note="proxy only (params/MACs/memory)")
            np.savez_compressed(out / (run_key(ds, e, det, tier, adapt, dcfg["name"], seed) + ".npz"),
                                scores=scores.astype(np.float32), labels=s.labels[te:],
                                train_scores=tr.astype(np.float32), meta=json.dumps(meta))
        print(f"[{i + 1}/{len(pending)}] {ds}/{e} {det} {tier} s{seed}: {len(runs)} runs {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
