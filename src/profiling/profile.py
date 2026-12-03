"""LOCAL-ONLY latency / memory profiling of the detectors (never run on Kaggle: shared, variable hardware).

For each (dataset series, detector, tier) a fresh subprocess:
  1. fits the detector (learned models: PROFILE_EPOCHS epochs -- latency/size do not depend on weight values),
  2. warms up, then times a true per-sample streaming step (one sample in, one score out, adapt = none),
     single-threaded, gc disabled during timing,
  3. measures amortised adaptation overhead from batch scoring: (t_mode - t_none) / n for periodic_refit and
     adaptive_threshold over one block,
  4. records process RSS growth while streaming, python-level peak allocations (tracemalloc), and the
     analytical footprint (model_bytes, n_params, MACs).

Numbers are RELATIVE comparisons on this one machine; energy is NOT measured (params/MACs/bytes are proxies).

    python -m src.profiling.profile            # all configs -> results/profiling/profiling.csv + env.txt
    python -m src.profiling.profile --quick    # 3 repeats of a tiny subset to check the plumbing
"""
from __future__ import annotations
import argparse
import gc
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "profiling"
SERIES = [("nab", "realKnownCause/nyc_taxi.csv"), ("smap", "P-1"), ("smd", "machine-1-1")]  # D = 1, 25, 38
LEARNED = ["quant_ae", "tiny_seq"]
STATS = ["ewma", "ewma_slow", "static_z", "hst", "window_iforest"]
TIERS = ["micro", "tiny", "large"]
N_WARM, N_TIME, N_BLOCK = 300, 3000, 3000
PROFILE_EPOCHS = 1
SINGLE_THREAD = {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1"}


# ------------------------------------------------------------------ per-sample steppers
def make_stepper(det_name, d, train):
    """Return step(x) -> score for ONE new sample, keeping its own streaming state (adapt = none)."""
    import numpy as np
    if det_name in ("ewma", "ewma_slow"):
        a = d.alpha
        st = {"mu": d.mu0.copy(), "var": d.var0.copy()}

        def step(x):
            mu, var = st["mu"], st["var"]
            s = np.abs((x - mu) / np.sqrt(var)).max()
            dx = x - mu
            st["mu"] = mu + a * dx
            st["var"] = np.maximum((1 - a) * (var + a * dx * dx), 1e-6)
            return s
        return step
    if det_name == "static_z":
        from collections import deque
        buf = deque([0.0] * d.w, maxlen=d.w)
        tot = {"s": 0.0}

        def step(x):
            e = (((x - d.mu) / d.sd) ** 2).mean()
            tot["s"] += e - buf[0]
            buf.append(e)
            return tot["s"] / d.w
        return step
    if det_name == "hst":
        import pickle
        m = pickle.loads(pickle.dumps(d.model))

        def step(x):
            row = dict(enumerate(np.clip((x - d.lo) / d.rng, 0.0, 1.0).tolist()))
            s = m.score_one(row)
            m.learn_one(row)
            return s
        return step
    if det_name == "window_iforest":
        w, D = d.w, len(d.mu)
        win = np.repeat(((train[-1:].astype(np.float32) - d.mu) / d.sd), w, axis=0)

        def step(x):
            nonlocal win
            win = np.concatenate([win[1:], ((x - d.mu) / d.sd).astype(np.float32)[None, :]])
            return -d.model.score_samples(win.reshape(1, -1))[0]
        return step
    if det_name in LEARNED:
        import torch
        w = d.w
        win = torch.from_numpy(np.repeat(((train[-1:].astype(np.float32) - d.mu) / d.sd), w, axis=0))
        model = d.model

        def step(x):
            nonlocal win
            xt = torch.from_numpy(((x - d.mu) / d.sd).astype(np.float32))
            win = torch.cat([win[1:], xt[None, :]])
            with torch.no_grad():
                return d._loss(model, win[None])[0].item()
        return step
    raise ValueError(det_name)


# ------------------------------------------------------------------ worker (one config, fresh process)
def worker(dataset, entity, det_name, tier):
    import numpy as np
    import psutil
    import torch  # noqa: F401  (before sklearn on Windows)
    import tracemalloc
    import yaml
    torch.set_num_threads(1)
    from ..detectors import REGISTRY, LEARNED as LRN
    from ..detectors import nn_common
    from ..runner.__main__ import load
    nn_common.EPOCHS = PROFILE_EPOCHS
    proc = psutil.Process()
    rss_import = proc.memory_info().rss / 2**20
    s = load(dataset, entity)
    te = s.meta["train_end"]
    train, test = s.values[:te], s.values[te:]
    kw = {}
    if det_name in LRN:
        kw["max_kb"] = yaml.safe_load(open(ROOT / "configs" / "budgets.yaml"))["tiers"][tier]["max_model_kb"]
    d = REGISTRY[det_name](seed=0, **kw)
    t0 = time.perf_counter()
    d.fit(train)
    fit_s = time.perf_counter() - t0
    gc.collect()
    rss_fit = proc.memory_info().rss / 2**20

    test = test.astype(np.float32)
    n_need = N_WARM + N_TIME
    stream = np.concatenate([test] * (n_need // len(test) + 1))[:n_need]
    step = make_stepper(det_name, d, train)

    # timer overhead (empty call)
    c0 = [time.perf_counter_ns() for _ in range(2000)]
    timer_ns = float(np.median(np.diff(c0)))

    rss_before = proc.memory_info().rss / 2**20
    rss_peak = rss_before
    tracemalloc.start()
    for i in range(N_WARM):
        step(stream[i])
    gc.collect()
    gc.disable()
    lat = np.empty(N_TIME)
    for k in range(N_TIME):
        x = stream[N_WARM + k]
        t = time.perf_counter_ns()
        step(x)
        lat[k] = time.perf_counter_ns() - t
        if k % 100 == 0:
            rss_peak = max(rss_peak, proc.memory_info().rss / 2**20)
    gc.enable()
    _, tm_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    # amortised adaptation overhead from batch scoring (same code path as the sweep)
    block = stream[:N_BLOCK]
    t_mode = {}
    for mode in ("none", "periodic_refit", "adaptive_threshold"):
        reps = []
        for _ in range(3):
            t = time.perf_counter()
            d.score_stream(block, mode)
            reps.append(time.perf_counter() - t)
        t_mode[mode] = float(np.median(reps))
    lat_us = lat / 1e3
    return dict(
        dataset=dataset, entity=entity, n_features=int(train.shape[1]), detector=det_name,
        tier=tier if det_name in LRN else "none", fit_epochs=PROFILE_EPOCHS if det_name in LRN else None,
        n_params=d.n_params(), model_bytes=d.model_bytes(), macs_per_sample=d.macs_per_sample(),
        over_budget=getattr(d, "over_budget", None),
        lat_median_us=float(np.median(lat_us)), lat_p95_us=float(np.percentile(lat_us, 95)),
        lat_p99_us=float(np.percentile(lat_us, 99)), lat_mean_us=float(lat_us.mean()), timer_overhead_us=timer_ns / 1e3,
        rss_after_import_mb=rss_import, rss_after_fit_mb=rss_fit, rss_stream_growth_mb=rss_peak - rss_before,
        tracemalloc_peak_kb=tm_peak / 1024,
        batch_us_per_sample_none=t_mode["none"] / N_BLOCK * 1e6,
        refit_overhead_us_per_sample=(t_mode["periodic_refit"] - t_mode["none"]) / N_BLOCK * 1e6,
        thr_overhead_us_per_sample=(t_mode["adaptive_threshold"] - t_mode["none"]) / N_BLOCK * 1e6,
        fit_s=fit_s, n_timed=N_TIME,
    )


# ------------------------------------------------------------------ driver
def env_report() -> str:
    import torch  # noqa: F401  (import before sklearn/pandas on Windows to avoid the DLL error)
    import psutil
    lines = [f"time: {time.strftime('%Y-%m-%d %H:%M:%S')}", f"os: {platform.platform()}", f"python: {sys.version.split()[0]}",
             f"machine: {platform.machine()}  processor: {platform.processor()}",
             f"logical cpus: {os.cpu_count()}  physical: {psutil.cpu_count(logical=False)}",
             f"ram total GB: {psutil.virtual_memory().total / 2**30:.1f}  available GB: {psutil.virtual_memory().available / 2**30:.1f}",
             f"cpu load % (1 s sample) before profiling: {psutil.cpu_percent(interval=1.0)}",
             f"thread env: {SINGLE_THREAD}",
             f"protocol: fresh subprocess per config; {N_WARM} warm-up + {N_TIME} timed samples; gc disabled while timing; "
             f"learned models trained {PROFILE_EPOCHS} epoch(s) (latency/size independent of weights); adapt=none per-sample; "
             "adaptation overhead = (batch time of mode - batch time of none)/block."]
    try:
        import cpuinfo  # optional
        lines.append("cpu: " + cpuinfo.get_cpu_info()["brand_raw"])
    except Exception:
        try:
            out = subprocess.run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"],
                                 capture_output=True, text=True, timeout=20).stdout.strip()
            lines.append("cpu: " + out)
        except Exception:
            lines.append("cpu: unknown")
    for lib in ("numpy", "pandas", "scipy", "sklearn", "torch", "river"):
        try:
            lines.append(f"{lib}: {__import__(lib).__version__}")
        except Exception:
            lines.append(f"{lib}: not importable")
    return "\n".join(lines) + "\n"


def configs(quick=False):
    cs = []
    for ds, e in SERIES:
        for det in STATS:
            cs.append((ds, e, det, "none"))
        for det in LEARNED:
            for t in TIERS:
                cs.append((ds, e, det, t))
    if quick:
        cs = [c for c in cs if c[0] == "nab" and c[2] in ("ewma", "hst", "quant_ae") and c[3] in ("none", "tiny")]
    return cs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", nargs=4, metavar=("DATASET", "ENTITY", "DETECTOR", "TIER"))
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--repeats", type=int, default=1, help="independent repeats of every config (different processes)")
    args = ap.parse_args()
    if args.worker:
        print("RESULT " + json.dumps(worker(*args.worker)))
        return
    import pandas as pd
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "env.txt").write_text(env_report())
    env = dict(os.environ, **SINGLE_THREAD, PYTHONPATH=str(ROOT))
    rows = []
    cs = configs(args.quick)
    for rep in range(args.repeats):
        for i, c in enumerate(cs):
            t0 = time.time()
            p = subprocess.run([sys.executable, "-m", "src.profiling.profile", "--worker", *c], cwd=ROOT, env=env,
                               capture_output=True, text=True)
            line = next((l for l in p.stdout.splitlines() if l.startswith("RESULT ")), None)
            if p.returncode != 0 or line is None:
                print(f"FAILED {c}: {p.stderr[-300:]}", flush=True)
                continue
            r = json.loads(line[7:])
            r["repeat"] = rep
            rows.append(r)
            print(f"[{rep + 1}.{i + 1}/{len(cs)}] {c} median {r['lat_median_us']:.1f}us p95 {r['lat_p95_us']:.1f}us "
                  f"{time.time() - t0:.0f}s", flush=True)
            pd.DataFrame(rows).to_csv(OUT / "profiling.csv", index=False)
    print("wrote", OUT / "profiling.csv")


if __name__ == "__main__":
    main()
