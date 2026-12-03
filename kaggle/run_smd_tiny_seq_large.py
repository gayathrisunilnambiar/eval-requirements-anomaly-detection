"""Kaggle job: the 12 missing SMD x tiny_seq x large-tier fits (36 score files), see kaggle/README.md.

Run in a Kaggle notebook cell (path as shown by the Input panel; for your upload it is):
    %run /kaggle/input/<dataset-path>/edge_ad_code/kaggle/run_smd_tiny_seq_large.py
Or paste this whole file into a cell. The code and the SMD subset are found automatically under /kaggle/input
(any layout), outputs go to /kaggle/working/scores and are zipped to /kaggle/working/scores_smd_tiny_seq_large.zip.

Runs up to WORKERS fits in parallel (independent processes, hash-sharded); output is streamed to the cell.
Environment switches: DRY_RUN=1 prints the plan only; KAGGLE_INPUT / KAGGLE_WORK override the roots (for local tests).
"""
import glob
import os
import platform
import shutil
import subprocess
import sys
import threading
from pathlib import Path

INPUT = os.environ.get("KAGGLE_INPUT", "/kaggle/input")
WORK = Path(os.environ.get("KAGGLE_WORK", "/kaggle/working"))
WORKERS = max(1, min(4, (os.cpu_count() or 1)))

code = next((Path(p).parents[2] for p in sorted(glob.glob(f"{INPUT}/**/src/runner/__main__.py", recursive=True))), None)
smd = next(iter(sorted(glob.glob(f"{INPUT}/**/ServerMachineDataset", recursive=True))), None)
assert code, f"code not found under {INPUT} (needs <dir>/src/runner/__main__.py)"
assert smd, f"SMD subset not found under {INPUT} (needs a ServerMachineDataset folder)"
todo = code / "kaggle" / "todo_smd_tiny_seq_large.txt"
assert todo.exists(), f"missing {todo}"
(WORK / "scores").mkdir(parents=True, exist_ok=True)

env = dict(
    os.environ,
    EDGE_AD_SMD_DIR=str(smd),
    EDGE_AD_OUT_DIR=str(WORK / "scores"),
    EDGE_AD_CACHE_DIR=str(WORK / "cache"),
    PYTHONPATH=str(code),
    PYTHONUNBUFFERED="1",
    GIT_COMMIT=os.environ.get("GIT_COMMIT", "no-git"),
    OMP_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
)
try:
    import torch, sklearn, numpy  # noqa: E401
    print("versions: torch", torch.__version__, "| sklearn", sklearn.__version__, "| numpy", numpy.__version__,
          "|", platform.platform(), "| cpus", os.cpu_count(), flush=True)
except Exception as e:  # versions are informational only
    print("could not read library versions:", e)
print("code:", code, "\nsmd :", smd, "\nout :", WORK / "scores", flush=True)

base = [sys.executable, "-u", "-m", "src.runner", "--drift", "clean", "--tiers", "large", "--detectors", "tiny_seq",
        "--datasets", "smd", "--only-file", str(todo)]


def stream(cmd, tag):
    """Run cmd, print its output line by line (a plain subprocess would not show up in a notebook cell)."""
    p = subprocess.Popen(cmd, cwd=code, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in p.stdout:
        print(f"{tag}{line}", end="", flush=True)
    return p.wait()


print("\n--- plan (expect: planned runs: 36 ... model fits needed: 12) ---", flush=True)
assert stream(base, "") == 0, "dry run failed"
if os.environ.get("DRY_RUN"):
    sys.exit(0)

print(f"\n--- running with {WORKERS} parallel workers ---", flush=True)
codes = [None] * WORKERS


def worker(i):
    codes[i] = stream(base + ["--shard", f"{i}/{WORKERS}", "--yes"], f"[w{i}] ")


threads = [threading.Thread(target=worker, args=(i,)) for i in range(WORKERS)]
[t.start() for t in threads]
[t.join() for t in threads]
print("worker exit codes:", codes, flush=True)

n = len(list((WORK / "scores").glob("*.npz")))
print(f"\nscore files written: {n} (expected 36)", flush=True)
if n != 36 or any(codes):
    print("INCOMPLETE: re-run this cell; finished files are skipped and only the missing fits are redone.")
shutil.make_archive(str(WORK / "scores_smd_tiny_seq_large"), "zip", WORK / "scores")
print("zipped ->", WORK / "scores_smd_tiny_seq_large.zip (download it from the notebook Output tab)")
