"""How different is the learned autoencoder's score from the no-learning static_z score?

Per entity (clean data, no adaptation, seed 0, tiny tier) Spearman rank correlation between the two score streams.
A value near 1 means the autoencoder ranks time steps almost exactly like the fixed-baseline score.
Output: results/metrics/score_similarity.csv (per entity) and score_similarity_summary.csv (per dataset).

Usage: python -m src.analysis.score_similarity
"""
from __future__ import annotations
import csv
import glob
import os

import numpy as np
from scipy.stats import spearmanr

SCORES = "results/scores"
OUT = "results/metrics"


def main() -> None:
    import sys
    scores = sys.argv[1] if len(sys.argv) > 1 else SCORES
    tag = f"_{sys.argv[2]}" if len(sys.argv) > 2 else ""
    rows = []
    for f in sorted(glob.glob(f"{scores}/*--quant_ae--tiny--none--clean--s0.npz")):
        g = f.replace("quant_ae--tiny", "static_z--none")
        if not os.path.exists(g):
            continue
        a = np.load(f, allow_pickle=True)["scores"]
        b = np.load(g, allow_pickle=True)["scores"]
        if len(a) != len(b):
            continue
        ds, ent = os.path.basename(f).split("--")[:2]
        rows.append({"dataset": ds, "entity": ent, "spearman": float(spearmanr(a, b).correlation)})
    with open(f"{OUT}/score_similarity{tag}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["dataset", "entity", "spearman"])
        w.writeheader()
        w.writerows(rows)
    with open(f"{OUT}/score_similarity_summary{tag}.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["dataset", "n_entities", "median_spearman", "min_spearman", "frac_above_0.99"])
        for ds in sorted({r["dataset"] for r in rows}):
            v = np.array([r["spearman"] for r in rows if r["dataset"] == ds])
            w.writerow([ds, len(v), round(float(np.nanmedian(v)), 3), round(float(np.nanmin(v)), 3),
                        round(float(np.mean(v > 0.99)), 2)])
    print(open(f"{OUT}/score_similarity_summary{tag}.csv").read())


if __name__ == "__main__":
    main()
