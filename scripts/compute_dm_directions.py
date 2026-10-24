"""Fit per-layer V-vs-P difference-of-means directions from the baseline cache.

Output: results/sae_ablation/dm_directions_9b.npz
Usage:  python scripts/compute_dm_directions.py
"""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from core.config import BASELINE_DIR, RESULTS_DIR
from prompt_ablation import select_samples

RUN = BASELINE_DIR / "9b_20260728_000241"
N_LAYERS = 42

patched, vuln = select_samples(300, 42)
eval_ids = {s["id"] for s in patched + vuln}

rows = [json.loads(l) for l in open(RUN / "results.jsonl")]
train = [r for r in rows if r["source"] == "cwe_bench"
         and r["split"] in ("vulnerable", "patched") and r["id"] not in eval_ids]
assert len(eval_ids) == 600 and not eval_ids & {r["id"] for r in train}
y = np.array([r["split"] == "vulnerable" for r in train])
print(f"train: V={y.sum()} P={(~y).sum()}  (eval set of {len(eval_ids)} excluded)")

acts = [np.load(RUN / "activations" / f"{r['id']}.npz") for r in train]
directions = np.zeros((N_LAYERS, acts[0]["layer_0"].shape[0]), dtype=np.float32)
dm_norms = np.zeros(N_LAYERS)
for l in range(N_LAYERS):
    X = np.stack([a[f"layer_{l}"] for a in acts]).astype(np.float64)
    dm = X[y].mean(0) - X[~y].mean(0)
    dm_norms[l] = np.linalg.norm(dm)
    directions[l] = dm / dm_norms[l]

out = RESULTS_DIR / "sae_ablation" / "dm_directions_9b.npz"
np.savez(out, directions=directions, dm_norms=dm_norms,
         train_ids=np.array([r["id"] for r in train]), eval_ids=np.array(sorted(eval_ids)))
print(f"saved {out}")
print("  |mean diff| by layer:", " ".join(f"L{l}:{dm_norms[l]:.1f}" for l in (0, 6, 12, 18, 24, 30, 36, 41)))
