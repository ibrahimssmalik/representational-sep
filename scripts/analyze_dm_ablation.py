"""Analysis of the difference-of-means ablation run (src/sae_ablation.py --mode dm).

Usage: python scripts/analyze_dm_ablation.py results/sae_ablation/dm_ablation_9b_<ts>
"""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import binomtest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
BASELINE = ROOT / "results" / "baseline" / "9b_20260728_000241"
DIRECTIONS = ROOT / "results" / "sae_ablation" / "dm_directions_9b.npz"

run = Path(sys.argv[1])
preds = json.load(open(run / "sample_preds.json"))
conditions = list(preds)
base = {p["id"]: p["predicted_vuln"] for p in preds["baseline"]}

print(f"=== Verdicts ({run.name}) ===")
for c in conditions:
    for sp, name in [("patched", "FPR"), ("vulnerable", "TPR")]:
        ps = [p for p in preds[c] if p["split"] == sp]
        k = sum(p["predicted_vuln"] for p in ps)
        to_safe = sum(base[p["id"]] and not p["predicted_vuln"] for p in ps)
        to_vuln = sum(p["predicted_vuln"] and not base[p["id"]] for p in ps)
        p_mc = binomtest(min(to_safe, to_vuln), to_safe + to_vuln, 0.5).pvalue if to_safe + to_vuln else 1.0
        print(f"  {c:<14} {name} {k}/{len(ps)} ({k / len(ps):.1%})  "
              f"flagged->safe {to_safe}  safe->flagged {to_vuln}  McNemar p={p_mc:.2g}")
    n_err = sum(p["parse_error"] is not None for p in preds[c])
    print(f"  {c:<14} parse errors {n_err}/{len(preds[c])}")

rows = {r["id"]: r for r in map(json.loads, open(BASELINE / "results.jsonl"))}
D = np.load(DIRECTIONS)
tr_ids = list(D["train_ids"])
acts = {c: np.load(run / f"acts_{c}.npz") for c in conditions if (run / f"acts_{c}.npz").exists()}
ev_ids = list(acts["baseline"]["ids"])
layers = [int(L) for L in acts["baseline"]["layers"]]
y_tr = np.array([rows[i]["split"] == "vulnerable" for i in tr_ids])
y_ev = acts["baseline"]["splits"] == "vulnerable"
g_ev = np.array([rows[i]["cve_id"] for i in ev_ids])

probe = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=3000))
cv_rand = StratifiedKFold(5, shuffle=True, random_state=42)
cv_grp = StratifiedGroupKFold(5, shuffle=True, random_state=42)
mean_diff = lambda X: X[y_ev].mean(0) - X[~y_ev].mean(0)

print(f"\n=== Per-layer checks (eval: {len(set(g_ev))} CVEs; train: {len(tr_ids)} samples) ===")
for i, L in enumerate(layers):
    u = D["directions"][L].astype(np.float64)
    X = {c: a["acts"][:, i].astype(np.float64) for c, a in acts.items()}
    dev = mean_diff(X["baseline"])
    print(f"\nL{L}: cos(train dir, eval mean diff) {dev @ u / np.linalg.norm(dev):+.3f}   |eval mean diff| "
          + "  ".join(f"{c} {np.linalg.norm(mean_diff(X[c])):.1f}" for c in X))

    X_tr = np.stack([np.load(BASELINE / "activations" / f"{k}.npz")[f"layer_{L}"] for k in tr_ids]).astype(np.float64)
    full = probe().fit(X_tr, y_tr)
    erased = probe().fit(X_tr - np.outer(X_tr @ u, u), y_tr)
    for c in X:
        # erased probe only where this condition removed layer L's own direction
        m = erased if c == "dm_layerwise" or (c == "dm_L18" and L == 18) else full
        a_tr = roc_auc_score(y_ev, m.decision_function(X[c]))
        a_rand = cross_val_score(probe(), X[c], y_ev, cv=cv_rand, scoring="roc_auc").mean()
        a_grp = cross_val_score(probe(), X[c], y_ev, cv=cv_grp, groups=g_ev, scoring="roc_auc").mean()
        print(f"  {c:<14} train-fitted probe {a_tr:.3f}   fresh probe: random folds {a_rand:.3f}  CVE-grouped {a_grp:.3f}")
    sys.stdout.flush()
