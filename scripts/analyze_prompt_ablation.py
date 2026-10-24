"""Paired analysis: cwe vs nocwe prompt runs (verdicts, discrimination, L38 features).

Usage: python scripts/analyze_prompt_ablation.py [cwe_run_dir] [nocwe_run_dir]
       (dirs under results/prompt_ablation/)
"""
import json, sys
import numpy as np
from scipy.stats import binomtest, wilcoxon
from sklearn.metrics import roc_auc_score

R = str(__import__("pathlib").Path(__file__).resolve().parent.parent / "results")
load = lambda d: {(r := json.loads(l))["id"]: r for l in open(f"{R}/prompt_ablation/{d}/results.jsonl")}
A = load(sys.argv[1] if len(sys.argv) > 1 else "cwe_full_20261021_064712")
B = load(sys.argv[2] if len(sys.argv) > 2 else "nocwe_full_20261021_064656")
assert A.keys() == B.keys()
ids = list(A)

def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z**2 / n
    c = (p + z**2 / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / d
    return c - h, c + h

def mcnemar(a, b):
    n01 = sum(x and not y for x, y in zip(a, b)); n10 = sum(y and not x for x, y in zip(a, b))
    p = binomtest(min(n01, n10), n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
    return n01, n10, p

print("=== Verdict rates ===")
for sp in ["patched", "vulnerable"]:
    k = [i for i in ids if A[i]["split"] == sp]
    a = [A[i]["predicted_vuln"] for i in k]; b = [B[i]["predicted_vuln"] for i in k]
    n01, n10, p = mcnemar(a, b)
    lo_a, hi_a = wilson(sum(a), len(k)); lo_b, hi_b = wilson(sum(b), len(k))
    print(f"{sp:<10} n={len(k)}  cwe {sum(a)} ({sum(a)/len(k):.1%}, CI {lo_a:.1%}-{hi_a:.1%})  "
          f"nocwe {sum(b)} ({sum(b)/len(k):.1%}, CI {lo_b:.1%}-{hi_b:.1%})  "
          f"flagged->safe {n01}  safe->flagged {n10}  McNemar p={p:.2g}")

def disc(D):
    y = [D[i]["split"] == "vulnerable" for i in ids]; pred = [D[i]["predicted_vuln"] for i in ids]
    tpr = np.mean([p for p, t in zip(pred, y) if t]); fpr = np.mean([p for p, t in zip(pred, y) if not t])
    # graded score: +confidence_score if flagged, -score if not (from raw JSON)
    sc = []
    for i in ids:
        m = __import__("re").search(r'"confidence_score"\s*:\s*(\d+)', D[i]["raw_output"])
        s = int(m.group(1)) if m else 5
        sc.append(s if D[i]["predicted_vuln"] else -s)
    return tpr, fpr, tpr - fpr, roc_auc_score(y, sc)
print("\n=== Discrimination (V vs P) ===")
for name, D in [("cwe", A), ("nocwe", B)]:
    tpr, fpr, j, auc = disc(D)
    print(f"{name:<6} TPR {tpr:.1%}  FPR {fpr:.1%}  Youden J {j:+.3f}  AUROC(signed confidence) {auc:.3f}")

print("\n=== L38 feature activations (final prompt token), paired ===")
for sp in ["patched", "vulnerable", "all"]:
    k = [i for i in ids if sp == "all" or A[i]["split"] == sp]
    for f in ["13151", "10858"]:
        x = np.array([A[i]["feature_acts"][f] for i in k]); y = np.array([B[i]["feature_acts"][f] for i in k])
        w = wilcoxon(y, x)
        print(f"{sp:<10} f{f}: cwe {x.mean():.2f}±{x.std():.2f} (fires {np.mean(x>0):.1%})  nocwe {y.mean():.2f}±{y.std():.2f} "
              f"(fires {np.mean(y>0):.1%})  diff {np.mean(y-x):+.2f} ({np.mean(y-x)/x.mean():+.1%})  "
              f"lower w/o CWE {np.mean(y<x):.0%}  Wilcoxon p={w.pvalue:.2g}")

print("\n=== Parse errors ===")
for name, D in [("cwe", A), ("nocwe", B)]:
    print(name, sum(D[i]["parse_error"] is not None for i in ids), "/", len(ids))

