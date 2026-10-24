"""
Baseline inference on Gemma-2.

Runs inference on CWE-Bench-Java and SecuriBench Micro, records the verdict
(flag rates: TPR on vulnerable, FPR on both negative classes), and caches
residual stream activations for all downstream analyses.

Usage:
    python baseline_inference.py [--model 2b|9b] [--limit N] [--no-cache] [--dataset cwe|securibench|all]

Outputs (each run gets its own directory):
    results/baseline/{model}_{YYYYMMDD_HHMMSS}/results.jsonl
    results/baseline/{model}_{YYYYMMDD_HHMMSS}/activations/{sample_id}.npz
"""

import argparse
from datetime import datetime
import json
import sys
from pathlib import Path

import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))
from core.config import (
    CWE_BENCH_ROOT, SV_BENCH_ROOT, BASELINE_DIR,
    MODEL_2B, MODEL_9B,
)
from core.data_loading import load_cwe_bench_java, load_securibench_micro, summary
from core.prompts import build_chat_messages
from core.model_runner import load_model, ResidualStreamExtractor, run_sample, parse_model_output


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def score_sample(parsed: dict) -> dict:
    """Extract the verdict fields from the parsed model output."""
    has_vuln = parsed.get("has_vulnerability", False)
    if isinstance(has_vuln, str):
        has_vuln = has_vuln.lower() == "true"

    return {
        "predicted_vuln": bool(has_vuln),
        "predicted_cwe":  parsed.get("cwe_class"),
        "confidence":     parsed.get("confidence"),
        "confidence_score": parsed.get("confidence_score"),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model",   choices=["2b", "9b"], default="2b")
    parser.add_argument("--limit",   type=int, default=None)
    parser.add_argument("--dataset", choices=["cwe", "securibench", "all"], default="all")
    parser.add_argument("--no-cache", action="store_true")
    args = parser.parse_args()

    model_id = MODEL_2B if args.model == "2b" else MODEL_9B
    run_id   = f"{args.model}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    run_dir  = BASELINE_DIR / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    output_path = run_dir / "results.jsonl"
    cache_dir   = run_dir / "activations"
    print(f"[baseline] Run dir: {run_dir}")

    samples = []
    if args.dataset in ("cwe", "all"):
        try:
            samples += load_cwe_bench_java(CWE_BENCH_ROOT)
        except FileNotFoundError as e:
            print(f"[WARNING] {e}")
    if args.dataset in ("securibench", "all"):
        try:
            samples += load_securibench_micro(SV_BENCH_ROOT)
        except FileNotFoundError as e:
            print(f"[WARNING] {e}")

    if not samples:
        print("No samples loaded.")
        sys.exit(1)

    if args.limit:
        samples = samples[: args.limit]

    summary(samples)

    tokenizer, model = load_model(model_id)
    device = str(next(model.parameters()).device)

    results = []
    if not args.no_cache:
        cache_dir.mkdir(parents=True, exist_ok=True)

    # Incremental JSONL writes; results survive if interrupted.
    with open(output_path, "w") as out_f, ResidualStreamExtractor(model) as extractor:
        for sample in tqdm(samples, desc="Baseline inference"):
            messages   = build_chat_messages(sample["method_body"], source=sample["source"])
            generated, activations = run_sample(tokenizer, model, messages, extractor, device=device)
            parsed     = parse_model_output(generated)

            scores     = score_sample(parsed)

            record = {
                "id":          sample["id"],
                "split":       sample["split"],
                "source":      sample["source"],
                "cwe_gt":      sample.get("cwe"),
                "cve_id":      sample.get("cve_id"),
                **scores,
                "raw_output":  generated,
                "parse_error": parsed.get("parse_error"),
            }
            results.append(record)
            out_f.write(json.dumps(record) + "\n")
            out_f.flush()

            if not args.no_cache and activations:
                act_path = cache_dir / f"{sample['id']}.npz"
                np.savez_compressed(
                    act_path,
                    **{f"layer_{l}": a.float().numpy() for l, a in activations.items()},
                )

    print_metrics(results, args.model)


def print_metrics(results: list[dict], model_tag: str):
    from collections import defaultdict
    groups = defaultdict(list)
    for r in results:
        groups[(r["source"], r["split"])].append(r)

    print(f"\n=== Baseline Metrics ({model_tag}) ===")

    for (source, split), name in [(("cwe_bench", "vulnerable"), "Vulnerable"),
                                  (("cwe_bench", "patched"),    "Patched")]:
        g = groups[(source, split)]
        if g:
            rate = sum(r["predicted_vuln"] for r in g) / len(g)
            print(f"  [cwe_bench]   {name:<12} N={len(g):3d}  {'TPR' if split == 'vulnerable' else 'FPR'}={rate:.1%}")

    # SecuriBench: report TPR (binary only, no CWE ground truth) and FPR on verified safe
    vuln_sec = groups[("securibench", "vulnerable")]
    if vuln_sec:
        tpr = sum(r["predicted_vuln"] for r in vuln_sec) / len(vuln_sec)
        print(f"  [securibench] Vulnerable   N={len(vuln_sec):3d}  TPR={tpr:.1%}  (binary, no CWE GT)")

    verified = groups[("securibench", "verified_safe")]
    if verified:
        fpr = sum(r["predicted_vuln"] for r in verified) / len(verified)
        print(f"  [securibench] Verified Safe N={len(verified):3d}  FPR={fpr:.1%}")

    print()


if __name__ == "__main__":
    main()
