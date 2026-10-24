"""
Baseline inference on Gemma-2.

Runs inference on CWE-Bench-Java and SecuriBench Micro, records TPR_SM-C,
SM-A, and FPR on both negative classes, and caches residual stream activations
for all downstream analyses.

Usage:
    python baseline_inference.py [--model 2b|9b] [--limit N] [--no-cache] [--dataset cwe|securibench|all]

Outputs (each run gets its own directory):
    results/baseline/{model}_{YYYYMMDD_HHMMSS}/results.jsonl
    results/baseline/{model}_{YYYYMMDD_HHMMSS}/activations/{sample_id}.npz
"""

import argparse
from datetime import datetime
import json
import openpyxl
import re
import sys
from pathlib import Path

import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))
from core.config import (
    CWE_BENCH_ROOT, SV_BENCH_ROOT, CWE_MAPPING_FILE, BASELINE_DIR,
    MODEL_2B, MODEL_9B,
)
from core.data_loading import load_cwe_bench_java, load_securibench_micro, summary
from core.prompts import build_chat_messages
from core.model_runner import load_model, ResidualStreamExtractor, run_sample, parse_model_output


# ---------------------------------------------------------------------------
# CWE-to-pillar mapping
# ---------------------------------------------------------------------------

_PILLAR_CLASSES = frozenset({
    "CWE-284", "CWE-435", "CWE-664", "CWE-682",
    "CWE-691", "CWE-693", "CWE-697", "CWE-703",
    "CWE-707", "CWE-710",
})

_CWE_PILLAR_MAP: dict[str, list[str]] | None = None


def _load_cwe_pillar_map() -> dict[str, list[str]]:
    global _CWE_PILLAR_MAP
    if _CWE_PILLAR_MAP is not None:
        return _CWE_PILLAR_MAP
    if not CWE_MAPPING_FILE.exists():
        _CWE_PILLAR_MAP = {}
        return {}
    try:
        wb = openpyxl.load_workbook(CWE_MAPPING_FILE, read_only=True, data_only=True)
        ws = wb.active
        mapping: dict[str, list[str]] = {}
        for row in ws.iter_rows(min_row=2, max_col=2, values_only=True):
            cwe_raw, pillar_raw = row
            if not cwe_raw or not pillar_raw:
                continue
            cwe_id = str(cwe_raw).replace("‑", "-").replace("‐", "-").strip().upper()
            pillar_str = str(pillar_raw).replace("，", ",")
            pillars = [f"CWE-{int(p.strip())}" for p in pillar_str.split(",") if p.strip()]
            mapping.setdefault(cwe_id, [])
            for p in pillars:
                if p not in mapping[cwe_id]:
                    mapping[cwe_id].append(p)
        wb.close()
        _CWE_PILLAR_MAP = mapping
    except Exception as e:
        print(f"[WARNING] Failed to load CWE mapping: {e}")
        _CWE_PILLAR_MAP = {}
    return _CWE_PILLAR_MAP


def _normalize_cwe(cwe: str) -> str:
    cwe = cwe.strip().upper().replace("‑", "-").replace("‐", "-")
    if ':' in cwe:
        cwe = cwe.split(':')[0].strip()
    cwe = cwe.replace(' ', '')
    # Strip leading zeros: CWE-022 -> CWE-22, CWE-079 -> CWE-79
    m = re.match(r'CWE-0*(\d+)$', cwe)
    return f'CWE-{m.group(1)}' if m else cwe


def _map_to_pillars(cwe: str) -> set[str]:
    cwe = _normalize_cwe(cwe)
    if cwe in _PILLAR_CLASSES:
        return {cwe}
    mapping = _load_cwe_pillar_map()
    if cwe in mapping:
        return set(mapping[cwe])
    return {cwe}


def cwe_matches(detected: str | None, expected: str | None) -> bool:
    """True if detected CWE matches expected when both are mapped to CWE-1000 pillars."""
    if not detected or not expected:
        return False
    expected_pillars = set()
    for e in expected.split(','):
        expected_pillars |= _map_to_pillars(e.strip())
    for d in detected.split(','):
        if _map_to_pillars(d.strip()) & expected_pillars:
            return True
    return False


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def score_sample(parsed: dict, ground_truth_vuln: bool, ground_truth_cwe: str | None) -> dict:
    """
    SM-A: correct binary detection (vulnerable/safe).
    SM-C (TPR_SM-C): SM-A AND CWE pillar class matches ground truth.
    For negative samples, SM-A = SM-C = not predicted vulnerable.
    """
    has_vuln = parsed.get("has_vulnerability", False)
    if isinstance(has_vuln, str):
        has_vuln = has_vuln.lower() == "true"
    predicted_vuln = bool(has_vuln)
    predicted_cwe  = parsed.get("cwe_class")

    if ground_truth_vuln:
        sm_a = predicted_vuln
        sm_c = predicted_vuln and cwe_matches(predicted_cwe, ground_truth_cwe)
    else:
        sm_a = not predicted_vuln
        sm_c = not predicted_vuln

    return {
        "sm_a":           sm_a,
        "sm_c":           sm_c,
        "predicted_vuln": predicted_vuln,
        "predicted_cwe":  predicted_cwe,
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

            is_vuln_gt = sample["split"] == "vulnerable"
            scores     = score_sample(parsed, is_vuln_gt, sample.get("cwe"))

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

    # CWE-Bench-Java: report both SM-A and TPR_SM-C (CWE classification matters)
    vuln_cwe = groups[("cwe_bench", "vulnerable")]
    if vuln_cwe:
        sm_a = sum(r["sm_a"] for r in vuln_cwe) / len(vuln_cwe)
        sm_c = sum(r["sm_c"] for r in vuln_cwe) / len(vuln_cwe)
        print(f"  [cwe_bench]   Vulnerable   N={len(vuln_cwe):3d}  SM-A={sm_a:.1%}  TPR_SM-C={sm_c:.1%}")

    patched = groups[("cwe_bench", "patched")]
    if patched and vuln_cwe:
        # patch_pct (prior paper definition): among methods detected as vulnerable
        # in the vulnerable version, what fraction are also flagged in the patched version?
        patched_lookup = {r["id"].replace("_patched", ""): r for r in patched}
        detected_vuln = [r for r in vuln_cwe if r["predicted_vuln"]]
        fps = sum(
            1 for r in detected_vuln
            if patched_lookup.get(r["id"].replace("_vulnerable", ""), {}).get("predicted_vuln", False)
        )
        patch_pct = fps / len(detected_vuln) if detected_vuln else 0.0
        print(f"  [cwe_bench]   Patched CVEs N={len(patched):3d}  patch_pct={patch_pct:.1%}  (of {len(detected_vuln)} detected vuln methods)")

    # SecuriBench: report TPR (binary only, no CWE ground truth) and FPR on verified safe
    vuln_sec = groups[("securibench", "vulnerable")]
    if vuln_sec:
        tpr = sum(r["sm_a"] for r in vuln_sec) / len(vuln_sec)
        print(f"  [securibench] Vulnerable   N={len(vuln_sec):3d}  TPR={tpr:.1%}  (binary, no CWE GT)")

    verified = groups[("securibench", "verified_safe")]
    if verified:
        fpr = sum(r["predicted_vuln"] for r in verified) / len(verified)
        print(f"  [securibench] Verified Safe N={len(verified):3d}  FPR={fpr:.1%}")

    print()


if __name__ == "__main__":
    main()
