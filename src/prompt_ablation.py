"""
Prompt ablation: does removing the CWE request from the prompt reduce FPR?

Runs Gemma-2-9B-IT on CWE-Bench-Java V and P samples with one of two prompts:
    cwe    -- the original CWE-Bench template (baseline prompt)
    nocwe  -- identical, minus the CWE-1000 instruction and the cwe_class field

Run both prompts on the same samples (two jobs, can run in parallel) and compare
per sample (paired / McNemar) rather than against the baseline numbers,
which came from a different machine and library versions.

Also records, at the final prompt token, the layer-38 SAE activations of the
features whose gradient attribution pointed at the " CWE" token (13151, 10858).
This tests the claim directly: if the CWE token drives these
features, they should drop under the nocwe prompt.

Outputs (RESULTS_DIR / prompt_ablation / {prompt}_{subset}_{timestamp}/):
    meta.json       -- run parameters, sample count, SAE id
    results.jsonl   -- per-sample prediction, raw output, feature activations

Usage:
    python prompt_ablation.py --prompt nocwe                 # full population
    python prompt_ablation.py --prompt cwe
    python prompt_ablation.py --prompt nocwe --subset 300    # same 300V+300P as steering/weight_ortho
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))
from core.config import CWE_BENCH_ROOT, MODEL_9B, SAE_DECOMP_DIR, RESULTS_DIR
from core.data_loading import load_cwe_bench_java
from core.model_runner import ResidualStreamExtractor, load_model, parse_model_output, run_sample
from core.prompts import build_chat_messages

PROMPT_SOURCE = {"cwe": "cwe_bench", "nocwe": "cwe_bench_nocwe"}
MAX_NEW_TOKENS = 256   # matches baseline inference


def select_samples(subset: int | None, seed: int) -> tuple[list[dict], list[dict]]:
    """Same selection as activation_steering.py / weight_orthogonalization.py, so --subset 300
    reproduces the intervention experiments' 300V+300P exactly."""
    samples = load_cwe_bench_java(CWE_BENCH_ROOT)
    patched = [s for s in samples if s["split"] == "patched"]
    vuln    = [s for s in samples if s["split"] == "vulnerable"]
    if subset:
        rng = np.random.default_rng(seed)
        if len(patched) > subset:
            patched = [patched[i] for i in sorted(rng.choice(len(patched), subset, replace=False))]
        if len(vuln) > subset:
            vuln    = [vuln[i]    for i in sorted(rng.choice(len(vuln),    subset, replace=False))]
    return patched, vuln


def load_sae_encoder(layer: int, device: str):
    from sae_lens import SAE
    sae_decomp_runs = sorted(d for d in SAE_DECOMP_DIR.iterdir() if d.is_dir() and d.name.startswith("9b_"))
    with open(sae_decomp_runs[-1] / "meta.json") as f:
        sae_id = json.load(f)["sae_ids"][str(layer)]
    sae = SAE.from_pretrained(release="gemma-scope-9b-pt-res", sae_id=sae_id, device=device).eval()
    return sae, sae_id


def main():
    parser = argparse.ArgumentParser(description="Prompt ablation: no-CWE prompt experiment")
    parser.add_argument("--prompt",   required=True, choices=["cwe", "nocwe"])
    parser.add_argument("--subset",   type=int, default=None,
                        help="Samples per class (seed-42, same draw as steering/weight_ortho). Omit for all.")
    parser.add_argument("--seed",     type=int, default=42)
    parser.add_argument("--layer",    type=int, default=38)
    parser.add_argument("--features", type=int, nargs="+", default=[13151, 10858])
    parser.add_argument("--run-id",   type=str, default=None)
    args = parser.parse_args()

    patched, vuln = select_samples(args.subset, args.seed)
    samples = patched + vuln
    tag     = f"sub{args.subset}" if args.subset else "full"
    run_id  = args.run_id or f"{args.prompt}_{tag}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    out_dir = RESULTS_DIR / "prompt_ablation" / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[prompt_abl] prompt={args.prompt}  patched={len(patched)}  vuln={len(vuln)}", flush=True)
    print(f"[prompt_abl] Output → {out_dir}", flush=True)

    tokenizer, model = load_model(MODEL_9B)
    device = str(next(model.parameters()).device)
    sae, sae_id = load_sae_encoder(args.layer, device)

    with open(out_dir / "meta.json", "w") as f:
        json.dump({
            "prompt":         args.prompt,
            "source":         PROMPT_SOURCE[args.prompt],
            "subset":         args.subset,
            "seed":           args.seed,
            "n_patched":      len(patched),
            "n_vuln":         len(vuln),
            "max_new_tokens": MAX_NEW_TOKENS,
            "layer":          args.layer,
            "sae_id":         sae_id,
            "features":       args.features,
            "timestamp":      datetime.now().isoformat(),
        }, f, indent=2)

    results = []
    with ResidualStreamExtractor(model) as extractor, open(out_dir / "results.jsonl", "w") as f:
        for s in tqdm(samples, desc=f"prompt_abl {args.prompt}"):
            messages = build_chat_messages(s["method_body"], source=PROMPT_SOURCE[args.prompt])
            generated, acts = run_sample(tokenizer, model, messages, extractor,
                                         max_new_tokens=MAX_NEW_TOKENS, device=device)
            with torch.no_grad():
                feat = sae.encode(acts[args.layer].float().to(device)[None])[0, args.features]
            parsed = parse_model_output(generated)
            record = {
                "id":             s["id"],
                "split":          s["split"],
                "predicted_vuln": bool(parsed.get("has_vulnerability", False)),
                "predicted_cwe":  parsed.get("cwe_class"),
                "parse_error":    parsed.get("parse_error"),
                "feature_acts":   {str(fid): float(a) for fid, a in zip(args.features, feat.tolist())},
                "raw_output":     generated,
            }
            results.append(record)
            f.write(json.dumps(record) + "\n")
            f.flush()

    p = [r for r in results if r["split"] == "patched"]
    v = [r for r in results if r["split"] == "vulnerable"]
    print(f"\n[prompt_abl] === prompt={args.prompt} ===")
    print(f"  FPR = {sum(r['predicted_vuln'] for r in p)}/{len(p)} = {sum(r['predicted_vuln'] for r in p) / len(p):.1%}")
    print(f"  TPR = {sum(r['predicted_vuln'] for r in v)}/{len(v)} = {sum(r['predicted_vuln'] for r in v) / len(v):.1%}")
    print(f"  parse errors = {sum(r['parse_error'] is not None for r in results)}/{len(results)}")
    for fid in args.features:
        a = np.array([r["feature_acts"][str(fid)] for r in results])
        print(f"  L{args.layer} f{fid}: fires {np.mean(a > 0):.1%}, mean {a.mean():.3f}")
    print(f"[prompt_abl] Done → {out_dir}")


if __name__ == "__main__":
    main()
