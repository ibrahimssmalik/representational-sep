"""
Unembedding Weight Orthogonalisation.

Projects the FPR-candidate SAE feature directions (13151 and 10858) out of the
model's unembedding matrix W_U (lm_head.weight) and measures whether FPR drops.

Four conditions are run in a single model load:
    baseline    -- unmodified W_U
    ortho_13151 -- d_13151 projected out of W_U
    ortho_10858 -- d_10858 projected out of W_U
    ortho_both  -- both directions projected out (sequential)

Gemma-2 uses tied embeddings (lm_head.weight is embed_tokens.weight). W_U is
cloned and untied before modification so the input embedding table is never touched.

Outputs (results/weight_ortho/ortho_{model}_{timestamp}/ at the SAE-decomposition best layer,
         results/weight_ortho_layer{L}/ortho_{model}_{timestamp}/ with --layer-override L):
    meta.json          -- run parameters and direction norms
    ortho_results.json -- FPR and TPR for each condition
    sample_preds.json  -- per-sample predictions for each condition

Usage:
    python weight_orthogonalization.py --model 9b
    python weight_orthogonalization.py --model 9b --limit 100   # quick smoke-test
"""

import argparse
import gc
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))
from core.config import (
    CWE_BENCH_ROOT, SV_BENCH_ROOT,
    MODEL_2B, MODEL_9B,
    SAE_DECOMP_DIR, RESULTS_DIR,
)
from core.data_loading import load_cwe_bench_java, load_securibench_micro
from core.model_runner import load_model, parse_model_output
from core.prompts import build_chat_messages

MAX_NEW_TOKENS = 100


# ---------------------------------------------------------------------------
# W_U manipulation
# ---------------------------------------------------------------------------

def untie_lm_head(model) -> torch.Tensor:
    """
    Gemma-2 ties lm_head.weight to embed_tokens.weight. Clone it so we can
    modify W_U without corrupting the input embedding table.
    Returns the original weight tensor for later restoration.
    """
    original_weight = model.lm_head.weight.data.clone()
    if model.lm_head.weight is model.model.embed_tokens.weight:
        model.lm_head.weight = torch.nn.Parameter(
            original_weight.clone(), requires_grad=False
        )
    return original_weight


def restore_lm_head(model, original_weight: torch.Tensor):
    """Restore W_U to the original tied weight."""
    model.lm_head.weight.data.copy_(original_weight)


def project_out_direction(W: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
    """
    Remove the component along unit vector d from every row of W.
    W: (vocab_size, d_model)
    d: (d_model,) unit vector
    Returns W - (W @ d).unsqueeze(1) * d, in-place on W, also returned.
    """
    d = d / d.norm()                          # ensure unit norm
    d = d.to(dtype=W.dtype, device=W.device)
    proj = (W @ d)                            # (vocab_size,)
    W -= proj.unsqueeze(1) * d.unsqueeze(0)   # in-place
    return W


# ---------------------------------------------------------------------------
# SAE direction loading
# ---------------------------------------------------------------------------

def _release(model_tag: str) -> str:
    return "gemma-scope-2b-pt-res" if model_tag == "2b" else "gemma-scope-9b-pt-res"


def load_direction(release: str, sae_id: str, feature_id: int) -> np.ndarray:
    from sae_lens import SAE
    print(f"[weight_ortho] Loading SAE {sae_id} for feature {feature_id} ...")
    sae = SAE.from_pretrained(release=release, sae_id=sae_id, device="cpu")
    direction = sae.W_dec.detach().cpu().float().numpy()[feature_id]
    del sae
    gc.collect()
    norm = np.linalg.norm(direction)
    if norm > 0:
        direction = direction / norm
    print(f"[weight_ortho] Feature {feature_id} direction loaded (pre-norm: {norm:.4f})")
    return direction


# ---------------------------------------------------------------------------
# SAE decomp metadata
# ---------------------------------------------------------------------------

def find_sae_decomp_run(model_tag: str, run_dir: Path | None) -> Path:
    if run_dir is not None:
        p = Path(run_dir)
        if not p.exists():
            raise FileNotFoundError(f"--sae-decomp-dir {p} does not exist")
        return p
    candidates = sorted(
        d for d in SAE_DECOMP_DIR.iterdir()
        if d.is_dir() and d.name.startswith(f"{model_tag}_")
    )
    if not candidates:
        raise FileNotFoundError(f"No SAE decomposition run dirs in {SAE_DECOMP_DIR} for model={model_tag}")
    chosen = candidates[-1]
    print(f"[weight_ortho] Auto-selected SAE decomposition run: {chosen.name}")
    return chosen


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------

def run_inference(tokenizer, model, sample: dict, device: str) -> dict:
    messages = build_chat_messages(sample["method_body"], source=sample.get("source", "cwe_bench"))
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    prompt_len = inputs["input_ids"].shape[1]

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            temperature=None,
            top_p=None,
        )
    generated = tokenizer.decode(output_ids[0, prompt_len:], skip_special_tokens=True)
    parsed = parse_model_output(generated)
    return {
        "id":             sample.get("id", ""),
        "split":          sample["split"],
        "predicted_vuln": bool(parsed.get("has_vulnerability", False)),
        "parse_error":    parsed.get("parse_error"),
    }


def compute_rates(predictions: list[dict]) -> dict:
    patched = [p for p in predictions if p["split"] == "patched"]
    vuln    = [p for p in predictions if p["split"] == "vulnerable"]
    return {
        "fpr": sum(p["predicted_vuln"] for p in patched) / len(patched) if patched else None,
        "tpr": sum(p["predicted_vuln"] for p in vuln)    / len(vuln)    if vuln    else None,
        "n_patched":          len(patched),
        "n_vuln":             len(vuln),
        "n_patched_flagged":  sum(p["predicted_vuln"] for p in patched),
        "n_vuln_flagged":     sum(p["predicted_vuln"] for p in vuln),
    }


def run_condition(label: str, tokenizer, model, samples, device, out_dir) -> dict:
    """Run all samples for one W_U condition; save incrementally."""
    preds = []
    pred_path = out_dir / f"preds_{label}.json"

    for sample in tqdm(samples, desc=label):
        pred = run_inference(tokenizer, model, sample, device)
        preds.append(pred)

    with open(pred_path, "w") as f:
        json.dump(preds, f, indent=2)

    rates = compute_rates(preds)
    fpr_s = f"{rates['fpr']:.1%}" if rates["fpr"] is not None else "N/A"
    tpr_s = f"{rates['tpr']:.1%}" if rates["tpr"] is not None else "N/A"
    print(f"  [{label}]  FPR={fpr_s}  TPR={tpr_s}")
    return {"rates": rates, "predictions": preds}


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="W_U orthogonalisation")
    parser.add_argument("--model",       default="9b", choices=["2b", "9b"])
    parser.add_argument("--features",    type=int, nargs="+", default=[13151, 10858])
    parser.add_argument("--limit",       type=int, default=300,
                        help="Max samples per class (0 = all)")
    parser.add_argument("--seed",        type=int, default=42)
    parser.add_argument("--sae-decomp-dir",  type=Path, default=None)
    parser.add_argument("--layer-override", type=int, default=None,
                        help="Project directions from this layer's SAE instead of SAE decomp best_layer")
    parser.add_argument("--run-id",      type=str, default=None)
    args = parser.parse_args()

    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    print(f"[weight_ortho] model={args.model}  device={device}")

    # SAE decomp metadata: needed to know the SAE ID for the target layer
    sae_decomp_dir = find_sae_decomp_run(args.model, args.sae_decomp_dir)
    with open(sae_decomp_dir / "meta.json") as f:
        meta = json.load(f)
    best_layer = meta["best_layer"]
    sae_ids    = meta["sae_ids"]

    if args.layer_override is not None:
        n_layers = len(sae_ids)
        if not (0 <= args.layer_override < n_layers):
            parser.error(f"--layer-override {args.layer_override} out of range (0-{n_layers - 1})")
        target_layer = args.layer_override
        print(f"[weight_ortho] SAE decomp best layer: {best_layer}  |  override -> layer {target_layer}")
    else:
        target_layer = best_layer
        print(f"[weight_ortho] SAE decomp best layer: {best_layer}")

    sae_id  = sae_ids[str(target_layer)]
    release = _release(args.model)
    print(f"[weight_ortho] Target layer: {target_layer}  SAE: {sae_id}")

    directions: dict[int, torch.Tensor] = {}
    for fid in args.features:
        d = load_direction(release, sae_id, fid)
        directions[fid] = torch.from_numpy(d).float()

    # ortho_both applies both sequentially; order doesn't matter for near-orthogonal SAE directions
    conditions: list[tuple[str, list[int]]] = [("baseline", [])]
    for fid in args.features:
        conditions.append((f"ortho_{fid}", [fid]))
    if len(args.features) > 1:
        conditions.append(("ortho_both", list(args.features)))

    print("[weight_ortho] Loading datasets ...")
    samples_all = []
    for loader, root in [
        (load_cwe_bench_java,    CWE_BENCH_ROOT),
        (load_securibench_micro, SV_BENCH_ROOT),
    ]:
        try:
            samples_all += loader(root)
        except FileNotFoundError as e:
            print(f"  Warning: {e}")

    patched = [s for s in samples_all if s["split"] == "patched"    and s["source"] == "cwe_bench"]
    vuln    = [s for s in samples_all if s["split"] == "vulnerable"  and s["source"] == "cwe_bench"]

    rng   = np.random.default_rng(args.seed)
    limit = None if args.limit == 0 else args.limit
    if limit and len(patched) > limit:
        patched = [patched[i] for i in sorted(rng.choice(len(patched), limit, replace=False))]
    if limit and len(vuln) > limit:
        vuln    = [vuln[i]    for i in sorted(rng.choice(len(vuln),    limit, replace=False))]
    samples = patched + vuln
    print(f"[weight_ortho] Samples: patched={len(patched)}  vuln={len(vuln)}")

    model_id = MODEL_2B if args.model == "2b" else MODEL_9B
    tokenizer, model = load_model(model_id, device=device)

    # Untie lm_head from embed_tokens so we can modify W_U safely
    original_weight = untie_lm_head(model)
    print(f"[weight_ortho] W_U shape: {model.lm_head.weight.shape}  "
          f"(tied={model.lm_head.weight.data_ptr() == original_weight.data_ptr()})")

    run_id  = args.run_id or f"ortho_{args.model}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    folder  = "weight_ortho" if target_layer == best_layer else f"weight_ortho_layer{target_layer}"
    out_dir = RESULTS_DIR / folder / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[weight_ortho] Output → {out_dir}")

    all_results: dict[str, dict] = {}

    for label, feat_ids in conditions:
        print(f"\n[weight_ortho] === Condition: {label} ===")

        # Restore clean W_U, then apply the requested projections
        restore_lm_head(model, original_weight)
        for fid in feat_ids:
            d = directions[fid].to(device=model.lm_head.weight.device)
            project_out_direction(model.lm_head.weight.data, d)
            dot = float((model.lm_head.weight.data @ d.to(dtype=model.lm_head.weight.dtype)).abs().max())
            print(f"  Projected out feature {fid}: max residual dot: {dot:.2e}")

        result = run_condition(label, tokenizer, model, samples, device, out_dir)
        all_results[label] = {k: v for k, v in result.items() if k != "predictions"}

    restore_lm_head(model, original_weight)

    print("\n[weight_ortho] ── Summary ─────────────────────────────────")
    print(f"  {'Condition':<16}  {'FPR':>6}  {'TPR':>6}  {'ΔFPR':>7}")
    baseline_fpr = all_results["baseline"]["rates"]["fpr"]
    for label, res in all_results.items():
        fpr = res["rates"]["fpr"]
        tpr = res["rates"]["tpr"]
        delta = (fpr - baseline_fpr) if (fpr is not None and baseline_fpr is not None) else None
        fpr_s   = f"{fpr:.1%}"   if fpr   is not None else "N/A"
        tpr_s   = f"{tpr:.1%}"   if tpr   is not None else "N/A"
        delta_s = f"{delta:+.3f}" if delta is not None else "  --  "
        print(f"  {label:<16}  {fpr_s:>6}  {tpr_s:>6}  {delta_s:>7}")
    print("[weight_ortho] ─────────────────────────────────────────────")

    with open(out_dir / "ortho_results.json", "w") as f:
        json.dump(all_results, f, indent=2)

    sample_preds = {}
    for label, _ in conditions:
        pred_path = out_dir / f"preds_{label}.json"
        if pred_path.exists():
            with open(pred_path) as f:
                sample_preds[label] = json.load(f)
    with open(out_dir / "sample_preds.json", "w") as f:
        json.dump(sample_preds, f, indent=2)

    with open(out_dir / "meta.json", "w") as f:
        json.dump({
            "model":       args.model,
            "features":    args.features,
            "conditions":  [c[0] for c in conditions],
            "best_layer":  best_layer,
            "target_layer": target_layer,
            "sae_id":      sae_id,
            "n_patched":   len(patched),
            "n_vuln":      len(vuln),
            "limit":       args.limit,
            "seed":        args.seed,
            "timestamp":   datetime.now().isoformat(),
            "direction_norms": {
                str(fid): float(directions[fid].norm()) for fid in args.features
            },
        }, f, indent=2)

    print(f"\n[weight_ortho] Done → {out_dir}")


if __name__ == "__main__":
    main()
