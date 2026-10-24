"""
Activation Steering.

Causally validates the FPR-mechanism features found in SAE decomposition by injecting
steering vectors at the best SAE layer during model inference, then measuring
how predictions shift.

Two experiments:
  Negative α: steer patched-code activations toward "safe" (FPR reduction)
  Positive α: steer safe code toward "vulnerable" (sensitivity check)

Outputs (results/steering/{model}_{timestamp}/ at the SAE-decomposition best layer,
         results/steering_layer{L}/{model}_{timestamp}/ with --layer-override L):
    meta.json              -- run parameters and selected features
    steering_curve.json    -- {alpha: {fpr, tpr, n_patched, n_vuln, ...}}
    sample_preds.json      -- per-sample per-alpha predictions

Usage:
    python activation_steering.py --model 9b
    python activation_steering.py --model 9b --features 13151 10858
    python activation_steering.py --model 9b --alpha-max 150 --n-alpha 16 --limit 100
    python activation_steering.py --model 9b --layer-override 41   # hook layer 41 instead of SAE decomposition best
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
    SAE_WIDTH,
)
from core.data_loading import load_cwe_bench_java, load_securibench_micro
from core.model_runner import load_model, parse_model_output
from core.prompts import build_chat_messages

MAX_NEW_TOKENS = 100   # enough to capture has_vulnerability field in the JSON response


# ---------------------------------------------------------------------------
# Steering hook
# ---------------------------------------------------------------------------

def make_steering_hook(direction: torch.Tensor, alpha: float):
    """Add alpha * direction to the hidden states at the hooked layer output."""
    def hook(module, input, output):
        if isinstance(output, torch.Tensor):
            # Layer returned a bare tensor (some transformers versions / use_cache=False)
            return output + alpha * direction.to(device=output.device, dtype=output.dtype)

        # Newer transformers wraps output in ModelOutput; tuple() converts it safely.
        # output[1:] on a dataclass returns a Tensor, not a tuple, which breaks concatenation.
        out_tuple = output if isinstance(output, tuple) else tuple(output)
        hidden = out_tuple[0]
        hidden = hidden + alpha * direction.to(device=hidden.device, dtype=hidden.dtype)
        return (hidden,) + out_tuple[1:]
    return hook


# ---------------------------------------------------------------------------
# SAE direction loading
# ---------------------------------------------------------------------------

def _release(model_tag: str) -> str:
    return "gemma-scope-2b-pt-res" if model_tag == "2b" else "gemma-scope-9b-pt-res"


def load_direction(release: str, sae_id: str, feature_id: int) -> np.ndarray:
    """Return unit-normalised W_dec[feature_id, :] from the named SAE."""
    from sae_lens import SAE
    print(f"[steering] Loading SAE {sae_id} for feature {feature_id} ...")
    sae = SAE.from_pretrained(release=release, sae_id=sae_id, device="cpu")
    direction = sae.W_dec.detach().cpu().float().numpy()[feature_id]  # [d_model]
    del sae
    gc.collect()
    norm = np.linalg.norm(direction)
    if norm > 0:
        direction = direction / norm
    print(f"[steering] Direction loaded (norm before normalisation: {norm:.4f})")
    return direction


# ---------------------------------------------------------------------------
# SAE decomp metadata helpers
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
        raise FileNotFoundError(
            f"No SAE decomposition run directories in {SAE_DECOMP_DIR} for model={model_tag}"
        )
    chosen = candidates[-1]
    print(f"[steering] Auto-selected SAE decomposition run: {chosen.name}")
    return chosen


def find_fpr_features(sae_decomp_dir: Path, meta: dict) -> list[int]:
    """
    From three_way_profiles.json at best layer, return feature IDs that satisfy
    the FPR mechanism pattern:
        H0(1) not rejected: vuln not > patched   (context-sensitive, p > 0.05)
        H0(2) rejected:     patched > verified   (fires above verified baseline, p < 0.05)
    Preserves SAE decomp ranking order (descending |t_filt|).
    """
    best_layer = meta["best_layer"]
    profiles_path = sae_decomp_dir / "three_way_profiles.json"
    if not profiles_path.exists():
        raise FileNotFoundError(f"three_way_profiles.json not found in {sae_decomp_dir}")
    with open(profiles_path) as f:
        profiles = json.load(f)

    layer_profiles = profiles.get(str(best_layer), [])
    fpr_feats = []
    for entry in layer_profiles:
        tvp = entry["test_vuln_vs_patched"]
        tpv = entry["test_patched_vs_verified"]
        context_sensitive = (tvp["p"] is not None and tvp["p"] > 0.05)
        fires_above_verif  = (tpv["p"] is not None and tpv["p"] < 0.05)
        if context_sensitive and fires_above_verif:
            fpr_feats.append(entry["feature_id"])

    if fpr_feats:
        print(f"[steering] Auto-detected FPR mechanism features at layer {best_layer}: {fpr_feats}")
        return fpr_feats

    fallback = meta["layer_summary"][str(best_layer)]["top_t_feat"]
    print(f"[steering] No context-sensitive features found; falling back to top |t| feature: {fallback}")
    return [fallback]


# ---------------------------------------------------------------------------
# Per-sample inference
# ---------------------------------------------------------------------------

def run_inference(tokenizer, model, sample: dict, device: str) -> dict:
    """Single-sample inference. Returns parse_model_output dict plus id/split/source."""
    messages = build_chat_messages(sample["method_body"], source=sample["source"])
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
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
        "id":             sample["id"],
        "split":          sample["split"],
        "source":         sample["source"],
        "predicted_vuln": bool(parsed.get("has_vulnerability", False)),
        "parse_error":    parsed.get("parse_error"),
    }


# ---------------------------------------------------------------------------
# Steering sweep
# ---------------------------------------------------------------------------

def _compute_rates(predictions: list[dict]) -> dict:
    vuln    = [p for p in predictions if p["split"] == "vulnerable"]
    patched = [p for p in predictions if p["split"] == "patched"]
    return {
        "fpr":        sum(p["predicted_vuln"] for p in patched) / len(patched) if patched else None,
        "tpr":        sum(p["predicted_vuln"] for p in vuln)    / len(vuln)    if vuln    else None,
        "n_patched":  len(patched),
        "n_vuln":     len(vuln),
        "n_patched_flagged": sum(p["predicted_vuln"] for p in patched),
        "n_vuln_flagged":    sum(p["predicted_vuln"] for p in vuln),
    }


def run_sweep(
    model,
    tokenizer,
    samples: list[dict],
    layer_idx: int,
    direction_t: torch.Tensor,
    alphas: list[float],
    device: str,
    out_dir: Path,
) -> dict:
    """
    For each α, run all samples with the steering hook active.
    Saves incremental results to out_dir/steering_curve.json after each α.
    Returns the full results dict.
    """
    curve: dict[str, dict] = {}

    for alpha in tqdm(alphas, desc="α sweep"):
        alpha_key = f"{alpha:.1f}"

        if alpha == 0.0:
            handle = None
        else:
            handle = model.model.layers[layer_idx].register_forward_hook(
                make_steering_hook(direction_t, alpha)
            )

        preds = []
        try:
            for sample in tqdm(samples, desc=f"  α={alpha:.0f}", leave=False):
                pred = run_inference(tokenizer, model, sample, device)
                preds.append(pred)
        finally:
            if handle is not None:
                handle.remove()

        rates = _compute_rates(preds)
        fpr_str = f"{rates['fpr']:.1%}" if rates["fpr"] is not None else "N/A"
        tpr_str = f"{rates['tpr']:.1%}" if rates["tpr"] is not None else "N/A"
        print(f"  α={alpha:+.0f}  FPR={fpr_str}  TPR={tpr_str}")

        curve[alpha_key] = {**rates, "predictions": preds}

        # Incremental save: if the run is interrupted, partial results survive
        with open(out_dir / "steering_curve.json", "w") as f:
            json.dump(
                {k: {kk: vv for kk, vv in v.items() if kk != "predictions"}
                 for k, v in curve.items()},
                f, indent=2,
            )

    return curve


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--model",      choices=["2b", "9b"], default="2b")
    parser.add_argument("--sae-decomp-dir", type=Path, default=None,
                        help="SAE decomposition run dir; auto-selects latest if omitted")
    parser.add_argument("--features",   type=int, nargs="+", default=None,
                        help="Feature IDs to steer (auto-detected from SAE decomp if omitted)")
    parser.add_argument("--alpha-max",  type=float, default=200.0,
                        help="Sweep ±alpha_max (default: 200)")
    parser.add_argument("--n-alpha",    type=int, default=21,
                        help="Number of alpha values including 0 (default: 21)")
    parser.add_argument("--limit",      type=int, default=100,
                        help="Max samples per group (patched/vuln); 0 = all (very slow)")
    parser.add_argument("--seed",       type=int, default=42,
                        help="Random seed for --limit subsampling")
    parser.add_argument("--layer-override", type=int, default=None,
                        help="Hook this layer instead of the SAE decomposition best layer; "
                             "also loads that layer's SAE (default: use SAE decomposition best)")
    parser.add_argument("--run-id", type=str, default=None,
                        help="Fixed output directory name under the results folder "
                             "(default: {model}_{timestamp}). Useful for array jobs "
                             "where multiple features should share one output directory.")
    args = parser.parse_args()

    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    print(f"[steering] model={args.model}  device={device}")

    sae_decomp_dir = find_sae_decomp_run(args.model, args.sae_decomp_dir)
    with open(sae_decomp_dir / "meta.json") as f:
        meta = json.load(f)
    best_layer = meta["best_layer"]
    sae_ids    = meta["sae_ids"]

    if args.layer_override is not None:
        n_layers = len(sae_ids)
        if not (0 <= args.layer_override < n_layers):
            parser.error(f"--layer-override {args.layer_override} out of range (0–{n_layers - 1})")
        hook_layer = args.layer_override
        print(f"[steering] SAE decomp best layer: {best_layer}  |  hook override → layer {hook_layer}")
    else:
        hook_layer = best_layer
        print(f"[steering] SAE decomp best layer: {best_layer}")

    feature_ids = args.features if args.features else find_fpr_features(sae_decomp_dir, meta)

    # α sweep: linspace from -alpha_max to +alpha_max, always including 0
    alphas = sorted(set(
        [0.0] + list(np.linspace(-args.alpha_max, args.alpha_max, args.n_alpha))
    ))
    print(f"[steering] α sweep: {len(alphas)} values from {alphas[0]:.0f} to {alphas[-1]:.0f}")

    # Load dataset: CWE-Bench patched + vulnerable (same splits as baseline/SAE decomp)
    print("[steering] Loading datasets ...")
    samples_all = []
    try:
        samples_all += load_cwe_bench_java(CWE_BENCH_ROOT)
    except FileNotFoundError as e:
        print(f"[steering] Warning: {e}")
    try:
        samples_all += load_securibench_micro(SV_BENCH_ROOT)
    except FileNotFoundError as e:
        print(f"[steering] Warning: {e}")

    # Keep only CWE-Bench patched + vulnerable for the core FPR/TPR experiment
    patched = [s for s in samples_all
               if s["split"] == "patched" and s["source"] == "cwe_bench"]
    vuln    = [s for s in samples_all
               if s["split"] == "vulnerable" and s["source"] == "cwe_bench"]

    rng = np.random.default_rng(args.seed)
    limit = None if args.limit == 0 else args.limit
    if limit is None:
        est_h = (len(patched) + len(vuln)) * len(alphas) * MAX_NEW_TOKENS / 50 / 3600
        print(f"[steering] Warning: --limit 0 (all samples). Estimated runtime: ~{est_h:.0f}h on MPS.")
    if limit and len(patched) > limit:
        idx = rng.choice(len(patched), size=limit, replace=False)
        patched = [patched[i] for i in sorted(idx)]
    if limit and len(vuln) > limit:
        idx = rng.choice(len(vuln), size=limit, replace=False)
        vuln = [vuln[i] for i in sorted(idx)]

    samples = patched + vuln
    print(f"[steering] Samples: patched={len(patched)}  vuln={len(vuln)}")

    # Load model once; shared across all features and α values
    model_id = MODEL_2B if args.model == "2b" else MODEL_9B
    tokenizer, model = load_model(model_id, device=device)

    run_id  = args.run_id if args.run_id else f"{args.model}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    folder  = "steering" if hook_layer == best_layer else f"steering_layer{hook_layer}"
    out_dir = RESULTS_DIR / folder / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[steering] Output directory: {out_dir}")

    all_results: dict[int, dict] = {}

    for feature_id in feature_ids:
        print(f"\n[steering] === Feature {feature_id} ===")
        sae_id    = sae_ids[str(hook_layer)]
        release   = _release(args.model)
        direction = load_direction(release, sae_id, feature_id)
        direction_t = torch.from_numpy(direction).float()

        feat_dir = out_dir / f"feature_{feature_id}"
        feat_dir.mkdir(exist_ok=True)

        curve = run_sweep(
            model=model,
            tokenizer=tokenizer,
            samples=samples,
            layer_idx=hook_layer,
            direction_t=direction_t,
            alphas=alphas,
            device=device,
            out_dir=feat_dir,
        )

        # Save per-sample predictions separately (can be large)
        sample_preds = {
            alpha_key: [
                {k: v for k, v in p.items()}
                for p in v["predictions"]
            ]
            for alpha_key, v in curve.items()
        }
        with open(feat_dir / "sample_preds.json", "w") as f:
            json.dump(sample_preds, f, indent=2)

        baseline_fpr = curve.get("0.0", {}).get("fpr")
        best_neg_alpha = min((k for k in curve if float(k) < 0), key=float, default=None)
        if baseline_fpr is not None and best_neg_alpha is not None:
            steered_fpr = curve[best_neg_alpha].get("fpr")
            steered_tpr = curve[best_neg_alpha].get("tpr")
            baseline_tpr = curve.get("0.0", {}).get("tpr")
            print(f"\n  Feature {feature_id} summary:")
            print(f"  Baseline   FPR={baseline_fpr:.1%}  TPR={baseline_tpr:.1%}")
            print(f"  α={float(best_neg_alpha):+.0f}  FPR={steered_fpr:.1%}  TPR={steered_tpr:.1%}")
            if baseline_fpr and steered_fpr is not None:
                print(f"  FPR reduction: {baseline_fpr - steered_fpr:.1%}")

        all_results[feature_id] = {
            alpha_key: {k: v for k, v in stats.items() if k != "predictions"}
            for alpha_key, stats in curve.items()
        }

    meta_out = {
        "model_tag":       args.model,
        "sae_decomp_run_dir": str(sae_decomp_dir),
        "best_layer":      best_layer,
        "hook_layer":      hook_layer,
        "feature_ids":     feature_ids,
        "alphas":          alphas,
        "alpha_max":       args.alpha_max,
        "n_alpha":         args.n_alpha,
        "n_patched":       len(patched),
        "n_vuln":          len(vuln),
        "limit":           args.limit,
        "seed":            args.seed,
        "timestamp":       datetime.now().isoformat(),
    }
    with open(out_dir / "meta.json", "w") as f:
        json.dump(meta_out, f, indent=2)

    with open(out_dir / "all_results.json", "w") as f:
        json.dump(all_results, f, indent=2)

    print(f"\n[steering] Done. Results saved to {out_dir}")


if __name__ == "__main__":
    main()
