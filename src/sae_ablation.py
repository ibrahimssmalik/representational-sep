"""
SAE Ablation.

Stronger alternative to weight_orthogonalization.py. Instead of projecting a feature
direction out of W_U only, this script uses SAE zero-ablation: at the target
layer, the SAE encodes the residual stream and the targeted feature's
contribution (f_j * d_j) is subtracted at source before any downstream layer
runs.

Why this is stronger than W_U-only orthogonalisation:
    W_U orthogonalisation removes only the direct logit path from d_j. For a
    layer-18 feature, the direction propagates through 24 transformer layers
    before reaching W_U; those indirect paths are untouched. SAE zero-ablation
    removes the feature's contribution from the residual stream at its source
    layer, so all subsequent attention and MLP computations are unaffected by
    that feature. If FPR still does not budge, the null result is unambiguous.

Two modes (--mode):
    sae          -- f_j * d_j subtracted at target_layer only (default)
    directional  -- d_j projected out of the residual stream at target_layer's
                    output and out of every attn/MLP write in later layers
                    (Arditi et al. directional ablation), so downstream layers
                    cannot rebuild the direction

    dm           -- difference-of-means V/P directions (--direction-file) instead
                    of SAE features; conditions baseline, dm_L{target} (target
                    layer's direction, removed as in `directional`) and
                    dm_layerwise (each layer's own direction projected out of
                    its output, every layer from target on)

--record-layers saves post-ablation final-prompt-token residuals per condition
(acts_{condition}.npz), so probes can check whether V/P information survives.

Four conditions (sae / directional modes):
    baseline      -- no intervention
    ablate_XXXXX  -- feature XXXXX ablated (per --mode)
    ablate_both   -- both features ablated simultaneously

Outputs (RESULTS_DIR / sae_ablation / {sae,dir,dm}_ablation_{model}_{timestamp}/):
    meta.json              -- run parameters, SAE id, feature norms
    ablation_results.json  -- FPR/TPR per condition
    sample_preds.json      -- per-sample predictions per condition

Usage:
    python src/sae_ablation.py --model 9b
    python src/sae_ablation.py --model 9b --layer-override 18 --features 13781 5780
    python src/sae_ablation.py --model 9b --limit 100   # smoke-test
    python src/sae_ablation.py --model 9b --layer-override 18 --mode directional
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
# SAE utilities
# ---------------------------------------------------------------------------

def _release(model_tag: str) -> str:
    return "gemma-scope-2b-pt-res" if model_tag == "2b" else "gemma-scope-9b-pt-res"


def load_sae(release: str, sae_id: str, device: str):
    """Load the full SAE (not just the direction) and move it to device."""
    from sae_lens import SAE
    print(f"[sae_abl] Loading SAE {sae_id} onto {device} ...")
    sae = SAE.from_pretrained(release=release, sae_id=sae_id, device=device)
    sae = sae.eval()
    print(f"[sae_abl] SAE loaded: W_dec {tuple(sae.W_dec.shape)}, dtype={sae.W_dec.dtype}")
    return sae


# ---------------------------------------------------------------------------
# SAE zero-ablation hook
# ---------------------------------------------------------------------------

def make_sae_ablation_hook(sae, feature_ids: list[int]):
    """
    Returns a forward hook that removes the contribution of each targeted
    feature from the residual stream.

    For each targeted feature j:
        f_j = sae.encode(h)[..., j]         (actual activation, 0 if below threshold)
        h   = h - f_j.unsqueeze(-1) * d_j   (remove contribution)

    The SAE decomposition is h ≈ b_dec + Σ_k f_k * W_dec[k], so subtracting
    f_j * W_dec[j] gives the stream as if feature j had never fired.
    """
    # Pre-fetch decoder directions for targeted features, keep on same device as SAE.
    # These are raw (unnormalised) W_dec rows so that f_j * d_j is the true contribution.
    d_vecs = {fid: sae.W_dec[fid].detach().clone() for fid in feature_ids}

    def hook(module, input, output):
        # Extract hidden state tensor regardless of whether output is a bare
        # tensor or a tuple/ModelOutput (matches the pattern in activation_steering.py).
        is_tuple = not isinstance(output, torch.Tensor)
        out_tuple = output if is_tuple else None
        if is_tuple:
            out_tuple = output if isinstance(output, tuple) else tuple(output)
        h = out_tuple[0] if is_tuple else output

        # Work in float32 for numerical precision; cast back at the end.
        orig_dtype = h.dtype
        orig_device = h.device
        batch, seq_len, d_model = h.shape

        # Keep a float32 working copy for the subtraction (avoids bfloat16 → float32
        # round-trip precision loss). Use a separate SAE-dtype copy only for encode.
        h_f32 = h.reshape(-1, d_model).to(dtype=torch.float32, device=orig_device)
        sae_input = h_f32.to(dtype=sae.W_enc.dtype, device=sae.W_dec.device)

        with torch.no_grad():
            acts_flat = sae.encode(sae_input).float()   # (batch*seq_len, n_features)

        for fid in feature_ids:
            f_j = acts_flat[:, fid]                               # (batch*seq_len,)
            d_j = d_vecs[fid].float().to(device=orig_device)     # (d_model,)
            h_f32 = h_f32 - f_j.unsqueeze(-1) * d_j.unsqueeze(0)

        h_new = h_f32.to(dtype=orig_dtype).reshape(batch, seq_len, d_model)

        if is_tuple:
            return (h_new,) + out_tuple[1:]
        return h_new

    return hook


# ---------------------------------------------------------------------------
# Directional ablation hooks (Arditi et al. style)
# ---------------------------------------------------------------------------

def make_directional_ablation_hook(Q: torch.Tensor):
    """
    Returns a forward hook that projects the span of Q out of a module output.
    Q: (d_model, k) orthonormal basis of the directions to remove.
        h = h - (h @ Q) @ Q^T
    """
    def hook(module, input, output):
        is_tuple = not isinstance(output, torch.Tensor)
        out_tuple = (output if isinstance(output, tuple) else tuple(output)) if is_tuple else None
        h = out_tuple[0] if is_tuple else output

        Qd = Q.to(device=h.device, dtype=torch.float32)
        h_f32 = h.float()
        h_new = (h_f32 - (h_f32 @ Qd) @ Qd.T).to(dtype=h.dtype)

        if is_tuple:
            return (h_new,) + out_tuple[1:]
        return h_new

    return hook


def register_directional_ablation(model, Q: torch.Tensor, target_layer: int) -> list:
    """
    Remove span(Q) from the residual stream at target_layer's output, then from
    every write into the residual stream in all later layers. Gemma-2 applies
    post_attention_layernorm / post_feedforward_layernorm after attn / MLP, so
    those norm outputs (not self_attn / mlp themselves) are what get added to the
    residual stream and are the modules that must be hooked. From target_layer
    onward the residual stream then has zero component along span(Q) at every
    position.
    """
    hook_fn = make_directional_ablation_hook(Q)
    layers  = model.model.layers
    handles = [layers[target_layer].register_forward_hook(hook_fn)]
    for l in range(target_layer + 1, len(layers)):
        handles.append(layers[l].post_attention_layernorm.register_forward_hook(hook_fn))
        handles.append(layers[l].post_feedforward_layernorm.register_forward_hook(hook_fn))
    return handles


def register_layerwise_ablation(model, directions: torch.Tensor, target_layer: int) -> list:
    """
    Project each layer's own direction directions[l] out of that layer's output
    (residual stream) for every layer from target_layer onward. With
    difference-of-means directions this equalises the V/P class means at every
    one of those layers, so none of them encodes V vs P linearly.
    """
    layers = model.model.layers
    return [
        layers[l].register_forward_hook(make_directional_ablation_hook(directions[l][:, None]))
        for l in range(target_layer, len(layers))
    ]


class FinalTokenRecorder:
    """
    Records the residual stream at the final prompt token for the given layers,
    on the prefill pass only (generation steps have seq_len 1 and are skipped).
    Register after any ablation hooks so it sees the post-ablation output.
    """

    def __init__(self, model, layers: list[int]):
        self.layers = layers
        self.current: dict[int, np.ndarray] = {}
        self.rows: list[np.ndarray] = []
        self._handles = [model.model.layers[l].register_forward_hook(self._hook(l)) for l in layers]

    def _hook(self, l):
        def hook(module, input, output):
            h = output if isinstance(output, torch.Tensor) else output[0]
            if h.shape[1] > 1 and l not in self.current:
                self.current[l] = h[0, -1].float().cpu().numpy()
        return hook

    def end_sample(self):
        self.rows.append(np.stack([self.current[l] for l in self.layers]))
        self.current = {}

    def remove(self) -> np.ndarray:
        for h in self._handles:
            h.remove()
        return np.stack(self.rows)   # (n_samples, n_layers, d_model)


def orthonormal_basis(sae, feature_ids: list[int]) -> torch.Tensor:
    """(d_model, k) orthonormal basis spanning the targeted W_dec rows."""
    D = sae.W_dec[feature_ids].detach().float()   # (k, d_model)
    Q, _ = torch.linalg.qr(D.T)                     # (d_model, k)
    return Q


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
    print(f"[sae_abl] Auto-selected SAE decomposition run: {chosen.name}")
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
        "fpr":              sum(p["predicted_vuln"] for p in patched) / len(patched) if patched else None,
        "tpr":              sum(p["predicted_vuln"] for p in vuln)    / len(vuln)    if vuln    else None,
        "n_patched":        len(patched),
        "n_vuln":           len(vuln),
        "n_patched_flagged": sum(p["predicted_vuln"] for p in patched),
        "n_vuln_flagged":    sum(p["predicted_vuln"] for p in vuln),
        # Heavy interventions can break JSON output; an FPR drop that comes
        # with a parse-error spike is degradation, not a mechanistic effect.
        "parse_error_rate":  sum(p["parse_error"] is not None for p in predictions) / len(predictions)
                             if predictions else None,
    }


def run_condition(label: str, tokenizer, model, samples, device, out_dir, record_layers=None) -> dict:
    preds = []
    pred_path = out_dir / f"preds_{label}.json"
    recorder = FinalTokenRecorder(model, record_layers) if record_layers else None

    for sample in tqdm(samples, desc=label):
        pred = run_inference(tokenizer, model, sample, device)
        preds.append(pred)
        if recorder:
            recorder.end_sample()

    if recorder:
        np.savez(out_dir / f"acts_{label}.npz", acts=recorder.remove(), layers=np.array(record_layers),
                 ids=np.array([p["id"] for p in preds]), splits=np.array([p["split"] for p in preds]))

    with open(pred_path, "w") as f:
        json.dump(preds, f, indent=2)

    rates = compute_rates(preds)
    fpr_s = f"{rates['fpr']:.1%}" if rates["fpr"] is not None else "N/A"
    tpr_s = f"{rates['tpr']:.1%}" if rates["tpr"] is not None else "N/A"
    print(f"  [{label}]  FPR={fpr_s}  TPR={tpr_s}  parse_err={rates['parse_error_rate']:.1%}")
    return {"rates": rates, "predictions": preds}


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="SAE zero-ablation / directional ablation")
    parser.add_argument("--model",        default="9b", choices=["2b", "9b"])
    parser.add_argument("--features",     type=int, nargs="+", default=[13781, 5780],
                        help="Feature IDs to ablate (default: layer-18 FPR candidates)")
    parser.add_argument("--limit",        type=int, default=300,
                        help="Max samples per class (0 = all)")
    parser.add_argument("--seed",         type=int, default=42)
    parser.add_argument("--sae-decomp-dir",   type=Path, default=None)
    parser.add_argument("--layer-override", type=int, default=None,
                        help="Ablate at this layer instead of SAE decomposition best_layer")
    parser.add_argument("--run-id",       type=str, default=None)
    parser.add_argument("--mode",         default="sae", choices=["sae", "directional", "dm"],
                        help="sae: remove f_j * d_j at target layer only; "
                             "directional: project d_j out of the residual stream "
                             "from target layer onward (Arditi et al.); "
                             "dm: same, with difference-of-means V/P directions from --direction-file")
    parser.add_argument("--direction-file", type=Path, default=None,
                        help="npz with 'directions' (n_layers, d_model), e.g. from "
                             "scripts/compute_dm_directions.py (required for --mode dm)")
    parser.add_argument("--record-layers", type=int, nargs="*", default=[],
                        help="Save final-prompt-token residuals at these layers per condition "
                             "(post-ablation), for probing whether V/P information survives")
    args = parser.parse_args()
    if args.mode == "dm" and args.direction_file is None:
        parser.error("--mode dm requires --direction-file")

    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    print(f"[sae_abl] model={args.model}  device={device}  mode={args.mode}")

    sae_decomp_dir = find_sae_decomp_run(args.model, args.sae_decomp_dir)
    with open(sae_decomp_dir / "meta.json") as f:
        meta = json.load(f)
    best_layer = meta["best_layer"]
    sae_ids    = meta["sae_ids"]

    if args.layer_override is not None:
        n_layers = len(sae_ids)
        if not (0 <= args.layer_override < n_layers):
            parser.error(
                f"--layer-override {args.layer_override} out of range (0-{n_layers - 1})"
            )
        target_layer = args.layer_override
        print(f"[sae_abl] SAE decomp best layer: {best_layer}  |  override -> layer {target_layer}")
    else:
        target_layer = best_layer
        print(f"[sae_abl] Target layer: {target_layer}")

    sae_id  = sae_ids[str(target_layer)]
    release = _release(args.model)
    print(f"[sae_abl] SAE: {sae_id}")

    wdec_norms = {}
    if args.mode == "dm":
        # Difference-of-means directions replace SAE features; no SAE needed.
        directions = torch.from_numpy(np.load(args.direction_file)["directions"]).float().to(device)
        conditions: list[tuple[str, object]] = [
            ("baseline",           None),
            (f"dm_L{target_layer}", "single"),     # layer-target direction, removed from target layer onward
            ("dm_layerwise",       "layerwise"),   # each layer's own direction, at every layer from target on
        ]
    else:
        # Load the full SAE (kept in memory for all conditions)
        sae = load_sae(release, sae_id, device)

        for fid in args.features:
            wdec_norms[fid] = float(sae.W_dec[fid].norm().item())
            print(f"[sae_abl] Feature {fid}: W_dec norm = {wdec_norms[fid]:.4f}")

        conditions = [("baseline", [])]
        for fid in args.features:
            conditions.append((f"ablate_{fid}", [fid]))
        if len(args.features) > 1:
            conditions.append(("ablate_both", list(args.features)))

    print("[sae_abl] Loading datasets ...")
    samples_all = []
    for loader, root in [
        (load_cwe_bench_java,    CWE_BENCH_ROOT),
        (load_securibench_micro, SV_BENCH_ROOT),
    ]:
        try:
            samples_all += loader(root)
        except FileNotFoundError as e:
            print(f"  Warning: {e}")

    patched = [s for s in samples_all if s["split"] == "patched"   and s["source"] == "cwe_bench"]
    vuln    = [s for s in samples_all if s["split"] == "vulnerable" and s["source"] == "cwe_bench"]

    rng   = np.random.default_rng(args.seed)
    limit = None if args.limit == 0 else args.limit
    if limit and len(patched) > limit:
        patched = [patched[i] for i in sorted(rng.choice(len(patched), limit, replace=False))]
    if limit and len(vuln) > limit:
        vuln    = [vuln[i]    for i in sorted(rng.choice(len(vuln),    limit, replace=False))]
    samples = patched + vuln
    print(f"[sae_abl] Samples: patched={len(patched)}  vuln={len(vuln)}")

    model_id = MODEL_2B if args.model == "2b" else MODEL_9B
    tokenizer, model = load_model(model_id, device=device)

    prefix  = {"sae": "sae_ablation", "directional": "dir_ablation", "dm": "dm_ablation"}[args.mode]
    run_id  = args.run_id or f"{prefix}_{args.model}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    out_dir = RESULTS_DIR / "sae_ablation" / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[sae_abl] Output → {out_dir}")

    all_results: dict[str, dict] = {}

    for label, feat_ids in conditions:
        print(f"\n[sae_abl] === Condition: {label} ===")

        # Register hooks for this condition (no-op for baseline)
        handles = []
        if args.mode == "dm":
            if feat_ids == "single":
                handles = register_directional_ablation(model, directions[target_layer][:, None], target_layer)
            elif feat_ids == "layerwise":
                handles = register_layerwise_ablation(model, directions, target_layer)
            if handles:
                print(f"  {len(handles)} hooks registered ({feat_ids}, layers {target_layer}-"
                      f"{len(model.model.layers) - 1})")
        elif feat_ids and args.mode == "sae":
            hook_fn = make_sae_ablation_hook(sae, feat_ids)
            handle  = model.model.layers[target_layer].register_forward_hook(hook_fn)
            handles.append(handle)
            print(f"  Hook registered on layer {target_layer} for features {feat_ids}")
        elif feat_ids:
            handles = register_directional_ablation(model, orthonormal_basis(sae, feat_ids), target_layer)
            print(f"  {len(handles)} directional-ablation hooks registered "
                  f"(layers {target_layer}-{len(model.model.layers) - 1}) for features {feat_ids}")

        result = run_condition(label, tokenizer, model, samples, device, out_dir, args.record_layers)
        all_results[label] = {k: v for k, v in result.items() if k != "predictions"}

        for h in handles:
            h.remove()

    print("\n[sae_abl] ── Summary ─────────────────────────────────")
    print(f"  {'Condition':<18}  {'FPR':>6}  {'TPR':>6}  {'ΔFPR':>7}  {'ParseErr':>8}")
    baseline_fpr = all_results["baseline"]["rates"]["fpr"]
    for label, res in all_results.items():
        fpr   = res["rates"]["fpr"]
        tpr   = res["rates"]["tpr"]
        delta = (fpr - baseline_fpr) if (fpr is not None and baseline_fpr is not None) else None
        fpr_s   = f"{fpr:.1%}"    if fpr   is not None else "N/A"
        tpr_s   = f"{tpr:.1%}"    if tpr   is not None else "N/A"
        delta_s = f"{delta:+.3f}" if delta is not None else "  --  "
        perr_s  = f"{res['rates']['parse_error_rate']:.1%}"
        print(f"  {label:<18}  {fpr_s:>6}  {tpr_s:>6}  {delta_s:>7}  {perr_s:>8}")
    print("[sae_abl] ─────────────────────────────────────────────")

    with open(out_dir / "ablation_results.json", "w") as f:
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
            "model":          args.model,
            "features":       args.features,
            "conditions":     [c[0] for c in conditions],
            "method":         {"sae": "sae_zero_ablation", "directional": "directional_ablation",
                               "dm": "diff_of_means_ablation"}[args.mode],
            "direction_file": str(args.direction_file) if args.direction_file else None,
            "record_layers":  args.record_layers,
            "best_layer":     best_layer,
            "target_layer":   target_layer,
            "sae_id":         sae_id,
            "n_patched":      len(patched),
            "n_vuln":         len(vuln),
            "limit":          args.limit,
            "seed":           args.seed,
            "timestamp":      datetime.now().isoformat(),
            "wdec_norms":     {str(fid): v for fid, v in wdec_norms.items()},
        }, f, indent=2)

    print(f"\n[sae_abl] Done → {out_dir}")


if __name__ == "__main__":
    main()
