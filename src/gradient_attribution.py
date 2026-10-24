"""
Gradient-based Token Attribution.

For each sample, computes the gradient of the SAE pre-activation for target
features w.r.t. the input token embeddings: dz_j/d_embed_t.

The L2 norm of this gradient at each token position measures how much that
input token causally influences feature j's activation. This is a first-order
causal measure: it asks "if this token's embedding changed, how much would
the feature's pre-activation change?" rather than measuring co-occurrence.

Key design choice: we use z_j (SAE pre-activation) not a_j (JumpReLU output)
to avoid zero gradients from the Heaviside step function on inactive positions.

Outputs (results/grad_attr_{model}/grad_attr_{model}_layer{L}_{timestamp}/ at the SAE-decomposition best layer,
         results/grad_attr_layer{L}_{model}/grad_attr_{model}_layer{L}_{timestamp}/ otherwise):
    meta.json                   -- run parameters
    grad_stats_{feat_id}.json   -- per-token-id gradient stats + positional profile
    grad_plot.png               -- positional profile + top-20 tokens by gradient

Usage:
    python gradient_attribution.py --model 9b --layer-override 18 --features 13781 5780
    python gradient_attribution.py --model 9b --layer-override 38 --features 13151 10858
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
from core.model_runner import load_model
from core.prompts import build_chat_messages


N_POS_BUCKETS = 20   # bins for the normalised-position profile (BOS excluded)


# ---------------------------------------------------------------------------
# Residual stream extractor — differentiable (no detach)
# ---------------------------------------------------------------------------

class GradExtractor:
    """
    Hooks into one transformer block and stores the full residual stream
    WITHOUT detaching, so that gradients can flow back through the stored
    tensor to the input embeddings.
    """

    def __init__(self, model, layer_idx: int):
        self.layer_idx = layer_idx
        self._layer    = model.model.layers[layer_idx]
        self._hook     = None
        self.hidden    = None   # (seq_len, d_model) on device, IN computation graph

    def __enter__(self):
        self._hook = self._layer.register_forward_hook(self._capture)
        return self

    def __exit__(self, *_):
        if self._hook:
            self._hook.remove()
            self._hook = None

    def _capture(self, module, input, output):
        h = output[0] if isinstance(output, tuple) else output
        if h.shape[1] > 1:   # prefill pass only (skip single-token KV-cache steps)
            self.hidden = h[0]   # (seq_len, d_model) — NOT detached


# ---------------------------------------------------------------------------
# SAE decomp metadata helper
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
    print(f"[grad_attr] Auto-selected SAE decomposition run: {chosen.name}")
    return chosen


# ---------------------------------------------------------------------------
# SAE loading
# ---------------------------------------------------------------------------

def load_sae(model_tag: str, sae_id: str):
    from sae_lens import SAE
    release = "gemma-scope-2b-pt-res" if model_tag == "2b" else "gemma-scope-9b-pt-res"
    print(f"[grad_attr] Loading SAE {sae_id} ...")
    sae = SAE.from_pretrained(release=release, sae_id=sae_id, device="cpu")
    sae.eval()
    print(f"[grad_attr] SAE loaded. W_enc: {sae.W_enc.shape}")
    return sae


# ---------------------------------------------------------------------------
# Stats helpers
# ---------------------------------------------------------------------------

def init_stats() -> dict:
    return {
        "bos_fractions":    [],                           # per-sample BOS fraction
        "token_grad":       {},                           # {tok_id: {sum_norm, count}}
        "pos_bucket_sum":   np.zeros(N_POS_BUCKETS),
        "pos_bucket_count": np.zeros(N_POS_BUCKETS),
    }


def accumulate_grad_stats(
    input_ids_np: np.ndarray,   # (prompt_len,) int
    grad_norms: np.ndarray,     # (prompt_len,) float
    stats: dict,
    prompt_len: int,
):
    total = grad_norms.sum()
    bos_frac = float(grad_norms[0] / total) if total > 0 else 0.0
    stats["bos_fractions"].append(bos_frac)

    tg = stats["token_grad"]
    for pos, (tok_id, norm) in enumerate(zip(input_ids_np[:prompt_len], grad_norms)):
        tok_id = int(tok_id)
        if tok_id not in tg:
            tg[tok_id] = {"sum_norm": 0.0, "count": 0}
        tg[tok_id]["sum_norm"] += float(norm)
        tg[tok_id]["count"]    += 1

        # Positional profile excludes BOS (position 0)
        if pos > 0:
            bucket = min(int(pos / prompt_len * N_POS_BUCKETS), N_POS_BUCKETS - 1)
            stats["pos_bucket_sum"][bucket]   += norm
            stats["pos_bucket_count"][bucket] += 1


def finalise_stats(stats: dict, tokenizer, top_k: int, min_count: int) -> dict:
    bos_fracs = stats["bos_fractions"]

    rows = []
    for tok_id, s in stats["token_grad"].items():
        if s["count"] < min_count:
            continue
        tok_str = tokenizer.decode([tok_id], skip_special_tokens=False)
        rows.append({
            "token_id":  tok_id,
            "token_str": tok_str,
            "mean_grad": s["sum_norm"] / s["count"],
            "count":     s["count"],
        })
    rows.sort(key=lambda x: x["mean_grad"], reverse=True)

    pos_profile = []
    for i in range(N_POS_BUCKETS):
        c = stats["pos_bucket_count"][i]
        pos_profile.append({
            "bucket":     i,
            "rel_pos_lo": i / N_POS_BUCKETS,
            "rel_pos_hi": (i + 1) / N_POS_BUCKETS,
            "mean_grad":  float(stats["pos_bucket_sum"][i] / c) if c > 0 else 0.0,
            "count":      int(c),
        })

    return {
        "bos_mean":    float(np.mean(bos_fracs)),
        "bos_std":     float(np.std(bos_fracs)),
        "bos_fractions": bos_fracs,
        "top_tokens":  rows[:top_k],
        "pos_profile": pos_profile,
    }


# ---------------------------------------------------------------------------
# Per-sample gradient computation
# ---------------------------------------------------------------------------

def compute_grad_norms(
    inputs_embeds: torch.Tensor,   # (1, seq_len, d_model), requires_grad=True
    residual: torch.Tensor,        # (seq_len, d_model), in computation graph
    W_enc_j: torch.Tensor,         # (d_model,)
    b_enc_j: torch.Tensor,         # scalar
    b_dec: torch.Tensor,           # (d_model,)
    prompt_len: int,
    retain_graph: bool,
) -> np.ndarray:
    """Returns (prompt_len,) gradient norm array."""
    residual_f = residual[:prompt_len].float()
    # SAE pre-activation for feature j (mean over positions -> scalar)
    z_j = ((residual_f - b_dec) @ W_enc_j + b_enc_j).mean()
    z_j.backward(retain_graph=retain_graph)

    grad = inputs_embeds.grad[0, :prompt_len].float()  # (prompt_len, d_model); bf16 has no numpy dtype
    norms = grad.norm(dim=-1).detach().cpu().numpy()   # (prompt_len,)
    inputs_embeds.grad.zero_()
    return norms


# ---------------------------------------------------------------------------
# Main attribution loop
# ---------------------------------------------------------------------------

def run_grad_attribution(
    tokenizer, model, sae,
    samples: list[dict],
    feature_ids: list[int],
    target_layer: int,
    device: str,
) -> dict[int, dict]:
    stats = {fid: init_stats() for fid in feature_ids}

    # Disable gradient tracking for model params — we only want grad w.r.t.
    # inputs_embeds, not the 9B model weights. Without this, backward would
    # allocate gradient buffers for every parameter on each sample.
    model.requires_grad_(False)

    # Move SAE params to device once and detach — SAE weights are nn.Parameters
    # (requires_grad=True by default); detaching ensures backward ignores them.
    W_enc = sae.W_enc.to(device).float().detach()    # (d_model, n_features)
    b_enc = sae.b_enc.to(device).float().detach()    # (n_features,)
    b_dec = sae.b_dec.to(device).float().detach()    # (d_model,)

    W_enc_by_feat = {fid: W_enc[:, fid] for fid in feature_ids}
    b_enc_by_feat = {fid: b_enc[fid]    for fid in feature_ids}

    with GradExtractor(model, target_layer) as extractor:
        for sample in tqdm(samples, desc="grad_attr"):
            messages = build_chat_messages(
                sample["method_body"],
                source=sample.get("source", "cwe_bench"),
            )
            prompt = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True,
            )

            input_ids  = tokenizer(prompt, return_tensors="pt").input_ids.to(device)
            prompt_len = input_ids.shape[1]

            # Get input embeddings; detach so grad is only w.r.t. these values,
            # not the embedding weight matrix itself.
            with torch.no_grad():
                raw_embeds = model.model.embed_tokens(input_ids)   # (1, seq_len, d_model)
            inputs_embeds = raw_embeds.detach().requires_grad_(True)

            attention_mask = torch.ones(1, prompt_len, dtype=torch.long, device=device)

            extractor.hidden = None
            model(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                use_cache=False,
            )

            if extractor.hidden is None:
                print(f"  [warn] No hidden state for sample {sample.get('id', '?')}")
                continue

            residual      = extractor.hidden          # in computation graph
            input_ids_np  = input_ids[0].cpu().numpy()

            for i, feat_id in enumerate(feature_ids):
                retain = (i < len(feature_ids) - 1)
                grad_norms = compute_grad_norms(
                    inputs_embeds, residual,
                    W_enc_by_feat[feat_id], b_enc_by_feat[feat_id], b_dec,
                    prompt_len, retain_graph=retain,
                )
                accumulate_grad_stats(input_ids_np, grad_norms, stats[feat_id], prompt_len)

            del residual, inputs_embeds, raw_embeds, input_ids
            gc.collect()
            if device == "cuda":
                torch.cuda.empty_cache()

    return stats


# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------

def save_grad_plot(finalised: dict[int, dict], out_dir: Path, top_n: int = 20):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    feature_ids = list(finalised.keys())
    n_cols = len(feature_ids)
    fig, axes = plt.subplots(2, n_cols, figsize=(8 * n_cols, 10))
    if n_cols == 1:
        axes = axes.reshape(2, 1)

    for col, feat_id in enumerate(feature_ids):
        d = finalised[feat_id]

        # Top panel: positional gradient profile (BOS excluded)
        ax = axes[0, col]
        profile = d["pos_profile"]
        xs = [(p["rel_pos_lo"] + p["rel_pos_hi"]) / 2 for p in profile]
        ys = [p["mean_grad"] for p in profile]
        ax.bar(xs, ys, width=1 / N_POS_BUCKETS, color="#6366F1", alpha=0.8)
        ax.set_xlabel("Relative position in prompt (0=early, 1=late)", fontsize=10)
        ax.set_ylabel("Mean ||dz_j/d_embed_t||", fontsize=10)
        ax.set_title(
            f"Feature {feat_id}: positional gradient profile (BOS excluded)\n"
            f"BOS fraction: {d['bos_mean']:.1%} +/- {d['bos_std']:.1%}",
            fontsize=11,
        )

        # Bottom panel: top-N tokens by mean gradient norm
        ax = axes[1, col]
        rows   = d["top_tokens"][:top_n]
        labels = [r["token_str"].replace("\n", "\\n").replace(" ", "·") for r in rows]
        values = [r["mean_grad"] for r in rows]
        colours = ["#EF4444" if r["token_str"].isascii() else "#6366F1" for r in rows]
        ax.barh(range(len(labels)), values[::-1], color=colours[::-1])
        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels(labels[::-1], fontsize=9)
        ax.set_xlabel("Mean gradient norm", fontsize=10)
        ax.set_title(f"Feature {feat_id}: top-{top_n} tokens by gradient norm", fontsize=11)
        ax.invert_yaxis()
        ax.legend(handles=[
            Patch(color="#EF4444", label="ASCII token"),
            Patch(color="#6366F1", label="Non-ASCII token"),
        ], fontsize=9)

    plt.tight_layout()
    path = out_dir / "grad_plot.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[grad_attr] Plot -> {path}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Gradient-based token attribution")
    parser.add_argument("--model",          default="9b", choices=["2b", "9b"])
    parser.add_argument("--features",       type=int, nargs="+", default=[13781, 5780])
    parser.add_argument("--n-per-class",    type=int, default=100)
    parser.add_argument("--min-count",      type=int, default=5,
                        help="Min token occurrences to include in ranked output")
    parser.add_argument("--top-k",          type=int, default=50)
    parser.add_argument("--seed",           type=int, default=42)
    parser.add_argument("--sae-decomp-dir",     type=Path, default=None)
    parser.add_argument("--layer-override", type=int, default=None)
    parser.add_argument("--run-id",         type=str, default=None)
    args = parser.parse_args()

    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    print(f"[grad_attr] model={args.model}  device={device}")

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
        print(f"[grad_attr] SAE decomp best layer: {best_layer}  |  override -> layer {target_layer}")
    else:
        target_layer = best_layer
        print(f"[grad_attr] SAE decomp best layer: {best_layer}")

    sae_id = sae_ids[str(target_layer)]
    print(f"[grad_attr] Target layer: {target_layer}  SAE: {sae_id}")

    print("[grad_attr] Loading datasets ...")
    samples_all = []
    for loader, root in [
        (load_cwe_bench_java,    CWE_BENCH_ROOT),
        (load_securibench_micro, SV_BENCH_ROOT),
    ]:
        try:
            samples_all += loader(root)
        except FileNotFoundError as e:
            print(f"  Warning: {e}")

    vuln    = [s for s in samples_all if s["split"] == "vulnerable" and s["source"] == "cwe_bench"]
    patched = [s for s in samples_all if s["split"] == "patched"    and s["source"] == "cwe_bench"]

    rng = np.random.default_rng(args.seed)
    if len(vuln) > args.n_per_class:
        idx = rng.choice(len(vuln), size=args.n_per_class, replace=False)
        vuln = [vuln[i] for i in sorted(idx)]
    if len(patched) > args.n_per_class:
        idx = rng.choice(len(patched), size=args.n_per_class, replace=False)
        patched = [patched[i] for i in sorted(idx)]

    samples = vuln + patched
    print(f"[grad_attr] V={len(vuln)}  P={len(patched)}  total={len(samples)}")

    model_id = MODEL_2B if args.model == "2b" else MODEL_9B
    tokenizer, model = load_model(model_id, device=device)
    sae = load_sae(args.model, sae_id)

    run_id  = args.run_id or f"grad_attr_{args.model}_layer{target_layer}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    folder  = f"grad_attr_{args.model}" if target_layer == best_layer else f"grad_attr_layer{target_layer}_{args.model}"
    out_dir = RESULTS_DIR / folder / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[grad_attr] Output -> {out_dir}")

    raw_stats = run_grad_attribution(
        tokenizer, model, sae,
        samples, args.features, target_layer, device,
    )

    finalised: dict[int, dict] = {}
    for feat_id in args.features:
        result = finalise_stats(raw_stats[feat_id], tokenizer, args.top_k, args.min_count)
        finalised[feat_id] = result

        with open(out_dir / f"grad_stats_{feat_id}.json", "w") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)

        print(f"\n[grad_attr] Feature {feat_id}:")
        print(f"  BOS fraction: mean={result['bos_mean']:.2%}  std={result['bos_std']:.2%}")
        print(f"  Top 10 tokens by gradient:")
        for row in result["top_tokens"][:10]:
            print(f"    {repr(row['token_str']):<30}  mean_grad={row['mean_grad']:.6f}  n={row['count']}")

    save_grad_plot(finalised, out_dir, top_n=20)

    with open(out_dir / "meta.json", "w") as f:
        json.dump({
            "model":        args.model,
            "features":     args.features,
            "best_layer":   best_layer,
            "target_layer": target_layer,
            "sae_id":       sae_id,
            "n_vuln":       len(vuln),
            "n_patched":    len(patched),
            "min_count":    args.min_count,
            "top_k":        args.top_k,
            "seed":         args.seed,
            "timestamp":    datetime.now().isoformat(),
        }, f, indent=2)

    print(f"\n[grad_attr] Done -> {out_dir}")


if __name__ == "__main__":
    main()
