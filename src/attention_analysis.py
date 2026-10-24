"""
Attention Head Discriminativity Analysis.

For each of 42×16 = 672 attention heads in Gemma-2-9B, computes the fraction
of attention from the final prompt token that lands on the Java code block
(vs. surrounding instruction text), for N samples per class.

Primary contrast: patched (P) vs. verified-safe (C), the FPR-gap-relevant pair.
A head that attends significantly more to code in P than in C is a candidate
mediator of why the model flags patched-but-safe Java as vulnerable.

Uses a single forward pass per sample (output_attentions=True, no generation).

Outputs (INTERVENTIONS_DIR / attention_{model}_{timestamp}/):
    meta.json              -- run parameters
    sample_stats.json      -- per-sample (layer, head) attn_code + entropy
    head_stats.json        -- MW U stats + per-class means for every (layer, head)
    top_heads.json         -- heads with p < p_thresh for P-vs-C, ranked by |diff_pc|
    heatmap_attention.png  -- 2-panel heatmap: -log10(p) and mean(P)-mean(C)

Usage:
    python attention_analysis.py --model 9b
    python attention_analysis.py --model 9b --n-per-class 50
"""

import argparse
import gc
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from scipy import stats as scipy_stats
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))
from core.config import (
    CWE_BENCH_ROOT, SV_BENCH_ROOT,
    MODEL_2B, MODEL_9B,
    INTERVENTIONS_DIR,
)
from core.data_loading import load_cwe_bench_java, load_securibench_micro
from core.model_runner import load_model
from core.prompts import build_chat_messages


# ---------------------------------------------------------------------------
# Token segment detection
# ---------------------------------------------------------------------------

def find_code_token_span(
    prompt: str,
    offsets: list[tuple[int, int]],
) -> tuple[int, int]:
    """
    Return (code_start_tok, code_end_tok): the token index range of the Java
    code block within the prompt. Falls back to (0, len(offsets)) on failure.

    offsets: [(char_start, char_end), ...] from tokenizer offset_mapping.
    """
    java_fence  = "```java"
    close_fence = "\n```"

    java_char = prompt.find(java_fence)
    if java_char < 0:
        return 0, len(offsets)

    code_start_char = java_char + len(java_fence)
    code_end_char   = prompt.find(close_fence, code_start_char)
    if code_end_char < 0:
        code_end_char = len(prompt)

    # First token whose span ends after code_start_char
    code_start_tok = next(
        (i for i, (s, e) in enumerate(offsets) if e > code_start_char),
        len(offsets),
    )
    # First token whose span starts at or after code_end_char
    code_end_tok = next(
        (i for i, (s, e) in enumerate(offsets) if s >= code_end_char),
        len(offsets),
    )

    # Sanity: code span must be non-empty and within the prompt
    if code_start_tok >= code_end_tok or code_end_tok > len(offsets):
        return 0, len(offsets)

    return code_start_tok, code_end_tok


# ---------------------------------------------------------------------------
# Per-sample attention extraction
# ---------------------------------------------------------------------------

def extract_sample_stats(
    attn_tuple,
    final_pos: int,
    code_start: int,
    code_end: int,
    n_layers: int,
    n_heads: int,
) -> dict:
    """
    For each (layer, head): fraction of attention from the final prompt token
    that lands on code tokens (attn_code) + Shannon entropy of the distribution.

    attn_tuple: tuple of n_layers tensors, each (1, n_heads, seq_len, seq_len).
    Returns {layer: {head: {attn_code, entropy}}}.
    """
    eps = 1e-12
    result = {}
    for l in range(n_layers):
        # (n_heads, seq_len): row for final prompt token
        a = attn_tuple[l][0, :, final_pos, :].float().cpu().numpy()
        result[l] = {}
        for h in range(n_heads):
            ah = a[h]
            attn_code = float(ah[code_start:code_end].sum())
            entropy   = float(-np.sum(ah * np.log(ah + eps)))
            result[l][h] = {"attn_code": attn_code, "entropy": entropy}
    return result


# ---------------------------------------------------------------------------
# Main analysis loop
# ---------------------------------------------------------------------------

def run_attention_analysis(
    tokenizer, model,
    samples_v: list[dict],
    samples_p: list[dict],
    samples_c: list[dict],
    n_layers: int,
    n_heads: int,
    device: str,
) -> list[dict]:
    """
    Single forward pass per sample. Returns flat list of per-sample records.
    """
    all_samples = (
        [(s, "vulnerable")    for s in samples_v] +
        [(s, "patched")       for s in samples_p] +
        [(s, "verified_safe") for s in samples_c]
    )
    records = []

    for sample, split_label in tqdm(all_samples, desc="attention_analysis"):
        messages = build_chat_messages(
            sample["method_body"],
            source=sample.get("source", "cwe_bench"),
        )
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

        # Tokenize once with offset mapping; reuse same ids for forward pass
        enc = tokenizer(
            prompt,
            return_tensors="pt",
            return_offsets_mapping=True,
        )
        offsets    = enc.pop("offset_mapping")[0].tolist()  # remove before model call
        enc        = {k: v.to(device) for k, v in enc.items()}
        input_ids  = enc["input_ids"][0]
        prompt_len = input_ids.shape[0]
        final_pos  = prompt_len - 1

        code_start, code_end = find_code_token_span(prompt, offsets)

        with torch.no_grad():
            out = model(**enc, output_attentions=True, use_cache=False)

        stats = extract_sample_stats(
            out.attentions, final_pos, code_start, code_end, n_layers, n_heads
        )
        records.append({
            "id":         sample.get("id", ""),
            "split":      split_label,
            "seq_len":    int(prompt_len),
            "code_start": code_start,
            "code_end":   code_end,
            "head_stats": stats,
        })

        del out
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()

    return records


# ---------------------------------------------------------------------------
# Aggregate statistics
# ---------------------------------------------------------------------------

def compute_head_stats(records: list[dict], n_layers: int, n_heads: int) -> dict:
    """
    For each (layer, head): MW U tests + per-class means on attn_code.
    Returns {layer: {head: {...}}}.
    """
    by_class: dict[str, dict] = {
        "vulnerable":    {},
        "patched":       {},
        "verified_safe": {},
    }

    for rec in records:
        split = rec["split"]
        if split not in by_class:
            continue
        for l_key, heads in rec["head_stats"].items():
            for h_key, vals in heads.items():
                k = (int(l_key), int(h_key))
                by_class[split].setdefault(k, [])
                by_class[split][k].append(vals["attn_code"])

    def _mwu(a, b):
        if len(a) >= 3 and len(b) >= 3:
            stat, p = scipy_stats.mannwhitneyu(a, b, alternative="two-sided")
            return float(stat), float(p)
        return None, None

    agg = {}
    for l in range(n_layers):
        agg[l] = {}
        for h in range(n_heads):
            k = (l, h)
            v_vals = by_class["vulnerable"].get(k, [])
            p_vals = by_class["patched"].get(k, [])
            c_vals = by_class["verified_safe"].get(k, [])

            mwu_pc_stat, mwu_pc_p = _mwu(p_vals, c_vals)
            mwu_vp_stat, mwu_vp_p = _mwu(v_vals, p_vals)

            mean_v = float(np.mean(v_vals)) if v_vals else None
            mean_p = float(np.mean(p_vals)) if p_vals else None
            mean_c = float(np.mean(c_vals)) if c_vals else None
            diff_pc = (mean_p - mean_c) if (mean_p is not None and mean_c is not None) else None

            agg[l][h] = {
                "mwu_pc_stat":      mwu_pc_stat,
                "mwu_pc_p":         mwu_pc_p,
                "mwu_vp_stat":      mwu_vp_stat,
                "mwu_vp_p":         mwu_vp_p,
                "mean_attn_code_v": mean_v,
                "mean_attn_code_p": mean_p,
                "mean_attn_code_c": mean_c,
                "diff_pc":          diff_pc,
                "n_v": len(v_vals),
                "n_p": len(p_vals),
                "n_c": len(c_vals),
            }
    return agg


def rank_top_heads(head_stats: dict, p_thresh: float = 0.05) -> list[dict]:
    tops = []
    for l, heads in head_stats.items():
        for h, s in heads.items():
            p = s.get("mwu_pc_p")
            d = s.get("diff_pc")
            if p is not None and p < p_thresh and d is not None:
                tops.append({
                    "layer":           int(l),
                    "head":            int(h),
                    "diff_pc":         d,
                    "mwu_pc_p":        p,
                    "mwu_pc_stat":     s["mwu_pc_stat"],
                    "mean_attn_code_p": s["mean_attn_code_p"],
                    "mean_attn_code_c": s["mean_attn_code_c"],
                })
    tops.sort(key=lambda x: abs(x["diff_pc"]), reverse=True)
    return tops


# ---------------------------------------------------------------------------
# Heatmap
# ---------------------------------------------------------------------------

def save_heatmap(head_stats: dict, n_layers: int, n_heads: int, out_dir: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    neg_log_p   = np.zeros((n_layers, n_heads))
    diff_matrix = np.zeros((n_layers, n_heads))

    for l in range(n_layers):
        for h in range(n_heads):
            entry = head_stats.get(l, {}).get(h, {})
            p = entry.get("mwu_pc_p")
            d = entry.get("diff_pc")
            if p and p > 0:
                neg_log_p[l, h] = -np.log10(max(p, 1e-300))
            if d is not None:
                diff_matrix[l, h] = d

    fig, axes = plt.subplots(1, 2, figsize=(18, 12))

    im1 = axes[0].imshow(neg_log_p, aspect="auto", cmap="hot_r", interpolation="nearest")
    axes[0].set_xlabel("Head", fontsize=12)
    axes[0].set_ylabel("Layer", fontsize=12)
    axes[0].set_title(
        "Patched vs. Verified-safe\n$-\\log_{10}(p)$, MW $U$, attention to code block",
        fontsize=11,
    )
    axes[0].set_xticks(range(n_heads))
    axes[0].axhline(37.5, color="cyan", lw=1.5, ls="--", label="Layer 38")
    axes[0].legend(fontsize=9)
    plt.colorbar(im1, ax=axes[0], shrink=0.8, label="$-\\log_{10}(p)$")

    vmax = float(np.percentile(np.abs(diff_matrix), 99)) or 0.1
    im2 = axes[1].imshow(
        diff_matrix, aspect="auto", cmap="RdBu_r",
        vmin=-vmax, vmax=vmax, interpolation="nearest",
    )
    axes[1].set_xlabel("Head", fontsize=12)
    axes[1].set_ylabel("Layer", fontsize=12)
    axes[1].set_title(
        "Mean attn-to-code: Patched $-$ Verified-safe\n"
        "(red = head attends more to code in patched inputs)",
        fontsize=11,
    )
    axes[1].set_xticks(range(n_heads))
    axes[1].axhline(37.5, color="black", lw=1.5, ls="--", label="Layer 38")
    axes[1].legend(fontsize=9)
    plt.colorbar(im2, ax=axes[1], shrink=0.8, label="$\\Delta$ attn to code")

    plt.tight_layout()
    path = out_dir / "heatmap_attention.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[attn] Heatmap → {path}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Attention head discriminativity")
    parser.add_argument("--model",       default="9b", choices=["2b", "9b"])
    parser.add_argument("--n-per-class", type=int, default=100,
                        help="Max samples for V and P (C always uses all ~22)")
    parser.add_argument("--seed",        type=int, default=42)
    parser.add_argument("--p-thresh",    type=float, default=0.05)
    parser.add_argument("--run-id",      type=str, default=None)
    args = parser.parse_args()

    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    print(f"[attn] model={args.model}  device={device}")

    print("[attn] Loading datasets ...")
    samples_all = []
    for loader, root in [
        (load_cwe_bench_java,     CWE_BENCH_ROOT),
        (load_securibench_micro,  SV_BENCH_ROOT),
    ]:
        try:
            samples_all += loader(root)
        except FileNotFoundError as e:
            print(f"  Warning: {e}")

    vuln          = [s for s in samples_all if s["split"] == "vulnerable"    and s["source"] == "cwe_bench"]
    patched       = [s for s in samples_all if s["split"] == "patched"       and s["source"] == "cwe_bench"]
    verified_safe = [s for s in samples_all if s["split"] == "verified_safe"]

    rng = np.random.default_rng(args.seed)
    if len(vuln) > args.n_per_class:
        vuln    = [vuln[i]    for i in sorted(rng.choice(len(vuln),    args.n_per_class, replace=False))]
    if len(patched) > args.n_per_class:
        patched = [patched[i] for i in sorted(rng.choice(len(patched), args.n_per_class, replace=False))]

    print(f"[attn] V={len(vuln)}  P={len(patched)}  C={len(verified_safe)}")

    model_id = MODEL_2B if args.model == "2b" else MODEL_9B
    tokenizer, model = load_model(model_id, device=device, attn_implementation="eager")

    n_layers = model.config.num_hidden_layers
    n_heads  = model.config.num_attention_heads
    print(f"[attn] n_layers={n_layers}  n_heads={n_heads}")

    run_id  = args.run_id or f"attention_{args.model}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    out_dir = INTERVENTIONS_DIR / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[attn] Output → {out_dir}")

    records = run_attention_analysis(
        tokenizer, model,
        vuln, patched, verified_safe,
        n_layers, n_heads, device,
    )

    with open(out_dir / "sample_stats.json", "w") as f:
        json.dump(records, f)
    print(f"[attn] {len(records)} sample records saved")

    head_stats = compute_head_stats(records, n_layers, n_heads)
    with open(out_dir / "head_stats.json", "w") as f:
        json.dump(
            {str(l): {str(h): v for h, v in heads.items()}
             for l, heads in head_stats.items()},
            f, indent=2,
        )

    top = rank_top_heads(head_stats, p_thresh=args.p_thresh)
    with open(out_dir / "top_heads.json", "w") as f:
        json.dump(top, f, indent=2)
    print(f"[attn] {len(top)} heads with p < {args.p_thresh} for P-vs-C")
    for entry in top[:10]:
        print(f"  L{entry['layer']:02d} H{entry['head']:02d}  "
              f"diff_pc={entry['diff_pc']:+.4f}  "
              f"p={entry['mwu_pc_p']:.3e}  "
              f"mean_P={entry['mean_attn_code_p']:.4f}  "
              f"mean_C={entry['mean_attn_code_c']:.4f}")

    save_heatmap(head_stats, n_layers, n_heads, out_dir)

    with open(out_dir / "meta.json", "w") as f:
        json.dump({
            "model":      args.model,
            "n_vuln":     len(vuln),
            "n_patched":  len(patched),
            "n_verified": len(verified_safe),
            "n_layers":   n_layers,
            "n_heads":    n_heads,
            "p_thresh":   args.p_thresh,
            "seed":       args.seed,
            "timestamp":  datetime.now().isoformat(),
        }, f, indent=2)

    print(f"[attn] Done → {out_dir}")


if __name__ == "__main__":
    main()
