"""
Extract V-vs-P (vulnerable vs. patched) discriminative SAE features at an
arbitrary layer, using cached baseline activations and the Pile-generic-feature
mask already computed by the SAE decomposition.

the SAE decomposition's own per-layer stats (t_filt, sep_filt) rank features against the
*pooled* safe class (patched + verified_safe). This script instead ranks
directly on freq_vuln - freq_patched, isolating the V/P contrast specifically
(the one relevant to hypothesis H3 / the FPR-gap investigation), reusing the
same not_generic Pile filter the SAE decomposition already computed for this layer so
results stay consistent with the rest of the pipeline.

No GPU forward pass needed: baseline cached residual-stream activations
already cover every layer, so this only requires loading the layer slice and
running it through one SAE.

Usage:
    python src/extract_features.py --layer 18
    python src/extract_features.py --layer 18 --top-k 10
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
from core.config import BASELINE_DIR, SAE_DECOMP_DIR, D_MODEL_2B, D_MODEL_9B, N_LAYERS_2B, N_LAYERS_9B
from sae_decomposition import (
    find_baseline_run, load_baseline_results, load_all_activations,
    load_sae, sae_encode, _release,
)


def main():
    parser = argparse.ArgumentParser(description="Extract V-vs-P features at a given layer")
    parser.add_argument("--model",      default="9b", choices=["2b", "9b"])
    parser.add_argument("--layer",      type=int, required=True)
    parser.add_argument("--top-k",      type=int, default=30)
    parser.add_argument("--sae-decomp-dir", type=Path, default=None,
                        help="SAE decomposition run dir to source sae_ids / not_generic mask from (default: latest)")
    args = parser.parse_args()

    n_layers = N_LAYERS_2B if args.model == "2b" else N_LAYERS_9B
    d_model  = D_MODEL_2B  if args.model == "2b" else D_MODEL_9B
    release  = _release(args.model)
    if not (0 <= args.layer < n_layers):
        parser.error(f"--layer {args.layer} out of range (0-{n_layers - 1})")

    # SAE decomposition run: sae_ids + not_generic Pile mask for this layer
    sae_decomp_dir = args.sae_decomp_dir
    if sae_decomp_dir is None:
        candidates = sorted(d for d in SAE_DECOMP_DIR.iterdir()
                            if d.is_dir() and d.name.startswith(f"{args.model}_"))
        if not candidates:
            raise FileNotFoundError(f"No SAE decomposition run directories found in {SAE_DECOMP_DIR}")
        sae_decomp_dir = candidates[-1]
    print(f"[extract_vp] SAE decomposition run: {sae_decomp_dir.name}")

    with open(sae_decomp_dir / "meta.json") as f:
        meta = json.load(f)
    sae_id = meta["sae_ids"][str(args.layer)]
    print(f"[extract_vp] Layer {args.layer}  SAE: {sae_id}")

    layer_stats_path = sae_decomp_dir / "layer_stats" / f"layer_{args.layer:02d}.npz"
    if not layer_stats_path.exists():
        raise FileNotFoundError(
            f"{layer_stats_path} not found — Pile-filter mask for layer {args.layer} "
            "isn't available in this SAE decomposition run."
        )
    not_generic = np.load(layer_stats_path)["not_generic"]
    print(f"[extract_vp] Pile filter: {not_generic.sum()}/{len(not_generic)} features not generic")

    baseline_run = find_baseline_run(args.model, None)
    results      = load_baseline_results(baseline_run)
    sample_ids = [r["id"] for r in results]

    splits  = np.array([r["split"]  for r in results])
    sources = np.array([r["source"] for r in results])
    is_vuln    = splits == "vulnerable"
    is_patched = (splits == "patched") & (sources == "cwe_bench")
    print(f"[extract_vp] V={is_vuln.sum()}  P={is_patched.sum()}")

    all_acts   = load_all_activations(baseline_run, sample_ids, n_layers, d_model)
    acts_layer = all_acts[:, args.layer, :]
    del all_acts

    sae   = load_sae(release, sae_id, device="cpu")
    feats = sae_encode(sae, acts_layer)   # [n_samples, d_sae]

    freq_vuln    = (feats[is_vuln]    > 0).mean(axis=0).astype(np.float32)
    freq_patched = (feats[is_patched] > 0).mean(axis=0).astype(np.float32)
    diff = freq_vuln - freq_patched

    diff_filt = np.where(not_generic, diff, -np.inf)
    top_ids = np.argsort(-diff_filt)[:args.top_k]

    rows = [
        {
            "feature_id":   int(fid),
            "freq_vuln":    float(freq_vuln[fid]),
            "freq_patched": float(freq_patched[fid]),
            "diff":         float(diff[fid]),
        }
        for fid in top_ids
    ]

    print(f"\n[extract_vp] Top {args.top_k} V>P features at layer {args.layer}:")
    for r in rows:
        print(f"  feat={r['feature_id']:<6}  freq_vuln={r['freq_vuln']:.3f}  "
              f"freq_patched={r['freq_patched']:.3f}  diff={r['diff']:+.3f}")

    out_path = SAE_DECOMP_DIR / sae_decomp_dir.name / f"vp_features_layer{args.layer}.json"
    with open(out_path, "w") as f:
        json.dump({
            "model": args.model, "layer": args.layer, "sae_id": sae_id,
            "n_vuln": int(is_vuln.sum()), "n_patched": int(is_patched.sum()),
            "top_features": rows,
        }, f, indent=2)
    print(f"\n[extract_vp] Saved: {out_path}")


if __name__ == "__main__":
    main()
