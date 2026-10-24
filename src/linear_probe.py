"""
Layer-wise Linear Probe AUROC.

At each of the 42 transformer layers in Gemma-2-9B, trains a logistic-regression
linear probe on the residual stream at the final prompt token and evaluates its
ability to discriminate vulnerability classes via stratified 5-fold CV AUROC.

Two contrasts:
  vc: vulnerable (V) vs. verified-safe (C) -- where does vulnerability signal crystallise?
  vp: vulnerable (V) vs. patched (P)        -- where does V/P distinction form?

Method: hook all 42 layers simultaneously via ResidualStreamExtractor, one forward
pass per sample, then fit LogisticRegression(C=1.0) + StratifiedKFold(5) per layer.

Note: ~22 C samples; vc AUROC is directional only with wide CIs.

Outputs (INTERVENTIONS_DIR / probe_{model}_{timestamp}/):
    meta.json        -- run parameters
    probe_auroc.json -- {layer: {vc: {mean, std, scores}, vp: {...}}}
    probe_auroc.png  -- AUROC curve over layers, intervention layer marked

Usage:
    python linear_probe.py --model 9b
    python linear_probe.py --model 9b --n-per-class 50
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
    N_LAYERS_2B, N_LAYERS_9B,
    INTERVENTIONS_DIR,
)
from core.data_loading import load_cwe_bench_java, load_securibench_micro
from core.model_runner import load_model, ResidualStreamExtractor
from core.prompts import build_chat_messages


# ---------------------------------------------------------------------------
# Activation collection
# ---------------------------------------------------------------------------

def collect_activations(
    tokenizer, model,
    samples: list[dict],
    n_layers: int,
    device: str,
) -> tuple[np.ndarray, list[str]]:
    """
    Single forward pass per sample with all layers hooked simultaneously.
    Returns:
        acts         : (n_samples, n_layers, d_model) float32
        split_labels : list of split strings, one per sample
    """
    acts_list:    list[np.ndarray] = []
    split_labels: list[str]        = []

    with ResidualStreamExtractor(model) as extractor:
        for sample in tqdm(samples, desc="collecting activations"):
            messages = build_chat_messages(
                sample["method_body"],
                source=sample.get("source", "cwe_bench"),
            )
            prompt = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True,
            )
            inputs     = tokenizer(prompt, return_tensors="pt").to(device)
            prompt_len = inputs["input_ids"].shape[1]

            extractor._final_token_idx = prompt_len - 1
            extractor._activations.clear()

            with torch.no_grad():
                model(**inputs, use_cache=False)

            layer_acts = extractor.get_activations()   # {layer_idx: Tensor(d_model)}

            if not layer_acts:
                print(f"  [warn] No activations for sample {sample.get('id', '?')}; skipping")
                del inputs
                continue

            d_model = next(iter(layer_acts.values())).shape[0]
            row = np.zeros((n_layers, d_model), dtype=np.float32)
            for l_idx, tensor in layer_acts.items():
                row[l_idx] = tensor.float().numpy()

            acts_list.append(row)
            split_labels.append(sample["split"])

            del inputs, layer_acts
            gc.collect()
            if device == "cuda":
                torch.cuda.empty_cache()

    acts = np.stack(acts_list, axis=0)   # (n_samples, n_layers, d_model)
    return acts, split_labels


# ---------------------------------------------------------------------------
# Probe fitting
# ---------------------------------------------------------------------------

def fit_probes(
    acts: np.ndarray,
    split_labels: list[str],
    n_layers: int,
    n_folds: int = 5,
    seed: int = 42,
) -> dict:
    """
    For each layer, fit probes for V-vs-C and V-vs-P and return CV AUROC.
    Returns {layer: {vc: {mean, std, scores}, vp: {...}}}.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_score

    labels  = np.array(split_labels)
    mask_v  = labels == "vulnerable"
    mask_p  = labels == "patched"
    mask_c  = labels == "verified_safe"

    cv = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)

    results = {}

    for l in tqdm(range(n_layers), desc="fitting probes"):
        X = acts[:, l, :]   # (n_samples, d_model)

        layer_res = {}
        for contrast, ma, mb in [("vc", mask_v, mask_c), ("vp", mask_v, mask_p)]:
            idx = np.where(ma | mb)[0]
            X_c = X[idx]
            y_c = ma[idx].astype(int)   # 1=V, 0=C or 0=P

            if len(np.unique(y_c)) < 2 or len(y_c) < n_folds * 2:
                layer_res[contrast] = {"mean": None, "std": None, "scores": []}
                continue

            clf    = LogisticRegression(C=1.0, max_iter=1000, solver="lbfgs")
            scores = cross_val_score(clf, X_c, y_c, cv=cv, scoring="roc_auc")
            layer_res[contrast] = {
                "mean":   float(scores.mean()),
                "std":    float(scores.std()),
                "scores": scores.tolist(),
            }

        results[l] = layer_res

    return results


# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------

def save_probe_plot(
    probe_results: dict,
    n_layers: int,
    intervention_layer: int,
    out_dir: Path,
):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    layers = list(range(n_layers))
    fig, ax = plt.subplots(figsize=(10, 5))

    for contrast, colour, label in [
        ("vc", "#EF4444", "V vs. C (vulnerable vs. verified-safe)"),
        ("vp", "#3B82F6", "V vs. P (vulnerable vs. patched)"),
    ]:
        raw_means = [probe_results[l][contrast]["mean"] for l in layers]
        raw_stds  = [probe_results[l][contrast]["std"]  for l in layers]

        valid = [(l, m, s) for l, m, s in zip(layers, raw_means, raw_stds) if m is not None]
        if not valid:
            continue
        ls, ms, ss = zip(*valid)
        ms, ss = np.array(ms), np.array(ss)

        ax.plot(ls, ms, color=colour, linewidth=2, label=label)
        ax.fill_between(ls, ms - ss, ms + ss, color=colour, alpha=0.15)

    ax.axvline(
        intervention_layer, color="#6B7280", linestyle="--", linewidth=1.5,
        label=f"Intervention layer ({intervention_layer})",
    )
    ax.axhline(0.5, color="#D1D5DB", linestyle=":", linewidth=1, label="Chance (0.5)")

    ax.set_xlabel("Layer", fontsize=12)
    ax.set_ylabel("AUROC (5-fold CV)", fontsize=12)
    ax.set_title("Layer-wise Linear Probe AUROC: Gemma-2-9B", fontsize=13)
    ax.set_xlim(0, n_layers - 1)
    ax.set_ylim(0.4, 1.05)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    path = out_dir / "probe_auroc.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[probe] Plot → {path}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Layer-wise linear probe AUROC")
    parser.add_argument("--model",       default="9b", choices=["2b", "9b"])
    parser.add_argument("--n-per-class", type=int, default=100,
                        help="Max V and P samples (C always uses all available)")
    parser.add_argument("--n-folds",     type=int, default=5)
    parser.add_argument("--seed",        type=int, default=42)
    parser.add_argument("--run-id",      type=str, default=None)
    args = parser.parse_args()

    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"

    n_layers = N_LAYERS_9B if args.model == "9b" else N_LAYERS_2B
    # Intervention layer from SAE decomp (argmax over layers of max_j |t_j|)
    intervention_layer = 38 if args.model == "9b" else 25
    print(f"[probe] model={args.model}  device={device}  layers={n_layers}")

    print("[probe] Loading datasets ...")
    samples_all = []
    for loader, root in [
        (load_cwe_bench_java,    CWE_BENCH_ROOT),
        (load_securibench_micro, SV_BENCH_ROOT),
    ]:
        try:
            samples_all += loader(root)
        except FileNotFoundError as e:
            print(f"  Warning: {e}")

    vuln    = [s for s in samples_all if s["split"] == "vulnerable"   and s["source"] == "cwe_bench"]
    patched = [s for s in samples_all if s["split"] == "patched"      and s["source"] == "cwe_bench"]
    safe    = [s for s in samples_all if s["split"] == "verified_safe"]

    rng = np.random.default_rng(args.seed)
    if len(vuln) > args.n_per_class:
        idx  = rng.choice(len(vuln), size=args.n_per_class, replace=False)
        vuln = [vuln[i] for i in sorted(idx)]
    if len(patched) > args.n_per_class:
        idx     = rng.choice(len(patched), size=args.n_per_class, replace=False)
        patched = [patched[i] for i in sorted(idx)]

    samples = vuln + patched + safe
    print(f"[probe] V={len(vuln)}  P={len(patched)}  C={len(safe)}  total={len(samples)}")
    if len(safe) < args.n_folds * 2:
        print(f"  [warn] C class has only {len(safe)} samples; vc AUROC will have wide CIs")

    model_id = MODEL_2B if args.model == "2b" else MODEL_9B
    tokenizer, model = load_model(model_id, device=device)

    acts, split_labels = collect_activations(tokenizer, model, samples, n_layers, device)
    print(f"[probe] Activations collected: {acts.shape}")  # (n_samples, n_layers, d_model)

    probe_results = fit_probes(acts, split_labels, n_layers, n_folds=args.n_folds, seed=args.seed)

    for contrast in ("vc", "vp"):
        valid = [(l, probe_results[l][contrast]["mean"]) for l in range(n_layers)
                 if probe_results[l][contrast]["mean"] is not None]
        if valid:
            peak_l, peak_auc = max(valid, key=lambda x: x[1])
            print(f"[probe] {contrast.upper()} peak: layer {peak_l}  AUROC={peak_auc:.4f}")

    run_id  = args.run_id or f"probe_{args.model}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    out_dir = INTERVENTIONS_DIR / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[probe] Output → {out_dir}")

    with open(out_dir / "probe_auroc.json", "w") as f:
        json.dump(probe_results, f, indent=2)

    save_probe_plot(probe_results, n_layers, intervention_layer, out_dir)

    with open(out_dir / "meta.json", "w") as f:
        json.dump({
            "model":              args.model,
            "n_vuln":             len(vuln),
            "n_patched":          len(patched),
            "n_safe":             len(safe),
            "n_layers":           n_layers,
            "n_folds":            args.n_folds,
            "seed":               args.seed,
            "intervention_layer": intervention_layer,
            "timestamp":          datetime.now().isoformat(),
        }, f, indent=2)

    print(f"\n[probe] Done → {out_dir}")


if __name__ == "__main__":
    main()
