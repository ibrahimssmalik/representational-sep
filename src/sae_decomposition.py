"""
SAE Feature Decomposition.

Applies GemmaScope JumpReLU SAEs post-hoc to cached baseline residual stream
activations. No model re-runs needed except for the one-time model-level cache
(Pile-10k frequency filter + LM head weights for logit lens).

Model-level caches (shared across runs, stored at SAE_DECOMP_DIR root):
    pile_cache_{model}.npz   -- Pile-10k firing frequencies [n_layers, d_sae] per layer
    lm_head_{model}.npz      -- LM head weight + vocab for logit lens

Per-run outputs (SAE_DECOMP_DIR / {model}_{timestamp}/):
    meta.json                -- run parameters and summary
    layer_stats/layer_LL.npz -- t_stats, sep, freq, mu per feature; pile-filtered variants
    top_features.npz         -- per-sample activations for top-K features (best layer ±1)
    three_way_profiles.json  -- vuln / patched / verified-safe stats for top features
    logit_lens.json          -- top-20 token projections per top feature
    cwe_stats/CWE-XXX.npz   -- within-CWE t-stats at best layer

Usage:
    python sae_decomposition.py --model 2b --pile-samples 500
    python src/sae_decomposition.py --model 9b --run-dir results/baseline/9b_<run_id>
    python sae_decomposition.py --model 2b --no-model   # skip pile+logit-lens; need existing cache
    python sae_decomposition.py --model 2b --pile-only  # build cache only; skip analysis
"""

import argparse
import gc
import json
import re
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy import stats as scipy_stats
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))
from core.config import (
    CWE_BENCH_TYPES,
    D_MODEL_2B, D_MODEL_9B,
    MODEL_2B, MODEL_9B,
    N_LAYERS_2B, N_LAYERS_9B,
    BASELINE_DIR, SAE_DECOMP_DIR,
    PILE_FILTER_FREQ,
    SAE_WIDTH,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

TOP_K = 20          # top features to track in full detail
PILE_MAX_LEN = 256  # max tokens per Pile-10k sample


# ---------------------------------------------------------------------------
# SAE utilities
# ---------------------------------------------------------------------------

def _release(model_tag: str) -> str:
    return "gemma-scope-2b-pt-res" if model_tag == "2b" else "gemma-scope-9b-pt-res"


def _load_pretrained_yaml() -> dict:
    """Load SAELens pretrained_saes.yaml from the installed package."""
    import yaml
    import sae_lens as _sl
    yaml_path = Path(_sl.__file__).parent / "pretrained_saes.yaml"
    with open(yaml_path) as f:
        return yaml.safe_load(f)


def find_sae_ids(release: str, width: str = "16k", target_l0: int = 82) -> dict[int, str]:
    """Parse pretrained_saes.yaml and return {layer: sae_id}.
    For each layer picks the L0 checkpoint closest to target_l0."""
    data = _load_pretrained_yaml()
    if release not in data:
        available = [k for k in data if "gemma-scope" in k]
        raise ValueError(
            f"Release '{release}' not found. GemmaScope releases: {available[:8]}"
        )
    # saes is a list of dicts with keys: id, path, l0 (optional)
    saes = data[release]["saes"]

    by_layer: dict[int, list[tuple[int, str]]] = {}
    for entry in saes:
        sae_id = entry["id"]
        m = re.match(rf"^layer_(\d+)/width_{width}/average_l0_(\d+)$", sae_id)
        if m:
            layer, l0 = int(m.group(1)), int(m.group(2))
            by_layer.setdefault(layer, []).append((l0, sae_id))

    if not by_layer:
        raise ValueError(f"No SAEs matching width_{width} in release {release}.")

    result = {}
    for layer, candidates in sorted(by_layer.items()):
        _, sae_id = min(candidates, key=lambda x: abs(x[0] - target_l0))
        result[layer] = sae_id

    print(f"[sae_decomp] Found {len(result)} SAEs for {release}/width_{width} "
          f"(target L0={target_l0})")
    return result


def load_sae(release: str, sae_id: str, device: str = "cpu"):
    from sae_lens import SAE
    sae = SAE.from_pretrained(release=release, sae_id=sae_id, device=device)
    return sae.eval()


def sae_encode(sae, acts_np: np.ndarray, device: str = "cpu") -> np.ndarray:
    """Encode residual stream activations through a JumpReLU SAE.
    acts_np: [n, d_model] float32 → returns [n, d_sae] float32 (sparse)."""
    import torch
    with torch.no_grad():
        # Cast to SAE parameter dtype (GemmaScope SAEs may be bfloat16)
        x = torch.from_numpy(acts_np).to(device=device, dtype=sae.W_enc.dtype)
        feats = sae.encode(x)
    return feats.cpu().float().numpy()


# ---------------------------------------------------------------------------
# Model-dependent cache (Pile-10k frequencies + LM head)
# ---------------------------------------------------------------------------

def build_model_cache(
    model_tag: str, sae_ids: dict[int, str], n_pile: int, device: str
) -> tuple[np.ndarray, np.ndarray, list[str], list[int]]:
    """Run the model on Pile-10k text, encode through SAEs, compute firing
    frequencies. Also extracts the LM head weight for logit lens.

    Returns:
        pile_freq  [n_layers, d_sae]    -- fraction of samples each feature fired on
        lm_head_w  [vocab_size, d_model] -- unembedding weight
        vocab      [vocab_size]          -- token strings
        layers     list[int]             -- layer indices matching pile_freq rows
    """
    import torch
    from datasets import load_dataset
    from core.model_runner import load_model, ResidualStreamExtractor

    model_id = MODEL_2B if model_tag == "2b" else MODEL_9B
    layers = sorted(sae_ids.keys())
    release = _release(model_tag)

    print(f"[sae_decomp] Loading {model_id} for Pile-10k cache ...")
    tokenizer, model = load_model(model_id, device=device)

    lm_head_w = model.lm_head.weight.detach().cpu().float().numpy()
    vocab = tokenizer.convert_ids_to_tokens(list(range(lm_head_w.shape[0])))
    print(f"[sae_decomp] LM head: {lm_head_w.shape}, vocab: {len(vocab)}")

    print(f"[sae_decomp] Loading Pile-10k (up to {n_pile} samples) ...")
    pile = load_dataset("NeelNanda/pile-10k", split="train", trust_remote_code=True)
    texts = [pile[i]["text"] for i in range(min(n_pile, len(pile)))]

    # Pass 1: forward through model, cache final-token residual stream per layer
    layer_acts: dict[int, list[np.ndarray]] = {L: [] for L in layers}
    n_ok = 0

    with ResidualStreamExtractor(model) as extractor:
        for text in tqdm(texts, desc="Pile-10k: model forward"):
            try:
                inputs = tokenizer(
                    text, return_tensors="pt",
                    truncation=True, max_length=PILE_MAX_LEN,
                ).to(device)
                plen = inputs["input_ids"].shape[1]
                if plen < 2:
                    continue
                # Extractor caches state across calls; reset per sample
                extractor._final_token_idx = plen - 1
                extractor._activations.clear()
                with torch.no_grad():
                    # use_cache=False: no KV-cache allocation; we only need the forward pass
                    model(**inputs, use_cache=False)
                acts = extractor.get_activations()
                for L in layers:
                    if L in acts:
                        layer_acts[L].append(acts[L].float().numpy())
                n_ok += 1
            except Exception:
                continue

    print(f"[sae_decomp] Pile-10k: {n_ok}/{len(texts)} samples processed")

    # Unload model before SAE pass: can't hold a 9B model and 42 SAEs in memory together
    del model
    gc.collect()
    if device == "cuda":
        import torch as _t
        _t.cuda.empty_cache()

    # Pass 2: encode through SAEs layer by layer
    pile_freq = None
    d_sae = None

    for li, layer in enumerate(tqdm(layers, desc="Pile-10k: SAE encode")):
        if not layer_acts[layer]:
            continue
        acts_mat = np.stack(layer_acts[layer])   # [n_ok, d_model]
        sae = load_sae(release, sae_ids[layer], device="cpu")
        feats = sae_encode(sae, acts_mat, device="cpu")  # [n_ok, d_sae]
        del sae

        if pile_freq is None:
            d_sae = feats.shape[1]
            pile_freq = np.zeros((len(layers), d_sae), dtype=np.float32)

        pile_freq[li] = (feats > 0).sum(axis=0) / max(len(acts_mat), 1)

    if pile_freq is None:
        raise RuntimeError("No Pile-10k activations were cached; check model loading.")

    return pile_freq, lm_head_w, vocab, layers


def load_or_build_model_cache(
    model_tag: str, sae_ids: dict[int, str], n_pile: int, device: str
) -> tuple[np.ndarray, np.ndarray, list[str], list[int]]:
    """Load model-level caches from disk if available; otherwise compute and save."""
    SAE_DECOMP_DIR.mkdir(parents=True, exist_ok=True)
    pile_path   = SAE_DECOMP_DIR / f"pile_cache_{model_tag}.npz"
    lmhead_path = SAE_DECOMP_DIR / f"lm_head_{model_tag}.npz"

    if pile_path.exists() and lmhead_path.exists():
        print(f"[sae_decomp] Loading model caches from {SAE_DECOMP_DIR} ...")
        pile_data  = np.load(pile_path)
        lm_data    = np.load(lmhead_path, allow_pickle=True)
        return (
            pile_data["pile_freq"],
            lm_data["lm_head_w"],
            lm_data["vocab"].tolist(),
            pile_data["layers"].tolist(),
        )

    pile_freq, lm_head_w, vocab, layers = build_model_cache(
        model_tag, sae_ids, n_pile, device
    )
    np.savez_compressed(pile_path,
                        pile_freq=pile_freq,
                        layers=np.array(layers))
    np.savez_compressed(lmhead_path,
                        lm_head_w=lm_head_w,
                        vocab=np.array(vocab, dtype=object))
    print(f"[sae_decomp] Saved: {pile_path}")
    print(f"[sae_decomp] Saved: {lmhead_path}")
    return pile_freq, lm_head_w, vocab, layers


# ---------------------------------------------------------------------------
# Baseline data loading
# ---------------------------------------------------------------------------

def find_baseline_run(model_tag: str, run_dir: Path | None) -> Path:
    if run_dir is not None:
        p = Path(run_dir)
        if not p.exists():
            raise FileNotFoundError(f"--run-dir {p} does not exist")
        return p
    candidates = sorted(
        d for d in BASELINE_DIR.iterdir()
        if d.is_dir() and d.name.startswith(f"{model_tag}_")
    )
    if not candidates:
        raise FileNotFoundError(
            f"No baseline run directories found in {BASELINE_DIR} for model={model_tag}"
        )
    chosen = candidates[-1]
    print(f"[sae_decomp] Auto-selected baseline run: {chosen.name}")
    return chosen


def load_baseline_results(run_dir: Path) -> list[dict]:
    results_file = run_dir / "results.jsonl"
    if not results_file.exists():
        raise FileNotFoundError(f"results.jsonl not found in {run_dir}")
    return [json.loads(line) for line in results_file.open()]


def load_all_activations(
    run_dir: Path, sample_ids: list[str], n_layers: int, d_model: int
) -> np.ndarray:
    """Load all baseline cached activations in one I/O pass.
    Returns [n_samples, n_layers, d_model] float32."""
    cache_dir = run_dir / "activations"
    # Pre-fill with zeros; missing activation files leave a zero vector (neutral default)
    acts = np.zeros((len(sample_ids), n_layers, d_model), dtype=np.float32)
    missing = 0

    for i, sid in enumerate(tqdm(sample_ids, desc="Loading baseline activations")):
        fpath = cache_dir / f"{sid}.npz"
        if not fpath.exists():
            missing += 1
            continue
        with np.load(fpath) as f:
            for L in range(n_layers):
                key = f"layer_{L}"
                if key in f:
                    acts[i, L] = f[key]

    if missing:
        print(f"[sae_decomp] Warning: {missing}/{len(sample_ids)} activation files missing")
    return acts


# ---------------------------------------------------------------------------
# Statistical analysis
# ---------------------------------------------------------------------------

def compute_t_stats(acts_vuln: np.ndarray, acts_safe: np.ndarray) -> np.ndarray:
    """Vectorized Welch t-statistic over non-zero activations only (Tahimic & Cheng §4).
    acts_vuln: [n_vuln, d_sae], acts_safe: [n_safe, d_sae] → t_stats [d_sae] float32."""
    v = acts_vuln.astype(np.float64)
    s = acts_safe.astype(np.float64)

    n_v = (v > 0).sum(axis=0)
    n_s = (s > 0).sum(axis=0)
    sum_v = v.sum(axis=0)
    sum_s = s.sum(axis=0)
    sq_v  = (v ** 2).sum(axis=0)
    sq_s  = (s ** 2).sum(axis=0)

    mu_v = np.where(n_v > 0, sum_v / np.maximum(n_v, 1), 0.0)
    mu_s = np.where(n_s > 0, sum_s / np.maximum(n_s, 1), 0.0)

    # Clamp to 0; float rounding can yield tiny negatives under sqrt
    var_v = np.maximum(np.where(n_v > 1, sq_v / np.maximum(n_v, 1) - mu_v ** 2, 0.0), 0.0)
    var_s = np.maximum(np.where(n_s > 1, sq_s / np.maximum(n_s, 1) - mu_s ** 2, 0.0), 0.0)

    # SE of the mean difference using population variance (not sample/Welch); 1e-12 guards dead features
    se = np.sqrt(var_v / np.maximum(n_v, 1) + var_s / np.maximum(n_s, 1))
    # Require ≥5 non-zero; tiny n with near-threshold JumpReLU features causes t to explode
    t  = np.where((n_v >= 5) & (n_s >= 5), (mu_v - mu_s) / (se + 1e-12), 0.0)
    return t.astype(np.float32)


def compute_separation(acts_vuln: np.ndarray, acts_safe: np.ndarray) -> np.ndarray:
    """Separation score = f_vuln − f_safe (firing frequency difference).
    Switch-like features score near ±1. Returns [d_sae] float32."""
    f_v = (acts_vuln > 0).mean(axis=0)
    f_s = (acts_safe > 0).mean(axis=0)
    return (f_v - f_s).astype(np.float32)


def three_way_stats(
    acts_vuln: np.ndarray,
    acts_patch: np.ndarray,
    acts_verified: np.ndarray,
    feature_ids: np.ndarray,
) -> list[dict]:
    """Per-sample activation stats for each group, plus Mann-Whitney tests.
    Core prediction (FPR mechanism): a_vuln ≈ a_patched >> a_verified."""

    def _grp(a: np.ndarray) -> dict:
        if len(a) == 0:
            return {"n": 0, "n_fire": 0, "freq": 0.0, "mean_nz": 0.0, "mean_all": 0.0}
        nz = a[a > 0]
        return {
            "n":        int(len(a)),
            "n_fire":   int((a > 0).sum()),
            "freq":     float((a > 0).mean()),
            "mean_nz":  float(nz.mean()) if len(nz) > 0 else 0.0,
            "mean_all": float(a.mean()),
        }

    def _mw(a: np.ndarray, b: np.ndarray, alternative: str = "greater") -> dict:
        if len(a) < 2 or len(b) < 2:
            return {"u": None, "p": None, "significant": None}
        u, p = scipy_stats.mannwhitneyu(a, b, alternative=alternative)
        return {"u": float(u), "p": float(p), "significant": bool(p < 0.05)}

    results = []
    for j in feature_ids:
        v = acts_vuln[:, j]   if len(acts_vuln)    > 0 else np.array([])
        p = acts_patch[:, j]  if len(acts_patch)   > 0 else np.array([])
        c = acts_verified[:, j] if len(acts_verified) > 0 else np.array([])

        results.append({
            "feature_id":              int(j),
            "vuln":                    _grp(v),
            "patched":                 _grp(p),
            "verified":                _grp(c),
            # H0: vuln == patched (fail to reject -> feature is context-sensitive, not vuln-specific)
            "test_vuln_vs_patched":    _mw(v, p),
            # H0: patched <= verified (reject -> patched still fires more than verified)
            "test_patched_vs_verified": _mw(p, c),
        })
    return results


def compute_logit_lens(
    sae,
    feature_ids: list[int],
    lm_head_w: np.ndarray,
    vocab: list[str],
    top_n: int = 20,
) -> dict:
    """Project SAE decoder directions through the unembedding matrix.
    Returns top tokens and logit effects per feature (no final-norm applied;
    sign/relative magnitude still meaningful for direction interpretation)."""
    W_dec = sae.W_dec.detach().cpu().float().numpy()  # [d_sae, d_model]
    results = {}
    for j in feature_ids:
        direction = W_dec[j]                       # [d_model]
        logit_effect = direction @ lm_head_w.T     # [vocab_size]
        top_ids = np.argsort(-logit_effect)[:top_n]
        bot_ids = np.argsort(logit_effect)[:top_n]
        results[str(j)] = {
            "top_promoted":    [vocab[i] if i < len(vocab) else f"<{i}>" for i in top_ids],
            "top_promoted_effects": logit_effect[top_ids].tolist(),
            "top_suppressed":  [vocab[i] if i < len(vocab) else f"<{i}>" for i in bot_ids],
            "top_suppressed_effects": logit_effect[bot_ids].tolist(),
        }
    return results


# ---------------------------------------------------------------------------
# Main analysis loop
# ---------------------------------------------------------------------------

def run_analysis(
    model_tag: str,
    run_dir: Path,
    sae_ids: dict[int, str],
    pile_freq: np.ndarray,
    pile_layers: list[int],
    lm_head_w: np.ndarray,
    vocab: list[str],
    all_acts: np.ndarray,
    results: list[dict],
    out_dir: Path,
    top_k: int,
) -> None:
    release = _release(model_tag)
    layers  = sorted(sae_ids.keys())

    splits  = np.array([r["split"]            for r in results])
    sources = np.array([r["source"]           for r in results])
    cwes    = np.array([r.get("cwe_gt") or "" for r in results])

    is_vuln     = splits == "vulnerable"
    # "safe" pools both negative classes for the primary t-stat (vuln vs. everything else)
    is_safe     = (splits == "patched") | (splits == "verified_safe")
    is_patched  = (splits == "patched")  & (sources == "cwe_bench")
    is_verified = (splits == "verified_safe") & (sources == "securibench")
    is_vuln_cwe = (splits == "vulnerable")    & (sources == "cwe_bench")

    print(f"[sae_decomp] Groups: vuln={is_vuln.sum()} safe={is_safe.sum()} "
          f"patched={is_patched.sum()} verified={is_verified.sum()}")

    # pile_freq rows are indexed by position in pile_layers, not by layer number directly
    pile_idx = {L: li for li, L in enumerate(pile_layers)}

    out_layer_dir = out_dir / "layer_stats"
    out_layer_dir.mkdir(parents=True, exist_ok=True)

    best_layer: int | None = None
    best_max_t = -np.inf
    layer_summary: dict[int, dict] = {}

    # ── Per-layer statistics ─────────────────────────────────────────────────
    print("[sae_decomp] Computing per-layer SAE stats ...")
    for layer in tqdm(layers, desc="Layer loop"):
        acts_layer = all_acts[:, layer, :]   # [n_samples, d_model]

        sae   = load_sae(release, sae_ids[layer], device="cpu")
        feats = sae_encode(sae, acts_layer)  # [n_samples, d_sae]
        del sae

        # Pile-10k generic-feature mask
        if layer in pile_idx:
            pf = pile_freq[pile_idx[layer]]
        else:
            pf = np.zeros(feats.shape[1], dtype=np.float32)
        not_generic = (pf <= PILE_FILTER_FREQ)

        feats_vuln = feats[is_vuln]
        feats_safe = feats[is_safe]

        t_raw  = compute_t_stats(feats_vuln, feats_safe)
        sep    = compute_separation(feats_vuln, feats_safe)
        freq_v = (feats_vuln > 0).mean(axis=0).astype(np.float32)
        freq_s = (feats_safe  > 0).mean(axis=0).astype(np.float32)

        # Zero out generic features rather than masking; keeps arrays dense for downstream ops
        t_filt   = np.where(not_generic, t_raw,  0.0).astype(np.float32)
        sep_filt = np.where(not_generic, sep,     0.0).astype(np.float32)

        max_t = float(np.abs(t_filt).max())
        if max_t > best_max_t:
            best_max_t = max_t
            best_layer = layer

        layer_summary[layer] = {
            "max_t":        max_t,
            "max_sep":      float(sep_filt.max()),
            "n_active":     int(not_generic.sum()),
            "top_t_feat":   int(np.abs(t_filt).argmax()),
        }

        np.savez_compressed(
            out_layer_dir / f"layer_{layer:02d}.npz",
            t_raw=t_raw,
            t_filt=t_filt,
            sep=sep.astype(np.float32),
            sep_filt=sep_filt,
            freq_vuln=freq_v,
            freq_safe=freq_s,
            pile_freq_layer=pf,
            not_generic=not_generic,
        )

    assert best_layer is not None, "No layers were processed."
    print(f"[sae_decomp] Best layer: {best_layer}  max|t|={best_max_t:.3f}")

    # ── Top features: per-sample activations + three-way profiles + logit lens
    # Clamp ±1 to valid layer range so boundary layers don't request a non-existent neighbour
    three_way_layers = sorted(
        {max(layers[0], best_layer - 1), best_layer, min(layers[-1], best_layer + 1)}
        & set(layers)
    )

    logit_data: dict = {}
    top_npz: dict   = {}
    profiles_by_layer: dict = {}

    for layer in tqdm(three_way_layers, desc="Top features"):
        saved    = np.load(out_layer_dir / f"layer_{layer:02d}.npz")
        t_filt   = saved["t_filt"]
        sep_filt = saved["sep_filt"]
        top_ids  = np.argsort(-np.abs(t_filt))[:top_k]  # rank by prediction score, not steering

        acts_layer = all_acts[:, layer, :]
        sae        = load_sae(release, sae_ids[layer], device="cpu")
        feats      = sae_encode(sae, acts_layer)  # [n_samples, d_sae]

        # Three-way profile for FPR mechanism
        profile = three_way_stats(
            feats[is_vuln_cwe],
            feats[is_patched],
            feats[is_verified],
            top_ids,
        )

        if layer == best_layer:
            logit_data = compute_logit_lens(sae, top_ids.tolist(), lm_head_w, vocab)

        del sae

        top_npz[f"feature_ids_{layer}"] = top_ids
        top_npz[f"t_filt_{layer}"]      = t_filt[top_ids]
        top_npz[f"sep_filt_{layer}"]    = sep_filt[top_ids]
        top_npz[f"acts_{layer}"]        = feats[:, top_ids].astype(np.float32)
        profiles_by_layer[str(layer)]   = profile

    top_npz["splits"]            = splits
    top_npz["sources"]           = sources
    top_npz["cwes"]              = cwes
    top_npz["best_layer"]        = np.array([best_layer])
    top_npz["three_way_layers"]  = np.array(three_way_layers)
    np.savez_compressed(out_dir / "top_features.npz", **top_npz)

    with open(out_dir / "logit_lens.json", "w") as f:
        json.dump(logit_data, f, indent=2)

    with open(out_dir / "three_way_profiles.json", "w") as f:
        json.dump(profiles_by_layer, f, indent=2)

    # ── CWE-specific t-stats at best layer ──────────────────────────────────
    out_cwe_dir = out_dir / "cwe_stats"
    out_cwe_dir.mkdir(parents=True, exist_ok=True)

    acts_best    = all_acts[:, best_layer, :]
    sae_best     = load_sae(release, sae_ids[best_layer], device="cpu")
    feats_best   = sae_encode(sae_best, acts_best)
    # Reuse the already-saved Pile filter rather than re-running it
    not_gen_best = np.load(out_layer_dir / f"layer_{best_layer:02d}.npz")["not_generic"]

    for cwe_type in CWE_BENCH_TYPES:
        mask_cwe = is_vuln & (cwes == cwe_type)
        if mask_cwe.sum() < 5:
            print(f"[sae_decomp] {cwe_type}: only {mask_cwe.sum()} vuln samples; skipping")
            continue
        t_cwe      = compute_t_stats(feats_best[mask_cwe], feats_best[is_safe])
        t_cwe_filt = np.where(not_gen_best, t_cwe, 0.0).astype(np.float32)
        np.savez_compressed(
            out_cwe_dir / f"{cwe_type}.npz",
            t_filt=t_cwe_filt,
            n_vuln=np.array(int(mask_cwe.sum())),
        )
        top5 = np.argsort(-np.abs(t_cwe_filt))[:5]
        print(f"[sae_decomp] {cwe_type} (n={mask_cwe.sum()}): "
              f"top features {top5.tolist()} "
              f"t={t_cwe_filt[top5].round(2).tolist()}")

    del sae_best

    # ── Summary printout ─────────────────────────────────────────────────────
    print("\n=== SAE Decomposition Summary ===")
    print(f"Best layer: {best_layer}  max|t|={best_max_t:.3f}")
    saved_best = np.load(out_layer_dir / f"layer_{best_layer:02d}.npz")
    t_filt_best = saved_best["t_filt"]
    top5_global = np.argsort(-np.abs(t_filt_best))[:5]
    print(f"Top 5 prediction features (layer {best_layer}): "
          f"{top5_global.tolist()}  "
          f"t={t_filt_best[top5_global].round(2).tolist()}")
    sep_filt_best = saved_best["sep_filt"]
    top5_sep = np.argsort(-sep_filt_best)[:5]
    print(f"Top 5 steering features (layer {best_layer}): "
          f"{top5_sep.tolist()}  "
          f"sep={sep_filt_best[top5_sep].round(3).tolist()}")

    three_way_best = profiles_by_layer[str(best_layer)]
    if three_way_best:
        feat0 = three_way_best[0]
        print(f"\nThree-way profile (feature {feat0['feature_id']} @ layer {best_layer}):")
        print(f"  vuln    freq={feat0['vuln']['freq']:.1%}  "
              f"mean_nz={feat0['vuln']['mean_nz']:.3f}")
        print(f"  patched freq={feat0['patched']['freq']:.1%}  "
              f"mean_nz={feat0['patched']['mean_nz']:.3f}")
        print(f"  verified freq={feat0['verified']['freq']:.1%}  "
              f"mean_nz={feat0['verified']['mean_nz']:.3f}")
        p_vp = feat0["test_vuln_vs_patched"]["p"]
        p_pv = feat0["test_patched_vs_verified"]["p"]
        print(f"  vuln>patched: p={p_vp:.3f}  patched>verified: p={p_pv:.3f}")

    # ── Meta ─────────────────────────────────────────────────────────────────
    meta = {
        "model_tag":      model_tag,
        "baseline_run_dir": str(run_dir),
        "best_layer":     best_layer,
        "best_max_t":     best_max_t,
        "layer_summary":  {str(k): v for k, v in layer_summary.items()},
        "three_way_layers": three_way_layers,
        "top_k":          top_k,
        "pile_filter_freq": PILE_FILTER_FREQ,
        "n_samples":      int(len(results)),
        "n_vuln":         int(is_vuln.sum()),
        "n_safe":         int(is_safe.sum()),
        "n_patched":      int(is_patched.sum()),
        "n_verified":     int(is_verified.sum()),
        "n_vuln_cwe":     int(is_vuln_cwe.sum()),
        "sae_ids":        {str(k): v for k, v in sae_ids.items()},
        "timestamp":      datetime.now().isoformat(),
    }
    with open(out_dir / "meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    print(f"\n[sae_decomp] All outputs saved to {out_dir}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model",         choices=["2b", "9b"], default="2b")
    parser.add_argument("--run-dir",       type=Path, default=None,
                        help="baseline run dir; auto-selects latest if omitted")
    parser.add_argument("--pile-samples",  type=int, default=500,
                        help="Pile-10k samples for frequency filter (default: 500)")
    parser.add_argument("--top-k",         type=int, default=TOP_K,
                        help=f"Top features to track in detail (default: {TOP_K})")
    parser.add_argument("--target-l0",    type=int, default=82,
                        help="Preferred average_l0 checkpoint per layer (default: 82)")
    parser.add_argument("--no-model",      action="store_true",
                        help="Skip Pile-10k / logit-lens; require existing model cache")
    parser.add_argument("--pile-only",     action="store_true",
                        help="Build model cache only; skip the main SAE analysis")
    args = parser.parse_args()

    import torch
    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    print(f"[sae_decomp] model={args.model}  device={device}")

    n_layers = N_LAYERS_2B if args.model == "2b" else N_LAYERS_9B
    d_model  = D_MODEL_2B  if args.model == "2b" else D_MODEL_9B
    release  = _release(args.model)

    sae_ids = find_sae_ids(release, width=SAE_WIDTH, target_l0=args.target_l0)

    if args.no_model:
        pile_path   = SAE_DECOMP_DIR / f"pile_cache_{args.model}.npz"
        lmhead_path = SAE_DECOMP_DIR / f"lm_head_{args.model}.npz"
        if not pile_path.exists() or not lmhead_path.exists():
            raise FileNotFoundError(
                "--no-model requested but cache missing; run without --no-model first."
            )
        pile_data  = np.load(pile_path)
        lm_data    = np.load(lmhead_path, allow_pickle=True)
        pile_freq  = pile_data["pile_freq"]
        pile_layers = pile_data["layers"].tolist()
        lm_head_w  = lm_data["lm_head_w"]
        vocab      = lm_data["vocab"].tolist()
    else:
        pile_freq, lm_head_w, vocab, pile_layers = load_or_build_model_cache(
            args.model, sae_ids, args.pile_samples, device
        )

    if args.pile_only:
        print("[sae_decomp] --pile-only: cache built. Exiting.")
        return

    baseline_run = find_baseline_run(args.model, args.run_dir)
    results      = load_baseline_results(baseline_run)
    sample_ids   = [r["id"] for r in results]

    est_gb = len(sample_ids) * n_layers * d_model * 4 / 1e9
    print(f"[sae_decomp] Loading activations: {len(sample_ids)} samples × "
          f"{n_layers} layers × {d_model} dims ≈ {est_gb:.2f} GB")
    all_acts = load_all_activations(baseline_run, sample_ids, n_layers, d_model)

    run_id  = f"{args.model}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    out_dir = SAE_DECOMP_DIR / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[sae_decomp] Output directory: {out_dir}")

    run_analysis(
        model_tag=args.model,
        run_dir=baseline_run,
        sae_ids=sae_ids,
        pile_freq=pile_freq,
        pile_layers=pile_layers,
        lm_head_w=lm_head_w,
        vocab=vocab,
        all_acts=all_acts,
        results=results,
        out_dir=out_dir,
        top_k=args.top_k,
    )


if __name__ == "__main__":
    main()
