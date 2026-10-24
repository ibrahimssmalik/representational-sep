# Representational Separability Without Causal Control

Artifact for the SANER 2027 submission: *"Representational Separability Without Causal Control: A Mechanistic Interpretability Study of LLM Vulnerability Detection"*.

Applies GemmaScope JumpReLU SAEs, linear probes, and causal interventions to Gemma-2-9B-IT to explain the 94.6% false-positive rate on patched Java code identified in the companion benchmark study.

Paper: [repository link, anonymised for review]

---

## Setup

Requires Python ≥ 3.10 and a GPU with ≥18 GB VRAM (≥48 GB system RAM).

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Model and SAE weights (`google/gemma-2-9b-it`, GemmaScope 16k) are fetched from HuggingFace Hub on first use. Set `HF_TOKEN` if the model is gated.

Two datasets are expected as siblings of this repository:

- `../cwe-bench-java/` — CWE-Bench-Java (Li et al., 2025)
- `../sv-benchmarks/` — SecuriBench Micro

---

## Reproducing results

All pre-computed results are in `results/`. To reproduce the paper's figures and statistics:

```bash
jupyter notebook notebooks/paper_numbers_validation.ipynb  # validates all cited numbers
jupyter notebook notebooks/baseline_analysis.ipynb         # baseline flag-rate breakdown
jupyter notebook notebooks/sae_feature_analysis.ipynb      # top features, logit lens, profiles
jupyter notebook notebooks/probe_analysis.ipynb            # layer-wise AUROC curves
jupyter notebook notebooks/steering_analysis.ipynb         # FPR vs. steering alpha
jupyter notebook notebooks/weight_ortho_analysis.ipynb     # orthogonalisation results
jupyter notebook notebooks/attention_analysis.ipynb        # attention head analysis
jupyter notebook notebooks/stats_verification.ipynb        # McNemar / paired tests
jupyter notebook notebooks/figures.ipynb                   # final paper figures
```

To re-run experiments from scratch, submit the LSF job scripts in `jobs/` in this order:

```bash
bsub < jobs/baseline_9b.sh            # inference + activation cache (required first)
bsub < jobs/sae_decomposition_9b.sh   # SAE decomposition (requires baseline cache)
python src/extract_features.py --layer 18  # V-vs-P feature ranking at layer 18
bsub < jobs/probe_9b.sh               # linear probes, all 42 layers
```

The remaining jobs are independent and can run in parallel after the baseline cache exists:

```bash
bsub < jobs/steering_9b.sh
bsub < jobs/steering_layer18_9b.sh
bsub < jobs/weight_ortho_9b.sh
bsub < jobs/weight_ortho_layer18_9b.sh
bsub < jobs/sae_ablation_layer18_9b.sh
bsub < jobs/dir_ablation_layer18_9b.sh
bsub < jobs/grad_attr_9b.sh
bsub < jobs/grad_attr_layer18_9b.sh
bsub < jobs/attention_9b.sh
PROMPT=cwe   bsub < jobs/prompt_ablation_9b.sh
PROMPT=nocwe bsub < jobs/prompt_ablation_9b.sh
python scripts/compute_dm_directions.py          # CPU, ~6 min; run before the next two lines
bsub < jobs/dm_ablation_layer18_9b.sh            # GPU, ~2 h
python scripts/analyze_dm_ablation.py results/sae_ablation/dm_ablation_9b_<ts>   # CPU, ~10 min
```

---

## Results layout

```
results/
├── baseline/
│   └── 9b_{timestamp}/
│       ├── results.jsonl          # per-sample predictions
│       └── activations/           # residual stream cache (1 .npz per sample, 42 layers)
├── sae_decomp/
│   └── 9b_{timestamp}/            # layer stats, top features, logit lens, CWE breakdowns
├── sae_decomp_layer18/
│   └── vp_features_layer18.json   # V-vs-P feature ranking at layer 18
├── probe/
│   └── probe_auroc.json           # AUROC per layer (vc and vp contrasts)
├── steering/                      # layer-38 steering results (features 13151, 10858)
├── steering_layer18/              # layer-18 steering results (features 13781, 5780)
├── weight_ortho/                  # W_U orthogonalisation (layer 38)
├── weight_ortho_layer18/          # W_U orthogonalisation (layer 18)
├── grad_attr_9b/                  # gradient attribution at layer 38
├── grad_attr_layer18_9b/          # gradient attribution at layer 18
├── attention/                     # attention head analysis (head_stats, top_heads)
├── prompt_ablation/               # cwe vs. nocwe prompt runs + feature activations
└── sae_ablation/
    ├── sae_ablation_9b_{timestamp}/    # SAE zero-ablation run (features 13781, 5780)
    ├── dir_ablation_9b_{timestamp}/    # directional ablation run
    ├── dm_ablation_9b_{timestamp}/     # diff-of-means direction ablation run
    └── dm_directions_9b.npz            # fitted V/P directions (42 layers)
```

---

## License

MIT
