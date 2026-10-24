from pathlib import Path

ROOT = Path(__file__).parent.parent.parent

# Shared datasets live above current project
CODE_ANALYSIS_DIR = ROOT.parent

# Dataset roots
CWE_BENCH_ROOT = CODE_ANALYSIS_DIR / "cwe-bench-java"
SV_BENCH_ROOT  = CODE_ANALYSIS_DIR / "sv-benchmarks"

# CWE-to-pillar mapping
CWE_MAPPING_FILE = ROOT / "data" / "CodeQL.xlsx"

RESULTS_DIR = ROOT / "results"

# Model IDs
MODEL_2B = "google/gemma-2-2b-it"
MODEL_9B = "google/gemma-2-9b-it"

# GemmaScope SAE feature count per layer
SAE_WIDTH = "16k"

# Gemma-2 architecture constants
D_MODEL_2B = 2304
D_MODEL_9B = 3584
N_LAYERS_2B = 26
N_LAYERS_9B = 42

# CWE-Bench-Java types (CWE-022=55, CWE-079=31, CWE-094=21, CWE-078=13)
CWE_BENCH_TYPES = ["CWE-022", "CWE-079", "CWE-094", "CWE-078"]

# Pile-10k filtering threshold (Tahimic & Cheng §4)
PILE_FILTER_FREQ = 0.02

# Output paths
BASELINE_DIR = RESULTS_DIR / "baseline"
SAE_DECOMP_DIR = RESULTS_DIR / "sae_decomp"
INTERVENTIONS_DIR = RESULTS_DIR / "interventions"
