"""
Central configuration -- Hybrid Imputation Project (Project 2)

HOW TO SWITCH BRANCHES:
  Change ACTIVE_BRANCH to any of the available branches below.
  All paths auto-update.

Available branches:
  "Branch A"
  "Branch B"
  "Branch C"
  "Branch D"
  "Branch E"
"""

import os
from pathlib import Path


# ---------------------------------------------------------------------------
# [edit]  CHANGE THIS ONE LINE TO SWITCH BRANCHES
# ---------------------------------------------------------------------------

ACTIVE_BRANCH = os.environ.get("ACTIVE_BRANCH_OVERRIDE", "Branch A").strip()


# ---------------------------------------------------------------------------
# [FIX A-1, A-2] Validate ACTIVE_BRANCH immediately -- raises a clear error
# if the value is empty or not in the allowed list, rather than silently
# producing broken paths throughout the pipeline.
# ---------------------------------------------------------------------------

VALID_BRANCHES = ["Branch A", "Branch B", "Branch C", "Branch D", "Branch E"]

if not ACTIVE_BRANCH:
    raise ValueError(
        "ACTIVE_BRANCH is empty. "
        f"Set it to one of: {VALID_BRANCHES}"
    )
if ACTIVE_BRANCH not in VALID_BRANCHES:
    raise ValueError(
        f"Invalid ACTIVE_BRANCH='{ACTIVE_BRANCH}'. "
        f"Choose from: {VALID_BRANCHES}"
    )


# ---------------------------------------------------------------------------
# Auto-generated settings -- do not edit below unless necessary
# ---------------------------------------------------------------------------

RAW_DATA_ROOT = Path("data") / "raw"
RESULTS_ROOT = Path("results") / "Results_Hybrid"
RUN_LABEL    = f"{ACTIVE_BRANCH}_Comparing_Hybrid_Imputation_Methods"

# [NOTE A-3] Input folders must be named exactly as the branch strings above
# under data/raw/, e.g. data/raw/Branch A.
_INPUT_DIR   = RAW_DATA_ROOT / ACTIVE_BRANCH
_OUTPUT_NAME = f"{ACTIVE_BRANCH}.csv"


# ---------------------------------------------------------------------------
# Folder structure
# ---------------------------------------------------------------------------
#
#  data/
#  ?-- raw/
#      ?-- Branch A/
#      ?-- ...
#
#  results/
#  ?-- Results_Hybrid/
#  ?-- <Branch>_Comparing_Hybrid_Imputation_Methods/
#      ?-- 01_data_cleaning/
#      ?   ?-- <Branch>.csv
#      ?-- 02_imputation/
#      ?   ?-- <Branch>_hybrid_imputed_data.csv
#      ?   ?-- hybrid_overall_results_inbound.csv
#      ?   ?-- hybrid_overall_results_outbound.csv
#      ?   ?-- hybrid_per_class_results_inbound.csv
#      ?   ?-- hybrid_per_class_results_outbound.csv
#      ?-- 03_data_visualization/
#          ?-- plots/
#
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# DataCleaning.py settings
# ---------------------------------------------------------------------------

DATA_CLEANING = {
    "input_dir":   _INPUT_DIR,
    "output_file": _OUTPUT_NAME,
    "skip_files":  [],
}


# ---------------------------------------------------------------------------
# HybridImputation.py settings
# ---------------------------------------------------------------------------

DATA_IMPUTATION = {
    "input_path": (
        RESULTS_ROOT / RUN_LABEL / "01_data_cleaning" / _OUTPUT_NAME
    ),
    "output_dir":  RESULTS_ROOT / RUN_LABEL / "02_imputation",
    "output_file": f"{Path(_OUTPUT_NAME).stem}_hybrid_imputed_data.csv",
    "overall_results": {
        "inbound":  "hybrid_overall_results_inbound.csv",
        "outbound": "hybrid_overall_results_outbound.csv",
    },
    "per_class_results": {
        "inbound":  "hybrid_per_class_results_inbound.csv",
        "outbound": "hybrid_per_class_results_outbound.csv",
    },
    "significance_results": {
        "inbound":  "hybrid_significance_inbound.csv",
        "outbound": "hybrid_significance_outbound.csv",
    },
    "run_metadata": "run_metadata.json",
    "mc_runs": int(os.environ.get("IMPUTATION_MONTE_CARLO_SEEDS", "10")),
    "base_seed": int(os.environ.get("IMPUTATION_BASE_SEED", "42")),
}


# ---------------------------------------------------------------------------
# DataVisualization.py settings
# ---------------------------------------------------------------------------

DATA_VISUALIZATION = {
    "input_file": (
        RESULTS_ROOT / RUN_LABEL / "02_imputation"
        / f"{Path(_OUTPUT_NAME).stem}_hybrid_imputed_data.csv"
    ),
    "output_dir": RESULTS_ROOT / RUN_LABEL / "03_data_visualization" / "plots",
}
