# Journal Hybrid Imputation

Python research pipeline for evaluating network-traffic imputation methods across five branch datasets at 5-minute resolution.

## What This Project Does

- Cleans raw branch CSV exports into a complete 5-minute timeline.
- Characterises real missingness descriptively.
- Benchmarks single-method baselines and hybrid imputation methods with repeated controlled Monte Carlo gap masking.
- Reports mean, standard deviation, and 95% confidence intervals for key metrics.
- Runs hybrid-only Wilcoxon significance tests with effect sizes.
- Adds a secondary selected-hybrid vs strongest-baseline reference comparison.
- Applies the locked best-hybrid policy by branch, traffic direction, and gap class.
- Produces branch-level and cross-branch comparison CSVs and figures.

## Dataset Assumptions

- Each branch folder (`Branch A` ... `Branch E`) lives under `data/raw/` and contains monthly CSV exports from the same traffic-monitoring source.
- The cleaned dataset is reindexed to a complete 5-minute schedule from `00:00` to `23:55`.
- Missing values after cleaning can come from true sensor absence, reporting gaps, or reindexing to intervals that were not present in the source export.
- The missingness section is descriptive only. Time-of-day concentration should be interpreted as possible structure, not a formal MCAR/MAR test.

## Methods Included

### Single-method baselines

- `BL-Linear`
- `BL-RollingMean`
- `BL-KNN`
- `BL-STL`
- `BL-EWMA`
- `BL-SeasNaive`
- `BL-SVD`

### Hybrid families

- `Component Blending`
- `Sequential Pipeline`
- `Weighted Ensemble`

### Weighting policy notes

- `WE-1` and `WE-2` are explicit transfer-prior methods using weights previously derived from Branch A / Project 1 style results.
- `WE-5` and `WE-6` learn local weights from secondary held-out observed blocks inside each evaluation fold.
- `WE-3` is an equal-weight neutral blend.

## Evaluation Protocol

- Artificial gaps are created only inside truly observed regions.
- Gap classes:
  - `Short`: 6 intervals, 40 gaps per run
  - `Medium`: 72 intervals, 20 gaps per run
  - `Long`: 576 intervals, 8 gaps per run
- Default Monte Carlo policy:
  - `10` runs
  - base seed `42`
  - run seeds: `42` to `51`
- Metrics:
  - `RMSE`
  - `MAE`
  - `MAPE`
  - `sMAPE`
  - `Std_Error`
  - `R2`
- Significance:
  - Wilcoxon signed-rank against the best hybrid within the same column and gap class
  - paired unit is gap-block MAE rather than individual timestamps
  - rank-biserial correlation effect size
  - mean block-MAE delta
- Final selection rule:
  - the paper-facing winner is the best hybrid for each `Branch x Direction x Gap_Class` cell
  - baselines remain reference comparators and do not replace the final hybrid winner

## Running The Pipeline

### Full branch pipeline

```powershell
python E_run_all.py --branch "Branch A"
```

### Single step

```powershell
python E_run_all.py --branch "Branch A" --step 2
```

### Multi-branch run

```powershell
python F_MultiBranchRunner.py
```

### Cross-branch comparison

```powershell
python G_MultiBranchComparison.py
```

## Code Layout

- `data/raw/`: raw monthly CSV exports for each branch.
- `results/Results_Hybrid/`: generated cleaning, imputation, visualization, and comparison outputs.
- `artifacts/`: temporary diagnostics and profiling outputs that are useful during development but not part of the main pipeline.
- `A_project_config.py`: central branch selection, shared paths, and environment overrides.
- `B_DataCleaning.py`: CSV discovery, header cleanup, date parsing, 5-minute reindexing, and missing-data characterisation.
- `C_hybridimputation.py`: method registry, controlled benchmarking, hybrid-only winner selection, final policy application, and result export.
- `D_DataVisualization.py`: branch-level traffic and evaluation plots plus summary tables.
- `E_run_all.py`: single-branch pipeline runner.
- `F_MultiBranchRunner.py`: batch runner for multiple branches.
- `G_MultiBranchComparison.py`: cross-branch CSV aggregation and comparison figures.
- `pipeline_runtime.py`: shared runner helper for resolving scripts, streaming subprocess output, and injecting branch overrides.

## Maintenance Notes

- Keep script filenames consistent when updating runner steps. The runners now call the real file casing directly so the project remains portable to case-sensitive filesystems.
- If a new imputation method is added in `C_hybridimputation.py`, update any method-family or short-label metadata used for reporting so the visualization and comparison steps keep showing readable labels.
- The Journal 1 flow is intentionally controlled-only. If you later reintroduce realistic or extreme validation for thesis extensions, keep those outputs clearly separated from the main journal exports.

## Environment Overrides

- `ACTIVE_BRANCH_OVERRIDE`
- `IMPUTATION_MONTE_CARLO_SEEDS`
- `IMPUTATION_BASE_SEED`

Example:

```powershell
$env:ACTIVE_BRANCH_OVERRIDE="Branch B"
$env:IMPUTATION_MONTE_CARLO_SEEDS="20"
python C_hybridimputation.py
```

## Outputs

Branch-level outputs go to:

`results/Results_Hybrid/<Branch>_Comparing_Hybrid_Imputation_Methods/`

Important files:

- `01_data_cleaning/<Branch>.csv`
- `02_imputation/hybrid_overall_results_<column>.csv`
- `02_imputation/hybrid_per_class_results_<column>.csv`
- `02_imputation/hybrid_per_run_results_<column>.csv`
- `02_imputation/hybrid_significance_<column>.csv`
- `02_imputation/hybrid_baseline_reference_<column>.csv`
- `02_imputation/selected_hybrid_policy.csv`
- `02_imputation/run_metadata.json`
- `03_data_visualization/plots/*.png`

Cross-branch outputs go to:

`results/Results_Hybrid/Multi_Branch_Comparison/`

Important files:

- `cross_branch_overall_<column>.csv`
- `cross_branch_per_class_<column>.csv`
- `cross_branch_per_run_<column>.csv`
- `cross_branch_significance_<column>.csv`
- `cross_branch_hybrid_baseline_reference_<column>.csv`
- `hybrid_vs_baseline_deltas.csv`
- `reviewer_sanity_table.csv`
- `winning_methods_summary.csv`

## Research Framing

The intended defensible claim is:

"The best hybrid imputation method depends on branch, traffic direction, and gap size; therefore a branch-aware hybrid selection policy is more defensible than claiming one universal winner."

This project should not claim universal superiority unless a later cross-branch synthesis genuinely shows the same hybrid winner across the branch-gap-direction matrix.
