"""
F_MultiBranchRunner.py -- Multi-Branch Hybrid Pipeline Runner
=============================================================
Iterates over all 5 branches and runs the full hybrid pipeline
(B_DataCleaning -> C_hybridimputation -> D_DataVisualization) for each.

This runner no longer edits A_project_config.py in place. Instead it passes
the target branch through ACTIVE_BRANCH_OVERRIDE for reproducible, auditable
execution.

After all branches complete, run:
    python G_MultiBranchComparison.py
"""

import argparse
import time
from pathlib import Path

from A_project_config import VALID_BRANCHES
from pipeline_runtime import run_python_script

ALL_BRANCHES = VALID_BRANCHES

PIPELINE_STEPS = [
    ("Data Cleaning", "B_DataCleaning.py"),
    ("Hybrid Imputation", "C_hybridimputation.py"),
    ("Data Visualization", "D_DataVisualization.py"),
]


def run_pipeline_step(script_name, branch):
    """Run a pipeline script, streaming its output live to the terminal."""
    returncode, elapsed, script_path = run_python_script(
        script_name,
        branch,
        base_dir=Path(__file__).parent,
    )
    if returncode is None:
        print(f"  [ERR] Script not found: {script_path}")
        return 1, 0.0

    return returncode, elapsed


def main():
    parser = argparse.ArgumentParser(description="Run the hybrid pipeline across multiple branches.")
    parser.add_argument(
        "--branches",
        nargs="+",
        choices=ALL_BRANCHES,
        default=ALL_BRANCHES,
        help="Subset of branches to run. Defaults to all branches.",
    )
    args = parser.parse_args()

    branches = args.branches
    t_total = time.time()
    print("=" * 70)
    print("  MULTI-BRANCH HYBRID PIPELINE RUNNER")
    print(f"  Branches: {len(branches)}  |  Steps/branch: {len(PIPELINE_STEPS)}")
    print("  Branch selection via ACTIVE_BRANCH_OVERRIDE")
    print("=" * 70)

    branch_status = {}

    for b_idx, branch in enumerate(branches, 1):
        print(f"\n\n{'#'*70}")
        print(f"  BRANCH {b_idx}/{len(branches)}: {branch}")
        print(f"{'#'*70}")

        branch_start = time.time()
        failed_step = None
        for step_label, script in PIPELINE_STEPS:
            print(f"\n  -- {step_label} --")
            rc, elapsed = run_pipeline_step(script, branch)
            if rc != 0:
                print(f"  X {step_label} FAILED (exit {rc}) -- skipping remaining steps")
                failed_step = step_label
                break
            print(f"  OK {step_label} done in {elapsed:.1f}s")

        branch_elapsed = time.time() - branch_start
        if failed_step:
            branch_status[branch] = {"status": "failed", "step": failed_step, "elapsed": branch_elapsed}
        else:
            branch_status[branch] = {"status": "ok", "step": "all", "elapsed": branch_elapsed}
            print(f"\n  Branch complete in {branch_elapsed:.1f}s")

    total_elapsed = time.time() - t_total
    print(f"\n\n{'='*70}")
    print(f"  MULTI-BRANCH HYBRID COMPLETE  --  Total: {total_elapsed:.1f}s")
    print(f"{'='*70}")
    print(f"\n  {'Branch':<30} {'Status':<10} {'Time':>8}  Notes")
    print(f"  {'-'*70}")
    ok_count = 0
    for branch, info in branch_status.items():
        status = info["status"]
        t_str = f"{info['elapsed']:.1f}s"
        note = "" if status == "ok" else f"Failed at: {info['step']}"
        icon = "OK" if status == "ok" else "FAIL"
        print(f"  {icon}  {branch:<28} {status:<10} {t_str:>8}  {note}")
        if status == "ok":
            ok_count += 1

    print(f"\n  {ok_count}/{len(branches)} branches completed successfully.")
    if ok_count > 0:
        print("\n  Next step: python G_MultiBranchComparison.py")


if __name__ == "__main__":
    main()
