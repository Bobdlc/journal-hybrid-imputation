"""
E_run_all.py -- Master Pipeline Runner (Project 2 -- Hybrid)
============================================================
Runs the full pipeline for whichever branch is set in A_project_config.py:
  Step 1: B_DataCleaning.py
  Step 2: C_hybridimputation.py
  Step 3: D_DataVisualization.py

Usage:
    python E_run_all.py                        # run all 3 steps
    python E_run_all.py --step 2               # run only step 2
    python E_run_all.py --branch "Branch B"    # run a specific branch
    python E_run_all.py --log                  # save terminal output to pipeline.log
"""

import sys
import time
import argparse
from pathlib import Path

from A_project_config import ACTIVE_BRANCH, RESULTS_ROOT, VALID_BRANCHES
from pipeline_runtime import run_python_script, safe_echo

STEPS = [
    ("Step 1 -- Data Cleaning",       "B_DataCleaning.py"),
    ("Step 2 -- Hybrid Imputation",   "C_hybridimputation.py"),
    ("Step 3 -- Data Visualization",  "D_DataVisualization.py"),
]


def _tee_output(line, log_fh=None):
    """Mirror child output to the console and an optional log file."""
    safe_echo(line)
    if log_fh:
        log_fh.write(line)
        log_fh.flush()


def run_step(label, script, branch, log_fh=None):
    header = (
        f"\n{'='*65}\n"
        f"  {label}\n"
        f"  Script : {script}\n"
        f"{'='*65}\n"
    )
    print(header, end="")
    if log_fh:
        log_fh.write(header)
        log_fh.flush()

    returncode, elapsed, script_path = run_python_script(
        script,
        branch,
        base_dir=Path(__file__).parent,
        line_handler=lambda line: _tee_output(line, log_fh),
    )

    if returncode is None:
        print(f"\n  X Script not found: {script_path}")
        sys.exit(1)

    if returncode != 0:
        msg = f"\n  X {label} FAILED (exit code {returncode}). Pipeline stopped.\n"
        print(msg, end="")
        if log_fh:
            log_fh.write(msg)
        sys.exit(returncode)

    ok = f"\n  OK {label} finished in {elapsed:.1f}s\n"
    print(ok, end="")
    if log_fh:
        log_fh.write(ok)
        log_fh.flush()


def main():
    # [FIX E-4] --step lets you run a single step without editing the file
    parser = argparse.ArgumentParser(description="Hybrid Imputation Pipeline Runner")
    parser.add_argument(
        "--step", type=int, choices=[1, 2, 3], default=None,
        help="Run only this step (1=DataCleaning, 2=HybridImputation, 3=DataViz)"
    )
    # [FIX E-2] --log saves full terminal output to a timestamped log file
    parser.add_argument(
        "--log", action="store_true",
        help="Save all terminal output to a log file in the results directory"
    )
    parser.add_argument(
        "--branch", choices=VALID_BRANCHES, default=ACTIVE_BRANCH,
        help="Branch to run. Defaults to ACTIVE_BRANCH / ACTIVE_BRANCH_OVERRIDE."
    )
    args = parser.parse_args()

    steps_to_run = STEPS if args.step is None else [STEPS[args.step - 1]]
    selected_branch = args.branch
    run_label = f"{selected_branch}_Comparing_Hybrid_Imputation_Methods"

    log_fh = None
    log_path = None
    if args.log:
        log_dir = RESULTS_ROOT / run_label
        log_dir.mkdir(parents=True, exist_ok=True)
        log_path = log_dir / f"pipeline_{time.strftime('%Y%m%d_%H%M%S')}.log"
        log_fh = open(log_path, "w", encoding="utf-8")
        print(f"  Logging to: {log_path}")

    banner = (
        f"{'='*65}\n"
        f"  HYBRID PIPELINE -- {selected_branch}\n"
        f"  Output root : {RESULTS_ROOT / run_label}\n"
        f"{'='*65}\n"
    )
    print(banner, end="")
    if log_fh:
        log_fh.write(banner)

    t_start = time.time()
    try:
        for label, script in steps_to_run:
            run_step(label, script, selected_branch, log_fh)
    finally:
        if log_fh:
            log_fh.close()

    total = time.time() - t_start
    footer = (
        f"\n{'='*65}\n"
        f"  All steps complete in {total:.1f}s\n"
        f"  Results in : {RESULTS_ROOT / run_label}\n"
    )
    if log_path:
        footer += f"  Log saved  : {log_path}\n"
    footer += f"{'='*65}\n"
    print(footer, end="")

if __name__ == "__main__":
    main()
