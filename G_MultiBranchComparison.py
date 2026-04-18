"""
G_MultiBranchComparison.py -- Cross-Branch Method Analysis
==========================================================
Aggregates evaluation results from all 5 branches and
produces cross-branch comparison charts + consolidated CSVs.

Prerequisites:
    Run F_MultiBranchRunner.py first so all branch results exist under:
    Results_Hybrid/<Branch>_Comparing_Hybrid_Imputation_Methods/02_imputation/

Outputs (written to Results_Hybrid/Multi_Branch_Comparison/):

  CSVs:
    1. cross_branch_overall_inbound.csv
    2. cross_branch_overall_outbound.csv
    3. cross_branch_per_class_inbound.csv
    4. cross_branch_per_class_outbound.csv
    5. winning_methods_summary.csv
    6. family_win_counts.csv

  Charts:
    7.  01_rmse_heatmap_overall_inbound.png
    8.  02_rmse_heatmap_overall_outbound.png
    9.  03_rmse_by_gap_inbound.png
    10. 04_rmse_by_gap_outbound.png
    11. 05_winning_method_matrix.png
    12. 06_family_win_frequency.png
    13. 07_branch_difficulty_radar.png
    14. 08_r2_comparison_inbound.png
    15. 09_r2_comparison_outbound.png
    16. 10_smape_heatmap_inbound.png
    17. 11_smape_heatmap_outbound.png
    18. 12_cross_branch_summary_panel.png
"""

import json
import sys
import warnings
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
import seaborn as sns
from pathlib import Path
from math import pi

from A_project_config import RESULTS_ROOT, VALID_BRANCHES

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

ALL_BRANCHES = VALID_BRANCHES
OUTPUT_DIR   = RESULTS_ROOT / "Multi_Branch_Comparison"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

BRANCH_SHORT = {
    "Branch A": "Branch A",
    "Branch B": "Branch B",
    "Branch C": "Branch C",
    "Branch D": "Branch D",
    "Branch E": "Branch E",
}

GAP_CLASSES = ["Short", "Medium", "Long"]
EVAL_COLS   = ["Inbound", "Outbound"]
SUMMARY_TABLE_COLUMNS = ["Method", "Family", "RMSE", "MAE", "sMAPE", "R2", "Branch"]
PER_CLASS_TABLE_KEYS = {"per_class"}
BRANCH_TABLE_FILES = {
    "overall": "hybrid_overall_results_{col}.csv",
    "per_class": "hybrid_per_class_results_{col}.csv",
    "per_run": "hybrid_per_run_results_{col}.csv",
    "significance": "hybrid_significance_{col}.csv",
    "baseline_reference": "hybrid_baseline_reference_{col}.csv",
}
CROSS_BRANCH_EXPORTS = [
    ("cross_branch_overall_{col}.csv", "overall", SUMMARY_TABLE_COLUMNS),
    ("cross_branch_per_class_{col}.csv", "per_class", None),
    ("cross_branch_per_run_{col}.csv", "per_run", None),
    ("cross_branch_significance_{col}.csv", "significance", None),
    ("cross_branch_hybrid_baseline_reference_{col}.csv", "baseline_reference", None),
]
METHOD_SHORT_LABELS = {
    "CB-1: STL-Trend + SeasNaive": "CB-1",
    "CB-2: STL-Trend + SVD-Residual": "CB-2",
    "CB-3: Linear-Trend + STL-Season": "CB-3",
    "SP-1: Linear + RollingMean Resid": "SP-1",
    "WE-1: SeasNaive+STL (Inbound w)": "WE-1",
    "WE-2: SVD+STL (Outbound w)": "WE-2",
    "WE-3: SeasNaive+STL+SVD (equal)": "WE-3",
    "WE-4: Gap-Adaptive Ensemble": "WE-4",
    "WE-5: Local SeasNaive+STL": "WE-5",
    "WE-6: Local SVD+STL": "WE-6",
}

FAMILY_COLORS = {
    "Single Method Baseline": "#7f8c8d",
    "Component Blending":  "#3498db",
    "Sequential Pipeline": "#e74c3c",
    "Weighted Ensemble":   "#2ecc71",
}

BRANCH_COLORS = {
    "Branch A":   "#2c3e50",
    "Branch B":      "#2980b9",
    "Branch C":  "#27ae60",
    "Branch D":       "#e67e22",
    "Branch E":       "#c0392b",
}

GAP_COLORS = {
    "Short":  "#2ecc71",
    "Medium": "#e67e22",
    "Long":   "#e74c3c",
}

sns.set_style("whitegrid")
plt.rcParams.update({"font.size": 11})


def _longest_nan_run(series):
    arr = series.isna().to_numpy()
    longest = 0
    current = 0
    for flag in arr:
        if flag:
            current += 1
            longest = max(longest, current)
        else:
            current = 0
    return int(longest)


def _load_branch_frame(path, branch_label, dropna_rmse=False):
    if not path.exists():
        return None

    frame = pd.read_csv(path)
    if dropna_rmse and "RMSE" in frame.columns:
        frame = frame.dropna(subset=["RMSE"])
    frame["Branch"] = branch_label
    return frame


def _concat_branch_tables(data, col, table_key, keep_cols=None):
    frames = []
    for entry in data.values():
        frame = entry.get(col, {}).get(table_key)
        if frame is None:
            continue
        if keep_cols is not None:
            available_cols = [column for column in keep_cols if column in frame.columns]
            frame = frame[available_cols]
        frames.append(frame)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _short_method_label(method_name):
    method_name = str(method_name)
    if method_name in METHOD_SHORT_LABELS:
        return METHOD_SHORT_LABELS[method_name]
    if ":" in method_name:
        return method_name.split(":", maxsplit=1)[0]
    return method_name


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def get_branch_paths(branch):
    run_label = f"{branch}_Comparing_Hybrid_Imputation_Methods"
    return {
        "imp_dir":   RESULTS_ROOT / run_label / "02_imputation",
        "clean_dir": RESULTS_ROOT / run_label / "01_data_cleaning",
    }


def load_all_branches():
    data = {}
    missing = []

    for branch in ALL_BRANCHES:
        paths   = get_branch_paths(branch)
        imp_dir = paths["imp_dir"]
        short   = BRANCH_SHORT[branch]

        if not imp_dir.exists():
            print(f"  Not found -- skipping: {imp_dir}")
            missing.append(branch)
            continue

        entry = {}
        for col in ["inbound", "outbound"]:
            entry[col.capitalize()] = {
                table_key: _load_branch_frame(
                    imp_dir / filename_pattern.format(col=col),
                    short,
                    dropna_rmse=table_key in PER_CLASS_TABLE_KEYS,
                )
                for table_key, filename_pattern in BRANCH_TABLE_FILES.items()
            }

        # Missing rates
        csv_name   = f"{branch}.csv"
        clean_path = paths["clean_dir"] / csv_name
        miss_rates = {"Inbound": np.nan, "Outbound": np.nan}
        clean_stats = {
            "Inbound": {"Observed_Points": np.nan, "Longest_Real_Gap_Intervals": np.nan, "Longest_Real_Gap_Hours": np.nan},
            "Outbound": {"Observed_Points": np.nan, "Longest_Real_Gap_Intervals": np.nan, "Longest_Real_Gap_Hours": np.nan},
        }
        if clean_path.exists():
            try:
                df_c = pd.read_csv(clean_path)
                for c in ["Inbound", "Outbound"]:
                    if c in df_c.columns:
                        miss_rates[c] = df_c[c].isna().mean() * 100
                        observed = int(df_c[c].notna().sum())
                        longest_gap = _longest_nan_run(df_c[c])
                        clean_stats[c] = {
                            "Observed_Points": observed,
                            "Longest_Real_Gap_Intervals": longest_gap,
                            "Longest_Real_Gap_Hours": round(longest_gap * 5 / 60, 3),
                        }
            except Exception:
                pass

        entry["missing_rates"] = miss_rates
        entry["clean_stats"] = clean_stats
        metadata_path = imp_dir / "run_metadata.json"
        if metadata_path.exists():
            try:
                entry["metadata"] = json.loads(metadata_path.read_text(encoding="utf-8"))
            except Exception:
                entry["metadata"] = {}
        else:
            entry["metadata"] = {}
        data[short] = entry
        print(f"  OK Loaded: {short}")

    if missing:
        print(f"\n  Skipped {len(missing)} branch(es) -- run F_MultiBranchRunner.py first")
        for b in missing:
            print(f"    - {b}")
    return data


# ---------------------------------------------------------------------------
# Aggregation helpers
# ---------------------------------------------------------------------------

def _build_table(data, col, table_key):
    return _concat_branch_tables(data, col, table_key, SUMMARY_TABLE_COLUMNS)


def build_overall_table(data, col):
    return _build_table(data, col, "overall")


def build_per_class_table(data, col):
    return _concat_branch_tables(data, col, "per_class")


def build_per_run_table(data, col):
    return _concat_branch_tables(data, col, "per_run")


def build_significance_table(data, col):
    return _concat_branch_tables(data, col, "significance")


def build_realistic_overall_table(data, col):
    return _build_table(data, col, "realistic_overall")


def build_realistic_per_class_table(data, col):
    return _concat_branch_tables(data, col, "realistic_per_class")


def build_realistic_per_run_table(data, col):
    return _concat_branch_tables(data, col, "realistic_per_run")


def build_realistic_significance_table(data, col):
    return _concat_branch_tables(data, col, "realistic_significance")


def build_extreme_overall_table(data, col):
    return _build_table(data, col, "extreme_overall")


def build_extreme_per_class_table(data, col):
    return _concat_branch_tables(data, col, "extreme_per_class")


def build_extreme_per_run_table(data, col):
    return _concat_branch_tables(data, col, "extreme_per_run")


def build_extreme_significance_table(data, col):
    return _concat_branch_tables(data, col, "extreme_significance")


def get_winners(data, per_class_key="per_class", gap_classes=None, hybrid_only=True):
    gap_classes = gap_classes or GAP_CLASSES
    rows = []
    for branch_short, entry in data.items():
        for col in EVAL_COLS:
            pc = entry.get(col, {}).get(per_class_key)
            if pc is None:
                continue
            for gc in gap_classes:
                sub = pc[pc["Gap_Class"] == gc].dropna(subset=["RMSE"])
                if sub.empty:
                    continue
                if hybrid_only and "Is_Hybrid" in sub.columns:
                    sub = sub[sub["Is_Hybrid"] == True]
                if sub.empty:
                    continue
                best = sub.loc[sub["RMSE"].idxmin()]
                rows.append({
                    "Branch":      branch_short,
                    "Column":      col,
                    "Gap_Class":   gc,
                    "Best_Method": best["Method"],
                    "Family":      best.get("Family", "Unknown"),
                    "RMSE":        round(best["RMSE"], 4),
                    "R2":          round(best["R2"],   4) if "R2"    in best.index else np.nan,
                    "sMAPE":       round(best["sMAPE"],4) if "sMAPE" in best.index else np.nan,
                })
    return pd.DataFrame(rows)


def build_hybrid_vs_baseline_delta_table(data, per_class_key="per_class", gap_classes=None):
    gap_classes = gap_classes or GAP_CLASSES
    rows = []
    for branch_short, entry in data.items():
        for col in EVAL_COLS:
            pc = entry.get(col, {}).get(per_class_key)
            if pc is None or pc.empty:
                continue
            for gap_class in gap_classes:
                sub = pc[pc["Gap_Class"] == gap_class].dropna(subset=["RMSE"])
                if sub.empty:
                    continue
                hybrid_sub = sub[sub["Is_Hybrid"] == True]
                baseline_sub = sub[sub["Is_Hybrid"] == False]
                if hybrid_sub.empty or baseline_sub.empty:
                    continue
                best_hybrid = hybrid_sub.sort_values("RMSE").iloc[0]
                best_baseline = baseline_sub.sort_values("RMSE").iloc[0]
                rows.append({
                    "Branch": branch_short,
                    "Column": col,
                    "Gap_Class": gap_class,
                    "Best_Hybrid_Method": best_hybrid["Method"],
                    "Best_Hybrid_RMSE": round(best_hybrid["RMSE"], 4),
                    "Best_Baseline_Method": best_baseline["Method"],
                    "Best_Baseline_RMSE": round(best_baseline["RMSE"], 4),
                    "RMSE_Delta_Hybrid_minus_Baseline": round(best_hybrid["RMSE"] - best_baseline["RMSE"], 4),
                    "Hybrid_Better": bool(best_hybrid["RMSE"] < best_baseline["RMSE"]),
                })
    return pd.DataFrame(rows)


def build_reviewer_sanity_table(data):
    rows = []
    for branch_short, entry in data.items():
        for col in EVAL_COLS:
            per_run = entry.get(col, {}).get("per_run")
            seeds = sorted(per_run["Seed"].unique().tolist()) if per_run is not None and not per_run.empty else []
            gap_classes = sorted(per_run["Gap_Class"].unique().tolist()) if per_run is not None and not per_run.empty else GAP_CLASSES
            for gap_class in gap_classes:
                if per_run is None or per_run.empty:
                    gap_size = np.nan
                    requested_gaps = np.nan
                    realized_min = np.nan
                    realized_max = np.nan
                    artificial_points_total = np.nan
                    artificial_points_min = np.nan
                    artificial_points_max = np.nan
                else:
                    sub = per_run[per_run["Gap_Class"] == gap_class]
                    seed_view = sub.groupby("Seed", as_index=False).agg({
                        "Gap_Size": "first",
                        "Requested_Gaps": "first",
                        "Realized_Gaps": "first",
                        "Test_Points": "first",
                    })
                    gap_size = int(seed_view["Gap_Size"].iloc[0]) if not seed_view.empty else np.nan
                    requested_gaps = int(seed_view["Requested_Gaps"].iloc[0]) if not seed_view.empty else np.nan
                    realized_min = int(seed_view["Realized_Gaps"].min()) if not seed_view.empty else np.nan
                    realized_max = int(seed_view["Realized_Gaps"].max()) if not seed_view.empty else np.nan
                    artificial_points_total = int(seed_view["Test_Points"].sum()) if not seed_view.empty else np.nan
                    artificial_points_min = int(seed_view["Test_Points"].min()) if not seed_view.empty else np.nan
                    artificial_points_max = int(seed_view["Test_Points"].max()) if not seed_view.empty else np.nan

                clean_stats = entry.get("clean_stats", {}).get(col, {})
                rows.append({
                    "Branch": branch_short,
                    "Column": col,
                    "Missing_Pct": entry["missing_rates"].get(col, np.nan),
                    "Observed_Points": clean_stats.get("Observed_Points", np.nan),
                    "Longest_Real_Gap_Intervals": clean_stats.get("Longest_Real_Gap_Intervals", np.nan),
                    "Longest_Real_Gap_Hours": clean_stats.get("Longest_Real_Gap_Hours", np.nan),
                    "Seeds_Evaluated": len(seeds),
                    "Gap_Class": gap_class,
                    "Gap_Size": gap_size,
                    "Requested_Gaps_Per_Run": requested_gaps,
                    "Realized_Gaps_Per_Run_Min": realized_min,
                    "Realized_Gaps_Per_Run_Max": realized_max,
                    "Artificial_Test_Points_Total": artificial_points_total,
                    "Artificial_Test_Points_Per_Run_Min": artificial_points_min,
                    "Artificial_Test_Points_Per_Run_Max": artificial_points_max,
                    "Rows": entry.get("metadata", {}).get("rows", np.nan),
                })
    return pd.DataFrame(rows)


def get_family_win_counts(winners):
    if winners.empty:
        return pd.DataFrame()
    return (
        winners.groupby(["Column", "Family"])
        .size()
        .reset_index(name="Wins")
        .sort_values(["Column", "Wins"], ascending=[True, False])
    )


# ---------------------------------------------------------------------------
# Save helper
# ---------------------------------------------------------------------------

def _save(fig, name):
    path = OUTPUT_DIR / name
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {name}")


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------

def plot_rmse_heatmap_overall(data, col, fig_num):
    print(f"\n[{fig_num:02d}] RMSE Heatmap -- {col} ...")
    df_o = build_overall_table(data, col)
    if df_o.empty:
        print("  Skipped -- no data.")
        return
    pivot = df_o.pivot_table(index="Method", columns="Branch", values="RMSE")
    branch_order = [BRANCH_SHORT[b] for b in ALL_BRANCHES if BRANCH_SHORT[b] in pivot.columns]
    pivot = pivot[branch_order]
    fig, ax = plt.subplots(figsize=(12, 9))
    sns.heatmap(pivot, ax=ax, cmap="RdYlGn_r", annot=True, fmt=".2f",
                linewidths=0.5, linecolor="white",
                cbar_kws={"label": "RMSE (Mbps)"})
    ax.set_title(f"Overall RMSE -- {col} -- All Branches\n(lower is better)",
                 fontsize=13, fontweight="bold")
    ax.set_xlabel("Branch"); ax.set_ylabel("Method")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=30, ha="right")
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=8)
    plt.tight_layout()
    _save(fig, f"0{fig_num}_rmse_heatmap_overall_{col.lower()}.png")


def plot_rmse_by_gap(data, col, fig_num):
    print(f"\n[{fig_num:02d}] RMSE by Gap Class -- {col} ...")
    df_pc = build_per_class_table(data, col)
    if df_pc.empty:
        print("  Skipped -- no data.")
        return
    branch_order = [BRANCH_SHORT[b] for b in ALL_BRANCHES if BRANCH_SHORT[b] in df_pc["Branch"].values]
    fig, axes = plt.subplots(1, 3, figsize=(22, 7), sharey=False)
    fig.suptitle(f"RMSE by Gap Class & Branch -- {col}", fontsize=14, fontweight="bold")
    for ax, gc in zip(axes, GAP_CLASSES):
        sub     = df_pc[df_pc["Gap_Class"] == gc].dropna(subset=["RMSE"])
        methods = sorted(sub["Method"].unique())
        x = np.arange(len(methods))
        w = 0.15
        n = len(branch_order)
        offsets = np.linspace(-(n-1)*w/2, (n-1)*w/2, n)
        for i, branch in enumerate(branch_order):
            bsub = sub[sub["Branch"] == branch].set_index("Method")
            vals = [bsub.loc[m, "RMSE"] if m in bsub.index else np.nan for m in methods]
            ax.bar(x + offsets[i], vals, w, label=branch,
                   color=BRANCH_COLORS.get(branch, "#999"), alpha=0.85, edgecolor="white")
        ax.set_title(f"{gc} Gaps", fontsize=12, fontweight="bold", color=GAP_COLORS[gc])
        ax.set_xticks(x)
        ax.set_xticklabels(methods, rotation=35, ha="right", fontsize=7)
        ax.set_ylabel("RMSE (Mbps)" if gc == "Short" else "")
        ax.legend(fontsize=7, ncol=2)
        ax.grid(True, alpha=0.3, axis="y")
    plt.tight_layout()
    _save(fig, f"0{fig_num}_rmse_by_gap_{col.lower()}.png")


def plot_winning_hybrid_matrix(winners):
    print(f"\n[05] Winning Method Matrix ...")
    if winners.empty:
        print("  Skipped -- no data.")
        return
    fig, axes = plt.subplots(1, 2, figsize=(22, 8))
    fig.suptitle("Best Hybrid Method -- Branch x Gap Class",
                 fontsize=14, fontweight="bold")
    branch_order = [BRANCH_SHORT[b] for b in ALL_BRANCHES]

    for ax, col in zip(axes, EVAL_COLS):
        sub    = winners[winners["Column"] == col]
        pivot_m = sub.pivot_table(
            index="Branch", columns="Gap_Class", values="Best_Method", aggfunc="first"
        ).reindex(index=branch_order)[GAP_CLASSES]
        pivot_r = sub.pivot_table(
            index="Branch", columns="Gap_Class", values="RMSE", aggfunc="first"
        ).reindex(index=branch_order)[GAP_CLASSES]

        all_methods = sorted(winners["Best_Method"].unique())
        method_cmap = {m: plt.cm.tab10(i / max(len(all_methods)-1, 1))
                       for i, m in enumerate(all_methods)}

        n_r, n_c = len(pivot_m), len(GAP_CLASSES)
        color_mat = np.zeros((n_r, n_c, 4))
        for r in range(n_r):
            for c in range(n_c):
                m = pivot_m.iloc[r, c]
                color_mat[r, c] = method_cmap.get(m if not pd.isna(m) else "", (0.9,0.9,0.9,1.0))

        ax.imshow(color_mat, aspect="auto")
        ax.set_xticks(range(n_c)); ax.set_xticklabels(GAP_CLASSES, fontsize=11)
        ax.set_yticks(range(n_r)); ax.set_yticklabels(pivot_m.index, fontsize=9)
        ax.set_title(col, fontsize=12, fontweight="bold")

        for r in range(n_r):
            for c in range(n_c):
                m = pivot_m.iloc[r, c]
                v = pivot_r.iloc[r, c]
                if pd.isna(m):
                    continue
                short = _short_method_label(m)
                txt = f"{short}\n{v:.2f}" if not pd.isna(v) else short
                ax.text(c, r, txt, ha="center", va="center", fontsize=8,
                        bbox=dict(boxstyle="round,pad=0.2", fc="white", alpha=0.65, lw=0))

    handles = [mpatches.Patch(color=plt.cm.tab10(i / max(len(all_methods)-1,1)), label=m)
               for i, m in enumerate(sorted(winners["Best_Method"].unique()))]
    fig.legend(handles=handles, loc="lower center", ncol=4,
               fontsize=7, bbox_to_anchor=(0.5, -0.05), title="Method")
    plt.tight_layout()
    legacy_path = OUTPUT_DIR / "05_winning_hybrid_matrix.png"
    if legacy_path.exists():
        legacy_path.unlink()
    _save(fig, "05_winning_method_matrix.png")


def plot_family_win_frequency(family_wins):
    print(f"\n[06] Family Win Frequency ...")
    if family_wins.empty:
        print("  Skipped -- no data.")
        return
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle("Method Family Win Frequency -- All Branches & Gap Classes",
                 fontsize=13, fontweight="bold")
    for ax, col in zip(axes, EVAL_COLS):
        sub = family_wins[family_wins["Column"] == col].sort_values("Wins", ascending=False)
        colors = [FAMILY_COLORS.get(f, "#aaa") for f in sub["Family"]]
        bars = ax.bar(sub["Family"], sub["Wins"], color=colors, alpha=0.88, edgecolor="white")
        for bar, val in zip(bars, sub["Wins"]):
            ax.text(bar.get_x() + bar.get_width()/2,
                    bar.get_height() + 0.05,
                    str(int(val)), ha="center", va="bottom", fontsize=11, fontweight="bold")
        ax.set_title(f"{col}", fontsize=12, fontweight="bold")
        ax.set_xticklabels([f.replace(" ", "\n") for f in sub["Family"]], fontsize=10)
        ax.set_ylabel("Number of Wins")
        ax.grid(True, alpha=0.3, axis="y")
    plt.tight_layout()
    _save(fig, "06_family_win_frequency.png")


def plot_branch_difficulty_radar(data):
    print(f"\n[07] Branch Difficulty Radar ...")
    branch_order = [BRANCH_SHORT[b] for b in ALL_BRANCHES]
    available    = [b for b in branch_order if b in data]
    if len(available) < 3:
        print("  Skipped -- need at least 3 branches.")
        return
    axes_labels = ["Missing %\n(Inbound)", "Missing %\n(Outbound)",
                   "Best RMSE\n(Inbound)", "Best RMSE\n(Outbound)"]
    N = len(axes_labels)
    angles = [n / float(N) * 2 * pi for n in range(N)] + [0]
    branch_values = {}
    for b in available:
        entry   = data[b]
        mr_in   = entry["missing_rates"].get("Inbound",  0) or 0
        mr_out  = entry["missing_rates"].get("Outbound", 0) or 0
        o_in    = entry.get("Inbound",  {}).get("overall")
        o_out   = entry.get("Outbound", {}).get("overall")
        if o_in is not None and not o_in.empty and "Is_Hybrid" in o_in.columns:
            o_in = o_in[o_in["Is_Hybrid"] == True]
        if o_out is not None and not o_out.empty and "Is_Hybrid" in o_out.columns:
            o_out = o_out[o_out["Is_Hybrid"] == True]
        best_in  = o_in.sort_values("RMSE").iloc[0]["RMSE"]  if o_in  is not None and not o_in.empty  else 0
        best_out = o_out.sort_values("RMSE").iloc[0]["RMSE"] if o_out is not None and not o_out.empty else 0
        branch_values[b] = [mr_in, mr_out, best_in, best_out]

    mat = np.array([branch_values[b] for b in available])
    col_max = mat.max(axis=0); col_max[col_max == 0] = 1
    mat_norm = mat / col_max

    fig, ax = plt.subplots(figsize=(9, 9), subplot_kw={"polar": True})
    ax.set_theta_offset(pi / 2); ax.set_theta_direction(-1)
    ax.set_xticks(angles[:-1]); ax.set_xticklabels(axes_labels, size=11)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["25%","50%","75%","100%"], size=8, color="grey")
    ax.set_ylim(0, 1)
    for i, b in enumerate(available):
        vals  = list(mat_norm[i]) + [mat_norm[i][0]]
        color = BRANCH_COLORS.get(b, "#555")
        ax.plot(angles, vals, linewidth=2, color=color, label=b)
        ax.fill(angles, vals, alpha=0.12, color=color)
    ax.set_title("Branch Difficulty Profile\n(normalised -- higher = harder)",
                 fontsize=13, fontweight="bold", pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.15), fontsize=10)
    plt.tight_layout()
    _save(fig, "07_branch_difficulty_radar.png")


def plot_r2_comparison(data, col, fig_num):
    print(f"\n[{fig_num:02d}] R2 Comparison -- {col} ...")
    df_o = build_overall_table(data, col)
    if df_o.empty or "R2" not in df_o.columns:
        print("  Skipped -- no data.")
        return
    pivot = df_o.pivot_table(index="Method", columns="Branch", values="R2")
    branch_order = [BRANCH_SHORT[b] for b in ALL_BRANCHES if BRANCH_SHORT[b] in pivot.columns]
    pivot = pivot[branch_order]
    all_methods = pivot.index.tolist()
    method_cmap = {m: plt.cm.tab10(i / max(len(all_methods)-1, 1)) for i, m in enumerate(all_methods)}

    fig, ax = plt.subplots(figsize=(14, 7))
    for method in pivot.index:
        vals  = pivot.loc[method, branch_order].values
        color = method_cmap[method]
        ax.plot(branch_order, vals, marker="o", lw=2, color=color, label=method, alpha=0.9)
        for x, y in zip(range(len(branch_order)), vals):
            if not np.isnan(y):
                ax.annotate(f"{y:.3f}", (x, y), textcoords="offset points",
                            xytext=(0, 6), ha="center", fontsize=7, color=color)
    ax.axhline(y=0, color="red", lw=1, linestyle="--", alpha=0.4, label="R2=0 baseline")
    ax.set_title(f"R2 Across Branches -- {col}", fontsize=13, fontweight="bold")
    ax.set_ylabel("R2 (higher is better)"); ax.set_xlabel("Branch")
    ax.set_xticks(range(len(branch_order)))
    ax.set_xticklabels(branch_order, rotation=20, ha="right")
    ax.legend(fontsize=8, ncol=2, loc="lower right")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    _save(fig, f"0{fig_num}_r2_comparison_{col.lower()}.png")


def plot_smape_heatmap(data, col, fig_num):
    print(f"\n[{fig_num:02d}] sMAPE Heatmap -- {col} ...")
    df_o = build_overall_table(data, col)
    if df_o.empty or "sMAPE" not in df_o.columns:
        print("  Skipped -- no data.")
        return
    pivot = df_o.pivot_table(index="Method", columns="Branch", values="sMAPE")
    branch_order = [BRANCH_SHORT[b] for b in ALL_BRANCHES if BRANCH_SHORT[b] in pivot.columns]
    pivot = pivot[branch_order]
    fig, ax = plt.subplots(figsize=(12, 9))
    sns.heatmap(pivot, ax=ax, cmap="YlOrRd", annot=True, fmt=".1f",
                linewidths=0.5, linecolor="white",
                cbar_kws={"label": "sMAPE (%)"})
    ax.set_title(f"sMAPE Heatmap -- {col} -- All Branches\n(lower is better)",
                 fontsize=13, fontweight="bold")
    ax.set_xlabel("Branch"); ax.set_ylabel("Method")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=30, ha="right")
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=8)
    plt.tight_layout()
    _save(fig, f"{fig_num:02d}_smape_heatmap_{col.lower()}.png")


def plot_summary_panel(data, winners, family_wins):
    print(f"\n[12] Cross-Branch Summary Panel ...")
    fig = plt.figure(figsize=(28, 16))
    fig.suptitle("Cross-Branch Hybrid Comparison -- All Branches",
                 fontsize=16, fontweight="bold", y=0.98)
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35)
    branch_order = [BRANCH_SHORT[b] for b in ALL_BRANCHES]

    # [0,0] and [0,1]: RMSE heatmaps
    for col_i, col in enumerate(EVAL_COLS):
        ax = fig.add_subplot(gs[0, col_i])
        df_o = build_overall_table(data, col)
        if df_o.empty:
            ax.text(0.5, 0.5, "No data", ha="center", va="center"); continue
        pivot = df_o.pivot_table(index="Method", columns="Branch", values="RMSE")
        avail = [b for b in branch_order if b in pivot.columns]
        pivot = pivot[avail]
        sns.heatmap(pivot, ax=ax, cmap="RdYlGn_r", annot=True, fmt=".1f",
                    linewidths=0.4, linecolor="white",
                    cbar_kws={"label": "RMSE", "shrink": 0.7},
                    annot_kws={"size": 7})
        ax.set_title(f"RMSE -- {col}", fontsize=11, fontweight="bold")
        ax.set_xlabel(""); ax.set_ylabel("Method" if col == "Inbound" else "")
        ax.set_xticklabels(ax.get_xticklabels(), rotation=30, ha="right", fontsize=8)
        ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=7)

    # [0,2] and [1,2]: Family win frequency
    for col_i, col in enumerate(EVAL_COLS):
        ax = fig.add_subplot(gs[col_i, 2])
        sub = family_wins[family_wins["Column"] == col].sort_values("Wins", ascending=False)
        if sub.empty:
            ax.text(0.5, 0.5, "No data", ha="center", va="center"); continue
        colors = [FAMILY_COLORS.get(f, "#aaa") for f in sub["Family"]]
        bars = ax.bar(sub["Family"], sub["Wins"], color=colors, alpha=0.88, edgecolor="white")
        for bar, val in zip(bars, sub["Wins"]):
            ax.text(bar.get_x() + bar.get_width()/2,
                    bar.get_height() + 0.05,
                    str(int(val)), ha="center", va="bottom", fontsize=9, fontweight="bold")
        ax.set_title(f"Family Wins -- {col}", fontsize=11, fontweight="bold")
        ax.set_xticklabels([f.replace(" ", "\n") for f in sub["Family"]], fontsize=9)
        ax.set_ylabel("Wins")
        ax.grid(True, alpha=0.3, axis="y")

    # [1,0] and [1,1]: Winning method matrix
    for col_i, col in enumerate(EVAL_COLS):
        ax = fig.add_subplot(gs[1, col_i])
        sub     = winners[winners["Column"] == col]
        avail_b = [b for b in branch_order if b in data]
        if sub.empty:
            ax.text(0.5, 0.5, "No data", ha="center", va="center"); continue
        pivot_m = sub.pivot_table(
            index="Branch", columns="Gap_Class", values="Best_Method", aggfunc="first"
        ).reindex(index=avail_b)[GAP_CLASSES]
        pivot_r = sub.pivot_table(
            index="Branch", columns="Gap_Class", values="RMSE", aggfunc="first"
        ).reindex(index=avail_b)[GAP_CLASSES]

        all_m   = sorted(winners["Best_Method"].unique())
        mcmap   = {m: plt.cm.tab10(i / max(len(all_m)-1,1)) for i, m in enumerate(all_m)}
        n_r, n_c = len(pivot_m), len(GAP_CLASSES)
        cmat = np.zeros((n_r, n_c, 4))
        for r in range(n_r):
            for c in range(n_c):
                m = pivot_m.iloc[r, c]
                cmat[r, c] = mcmap.get(m if not pd.isna(m) else "", (0.9,0.9,0.9,1.0))
        ax.imshow(cmat, aspect="auto")
        ax.set_xticks(range(n_c)); ax.set_xticklabels(GAP_CLASSES, fontsize=9)
        ax.set_yticks(range(n_r)); ax.set_yticklabels(avail_b, fontsize=9)
        ax.set_title(f"Best Hybrid -- {col}", fontsize=11, fontweight="bold")
        for r in range(n_r):
            for c in range(n_c):
                m = pivot_m.iloc[r, c]; v = pivot_r.iloc[r, c]
                if pd.isna(m):
                    continue
                short = _short_method_label(m)
                txt = f"{short}\n{v:.2f}" if not pd.isna(v) else short
                ax.text(c, r, txt, ha="center", va="center", fontsize=7,
                        bbox=dict(boxstyle="round,pad=0.2", fc="white", alpha=0.6, lw=0))

    plt.savefig(OUTPUT_DIR / "12_cross_branch_summary_panel.png",
                dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: 12_cross_branch_summary_panel.png")


# ---------------------------------------------------------------------------
# Export CSVs
# ---------------------------------------------------------------------------

def export_csvs(
    data,
    winners,
    family_wins,
    hybrid_vs_baseline,
    reviewer_sanity,
):
    for col in EVAL_COLS:
        for filename_pattern, table_key, keep_cols in CROSS_BRANCH_EXPORTS:
            _concat_branch_tables(data, col, table_key, keep_cols).to_csv(
                OUTPUT_DIR / filename_pattern.format(col=col.lower()),
                index=False,
            )
    legacy_winners = OUTPUT_DIR / "winning_hybrids_summary.csv"
    if legacy_winners.exists():
        legacy_winners.unlink()
    winners.to_csv(OUTPUT_DIR / "winning_methods_summary.csv", index=False)
    family_wins.to_csv(OUTPUT_DIR / "family_win_counts.csv", index=False)
    hybrid_vs_baseline.to_csv(OUTPUT_DIR / "hybrid_vs_baseline_deltas.csv", index=False)
    reviewer_sanity.to_csv(OUTPUT_DIR / "reviewer_sanity_table.csv", index=False)
    print(f"\n  CSV exports saved to {OUTPUT_DIR}")


# ---------------------------------------------------------------------------
# Console summary
# ---------------------------------------------------------------------------

def print_console_summary(winners, family_wins, data, hybrid_vs_baseline):
    print(f"\n\n{'='*72}")
    print("  CROSS-BRANCH HYBRID SUMMARY")
    print(f"{'='*72}")
    avail = [BRANCH_SHORT[b] for b in ALL_BRANCHES if BRANCH_SHORT[b] in data]
    print(f"\n  Branches analysed : {len(avail)} / {len(ALL_BRANCHES)}")
    for b in avail:
        mr_in  = data[b]["missing_rates"].get("Inbound",  np.nan)
        mr_out = data[b]["missing_rates"].get("Outbound", np.nan)
        print(f"    - {b:<16}  Missing Inbound: {mr_in:.1f}%   Outbound: {mr_out:.1f}%")

    for col in EVAL_COLS:
        print(f"\n  -- {col} --")
        print(f"  {'Branch':<16}  {'Short':^28}  {'Medium':^28}  {'Long':^28}")
        print(f"  {'-'*100}")
        sub = winners[winners["Column"] == col]
        for b in avail:
            bsub = sub[sub["Branch"] == b].set_index("Gap_Class")
            def fmt(gc):
                if gc not in bsub.index: return "N/A"
                row = bsub.loc[gc]
                return f"{row['Best_Method'][:16]} ({row['RMSE']:.2f})"
            print(f"  {b:<16}  {fmt('Short'):^28}  {fmt('Medium'):^28}  {fmt('Long'):^28}")

    print(f"\n  -- Family Win Counts --")
    for col in EVAL_COLS:
        print(f"\n  {col}:")
        sub = family_wins[family_wins["Column"] == col].sort_values("Wins", ascending=False)
        for _, row in sub.iterrows():
            print(f"    {row['Family']:<25}  {int(row['Wins'])} win(s)")

    if not hybrid_vs_baseline.empty:
        print(f"\n  -- Hybrid vs Baseline Delta --")
        summary = (
            hybrid_vs_baseline.groupby("Column")["Hybrid_Better"]
            .agg(["sum", "count"])
            .reset_index()
        )
        for _, row in summary.iterrows():
            print(f"    {row['Column']}: hybrids better in {int(row['sum'])}/{int(row['count'])} branch-gap cases")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=" * 72)
    print("  MULTI-BRANCH HYBRID COMPARISON")
    print(f"  Output dir : {OUTPUT_DIR}")
    print("=" * 72)
    print("\n  Loading branch results ...\n")

    data = load_all_branches()
    if not data:
        print("\n  X No branch data found. Run F_MultiBranchRunner.py first.")
        sys.exit(1)

    winners    = get_winners(data, hybrid_only=True)
    family_wins = get_family_win_counts(winners)
    hybrid_vs_baseline = build_hybrid_vs_baseline_delta_table(data)
    reviewer_sanity = build_reviewer_sanity_table(data)

    print("\n  Exporting CSVs ...")
    export_csvs(
        data,
        winners,
        family_wins,
        hybrid_vs_baseline,
        reviewer_sanity,
    )

    print("\n  Generating charts ...")
    plot_rmse_heatmap_overall(data, "Inbound",  1)
    plot_rmse_heatmap_overall(data, "Outbound", 2)
    plot_rmse_by_gap(data, "Inbound",  3)
    plot_rmse_by_gap(data, "Outbound", 4)
    plot_winning_hybrid_matrix(winners)
    plot_family_win_frequency(family_wins)
    plot_branch_difficulty_radar(data)
    plot_r2_comparison(data, "Inbound",  8)
    plot_r2_comparison(data, "Outbound", 9)
    plot_smape_heatmap(data, "Inbound",  10)
    plot_smape_heatmap(data, "Outbound", 11)
    plot_summary_panel(data, winners, family_wins)

    print_console_summary(winners, family_wins, data, hybrid_vs_baseline)

    charts = sorted(OUTPUT_DIR.glob("*.png"))
    csvs   = sorted(OUTPUT_DIR.glob("*.csv"))
    print(f"\n\n{'='*72}")
    print(f"  Multi-Branch Method Comparison Complete!")
    print(f"  Charts: {len(charts)}  |  CSVs: {len(csvs)}")
    print(f"  All outputs in: {OUTPUT_DIR}")
    print(f"{'='*72}\n")


if __name__ == "__main__":
    main()
