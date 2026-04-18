"""
Data Visualization -- Project 2 (Imputation Evaluation)
=======================================================
Reads the imputed dataset and evaluation CSVs from C_hybridimputation.py
and generates publication-ready charts.

Traffic Plots (shared with Project 1 structure):
  1.  Inbound & Outbound Daily Average           (line)
  2.  Inbound & Outbound Raw 5-min               (line)
  3.  Stacked Area                               (traffic composition)
  4.  Monthly Bar                                (grouped bar)
  5.  Weekly Heatmap                             (hour x day-of-week)

Evaluation Plots (per column -- _inbound / _outbound suffix):
  6.  Overall Leaderboard by Family              (horizontal bar, coloured by family)
  7.  Performance by Gap Class -- RMSE            (grouped bar, families highlighted)
  8.  RMSE Heatmap -- Method x Gap Class          (10x3 heatmap)
  9.  Best Method per Gap Class                  (annotated summary panel)
  10. Family Comparison -- avg RMSE per family    (grouped bar across all families)
  11. R2 Profile per Family                      (box/strip plot)

Summary:
  12. Summary Statistics                         (descriptive stats panel)
  13. summary_statistics.csv

Run order: Step 3 of 3
  A_project_config.py         <- shared settings
  B_DataCleaning.py
  C_hybridimputation.py
  D_DataVisualization.py      <- YOU ARE HERE
"""

import sys
import warnings
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from pathlib import Path

warnings.filterwarnings("ignore")

from A_project_config import DATA_VISUALIZATION, DATA_IMPUTATION, ACTIVE_BRANCH

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

INPUT_FILE = Path(DATA_VISUALIZATION["input_file"])
OUTPUT_DIR = Path(DATA_VISUALIZATION["output_dir"])
IMPUTE_DIR = Path(DATA_IMPUTATION["output_dir"])
BASELINE_REFERENCE_FILES = {
    "inbound": "hybrid_baseline_reference_inbound.csv",
    "outbound": "hybrid_baseline_reference_outbound.csv",
}
SELECTED_POLICY_FILE = "selected_hybrid_policy.csv"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Style
# ---------------------------------------------------------------------------

sns.set_style("whitegrid")
plt.rcParams.update({"font.size": 12})
BLUE   = "#1f77b4"
ORANGE = "#ff7f0e"

GAP_COLORS = {
    "Short":  "#2ecc71",
    "Medium": "#e67e22",
    "Long":   "#e74c3c",
}

FAMILY_COLORS = {
    "Single Method Baseline": "#7f8c8d",
    "Component Blending": "#3498db",
    "Sequential Pipeline": "#e74c3c",
    "Weighted Ensemble":  "#2ecc71",
}

METHOD_FAMILY = {
    "BL-Linear":                           "Single Method Baseline",
    "BL-RollingMean":                      "Single Method Baseline",
    "BL-KNN":                              "Single Method Baseline",
    "BL-STL":                              "Single Method Baseline",
    "BL-EWMA":                             "Single Method Baseline",
    "BL-SeasNaive":                        "Single Method Baseline",
    "BL-SVD":                              "Single Method Baseline",
    "CB-1: STL-Trend + SeasNaive":      "Component Blending",
    "CB-2: STL-Trend + SVD-Residual":   "Component Blending",
    "CB-3: Linear-Trend + STL-Season":  "Component Blending",
    "SP-1: Linear + RollingMean Resid": "Sequential Pipeline",
    "WE-1: SeasNaive+STL (Inbound w)":  "Weighted Ensemble",
    "WE-2: SVD+STL (Outbound w)":       "Weighted Ensemble",
    "WE-3: SeasNaive+STL+SVD (equal)":  "Weighted Ensemble",
    "WE-4: Gap-Adaptive Ensemble":      "Weighted Ensemble",
    "WE-5: Local SeasNaive+STL":        "Weighted Ensemble",
    "WE-6: Local SVD+STL":              "Weighted Ensemble",
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _save(fig, name):
    path = OUTPUT_DIR / name
    # [FIX D-6] dpi=300 for publication-quality output (was 150)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {name}")


def _ensure_family_column(frame, source_name):
    """Keep visualization logic tolerant of older CSVs without Family metadata."""
    if frame is None or "Family" in frame.columns:
        return frame

    frame = frame.copy()
    print(f"  [WARN] 'Family' column missing in {source_name} -- deriving from METHOD_FAMILY map.")
    frame["Family"] = frame["Method"].map(lambda method: METHOD_FAMILY.get(method, "Unknown"))
    return frame


def _ranked_frame(frame, hybrid_only=None):
    if frame is None or frame.empty:
        return pd.DataFrame()
    ranked = frame.copy()
    if "RMSE" in ranked.columns:
        ranked = ranked.dropna(subset=["RMSE"])
    if "Is_Hybrid" in ranked.columns and hybrid_only is not None:
        ranked = ranked[ranked["Is_Hybrid"] == hybrid_only]
    if ranked.empty:
        return ranked
    sort_cols = [col for col in ["RMSE", "Method"] if col in ranked.columns]
    return ranked.sort_values(sort_cols).reset_index(drop=True)


def _best_row(frame, hybrid_only=None):
    ranked = _ranked_frame(frame, hybrid_only=hybrid_only)
    if ranked.empty:
        return None
    return ranked.iloc[0]


def load_data():
    if not INPUT_FILE.exists():
        print(f"\n  X Imputed CSV not found:\n    {INPUT_FILE}")
        print("  Please run C_hybridimputation.py first.")
        sys.exit(1)
    df = pd.read_csv(INPUT_FILE, parse_dates=["Date"])
    df["Inbound"]  = pd.to_numeric(df["Inbound"],  errors="coerce").clip(lower=0)
    df["Outbound"] = pd.to_numeric(df["Outbound"], errors="coerce").clip(lower=0)
    print(f"  Loaded {len(df)} rows from {INPUT_FILE.name}")
    print(f"  Date range : {df['Date'].min()} -> {df['Date'].max()}")
    return df


def load_eval_csvs():
    results = {}
    selected_policy = None
    policy_path = IMPUTE_DIR / SELECTED_POLICY_FILE
    if policy_path.exists():
        selected_policy = pd.read_csv(policy_path)
        print(f"  Loaded policy   : {policy_path.name}")
    else:
        print(f"  Not found: {policy_path.name}")

    for col in ["inbound", "outbound"]:
        o_csv  = IMPUTE_DIR / DATA_IMPUTATION["overall_results"][col]
        pc_csv = IMPUTE_DIR / DATA_IMPUTATION["per_class_results"][col]
        ref_csv = IMPUTE_DIR / BASELINE_REFERENCE_FILES[col]
        overall, per_class, baseline_reference = None, None, None
        if o_csv.exists():
            overall = pd.read_csv(o_csv)
            # [FIX D-1] Family column should always be written by C_hybridimputation.
            # If missing, derive it here but warn so the root cause is visible.
            overall = _ensure_family_column(overall, o_csv.name)
            print(f"  Loaded overall  ({col}): {o_csv.name}")
        else:
            print(f"  Not found: {o_csv.name}")
        if pc_csv.exists():
            per_class = pd.read_csv(pc_csv)
            per_class = per_class.dropna(subset=["RMSE"])
            per_class = _ensure_family_column(per_class, pc_csv.name)
            print(f"  Loaded per-class({col}): {pc_csv.name}")
        else:
            print(f"  Not found: {pc_csv.name}")
        if ref_csv.exists():
            baseline_reference = pd.read_csv(ref_csv)
            print(f"  Loaded ref-comp ({col}): {ref_csv.name}")
        else:
            print(f"  Not found: {ref_csv.name}")
        policy_view = None
        if selected_policy is not None and "Column" in selected_policy.columns:
            policy_view = selected_policy[
                selected_policy["Column"].astype(str).str.lower() == col
            ].copy()
        results[col] = {
            "overall": overall,
            "per_class": per_class,
            "baseline_reference": baseline_reference,
            "selected_policy": policy_view,
        }
    return results


# ---------------------------------------------------------------------------
# Traffic Plots (1-5) -- identical structure to Project 1
# ---------------------------------------------------------------------------

def plot_daily_avg(df):
    print("\n[01] Daily Average Traffic...")
    # [FIX D-7] Use pd.Grouper(freq="D") so the index stays as DatetimeIndex
    # (better tick formatting) rather than Python date objects from dt.date.
    daily = df.set_index("Date").resample("D")[["Inbound", "Outbound"]].mean().reset_index()
    fig, ax = plt.subplots(figsize=(16, 5))
    ax.plot(daily["Date"], daily["Inbound"],  color=BLUE,   lw=1.5, label="Inbound")
    ax.plot(daily["Date"], daily["Outbound"], color=ORANGE, lw=1.5, label="Outbound")
    ax.set_title(f"Daily Average Traffic -- {ACTIVE_BRANCH} (Imputed)", fontweight="bold")
    ax.set_ylabel("Mbps"); ax.set_xlabel("Date"); ax.legend()
    ax.tick_params(axis="x", rotation=30)
    plt.tight_layout()
    _save(fig, "1_inbound_outbound_daily_avg.png")


def plot_raw(df):
    print("[02] Raw 5-min Traffic...")
    fig, ax = plt.subplots(figsize=(18, 5))
    ax.plot(df["Date"], df["Inbound"],  color=BLUE,   lw=0.5, alpha=0.8, label="Inbound")
    ax.plot(df["Date"], df["Outbound"], color=ORANGE, lw=0.5, alpha=0.8, label="Outbound")
    ax.set_title(f"Raw 5-min Traffic -- {ACTIVE_BRANCH} (Imputed)", fontweight="bold")
    ax.set_ylabel("Mbps"); ax.set_xlabel("Date"); ax.legend()
    ax.tick_params(axis="x", rotation=30)
    plt.tight_layout()
    _save(fig, "2_inbound_outbound_raw.png")


def plot_stacked_area(df):
    print("[03] Stacked Area...")
    daily = df.groupby(df["Date"].dt.date)[["Inbound", "Outbound"]].mean()
    fig, ax = plt.subplots(figsize=(16, 5))
    ax.stackplot(daily.index, daily["Inbound"], daily["Outbound"],
                 labels=["Inbound", "Outbound"], colors=[BLUE, ORANGE], alpha=0.75)
    ax.set_title(f"Stacked Traffic -- {ACTIVE_BRANCH}", fontweight="bold")
    ax.set_ylabel("Mbps"); ax.set_xlabel("Date"); ax.legend(loc="upper left")
    ax.tick_params(axis="x", rotation=30)
    plt.tight_layout()
    _save(fig, "3_stacked_area.png")


def plot_monthly_bar(df):
    print("[04] Monthly Bar...")
    df2 = df.copy()
    df2["Month"] = df2["Date"].dt.to_period("M")
    monthly = df2.groupby("Month")[["Inbound", "Outbound"]].mean()
    x = np.arange(len(monthly))
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.bar(x - 0.2, monthly["Inbound"],  0.4, label="Inbound",  color=BLUE,   alpha=0.85)
    ax.bar(x + 0.2, monthly["Outbound"], 0.4, label="Outbound", color=ORANGE, alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels([str(m) for m in monthly.index], rotation=30, ha="right")
    ax.set_title(f"Monthly Average Traffic -- {ACTIVE_BRANCH}", fontweight="bold")
    ax.set_ylabel("Mbps"); ax.legend()
    plt.tight_layout()
    _save(fig, "4_monthly_bar.png")


def plot_heatmap(df):
    print("[05] Weekly Heatmap...")
    df2 = df.copy()
    df2["Hour"] = df2["Date"].dt.hour
    df2["DoW"]  = df2["Date"].dt.day_name()
    dow_order   = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
    fig, axes   = plt.subplots(1, 2, figsize=(20, 6))
    for ax, col, cmap in zip(axes, ["Inbound", "Outbound"], ["Blues", "Oranges"]):
        pivot = df2.groupby(["Hour", "DoW"])[col].mean().unstack("DoW")[dow_order]
        sns.heatmap(pivot, ax=ax, cmap=cmap, fmt=".0f", annot=False,
                    cbar_kws={"label": "Mbps"})
        ax.set_title(f"{col} -- Hour x Day", fontweight="bold")
        ax.set_xlabel("Day of Week"); ax.set_ylabel("Hour")
    fig.suptitle(f"Traffic Heatmap -- {ACTIVE_BRANCH}", fontsize=14, fontweight="bold")
    plt.tight_layout()
    _save(fig, "5_heatmap.png")


# ---------------------------------------------------------------------------
# Imputation Evaluation Plots (6-11)
# ---------------------------------------------------------------------------

def plot_overall_leaderboard(eval_results, col):
    col_key = col.lower()
    df_o = eval_results[col_key]["overall"]
    if df_o is None:
        print(f"  [06] Skipped -- no overall CSV for {col}.")
        return
    print(f"[06] Overall Leaderboard -- {col}...")

    df_o = df_o.sort_values("RMSE")
    families = df_o["Family"].values if "Family" in df_o.columns else ["Unknown"] * len(df_o)
    colors   = [FAMILY_COLORS.get(f, "#95a5a6") for f in families]
    best_hybrid = _best_row(df_o, hybrid_only=True)

    fig, ax = plt.subplots(figsize=(12, 7))
    bars = ax.barh(df_o["Method"], df_o["RMSE"], color=colors, alpha=0.88, edgecolor="white")
    if best_hybrid is not None:
        for bar, (_, row) in zip(bars, df_o.iterrows()):
            if row["Method"] == best_hybrid["Method"]:
                bar.set_edgecolor("gold")
                bar.set_linewidth(2.5)
    for bar, val in zip(bars, df_o["RMSE"]):
        ax.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height()/2,
                f"{val:.3f}", va="center", fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("RMSE (Mbps)")
    ax.set_title(f"Method Leaderboard -- {col} -- {ACTIVE_BRANCH}\n(lower RMSE = better; gold outline = selected best hybrid)",
                 fontweight="bold")

    legend_handles = [mpatches.Patch(color=c, label=f)
                      for f, c in FAMILY_COLORS.items()]
    ax.legend(handles=legend_handles, title="Family", loc="lower right", fontsize=9)
    plt.tight_layout()
    _save(fig, f"6_overall_leaderboard_{col.lower()}.png")


def plot_rmse_by_gap(eval_results, col):
    col_key = col.lower()
    df_pc = eval_results[col_key]["per_class"]
    if df_pc is None:
        print(f"  [07] Skipped -- no per-class CSV for {col}.")
        return
    print(f"[07] RMSE by Gap Class -- {col}...")

    gap_classes = ["Short", "Medium", "Long"]
    methods     = df_pc["Method"].unique()
    x = np.arange(len(methods))
    w = 0.25

    fig, ax = plt.subplots(figsize=(18, 6))
    for i, gc in enumerate(gap_classes):
        sub  = df_pc[df_pc["Gap_Class"] == gc].set_index("Method")
        vals = [sub.loc[m, "RMSE"] if m in sub.index else np.nan for m in methods]
        ax.bar(x + (i - 1) * w, vals, w,
               label=gc, color=GAP_COLORS[gc], alpha=0.85, edgecolor="white")

    ax.set_xticks(x)
    ax.set_xticklabels(methods, rotation=35, ha="right", fontsize=8)
    ax.set_ylabel("RMSE (Mbps)")
    ax.set_title(f"RMSE by Gap Class -- {col} -- {ACTIVE_BRANCH}", fontweight="bold")
    ax.legend()

    # [FIX D-2] Derive family sizes dynamically from the DataFrame instead of
    # hardcoding [3, 3, 4] -- safe if methods are added/removed from the registry.
    # [FIX D-3] Family labels placed using ax.transAxes (axis-relative coords)
    # so they are always at the top of the plot regardless of y-scale, avoiding
    # the bug where ax.get_ylim() was called before bars were drawn.
    family_order = ["Single Method Baseline", "Component Blending", "Sequential Pipeline", "Weighted Ensemble"]
    method_list  = list(methods)
    boundary = 0
    for fi, fname in enumerate(family_order):
        # Count how many methods in this plot belong to this family
        fsize = sum(
            1 for m in method_list
            if METHOD_FAMILY.get(m, "Unknown") == fname
        )
        if fsize == 0:
            continue
        if fi > 0:
            ax.axvline(x=boundary - 0.5, color="black", lw=1.2, linestyle="--", alpha=0.4)
        ax.text(
            (boundary + fsize / 2 - 0.5) / len(methods),  # x in axes coords
            0.98,                                           # y near top
            fname,
            transform=ax.get_xaxis_transform(),
            ha="center", va="top", fontsize=8,
            color=list(FAMILY_COLORS.values())[fi],
            style="italic",
        )
        boundary += fsize

    plt.tight_layout()
    _save(fig, f"7_rmse_by_gap_{col.lower()}.png")


def plot_rmse_heatmap(eval_results, col):
    col_key = col.lower()
    df_pc = eval_results[col_key]["per_class"]
    if df_pc is None:
        print(f"  [08] Skipped -- no per-class CSV for {col}.")
        return
    print(f"[08] RMSE Heatmap -- {col}...")

    pivot = df_pc.pivot_table(index="Method", columns="Gap_Class",
                               values="RMSE")[["Short", "Medium", "Long"]]
    fig, ax = plt.subplots(figsize=(10, 9))
    sns.heatmap(pivot, ax=ax, cmap="RdYlGn_r", annot=True, fmt=".2f",
                linewidths=0.5, linecolor="white",
                cbar_kws={"label": "RMSE (Mbps)"})
    ax.set_title(f"RMSE Heatmap -- {col} -- {ACTIVE_BRANCH}\n(lower is better)",
                 fontweight="bold")
    ax.set_xlabel("Gap Class"); ax.set_ylabel("Method")
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=9)
    plt.tight_layout()
    _save(fig, f"8_rmse_heatmap_{col.lower()}.png")


def plot_best_per_gap(eval_results, col):
    col_key = col.lower()
    df_pc = eval_results[col_key]["per_class"]
    if df_pc is None:
        print(f"  [09] Skipped -- no per-class CSV for {col}.")
        return
    print(f"[09] Best Hybrid per Gap Class -- {col}...")

    fig, axes = plt.subplots(1, 3, figsize=(20, 6))
    fig.suptitle(f"Best Hybrid per Gap Class -- {col} -- {ACTIVE_BRANCH}",
                 fontsize=13, fontweight="bold")

    for ax, gc in zip(axes, ["Short", "Medium", "Long"]):
        sub = _ranked_frame(
            df_pc[(df_pc["Gap_Class"] == gc)],
            hybrid_only=True,
        )
        if sub.empty:
            ax.text(0.5, 0.5, "No data", ha="center", va="center")
            continue
        best = sub.iloc[0]
        family = best["Family"] if "Family" in best.index else "Unknown"
        fc = FAMILY_COLORS.get(family, "#95a5a6")

        colors = []
        for _, row in sub.iterrows():
            f = row["Family"] if "Family" in row.index else "Unknown"
            colors.append(FAMILY_COLORS.get(f, "#95a5a6"))

        bars = ax.barh(sub["Method"], sub["RMSE"],
                       color=colors, alpha=0.85, edgecolor="white")
        # Highlight best
        bars[0].set_edgecolor("gold")
        bars[0].set_linewidth(2.5)

        for bar, val in zip(bars, sub["RMSE"]):
            ax.text(bar.get_width() + 0.1, bar.get_y() + bar.get_height()/2,
                    f"{val:.3f}", va="center", fontsize=8)
        ax.invert_yaxis()
        # [FIX D-4] Use textwrap.shorten instead of raw [:22] slice so the
        # title never cuts a word mid-character.
        import textwrap
        short_name = textwrap.shorten(best["Method"], width=24, placeholder="?")
        ax.set_title(f"{gc} Gaps\nBEST HYBRID: {short_name}\nRMSE={best['RMSE']:.3f} R2={best['R2']:.4f}",
                     fontsize=9, color=GAP_COLORS[gc], fontweight="bold")
        ax.set_xlabel("RMSE (Mbps)")
        ax.set_yticklabels(ax.get_yticklabels(), fontsize=7)

    legend_handles = [mpatches.Patch(color=c, label=f)
                      for f, c in FAMILY_COLORS.items()]
    fig.legend(handles=legend_handles, title="Family",
               loc="lower center", ncol=3, fontsize=9, bbox_to_anchor=(0.5, -0.04))
    plt.tight_layout()
    _save(fig, f"9_best_per_gap_{col.lower()}.png")


def plot_family_comparison(eval_results, col):
    col_key = col.lower()
    df_o = eval_results[col_key]["overall"]
    if df_o is None:
        print(f"  [10] Skipped -- no overall CSV for {col}.")
        return
    print(f"[10] Family Comparison -- {col}...")

    if "Family" not in df_o.columns:
        df_o["Family"] = df_o["Method"].map(lambda m: METHOD_FAMILY.get(m, "Unknown"))

    family_stats = (
        df_o.groupby("Family")[["RMSE", "MAE", "sMAPE", "R2"]]
        .agg(["mean", "min", "max"])
    )

    families = list(FAMILY_COLORS.keys())
    families = [f for f in families if f in family_stats.index]
    x = np.arange(len(families))
    w = 0.25
    metrics = ["RMSE", "MAE", "sMAPE"]

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.suptitle(f"Method Family Comparison -- {col} -- {ACTIVE_BRANCH}",
                 fontsize=13, fontweight="bold")

    for ax, metric in zip(axes, metrics):
        means = [family_stats.loc[f, (metric, "mean")] if f in family_stats.index else np.nan
                 for f in families]
        mins  = [family_stats.loc[f, (metric, "min")]  if f in family_stats.index else np.nan
                 for f in families]
        maxs  = [family_stats.loc[f, (metric, "max")]  if f in family_stats.index else np.nan
                 for f in families]
        colors = [FAMILY_COLORS.get(f, "#95a5a6") for f in families]
        bars = ax.bar(x, means, color=colors, alpha=0.85, edgecolor="white")

        # Error bars showing min-max range across methods within family
        for i, (mn, mx, mean) in enumerate(zip(mins, maxs, means)):
            if not (np.isnan(mn) or np.isnan(mx)):
                ax.errorbar(i, mean, yerr=[[mean - mn], [mx - mean]],
                            fmt="none", color="black", capsize=4, lw=1.5)

        for bar, val in zip(bars, means):
            if not np.isnan(val):
                ax.text(bar.get_x() + bar.get_width()/2,
                        bar.get_height() + (max(means) * 0.01),
                        f"{val:.2f}", ha="center", fontsize=9, fontweight="bold")

        ax.set_xticks(x)
        ax.set_xticklabels([f.replace(" ", "\n") for f in families], fontsize=9)
        unit = "%" if metric == "sMAPE" else "Mbps"
        ax.set_ylabel(f"{metric} ({unit})")
        ax.set_title(f"{metric}", fontweight="bold")
        ax.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    _save(fig, f"10_family_comparison_{col.lower()}.png")


def plot_r2_profile(eval_results, col):
    col_key = col.lower()
    df_pc = eval_results[col_key]["per_class"]
    if df_pc is None:
        print(f"  [11] Skipped -- no per-class CSV for {col}.")
        return
    print(f"[11] R2 Profile -- {col}...")

    if "Family" not in df_pc.columns:
        df_pc["Family"] = df_pc["Method"].map(lambda m: METHOD_FAMILY.get(m, "Unknown"))

    fig, axes = plt.subplots(1, 3, figsize=(18, 6), sharey=True)
    fig.suptitle(f"R2 Profile per Gap Class -- {col} -- {ACTIVE_BRANCH}",
                 fontsize=13, fontweight="bold")

    for ax, gc in zip(axes, ["Short", "Medium", "Long"]):
        sub = df_pc[(df_pc["Gap_Class"] == gc) & df_pc["R2"].notna()].copy()
        if sub.empty:
            ax.text(0.5, 0.5, "No data", ha="center", va="center")
            continue

        sub = sub.sort_values("R2", ascending=False)
        colors = [FAMILY_COLORS.get(f, "#95a5a6") for f in sub["Family"]]
        bars = ax.barh(sub["Method"], sub["R2"], color=colors, alpha=0.85, edgecolor="white")
        ax.axvline(x=0, color="red", lw=1.2, linestyle="--", alpha=0.5, label="R2=0")
        ax.axvline(x=1, color="green", lw=0.8, linestyle=":", alpha=0.4, label="R2=1 (perfect)")

        for bar, val in zip(bars, sub["R2"]):
            xpos = max(bar.get_width(), 0) + 0.005
            ax.text(xpos, bar.get_y() + bar.get_height()/2,
                    f"{val:.4f}", va="center", fontsize=7.5)

        ax.invert_yaxis()
        ax.set_title(f"{gc} Gaps", fontsize=11, fontweight="bold",
                     color=GAP_COLORS[gc])
        ax.set_xlabel("R2 (higher is better)")
        ax.set_yticklabels(ax.get_yticklabels(), fontsize=7)
        if gc == "Short":
            ax.legend(fontsize=8)

    legend_handles = [mpatches.Patch(color=c, label=f)
                      for f, c in FAMILY_COLORS.items()]
    fig.legend(handles=legend_handles, title="Family",
               loc="lower center", ncol=3, fontsize=9, bbox_to_anchor=(0.5, -0.04))
    plt.tight_layout()
    _save(fig, f"11_r2_profile_{col.lower()}.png")


# ---------------------------------------------------------------------------
# Summary statistics plot + CSV (12-13)
# ---------------------------------------------------------------------------

def build_summary_df(df, eval_results):
    rows = []

    # [FIX D-5] Helper: safely format a float that may be NaN in an f-string.
    def _fmt(val, spec, suffix=""):
        try:
            if val is None or (isinstance(val, float) and np.isnan(val)):
                return "N/A"
            return f"{val:{spec}}{suffix}"
        except (TypeError, ValueError):
            return "N/A"

    # Traffic stats
    for col in ["Inbound", "Outbound"]:
        s = df[col].dropna()
        rows.append({
            "Category": "Traffic",
            "Item":     col,
            "Value":    f"mean={s.mean():.2f} | std={s.std():.2f} | min={s.min():.2f} | max={s.max():.2f}",
        })

    rows.append({"Category": "Dataset", "Item": "Total rows",  "Value": str(len(df))})
    rows.append({"Category": "Dataset", "Item": "Date range",
                 "Value": f"{df['Date'].min().date()} to {df['Date'].max().date()}"})

    # Best method per column x gap class
    for col_key, col_label in [("inbound", "Inbound"), ("outbound", "Outbound")]:
        df_pc = eval_results[col_key]["per_class"]
        df_o  = eval_results[col_key]["overall"]
        ref_df = eval_results[col_key]["baseline_reference"]
        policy_df = eval_results[col_key]["selected_policy"]

        if df_o is not None:
            best_hybrid_overall = _best_row(df_o, hybrid_only=True)
            best_baseline_overall = _best_row(df_o, hybrid_only=False)
            if best_hybrid_overall is not None:
                rows.append({
                    "Category": f"Selected Hybrid ({col_label})",
                    "Item":     "Overall",
                    "Value":    (f"{best_hybrid_overall['Method']} | "
                                 f"RMSE={_fmt(best_hybrid_overall['RMSE'], '.3f')} | "
                                 f"sMAPE={_fmt(best_hybrid_overall.get('sMAPE'), '.2f', '%')} | "
                                 f"R2={_fmt(best_hybrid_overall.get('R2'), '.4f')}"),
                })
            if best_baseline_overall is not None:
                rows.append({
                    "Category": f"Baseline Reference ({col_label})",
                    "Item":     "Overall",
                    "Value":    (f"{best_baseline_overall['Method']} | "
                                 f"RMSE={_fmt(best_baseline_overall['RMSE'], '.3f')} | "
                                 f"sMAPE={_fmt(best_baseline_overall.get('sMAPE'), '.2f', '%')} | "
                                 f"R2={_fmt(best_baseline_overall.get('R2'), '.4f')}"),
                })

        if policy_df is not None and not policy_df.empty:
            for gc in ["Short", "Medium", "Long"]:
                selected = policy_df[policy_df["Gap_Class"] == gc]
                if selected.empty:
                    continue
                row = selected.iloc[0]
                rows.append({
                    "Category": f"Selected Hybrid ({col_label})",
                    "Item":     f"{gc} gaps",
                    "Value":    (f"{row['Selected_Hybrid_Method']} | "
                                 f"RMSE={_fmt(row.get('Selected_Hybrid_RMSE'), '.3f')} | "
                                 f"R2={_fmt(row.get('Selected_Hybrid_R2'), '.4f')}"),
                })
                if pd.notna(row.get("Best_Baseline_RMSE", np.nan)):
                    rows.append({
                        "Category": f"Baseline Reference ({col_label})",
                        "Item":     f"{gc} gaps",
                        "Value":    (f"{row.get('Best_Baseline_Method')} | "
                                     f"RMSE={_fmt(row.get('Best_Baseline_RMSE'), '.3f')} | "
                                     f"Delta(H-B)={_fmt(row.get('RMSE_Delta_Hybrid_minus_Baseline'), '.3f')}"),
                    })
        elif df_pc is not None:
            for gc in ["Short", "Medium", "Long"]:
                best = _best_row(df_pc[df_pc["Gap_Class"] == gc], hybrid_only=True)
                if best is None:
                    continue
                rows.append({
                    "Category": f"Selected Hybrid ({col_label})",
                    "Item":     f"{gc} gaps",
                    "Value":    (f"{best['Method']} | "
                                 f"RMSE={_fmt(best['RMSE'], '.3f')} | "
                                 f"R2={_fmt(best.get('R2'), '.4f')}"),
                })

    return pd.DataFrame(rows)


def plot_summary(df, eval_results):
    print("\n[12] Summary Statistics...")
    summary = build_summary_df(df, eval_results)

    fig, ax = plt.subplots(figsize=(18, max(6, len(summary) * 0.45)))
    ax.axis("off")
    tbl = ax.table(
        cellText=summary.values,
        colLabels=["Category", "Item", "Value"],
        cellLoc="left",
        loc="center",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9)
    tbl.auto_set_column_width([0, 1, 2])

    # Colour header
    for col_idx in range(3):
        tbl[(0, col_idx)].set_facecolor("#2c3e50")
        tbl[(0, col_idx)].set_text_props(color="white", fontweight="bold")

    # Zebra rows
    for row_idx in range(1, len(summary) + 1):
        bg = "#f8f9fa" if row_idx % 2 == 0 else "white"
        for col_idx in range(3):
            tbl[(row_idx, col_idx)].set_facecolor(bg)

    ax.set_title(f"Summary Statistics -- {ACTIVE_BRANCH} (Imputation Evaluation)",
                 fontsize=13, fontweight="bold", pad=20)
    plt.tight_layout()
    _save(fig, "12_summary_statistics.png")

    csv_path = OUTPUT_DIR / "summary_statistics.csv"
    summary.to_csv(csv_path, index=False)
    print(f"  Saved: summary_statistics.csv")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=" * 65)
    print(f"  DATA VISUALIZATION (HYBRID) -- {ACTIVE_BRANCH}")
    print("=" * 65)
    print("\n  Loading data...")
    df = load_data()

    print("\n  Loading evaluation CSVs...")
    eval_results = load_eval_csvs()

    print("\n  Generating traffic plots...")
    plot_daily_avg(df)
    plot_raw(df)
    plot_stacked_area(df)
    plot_monthly_bar(df)
    plot_heatmap(df)

    print("\n  Generating hybrid evaluation plots...")
    for col in ["Inbound", "Outbound"]:
        plot_overall_leaderboard(eval_results, col)
        plot_rmse_by_gap(eval_results, col)
        plot_rmse_heatmap(eval_results, col)
        plot_best_per_gap(eval_results, col)
        plot_family_comparison(eval_results, col)
        plot_r2_profile(eval_results, col)

    print("\n  Generating summary...")
    plot_summary(df, eval_results)

    charts = sorted(OUTPUT_DIR.glob("*.png"))
    print(f"\n  Visualization complete!")
    print(f"  {len(charts)} charts in: {OUTPUT_DIR}")
    print(f"\n  Pipeline complete for {ACTIVE_BRANCH}")


if __name__ == "__main__":
    main()
