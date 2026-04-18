"""
Hybrid Imputation -- Journal 1 Objective 1
==========================================
Evaluates hybrid imputation methods for missing network traffic using a
controlled Monte Carlo benchmark only. Branches are analysed independently,
Inbound and Outbound are scored separately, and the final applied policy is
the best hybrid method per branch + gap class + traffic direction.

==========================================================================
HYBRID FAMILY 1 -- COMPONENT BLENDING (CB)
  Each method is decomposed into structural components (trend / seasonal).
  The best component from each method is recombined.

  CB-1  STL-Trend + SeasonalNaive         STL extracts smooth trend;
                                           SeasonalNaive contributes the
                                           historical seasonal pattern.
  CB-2  STL-Trend + SVD-Residual          STL trend + SVD matrix-completion
                                           residual correction.
  CB-3  Linear-Trend + STL-Seasonal       Local linear fill for trend;
                                           STL seasonal for periodic shape.

HYBRID FAMILY 2 -- SEQUENTIAL PIPELINE (SP)
  SP-1  Linear -> Rolling-Mean residual correction

HYBRID FAMILY 3 -- WEIGHTED ENSEMBLE (WE)
  WE-1  Top-2 Inbound   : SeasonalNaive + STL (R2-weighted)
  WE-2  Top-2 Outbound  : SVD + STL (R2-weighted)
  WE-3  Top-3 Universal : SeasonalNaive + STL + SVD (equal weights)
  WE-4  Gap-adaptive ensemble
  WE-5  Fold-local SeasNaive + STL
  WE-6  Fold-local SVD + STL

Reference comparators:
  BL-Linear, BL-RollingMean, BL-KNN, BL-STL, BL-EWMA, BL-SeasNaive, BL-SVD

==========================================================================
Gap classes  : Short=6 intervals | Medium=72 intervals | Long=576 intervals
Eval columns : Inbound AND Outbound (independent)
Metrics      : RMSE, MAE, MAPE, sMAPE, Std_Error, R2
Significance : Hybrid-only Wilcoxon signed-rank within each column/class,
               plus selected-hybrid vs strongest-baseline reference tests

Run order: Step 2 of 3
  A_project_config.py     <- shared settings
  B_DataCleaning.py
  C_hybridimputation.py   <- YOU ARE HERE
  D_DataVisualization.py
"""

import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.decomposition import TruncatedSVD
from sklearn.neighbors import KNeighborsRegressor
import warnings
warnings.filterwarnings("ignore")

from A_project_config import DATA_IMPUTATION, ACTIVE_BRANCH

# ---------------------------------------------------------------------------
# Paths  (constants only -- no side-effects at import time)
# ---------------------------------------------------------------------------

INPUT_PATH  = DATA_IMPUTATION["input_path"]
OUTPUT_DIR  = Path(DATA_IMPUTATION["output_dir"])
OUTPUT_FILE = DATA_IMPUTATION["output_file"]
SIGNIFICANCE_RESULTS = DATA_IMPUTATION["significance_results"]
RUN_METADATA_FILE = DATA_IMPUTATION["run_metadata"]
CONTROLLED_RESULTS = {
    "overall": DATA_IMPUTATION["overall_results"],
    "per_class": DATA_IMPUTATION["per_class_results"],
    "per_run": {
        "inbound": "hybrid_per_run_results_inbound.csv",
        "outbound": "hybrid_per_run_results_outbound.csv",
    },
    "significance": SIGNIFICANCE_RESULTS,
    "baseline_reference": {
        "inbound": "hybrid_baseline_reference_inbound.csv",
        "outbound": "hybrid_baseline_reference_outbound.csv",
    },
}
REALISTIC_RESULTS = {
    "overall": {
        "inbound": "realistic_overall_results_inbound.csv",
        "outbound": "realistic_overall_results_outbound.csv",
    },
    "per_class": {
        "inbound": "realistic_per_class_results_inbound.csv",
        "outbound": "realistic_per_class_results_outbound.csv",
    },
    "per_run": {
        "inbound": "realistic_per_run_results_inbound.csv",
        "outbound": "realistic_per_run_results_outbound.csv",
    },
    "significance": {
        "inbound": "realistic_significance_inbound.csv",
        "outbound": "realistic_significance_outbound.csv",
    },
}
EXTREME_RESULTS = {
    "overall": {
        "inbound": "extreme_overall_results_inbound.csv",
        "outbound": "extreme_overall_results_outbound.csv",
    },
    "per_class": {
        "inbound": "extreme_per_class_results_inbound.csv",
        "outbound": "extreme_per_class_results_outbound.csv",
    },
    "per_run": {
        "inbound": "extreme_per_run_results_inbound.csv",
        "outbound": "extreme_per_run_results_outbound.csv",
    },
    "significance": {
        "inbound": "extreme_significance_inbound.csv",
        "outbound": "extreme_significance_outbound.csv",
    },
}
MC_RUNS = max(1, int(DATA_IMPUTATION.get("mc_runs", 10)))
BASE_SEED = int(DATA_IMPUTATION.get("base_seed", 42))
GAP_SPECS = [
    ("Short", 6, 40),
    ("Medium", 72, 20),
    ("Long", 576, 8),
]
EXTREME_GAP_SPECS = [
    ("Extreme", np.nan, 1),
]
EVAL_COLUMNS = ["Inbound", "Outbound"]
GAP_SIZE_BY_CLASS = {gap_class: gap_size for gap_class, gap_size, _ in GAP_SPECS}
CALIBRATION_GAP_LADDERS = {
    "Short": [6, 3],
    "Medium": [72, 24, 6],
    "Long": [576, 288, 72],
}
EXTREME_REALISM_RMSE_TOLERANCE = 0.08
EXTREME_REALISM_CANDIDATE_LIMIT = 6
EXTREME_REALISM_MIN_VARIABILITY_RATIO = 0.20
EXTREME_REALISM_ZERO_STD_EPS = 1e-9
POINTS_PER_DAY = 288
DAY_PROFILE_MIN_COVERAGE_RATIO = 0.75
EXTREME_REALISM_MIN_DAILY_STD_RATIO = 0.35
EXTREME_REALISM_MIN_ADJ_DAY_DIFF_RATIO = 0.80
EXTREME_REALISM_MAX_ADJ_DAY_CORR = 0.95
DEFAULT_HYBRID_FALLBACK = "WE-3: SeasNaive+STL+SVD (equal)"
SELECTED_POLICY_FILE = "selected_hybrid_policy.csv"

# ---------------------------------------------------------------------------
# 2. Metrics
# ---------------------------------------------------------------------------

def compute_metrics(actual, predicted):
    actual    = np.array(actual,    dtype=float)
    predicted = np.array(predicted, dtype=float)
    mask = ~np.isnan(actual) & ~np.isnan(predicted)
    if mask.sum() == 0:
        return {"RMSE": np.nan, "MAE": np.nan, "MAPE": np.nan,
                "sMAPE": np.nan, "Std_Error": np.nan, "R2": np.nan}
    a, p   = actual[mask], predicted[mask]
    errors = a - p
    rmse   = np.sqrt(np.mean(errors ** 2))
    mae    = np.mean(np.abs(errors))
    nz     = a != 0
    mape   = np.mean(np.abs(errors[nz] / a[nz])) * 100 if nz.sum() > 0 else np.nan
    denom  = (np.abs(a) + np.abs(p)) / 2
    stable = denom > 0
    smape  = np.mean(np.abs(errors[stable]) / denom[stable]) * 100 if stable.sum() > 0 else np.nan
    ss_res = np.sum(errors ** 2)
    ss_tot = np.sum((a - np.mean(a)) ** 2)
    r2     = 1 - (ss_res / ss_tot) if ss_tot > 0 else np.nan
    return {"RMSE": rmse, "MAE": mae, "MAPE": mape,
            "sMAPE": smape, "Std_Error": np.std(errors), "R2": r2}


# ---------------------------------------------------------------------------
# 3. Gap simulation (identical seed/logic to Project 1)
# ---------------------------------------------------------------------------
# [FIX C-3] Removed the module-level np.random.seed(42) that appeared here.
# It was consumed by nothing before the evaluation loop re-seeded at its own
# np.random.seed(42) call, making it redundant and misleading about RNG state.
# Each block that needs a reproducible seed now sets it explicitly.

def _valid_gap_starts(series, gap_size):
    observed_idx = np.flatnonzero(~series.isna().to_numpy())
    limit = observed_idx.size - gap_size - 1
    if limit <= 0:
        return []

    start_idx = observed_idx[:limit]
    end_idx = observed_idx[gap_size - 1:-2]
    contiguous = (end_idx - start_idx) == (gap_size - 1)
    bounded = (start_idx > gap_size) & (end_idx < len(series) - gap_size)
    return start_idx[contiguous & bounded].tolist()


def create_artificial_gaps(series, gap_size, n_gaps, rng, verbose=True):
    valid_starts = _valid_gap_starts(series, gap_size)
    if len(valid_starts) < n_gaps:
        if verbose:
            print(f"  [WARN] WARNING: Only {len(valid_starts)} valid slot(s) found for "
                  f"{gap_size}-interval gaps; requested {n_gaps}. Reducing to {len(valid_starts)}.")
        n_gaps = len(valid_starts)
    chosen = []
    for start in rng.permutation(valid_starts):
        if not any(abs(start - c) < gap_size * 2 for c in chosen):
            chosen.append(start)
            if len(chosen) >= n_gaps:
                break
    masked    = series.copy()
    positions = []
    blocks    = []
    for start in chosen:
        masked.iloc[start:start + gap_size] = np.nan
        positions.extend(range(start, start + gap_size))
        blocks.append((start, start + gap_size - 1))
    return masked, positions, blocks


def _gap_class_from_size(size):
    if size <= 12:
        return "Short"
    if size <= 288:
        return "Medium"
    return "Long"


def _first_if_unique(series):
    vals = pd.Series(series).dropna()
    if vals.empty:
        return np.nan
    uniq = pd.unique(vals)
    if len(uniq) == 1:
        return uniq[0]
    return np.nan


def _observed_blocks(series):
    observed = (~series.isna().to_numpy()).astype(np.int8)
    if observed.size == 0 or not observed.any():
        return []

    edges = np.diff(np.concatenate(([0], observed, [0])))
    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1) - 1
    sizes = ends - starts + 1
    return list(zip(starts.tolist(), ends.tolist(), sizes.tolist()))


def _stable_series_seed(series, tag):
    missing_idx = np.where(series.isna().to_numpy())[0].astype(np.int64)
    if missing_idx.size == 0:
        signature = len(series) * 17
    else:
        weights = (np.arange(missing_idx.size, dtype=np.int64) + 1) * 1315423911
        signature = int(np.sum((missing_idx + 1) * weights) % (2 ** 32 - 1))
    tag_offsets = {"Short": 101, "Medium": 211, "Long": 307}
    return int((BASE_SEED * 1009 + signature + tag_offsets.get(tag, 0)) % (2 ** 32 - 1))


def _sample_internal_calibration_holdout(series, gc):
    gap_sizes = CALIBRATION_GAP_LADDERS.get(gc, [GAP_SIZE_BY_CLASS.get(gc, 6)])
    seed = _stable_series_seed(series, gc)
    rng = np.random.default_rng(seed)
    for gap_size in gap_sizes:
        observed = int(series.notna().sum())
        if observed <= gap_size:
            continue
        target_gaps = max(1, min(
            {"Short": 24, "Medium": 8, "Long": 4}.get(gc, 4),
            observed // max(gap_size * 6, 1),
        ))
        masked, positions, blocks = create_artificial_gaps(series.copy(), gap_size, target_gaps, rng, verbose=False)
        if positions:
            return masked, positions, blocks, gap_size
    return series.copy(), [], [], np.nan


def _fit_local_weights_from_holdout(series, gc, candidate_fns):
    calib_masked, positions, _, calib_gap_size = _sample_internal_calibration_holdout(series, gc)
    if not positions:
        return np.ones(len(candidate_fns), dtype=float) / len(candidate_fns), {
            "calibration_gap_size": np.nan,
            "calibration_points": 0,
            "calibration_blocks": 0,
        }

    truth = series.iloc[positions].to_numpy(dtype=float)
    scores = []
    for fn in candidate_fns:
        pred = _safe_fill(fn(calib_masked.copy(), gc=gc))
        err = np.mean(np.abs(truth - pred.iloc[positions].to_numpy(dtype=float)))
        if not np.isfinite(err):
            err = np.inf
        scores.append(1.0 / max(err, 1e-9))

    weights = np.array(scores, dtype=float)
    if not np.isfinite(weights).any() or weights.sum() == 0:
        weights = np.ones(len(candidate_fns), dtype=float)
    weights = weights / weights.sum()
    return weights, {
        "calibration_gap_size": calib_gap_size,
        "calibration_points": int(len(positions)),
        "calibration_blocks": int(len(positions) / calib_gap_size) if pd.notna(calib_gap_size) and calib_gap_size else 0,
    }


def _max_feasible_internal_gap(series):
    observed_lengths = [size for _, _, size in _observed_blocks(series)]
    if not observed_lengths:
        return 0
    for gap_size in range(int(max(observed_lengths)), 0, -1):
        if _valid_gap_starts(series, gap_size):
            return int(gap_size)
    return 0


def create_extreme_gap_holdout(series, rng):
    gap_size = _max_feasible_internal_gap(series)
    if gap_size <= 0:
        return series.copy(), [], [], {
            "requested_gaps": 1,
            "realized_gaps": 0,
            "test_points": 0,
            "record_fields": {
                "Gap_Size": np.nan,
                "Gap_Size_Min": np.nan,
                "Gap_Size_Median": np.nan,
                "Gap_Size_Max": np.nan,
                "Edge_Gaps": 0,
                "Interior_Gaps": 0,
                "Coverage_Ratio": np.nan,
            },
        }

    masked, positions, blocks = create_artificial_gaps(series.copy(), gap_size, 1, rng, verbose=False)
    longest_real_gap = max((size for _, _, size in get_gap_blocks(series)), default=0)
    coverage_ratio = float(gap_size / longest_real_gap) if longest_real_gap else np.nan
    record_fields = {
        "Gap_Size": gap_size,
        "Gap_Size_Min": gap_size,
        "Gap_Size_Median": gap_size,
        "Gap_Size_Max": gap_size,
        "Edge_Gaps": 0,
        "Interior_Gaps": len(blocks),
        "Coverage_Ratio": coverage_ratio,
    }
    return masked, positions, blocks, {
        "requested_gaps": 1,
        "realized_gaps": len(blocks),
        "test_points": len(positions),
        "record_fields": record_fields,
        "max_feasible_gap_size": gap_size,
        "longest_real_gap": longest_real_gap,
        "coverage_ratio": coverage_ratio,
    }


def _real_gap_templates(series, gap_class):
    templates = []
    n_rows = len(series)
    for start, end, size in get_gap_blocks(series):
        if _gap_class_from_size(size) != gap_class:
            continue
        placement = "Interior"
        if start == 0:
            placement = "EdgeStart"
        elif end == n_rows - 1:
            placement = "EdgeEnd"
        templates.append({
            "gap_size": int(size),
            "placement": placement,
        })
    return templates


def _choose_template_order(templates, rng):
    if not templates:
        return []
    order = rng.permutation(len(templates))
    ranked = []
    for idx in order:
        tpl = templates[int(idx)]
        placement_rank = 0 if tpl["placement"] != "Interior" else 1
        ranked.append((placement_rank, -tpl["gap_size"], tpl))
    ranked.sort(key=lambda item: (item[0], item[1]))
    return [tpl for _, _, tpl in ranked]


def create_realistic_gap_holdout(series, gap_class, rng):
    templates = _real_gap_templates(series, gap_class)
    requested_templates = len(templates)
    masked = series.copy()
    positions = []
    blocks = []
    placed_sizes = []
    edge_count = 0
    interior_count = 0

    for template in _choose_template_order(templates, rng):
        gap_size = template["gap_size"]
        placement = template["placement"]
        candidates = []
        for run_start, run_end, run_size in _observed_blocks(masked):
            if placement == "EdgeStart":
                if run_size >= gap_size:
                    candidates.append((run_size - gap_size, run_start, run_start))
            elif placement == "EdgeEnd":
                if run_size >= gap_size:
                    start = run_end - gap_size + 1
                    candidates.append((run_size - gap_size, run_start, start))
            else:
                if run_size >= gap_size + 2:
                    min_start = run_start + 1
                    max_start = run_end - gap_size
                    if min_start <= max_start:
                        start = int(rng.integers(min_start, max_start + 1))
                        candidates.append((run_size - (gap_size + 2), run_start, start))
        if not candidates:
            continue

        candidates.sort(key=lambda item: (item[0], item[1]))
        top_k = candidates[: min(3, len(candidates))]
        _, _, start = top_k[int(rng.integers(0, len(top_k)))]
        end = start + gap_size - 1
        masked.iloc[start:end + 1] = np.nan
        positions.extend(range(start, end + 1))
        blocks.append((start, end))
        placed_sizes.append(gap_size)
        if placement == "Interior":
            interior_count += 1
        else:
            edge_count += 1

    if placed_sizes:
        gap_size_mean = float(np.mean(placed_sizes))
        gap_size_median = float(np.median(placed_sizes))
        gap_size_min = int(np.min(placed_sizes))
        gap_size_max = int(np.max(placed_sizes))
    else:
        gap_size_mean = np.nan
        gap_size_median = np.nan
        gap_size_min = np.nan
        gap_size_max = np.nan

    record_fields = {
        "Gap_Size": gap_size_mean,
        "Gap_Size_Min": gap_size_min,
        "Gap_Size_Median": gap_size_median,
        "Gap_Size_Max": gap_size_max,
        "Edge_Gaps": edge_count,
        "Interior_Gaps": interior_count,
    }
    return masked, positions, blocks, {
        "requested_gaps": requested_templates,
        "realized_gaps": len(blocks),
        "test_points": len(positions),
        "record_fields": record_fields,
    }


def _metric_summary(values):
    arr = np.array(values, dtype=float)
    arr = arr[~np.isnan(arr)]
    if arr.size == 0:
        return np.nan, np.nan, np.nan
    mean = float(arr.mean())
    std = float(arr.std(ddof=1)) if arr.size > 1 else 0.0
    ci95 = float(1.96 * std / np.sqrt(arr.size)) if arr.size > 1 else 0.0
    return mean, std, ci95


def _paired_comparison_stats(left_errors, right_errors):
    left = np.asarray(left_errors, dtype=float)
    right = np.asarray(right_errors, dtype=float)
    valid = ~np.isnan(left) & ~np.isnan(right)
    left = left[valid]
    right = right[valid]
    min_len = min(len(left), len(right))

    if min_len == 0:
        return {
            "pairs": 0,
            "p_value": np.nan,
            "rank_biserial": np.nan,
            "left_minus_right": np.nan,
            "right_minus_left": np.nan,
            "left_win_rate": np.nan,
        }

    left = left[:min_len]
    right = right[:min_len]
    try:
        _, p_value = wilcoxon(left, right, zero_method="wilcox")
    except Exception:
        p_value = np.nan

    return {
        "pairs": int(min_len),
        "p_value": p_value,
        "rank_biserial": _rank_biserial_from_paired_errors(left, right),
        "left_minus_right": float(np.mean(left - right)),
        "right_minus_left": float(np.mean(right - left)),
        "left_win_rate": float(np.mean(left < right)),
    }


def _rank_biserial_from_paired_errors(best_errors, challenger_errors):
    best = np.asarray(best_errors, dtype=float)
    challenger = np.asarray(challenger_errors, dtype=float)
    valid = ~np.isnan(best) & ~np.isnan(challenger)
    if valid.sum() == 0:
        return np.nan

    diffs = challenger[valid] - best[valid]
    diffs = diffs[diffs != 0]
    if diffs.size == 0:
        return 0.0

    abs_diffs = np.abs(diffs)
    order = np.argsort(abs_diffs)
    ranks = np.empty_like(abs_diffs, dtype=float)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and abs_diffs[order[j + 1]] == abs_diffs[order[i]]:
            j += 1
        avg_rank = (i + j + 2) / 2.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_rank
        i = j + 1

    pos = ranks[diffs > 0].sum()
    neg = ranks[diffs < 0].sum()
    total = pos + neg
    if total == 0:
        return 0.0
    return float((pos - neg) / total)


def _get_git_commit():
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
        return proc.stdout.strip()
    except Exception:
        return None


def _block_mae(actual, predicted):
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    valid = ~np.isnan(actual) & ~np.isnan(predicted)
    if valid.sum() == 0:
        return np.nan
    return float(np.mean(np.abs(actual[valid] - predicted[valid])))


# ---------------------------------------------------------------------------
# 4. Base primitives (same as Project 1)
# ---------------------------------------------------------------------------

def _linear(s):
    return s.interpolate(method="linear", limit_direction="both")

def _rolling_mean(s, window=12):
    return s.fillna(s.rolling(window=window, min_periods=1, center=True).mean())

def _historical_mean(s):
    tmp  = pd.DataFrame({"val": s.values, "hour": s.index.hour,
                         "dow": s.index.dayofweek}, index=s.index)
    hdow = tmp.groupby(["dow", "hour"])["val"].mean()
    tmp["val"] = tmp.apply(
        lambda r: hdow.get((r["dow"], r["hour"]), np.nan) if pd.isna(r["val"]) else r["val"],
        axis=1)
    return tmp["val"]


def _build_observed_history_features(vals, history_window=12):
    """Return the previous observed value and rolling observed mean per row."""
    observed_mask = ~np.isnan(vals)
    lag1 = np.full(vals.shape, np.nan, dtype=float)
    lag_mean = np.full(vals.shape, np.nan, dtype=float)
    if not observed_mask.any():
        return lag1, lag_mean

    observed_values = vals[observed_mask]
    prefix = np.cumsum(observed_values, dtype=float)
    obs_index = np.arange(observed_values.size)
    window_start = np.maximum(0, obs_index - history_window + 1)
    window_sum = prefix.copy()
    nonzero_start = window_start > 0
    window_sum[nonzero_start] -= prefix[window_start[nonzero_start] - 1]
    window_size = obs_index - window_start + 1
    rolling_mean = window_sum / window_size

    observed_count = np.cumsum(observed_mask, dtype=int)
    prev_observed_index = np.where(observed_mask, observed_count - 2, observed_count - 1)
    valid = prev_observed_index >= 0
    lag1[valid] = observed_values[prev_observed_index[valid]]
    lag_mean[valid] = rolling_mean[prev_observed_index[valid]]
    return lag1, lag_mean


def _knn(s, n_neighbors=5):
    vals = s.to_numpy(dtype=float, copy=True)
    observed_mask = ~np.isnan(vals)
    lag1, lag_mean = _build_observed_history_features(vals)

    hour = s.index.hour.to_numpy(dtype=float)
    day_of_week = s.index.dayofweek.to_numpy(dtype=float)
    time_features = np.column_stack([
        np.sin(2 * np.pi * hour / 24.0),
        np.cos(2 * np.pi * hour / 24.0),
        np.sin(2 * np.pi * day_of_week / 7.0),
        np.cos(2 * np.pi * day_of_week / 7.0),
    ])
    all_features = np.column_stack([time_features, lag1, lag_mean])

    train_mask = observed_mask & ~np.isnan(lag1)
    test_with_lag_mask = ~observed_mask & ~np.isnan(lag1)
    test_without_lag_mask = ~observed_mask & np.isnan(lag1)
    result = vals.copy()

    if train_mask.any() and test_with_lag_mask.any():
        knn = KNeighborsRegressor(n_neighbors=min(n_neighbors, int(train_mask.sum())))
        knn.fit(all_features[train_mask], vals[train_mask])
        result[test_with_lag_mask] = knn.predict(all_features[test_with_lag_mask])

    if test_without_lag_mask.any() and observed_mask.any():
        knn_time = KNeighborsRegressor(n_neighbors=min(n_neighbors, int(observed_mask.sum())))
        knn_time.fit(time_features[observed_mask], vals[observed_mask])
        result[test_without_lag_mask] = knn_time.predict(time_features[test_without_lag_mask])

    return pd.Series(result, index=s.index)

def _stl(s, trend_window=288, seasonal_period=288):
    tmp = pd.DataFrame({"val": s.values, "hour": s.index.hour,
                        "dow": s.index.dayofweek}, index=s.index)
    if seasonal_period == 288:
        seasonal = tmp.groupby(["dow", "hour"])["val"].transform("mean")
    else:
        tmp["week_slot"] = tmp["dow"] * 24 + tmp["hour"]
        seasonal = tmp.groupby("week_slot")["val"].transform("mean")
    trend  = (s - seasonal).interpolate(method="linear").rolling(
                 window=trend_window, center=True, min_periods=1).mean()
    result = s.copy()
    missing = result.isna()
    result[missing] = (trend + seasonal)[missing]
    return result

def _stl_decompose(s, trend_window=288, seasonal_period=288):
    """Return (trend, seasonal) Series for use in CB methods."""
    tmp = pd.DataFrame({"val": s.values, "hour": s.index.hour,
                        "dow": s.index.dayofweek}, index=s.index)
    if seasonal_period == 288:
        seasonal = tmp.groupby(["dow", "hour"])["val"].transform("mean")
    else:
        tmp["week_slot"] = tmp["dow"] * 24 + tmp["hour"]
        seasonal = tmp.groupby("week_slot")["val"].transform("mean")
    trend = (s - seasonal).interpolate(method="linear").rolling(
                window=trend_window, center=True, min_periods=1).mean()
    return trend, pd.Series(seasonal.values, index=s.index)

def _stl_seasonal_only(s, seasonal_period=288):
    tmp = pd.DataFrame({"val": s.values, "hour": s.index.hour,
                        "dow": s.index.dayofweek}, index=s.index)
    if seasonal_period == 288:
        seasonal = tmp.groupby(["dow", "hour"])["val"].transform("mean")
    else:
        tmp["week_slot"] = tmp["dow"] * 24 + tmp["hour"]
        seasonal = tmp.groupby("week_slot")["val"].transform("mean")
    return pd.Series(seasonal.values, index=s.index)

def _ewma(s, span=24):
    fwd    = s.fillna(s.ewm(span=span, ignore_na=True).mean())
    bwd    = s[::-1].fillna(s[::-1].ewm(span=span, ignore_na=True).mean())[::-1]
    result = s.copy()
    missing = result.isna()
    result[missing] = (fwd[missing] + bwd[missing]) / 2
    return result

def _seasonal_naive(s, period=288):
    arr = s.to_numpy(dtype=float, copy=True)
    n = len(arr)
    missing_positions = np.flatnonzero(np.isnan(arr))
    lags = (period, period * 2, period * 7)

    for i in missing_positions:
        for lag in lags:
            prev_idx = i - lag
            if prev_idx >= 0 and not np.isnan(arr[prev_idx]):
                arr[i] = arr[prev_idx]
                break

            next_idx = i + lag
            if next_idx < n and not np.isnan(arr[next_idx]):
                arr[i] = arr[next_idx]
                break

    result = pd.Series(arr, index=s.index)
    if result.isna().sum() > 0:
        result = _stl(result, trend_window=576, seasonal_period=2016)
    if result.isna().sum() > 0:
        result = result.interpolate(method="linear", limit_direction="both")
    return result

def _svd(s, n_components=3):
    n   = len(s)
    ipd = 288
    pad = (ipd - n % ipd) % ipd
    arr = np.append(s.values.astype(float), [np.nan] * pad)
    mat = arr.reshape(-1, ipd)
    mf  = mat.copy()
    col_means = np.nanmean(mat, axis=0)
    for c in range(ipd):
        mf[np.isnan(mf[:, c]), c] = col_means[c]
    k   = min(n_components, min(mf.shape) - 1)
    svd_model = TruncatedSVD(n_components=k, random_state=42)
    lr  = svd_model.inverse_transform(svd_model.fit_transform(mf))
    ra  = mat.copy()
    ra[np.isnan(ra)] = lr[np.isnan(ra)]
    return pd.Series(ra.flatten()[:n], index=s.index)

def _safe_fill(s):
    if s.isna().sum() > 0:
        s = s.interpolate(method="linear", limit_direction="both").bfill().ffill()
    return s


def _finalize_applied_prediction(s):
    """Finalize full-dataset predictions for plotting/export in a non-negative traffic domain."""
    return _safe_fill(s).clip(lower=0.0)


def _merge_missing_values(original, candidate):
    """Fill only missing positions, then apply the shared safety backfill."""
    merged = original.copy()
    missing = original.isna()
    merged[missing] = candidate[missing]
    return _safe_fill(merged)


def _combine_predictions(original, predictions, weights):
    """Blend full-length predictions but write back only over the true gaps."""
    combined = _ensemble(predictions, weights)
    return _merge_missing_values(original, combined)


STL_KWARGS = {
    "Short":  {"trend_window": 288,  "seasonal_period": 288},
    "Medium": {"trend_window": 576,  "seasonal_period": 288},
    "Long":   {"trend_window": 576,  "seasonal_period": 2016},
}


def baseline_linear(s, gc="Medium"):
    return _linear(s)


def baseline_rolling_mean(s, gc="Medium"):
    return _rolling_mean(s)


def baseline_knn(s, gc="Medium"):
    return _knn(s)


def baseline_stl(s, gc="Medium"):
    return _stl(s, **STL_KWARGS[gc])


def baseline_ewma(s, gc="Medium"):
    return _ewma(s)


def baseline_seasonal_naive(s, gc="Medium"):
    return _seasonal_naive(s)


def baseline_svd(s, gc="Medium"):
    return _svd(s)


# ---------------------------------------------------------------------------
# 5. Hybrid implementations
# ---------------------------------------------------------------------------

# -- FAMILY 1: Component Blending -----------------------------------------

def hybrid_cb1_stl_trend_seasonal_naive(s, gc="Medium"):
    """CB-1: STL smooth trend + SeasonalNaive periodic pattern."""
    kwargs = STL_KWARGS[gc]
    trend, seasonal = _stl_decompose(s, **kwargs)
    trend_filled    = trend.interpolate(method="linear", limit_direction="both")
    missing         = s.isna()
    # SeasonalNaive on the seasonal component only
    seas_series     = seasonal.where(~missing, other=np.nan)
    seasonal_filled = _seasonal_naive(seas_series)
    return _merge_missing_values(s, trend_filled + seasonal_filled)


def hybrid_cb2_stl_trend_svd_residual(s, gc="Medium"):
    """CB-2: STL trend + SVD low-rank residual correction."""
    kwargs = STL_KWARGS[gc]
    trend, _     = _stl_decompose(s, **kwargs)
    trend_filled = trend.interpolate(method="linear", limit_direction="both")
    residual     = s - trend_filled          # NaN at gap positions
    residual_filled = _svd(residual)
    return _merge_missing_values(s, trend_filled + residual_filled)


def hybrid_cb3_linear_trend_stl_seasonal(s, gc="Medium"):
    """CB-3: Linear fill deseasonalised series + STL seasonal shape."""
    kwargs   = STL_KWARGS[gc]
    seasonal = _stl_seasonal_only(s, seasonal_period=kwargs["seasonal_period"])
    deseason = s - seasonal
    deseason_filled = deseason.interpolate(method="linear", limit_direction="both")
    return _merge_missing_values(s, deseason_filled + seasonal)


# -- FAMILY 2: Sequential Pipeline ----------------------------------------

def hybrid_sp1_linear_rolling_residual(s, gc="Medium"):
    """SP-1: Linear fill + Rolling Mean residual correction.

    [FIX C-9] The original implementation computed residual = s - filled_a,
    which is always zero at observed positions because linear interpolation
    exactly reproduces the known values. Rolling-mean of all-zeros gave zero
    correction, reducing SP-1 to plain linear interpolation.

    Fixed: residual is now the difference between observed values and a
    rolling-mean *prediction* built from a 12-period centred window of the
    original (gapped) series. This captures the local smoothing bias of a
    rolling mean vs. the true signal, giving a meaningful correction term.
    """
    filled_a = _linear(s.copy())

    # Rolling-mean prediction on the *observed* series (NaN at gap positions)
    rolling_pred = s.rolling(window=12, min_periods=1, center=True).mean()
    # Residual at observed positions = actual - rolling prediction
    residual = s - rolling_pred                     # NaN only at gap positions
    residual_filled = _rolling_mean(residual)       # fill gap residuals by rolling mean

    return _merge_missing_values(s, filled_a + residual_filled)


# -- FAMILY 3: Weighted Ensemble -------------------------------------------

def _ensemble(predictions, weights):
    weights = np.array(weights, dtype=float)
    weights = weights / weights.sum()
    stack   = np.vstack([p.values for p in predictions])
    out     = np.nansum(stack * weights[:, np.newaxis], axis=0)
    all_nan = np.all(np.isnan(stack), axis=0)
    out[all_nan] = np.nan
    return pd.Series(out, index=predictions[0].index)


def _finalize_local_ensemble(s, gc, candidate_fns):
    weights, _ = _fit_local_weights_from_holdout(s, gc, candidate_fns)
    predictions = [_safe_fill(fn(s.copy(), gc=gc)) for fn in candidate_fns]
    return _combine_predictions(s, predictions, weights)


def hybrid_we1_top2_inbound(s, gc="Medium"):
    """WE-1: SeasonalNaive + STL, R2-weighted (Inbound-tuned)."""
    kwargs = STL_KWARGS[gc]
    p1 = _safe_fill(_seasonal_naive(s.copy()))
    p2 = _safe_fill(_stl(s.copy(), **kwargs))
    # Weights from Project 1 Branch A Inbound R2 scores
    return _combine_predictions(s, [p1, p2], [0.84, 0.86])


def hybrid_we2_top2_outbound(s, gc="Medium"):
    """WE-2: SVD + STL, R2-weighted (Outbound-tuned)."""
    kwargs = STL_KWARGS[gc]
    p1 = _safe_fill(_svd(s.copy()))
    p2 = _safe_fill(_stl(s.copy(), **kwargs))
    # Weights from Project 1 Branch A Outbound R2 scores
    return _combine_predictions(s, [p1, p2], [0.68, 0.61])


def hybrid_we3_top3_universal(s, gc="Medium"):
    """WE-3: SeasonalNaive + STL + SVD, equal weights (universal)."""
    kwargs = STL_KWARGS[gc]
    p1 = _safe_fill(_seasonal_naive(s.copy()))
    p2 = _safe_fill(_stl(s.copy(), **kwargs))
    p3 = _safe_fill(_svd(s.copy()))
    return _combine_predictions(s, [p1, p2, p3], [1.0, 1.0, 1.0])


def hybrid_we4_gap_adaptive_ensemble(s, gc="Medium"):
    """
    WE-4: Gap-adaptive ensemble.
      Short  -> Linear + KNN     (both near-perfect on Short in P1)
      Medium -> STL + SeasNaive  (both win Medium class in P1)
      Long   -> SVD + SeasNaive  (complement on Long, cross-column)
    """
    kwargs = STL_KWARGS[gc]
    if gc == "Short":
        p1 = _safe_fill(_linear(s.copy()))
        p2 = _safe_fill(_knn(s.copy()))
    elif gc == "Medium":
        p1 = _safe_fill(_stl(s.copy(), **kwargs))
        p2 = _safe_fill(_seasonal_naive(s.copy()))
    else:
        p1 = _safe_fill(_svd(s.copy()))
        p2 = _safe_fill(_seasonal_naive(s.copy()))
    return _combine_predictions(s, [p1, p2], [1.0, 1.0])


def hybrid_we5_local_seasnaive_stl(s, gc="Medium"):
    """WE-5: Fold-local weighting calibrated on secondary held-out blocks."""
    return _finalize_local_ensemble(s, gc, [baseline_seasonal_naive, baseline_stl])


def hybrid_we6_local_svd_stl(s, gc="Medium"):
    """WE-6: Fold-local weighting calibrated on secondary held-out blocks."""
    return _finalize_local_ensemble(s, gc, [baseline_svd, baseline_stl])


# ---------------------------------------------------------------------------
# 6. Method registry
# ---------------------------------------------------------------------------

METHOD_REGISTRY = {
    # -- Baselines from Project 1 / single-method references --
    "BL-Linear": {
        "fn": baseline_linear,
        "gaps": None,
        "family": "Single Method Baseline",
        "desc": "Linear interpolation baseline",
        "is_hybrid": False,
        "provenance": "Project 1 style baseline",
    },
    "BL-RollingMean": {
        "fn": baseline_rolling_mean,
        "gaps": None,
        "family": "Single Method Baseline",
        "desc": "Centered rolling mean baseline",
        "is_hybrid": False,
        "provenance": "Project 1 style baseline",
    },
    "BL-KNN": {
        "fn": baseline_knn,
        "gaps": None,
        "family": "Single Method Baseline",
        "desc": "KNN temporal baseline",
        "is_hybrid": False,
        "provenance": "Project 1 style baseline",
    },
    "BL-STL": {
        "fn": baseline_stl,
        "gaps": None,
        "family": "Single Method Baseline",
        "desc": "STL structural baseline",
        "is_hybrid": False,
        "provenance": "Project 1 style baseline",
    },
    "BL-EWMA": {
        "fn": baseline_ewma,
        "gaps": None,
        "family": "Single Method Baseline",
        "desc": "EWMA smoothing baseline",
        "is_hybrid": False,
        "provenance": "Project 1 style baseline",
    },
    "BL-SeasNaive": {
        "fn": baseline_seasonal_naive,
        "gaps": None,
        "family": "Single Method Baseline",
        "desc": "Seasonal naive baseline",
        "is_hybrid": False,
        "provenance": "Project 1 style baseline",
    },
    "BL-SVD": {
        "fn": baseline_svd,
        "gaps": None,
        "family": "Single Method Baseline",
        "desc": "Low-rank SVD baseline",
        "is_hybrid": False,
        "provenance": "Project 1 style baseline",
    },
    # -- Family 1: Component Blending --
    "CB-1: STL-Trend + SeasNaive": {
        "fn":     hybrid_cb1_stl_trend_seasonal_naive,
        "gaps":   None,
        "family": "Component Blending",
        "desc":   "STL smooth trend + SeasonalNaive periodic pattern",
        "is_hybrid": True,
        "provenance": "Hybrid candidate",
    },
    "CB-2: STL-Trend + SVD-Residual": {
        "fn":     hybrid_cb2_stl_trend_svd_residual,
        "gaps":   None,
        "family": "Component Blending",
        "desc":   "STL trend + SVD low-rank residual correction",
        "is_hybrid": True,
        "provenance": "Hybrid candidate",
    },
    "CB-3: Linear-Trend + STL-Season": {
        "fn":     hybrid_cb3_linear_trend_stl_seasonal,
        "gaps":   None,
        "family": "Component Blending",
        "desc":   "Linear fill deseasonalised + STL seasonal shape",
        "is_hybrid": True,
        "provenance": "Hybrid candidate",
    },
    # -- Family 2: Sequential Pipeline --
    "SP-1: Linear + RollingMean Resid": {
        "fn":     hybrid_sp1_linear_rolling_residual,
        "gaps":   None,
        "family": "Sequential Pipeline",
        "desc":   "Linear fill + Rolling Mean residual correction",
        "is_hybrid": True,
        "provenance": "Hybrid candidate",
    },
    # -- Family 3: Weighted Ensemble --
    "WE-1: SeasNaive+STL (Inbound w)": {
        "fn":     hybrid_we1_top2_inbound,
        "gaps":   None,
        "family": "Weighted Ensemble",
        "desc":   "SeasonalNaive+STL transfer-prior weighted (Inbound-tuned)",
        "is_hybrid": True,
        "provenance": "Transfer prior from Branch A / Project 1",
    },
    "WE-2: SVD+STL (Outbound w)": {
        "fn":     hybrid_we2_top2_outbound,
        "gaps":   None,
        "family": "Weighted Ensemble",
        "desc":   "SVD+STL transfer-prior weighted (Outbound-tuned)",
        "is_hybrid": True,
        "provenance": "Transfer prior from Branch A / Project 1",
    },
    "WE-3: SeasNaive+STL+SVD (equal)": {
        "fn":     hybrid_we3_top3_universal,
        "gaps":   None,
        "family": "Weighted Ensemble",
        "desc":   "Top-3 equal-weight universal blend",
        "is_hybrid": True,
        "provenance": "Neutral hybrid baseline",
    },
    "WE-4: Gap-Adaptive Ensemble": {
        "fn":     hybrid_we4_gap_adaptive_ensemble,
        "gaps":   None,
        "family": "Weighted Ensemble",
        "desc":   "Short:Lin+KNN | Medium:STL+SN | Long:SVD+SN",
        "is_hybrid": True,
        "provenance": "Hybrid candidate",
    },
    "WE-5: Local SeasNaive+STL": {
        "fn": hybrid_we5_local_seasnaive_stl,
        "gaps": None,
        "family": "Weighted Ensemble",
        "desc": "Secondary-holdout calibrated local weighting for SeasNaive+STL",
        "is_hybrid": True,
        "provenance": "Fold-local holdout weighting",
    },
    "WE-6: Local SVD+STL": {
        "fn": hybrid_we6_local_svd_stl,
        "gaps": None,
        "family": "Weighted Ensemble",
        "desc": "Secondary-holdout calibrated local weighting for SVD+STL",
        "is_hybrid": True,
        "provenance": "Fold-local holdout weighting",
    },
}


# ---------------------------------------------------------------------------
# [FIX X-1, C-11] Evaluation loop -- wrapped in a function.
# NOTE ON WEIGHTING: The overall score is a point-count-weighted average
# across all gap classes. Long gaps (up to 576x8 = 4608 pts) dominate over
# Short (6x40 = 240 pts) and Medium (72x20 = 1440 pts). The "overall winner"
# therefore closely reflects Long-gap performance. Per-class tables give a
# more nuanced view across gap sizes.
# ---------------------------------------------------------------------------

def _generate_evaluation_runs(series):
    runs = []
    for run_idx in range(MC_RUNS):
        seed = BASE_SEED + run_idx
        rng = np.random.default_rng(seed)
        evaluation_sets = {}
        for gap_class, gap_size, n_gaps in GAP_SPECS:
            masked, positions, blocks = create_artificial_gaps(series.copy(), gap_size, n_gaps, rng)
            evaluation_sets[gap_class] = {
                "masked": masked,
                "positions": positions,
                "blocks": blocks,
                "gap_size": gap_size,
                "requested_gaps": n_gaps,
                "realized_gaps": len(blocks),
                "test_points": len(positions),
                "record_fields": {
                    "Gap_Size": gap_size,
                    "Gap_Size_Min": gap_size,
                    "Gap_Size_Median": gap_size,
                    "Gap_Size_Max": gap_size,
                    "Edge_Gaps": 0,
                    "Interior_Gaps": len(blocks),
                },
            }
        runs.append({"seed": seed, "evaluation_sets": evaluation_sets})
    return runs


def _generate_realistic_validation_runs(series):
    runs = []
    for run_idx in range(MC_RUNS):
        seed = BASE_SEED + run_idx
        rng = np.random.default_rng(seed)
        evaluation_sets = {}
        for gap_class, _, _ in GAP_SPECS:
            masked, positions, blocks, meta = create_realistic_gap_holdout(series.copy(), gap_class, rng)
            record_fields = meta.get("record_fields", {})
            evaluation_sets[gap_class] = {
                "masked": masked,
                "positions": positions,
                "blocks": blocks,
                "gap_size": record_fields.get("Gap_Size", np.nan),
                "requested_gaps": meta.get("requested_gaps", np.nan),
                "realized_gaps": meta.get("realized_gaps", 0),
                "test_points": meta.get("test_points", 0),
                "record_fields": record_fields,
            }
        runs.append({"seed": seed, "evaluation_sets": evaluation_sets})
    return runs


def _generate_extreme_validation_runs(series):
    runs = []
    for run_idx in range(MC_RUNS):
        seed = BASE_SEED + run_idx
        rng = np.random.default_rng(seed)
        masked, positions, blocks, meta = create_extreme_gap_holdout(series.copy(), rng)
        evaluation_sets = {
            "Extreme": {
                "masked": masked,
                "positions": positions,
                "blocks": blocks,
                "gap_size": meta.get("record_fields", {}).get("Gap_Size", np.nan),
                "requested_gaps": meta.get("requested_gaps", 1),
                "realized_gaps": meta.get("realized_gaps", 0),
                "test_points": meta.get("test_points", 0),
                "record_fields": meta.get("record_fields", {}),
            }
        }
        runs.append({"seed": seed, "evaluation_sets": evaluation_sets})
    return runs


def _validate_masking_uses_observed_only(series, runs, gap_specs, eval_col, protocol_label):
    for run in runs:
        for gap_class, _, _ in gap_specs:
            evaluation_set = run["evaluation_sets"].get(gap_class)
            if evaluation_set is None:
                continue
            positions = evaluation_set.get("positions", [])
            if positions and series.iloc[positions].isna().any():
                raise ValueError(
                    f"Artificial masking touched originally missing timestamps for "
                    f"{eval_col}/{gap_class} under '{protocol_label}'."
                )
    print(f"  [OK] Masking validation passed for {eval_col} -- observed timestamps only.")


def _summarise_per_class(per_class_records):
    df = pd.DataFrame(per_class_records)
    rows = []
    metrics = ["RMSE", "MAE", "MAPE", "sMAPE", "Std_Error", "R2"]
    for (gap_class, method), grp in df.groupby(["Gap_Class", "Method"], dropna=False):
        gap_size_fixed = _first_if_unique(grp["Gap_Size"])
        requested_fixed = _first_if_unique(grp["Requested_Gaps"])
        row = {
            "Protocol": grp["Protocol"].iloc[0],
            "Gap_Class": gap_class,
            "Method": method,
            "Family": grp["Family"].iloc[0],
            "Is_Hybrid": bool(grp["Is_Hybrid"].iloc[0]),
            "Provenance": grp["Provenance"].iloc[0],
            "Runs": int(grp["Seed"].nunique()),
            "Test_Points": int(grp["Test_Points"].sum()),
            "Gap_Size": int(gap_size_fixed) if pd.notna(gap_size_fixed) else np.nan,
            "Gap_Size_Min": float(grp["Gap_Size_Min"].min()) if "Gap_Size_Min" in grp.columns and grp["Gap_Size_Min"].notna().any() else np.nan,
            "Gap_Size_Median": float(grp["Gap_Size_Median"].median()) if "Gap_Size_Median" in grp.columns and grp["Gap_Size_Median"].notna().any() else np.nan,
            "Gap_Size_Max": float(grp["Gap_Size_Max"].max()) if "Gap_Size_Max" in grp.columns and grp["Gap_Size_Max"].notna().any() else np.nan,
            "Requested_Gaps_Per_Run": int(requested_fixed) if pd.notna(requested_fixed) else float(grp["Requested_Gaps"].mean()),
            "Requested_Gaps_Per_Run_Min": float(grp["Requested_Gaps"].min()) if grp["Requested_Gaps"].notna().any() else np.nan,
            "Requested_Gaps_Per_Run_Max": float(grp["Requested_Gaps"].max()) if grp["Requested_Gaps"].notna().any() else np.nan,
            "Realized_Gaps_Per_Run_Min": int(grp["Realized_Gaps"].min()),
            "Realized_Gaps_Per_Run_Max": int(grp["Realized_Gaps"].max()),
            "Test_Points_Per_Run_Min": int(grp["Test_Points"].min()),
            "Test_Points_Per_Run_Max": int(grp["Test_Points"].max()),
            "Edge_Gaps_Per_Run_Min": int(grp["Edge_Gaps"].min()) if "Edge_Gaps" in grp.columns else 0,
            "Edge_Gaps_Per_Run_Max": int(grp["Edge_Gaps"].max()) if "Edge_Gaps" in grp.columns else 0,
            "Interior_Gaps_Per_Run_Min": int(grp["Interior_Gaps"].min()) if "Interior_Gaps" in grp.columns else 0,
            "Interior_Gaps_Per_Run_Max": int(grp["Interior_Gaps"].max()) if "Interior_Gaps" in grp.columns else 0,
            "Coverage_Ratio": float(grp["Coverage_Ratio"].median()) if "Coverage_Ratio" in grp.columns and grp["Coverage_Ratio"].notna().any() else np.nan,
        }
        for metric in metrics:
            mean, std, ci95 = _metric_summary(grp[metric].tolist())
            row[metric] = mean
            if metric in {"RMSE", "sMAPE", "R2"}:
                row[f"{metric}_Std"] = std
                row[f"{metric}_CI95"] = ci95
        rows.append(row)
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    return out.sort_values(["Gap_Class", "RMSE", "Method"]).reset_index(drop=True)


def _summarise_overall(per_class_records):
    df = pd.DataFrame(per_class_records)
    rows = []
    metrics = ["RMSE", "MAE", "MAPE", "sMAPE", "Std_Error", "R2"]
    for method, grp in df.groupby("Method", dropna=False):
        run_rows = []
        for seed, run_grp in grp.groupby("Seed"):
            weights = run_grp["Test_Points"].astype(float).values
            total_w = weights.sum()
            if total_w == 0:
                continue
            run_summary = {"Seed": seed}
            for metric in metrics:
                vals = run_grp[metric].astype(float).values
                run_summary[metric] = np.average(vals, weights=weights)
            run_rows.append(run_summary)
        run_df = pd.DataFrame(run_rows)
        row = {
            "Protocol": grp["Protocol"].iloc[0],
            "Method": method,
            "Family": grp["Family"].iloc[0],
            "Is_Hybrid": bool(grp["Is_Hybrid"].iloc[0]),
            "Provenance": grp["Provenance"].iloc[0],
            "Runs": int(grp["Seed"].nunique()),
            "Test_Points": int(grp["Test_Points"].sum()),
        }
        for metric in metrics:
            mean, std, ci95 = _metric_summary(run_df.get(metric, pd.Series(dtype=float)).tolist())
            row[metric] = mean
            if metric in {"RMSE", "sMAPE", "R2"}:
                row[f"{metric}_Std"] = std
                row[f"{metric}_CI95"] = ci95
        rows.append(row)
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    return out.sort_values(["RMSE", "Method"]).reset_index(drop=True)


def _print_gap_run_summary(runs, gap_specs):
    for gap_class, _, _ in gap_specs:
        class_runs = [
            run["evaluation_sets"][gap_class]
            for run in runs
            if gap_class in run["evaluation_sets"]
        ]
        point_counts = [int(ev["test_points"]) for ev in class_runs]
        realized_gaps = [int(ev["realized_gaps"]) for ev in class_runs]
        if point_counts:
            print(
                f"  {gap_class:<6}: {min(point_counts):>5}-{max(point_counts):<5} test points/run  "
                f"({min(realized_gaps)}-{max(realized_gaps)} gaps)"
            )
        else:
            print(f"  {gap_class:<6}:     0 test points/run")


def _build_run_record(protocol_label, run_seed, gap_class, method_name, cfg, evaluation_set, metrics):
    record_fields = evaluation_set.get("record_fields", {})
    return {
        "Protocol": protocol_label,
        "Seed": run_seed,
        "Gap_Class": gap_class,
        "Method": method_name,
        "Family": cfg["family"],
        "Is_Hybrid": cfg["is_hybrid"],
        "Provenance": cfg["provenance"],
        "Gap_Size": evaluation_set["gap_size"],
        "Requested_Gaps": evaluation_set["requested_gaps"],
        "Realized_Gaps": evaluation_set["realized_gaps"],
        "Test_Points": len(evaluation_set["positions"]),
        "Gap_Size_Min": record_fields.get("Gap_Size_Min", evaluation_set["gap_size"]),
        "Gap_Size_Median": record_fields.get("Gap_Size_Median", evaluation_set["gap_size"]),
        "Gap_Size_Max": record_fields.get("Gap_Size_Max", evaluation_set["gap_size"]),
        "Edge_Gaps": record_fields.get("Edge_Gaps", 0),
        "Interior_Gaps": record_fields.get("Interior_Gaps", evaluation_set["realized_gaps"]),
        "Coverage_Ratio": record_fields.get("Coverage_Ratio", np.nan),
        **metrics,
    }


def _evaluate_method_gap_class(method_name, cfg, runs, ground_truth, gap_class, protocol_label):
    method_fn = cfg["fn"]
    method_gc = "Long" if gap_class == "Extreme" else gap_class
    records = []
    block_maes = []
    rmse_runs = []
    r2_runs = []

    for run in runs:
        evaluation_set = run["evaluation_sets"][gap_class]
        try:
            imputed = _safe_fill(method_fn(evaluation_set["masked"].copy(), gc=method_gc))
            actual = ground_truth.iloc[evaluation_set["positions"]].values
            predicted = imputed.iloc[evaluation_set["positions"]].values
            metrics = compute_metrics(actual, predicted)
            block_maes.extend(
                _block_mae(
                    ground_truth.iloc[start:end + 1].values,
                    imputed.iloc[start:end + 1].values,
                )
                for start, end in evaluation_set["blocks"]
            )
            records.append(
                _build_run_record(
                    protocol_label,
                    run["seed"],
                    gap_class,
                    method_name,
                    cfg,
                    evaluation_set,
                    metrics,
                )
            )
            rmse_runs.append(metrics["RMSE"])
            r2_runs.append(metrics["R2"])
        except Exception as exc:
            print(f"  ! {method_name} / {gap_class} / seed={run['seed']} failed: {exc}")

    return records, block_maes, rmse_runs, r2_runs


def _print_ranked_summary(eval_col, heading, summary_df):
    print(f"\n{'-'*120}")
    print(f"  {eval_col.upper()} -- {heading}")
    print(f"{'-'*120}")
    print(f"  {'Method':<38} {'Family':<24} {'RMSE':>8} {'CI95':>8} {'sMAPE':>9} {'R2':>8}  Rank")
    print(f"  {'-'*120}")
    for rank, (_, row) in enumerate(summary_df.sort_values("RMSE").iterrows(), start=1):
        marker = "BEST *" if rank == 1 else f"#{rank}"
        print(
            f"  {row['Method']:<38} {row['Family']:<24} {row['RMSE']:>8.3f} "
            f"{row['RMSE_CI95']:>8.3f} {row['sMAPE']:>9.2f} {row['R2']:>8.4f}  {marker}"
        )


def _run_evaluation(df, run_builder, protocol_label, gap_specs):
    overall_dfs = {}
    per_class_dfs = {}
    detailed_run_dfs = {}
    block_metric_store_by_col = {}

    for eval_col in EVAL_COLUMNS:
        print(f"\n{'='*72}")
        print(f"  EVALUATING COLUMN: {eval_col}  |  protocol: {protocol_label}")
        print(f"  Monte Carlo runs: {MC_RUNS}  |  base seed: {BASE_SEED}")
        print(f"{'='*72}")

        series = df[eval_col].copy()
        ground_truth = series.copy()
        runs = run_builder(series)
        _validate_masking_uses_observed_only(series, runs, gap_specs, eval_col, protocol_label)
        _print_gap_run_summary(runs, gap_specs)

        per_class_records = []
        block_metric_store = {
            gap_class: {method_name: [] for method_name in METHOD_REGISTRY}
            for gap_class, _, _ in gap_specs
        }
        current_family = None

        for method_name, cfg in METHOD_REGISTRY.items():
            method_fn = cfg["fn"]
            active_gaps = cfg["gaps"] or [gap for gap, _, _ in gap_specs]
            family = cfg["family"]

            if family != current_family:
                print(f"\n  -- {family} --")
                current_family = family

            for gap_class, _, _ in gap_specs:
                if gap_class not in active_gaps:
                    continue
                records, block_maes, rmse_runs, r2_runs = _evaluate_method_gap_class(
                    method_name,
                    cfg,
                    runs,
                    ground_truth,
                    gap_class,
                    protocol_label,
                )
                per_class_records.extend(records)
                block_metric_store[gap_class][method_name].extend(block_maes)
                rmse_mean, rmse_std, rmse_ci = _metric_summary(rmse_runs)
                r2_mean, _, _ = _metric_summary(r2_runs)
                print(f"    {method_name:<38} [{gap_class:<6}]  "
                      f"RMSE={rmse_mean:7.3f} +/- {rmse_ci:6.3f}  R2={r2_mean:6.4f}")

        per_class_df = _summarise_per_class(per_class_records)
        overall_df = _summarise_overall(per_class_records)
        detailed_run_dfs[eval_col] = pd.DataFrame(per_class_records)

        _print_ranked_summary(eval_col, "OVERALL -- Monte Carlo weighted averages", overall_df)

        best_hybrid_overall = _best_row_from_frame(overall_df, hybrid_only=True)
        best_baseline_overall = _best_row_from_frame(overall_df, hybrid_only=False)
        if best_hybrid_overall is not None:
            print(f"\n  Selected best hybrid ({eval_col}): {best_hybrid_overall['Method']}  "
                  f"[{best_hybrid_overall['Family']}]")
        if best_baseline_overall is not None:
            print(f"  Best baseline reference ({eval_col}): {best_baseline_overall['Method']}  "
                  f"[{best_baseline_overall['Family']}]")

        for gap_class, _, _ in gap_specs:
            sub = per_class_df[per_class_df["Gap_Class"] == gap_class].copy()
            _print_ranked_summary(
                eval_col,
                f"{gap_class.upper()} GAPS -- Monte Carlo summary",
                sub,
            )

        overall_dfs[eval_col] = overall_df
        per_class_dfs[eval_col] = per_class_df
        block_metric_store_by_col[eval_col] = block_metric_store

    return overall_dfs, per_class_dfs, detailed_run_dfs, block_metric_store_by_col


# ---------------------------------------------------------------------------
# 8. Statistical significance testing
# ---------------------------------------------------------------------------

def _run_significance(per_class_dfs, block_metric_store, protocol_label, gap_specs):
    print(f"\n\n{'='*72}")
    print(f"  STATISTICAL SIGNIFICANCE -- {protocol_label}")
    print("  Unit: paired gap-block MAE  |  alpha=0.05  |  hybrid-only comparisons")
    print(f"{'='*72}")

    significance_results = {}
    for eval_col in EVAL_COLUMNS:
        rows = []
        print(f"\n  [{eval_col}]")
        for gap_class, _, _ in gap_specs:
            ranked_hybrids = _ranked_methods_for_class(
                per_class_dfs[eval_col],
                gap_class,
                hybrid_only=True,
            )
            if ranked_hybrids.empty:
                continue
            best_method = ranked_hybrids.iloc[0]["Method"]
            col_block_store = block_metric_store[eval_col][gap_class]
            best_errors = np.asarray(col_block_store[best_method], dtype=float)
            print(f"    {gap_class:<6} selected hybrid: {best_method}")

            for method_name in ranked_hybrids["Method"]:
                challenger_errors = np.asarray(col_block_store[method_name], dtype=float)
                if method_name == best_method:
                    rows.append({
                        "Protocol": protocol_label,
                        "Gap_Class": gap_class,
                        "Best_Method": best_method,
                        "Method": method_name,
                        "Family": METHOD_REGISTRY[method_name]["family"],
                        "Paired_Unit": "Gap-block MAE",
                        "Pairs": int(len(best_errors)),
                        "P_Value": np.nan,
                        "Significant": False,
                        "Rank_Biserial": 0.0,
                        "Mean_Block_MAE_Delta": 0.0,
                        "Best_Block_Win_Rate": np.nan,
                        "Comparison_Set": "Hybrid-only",
                    })
                    continue

                stats = _paired_comparison_stats(best_errors, challenger_errors)

                rows.append({
                    "Protocol": protocol_label,
                    "Gap_Class": gap_class,
                    "Best_Method": best_method,
                    "Method": method_name,
                    "Family": METHOD_REGISTRY[method_name]["family"],
                    "Paired_Unit": "Gap-block MAE",
                    "Pairs": stats["pairs"],
                    "P_Value": stats["p_value"],
                    "Significant": bool(stats["p_value"] < 0.05) if not np.isnan(stats["p_value"]) else False,
                    "Rank_Biserial": stats["rank_biserial"],
                    "Mean_Block_MAE_Delta": stats["right_minus_left"],
                    "Best_Block_Win_Rate": stats["left_win_rate"],
                    "Comparison_Set": "Hybrid-only",
                })

        significance_results[eval_col] = pd.DataFrame(rows)
    return significance_results


def _run_hybrid_baseline_reference(per_class_dfs, block_metric_store, protocol_label, gap_specs):
    print(f"\n\n{'='*72}")
    print(f"  HYBRID VS BASELINE REFERENCE -- {protocol_label}")
    print("  Unit: paired gap-block MAE  |  selected best hybrid vs strongest baseline")
    print(f"{'='*72}")

    reference_results = {}
    for eval_col in EVAL_COLUMNS:
        rows = []
        print(f"\n  [{eval_col}]")
        for gap_class, _, _ in gap_specs:
            hybrid_row = _best_row_from_frame(
                _ranked_methods_for_class(per_class_dfs[eval_col], gap_class, hybrid_only=True)
            )
            baseline_row = _best_row_from_frame(
                _ranked_methods_for_class(per_class_dfs[eval_col], gap_class, hybrid_only=False)
            )
            if hybrid_row is None or baseline_row is None:
                continue

            hybrid_name = hybrid_row["Method"]
            baseline_name = baseline_row["Method"]
            hybrid_errors = np.asarray(block_metric_store[eval_col][gap_class][hybrid_name], dtype=float)
            baseline_errors = np.asarray(block_metric_store[eval_col][gap_class][baseline_name], dtype=float)
            stats = _paired_comparison_stats(hybrid_errors, baseline_errors)

            print(f"    {gap_class:<6} hybrid={hybrid_name}  |  baseline={baseline_name}")
            rows.append({
                "Protocol": protocol_label,
                "Gap_Class": gap_class,
                "Selected_Hybrid_Method": hybrid_name,
                "Selected_Hybrid_Family": hybrid_row["Family"],
                "Selected_Hybrid_RMSE": hybrid_row["RMSE"],
                "Best_Baseline_Method": baseline_name,
                "Best_Baseline_Family": baseline_row["Family"],
                "Best_Baseline_RMSE": baseline_row["RMSE"],
                "RMSE_Delta_Hybrid_minus_Baseline": hybrid_row["RMSE"] - baseline_row["RMSE"],
                "Paired_Unit": "Gap-block MAE",
                "Pairs": stats["pairs"],
                "P_Value": stats["p_value"],
                "Significant": bool(stats["p_value"] < 0.05) if not np.isnan(stats["p_value"]) else False,
                "Rank_Biserial": stats["rank_biserial"],
                "Mean_Block_MAE_Delta_Hybrid_minus_Baseline": stats["left_minus_right"],
                "Hybrid_Block_Win_Rate": stats["left_win_rate"],
            })

        reference_results[eval_col] = pd.DataFrame(rows)
    return reference_results


# ---------------------------------------------------------------------------
# 9. Apply best hybrid pipeline to full dataset
# ---------------------------------------------------------------------------

def get_gap_blocks(series):
    arr    = series.isna().values
    blocks = []
    i = 0
    while i < len(arr):
        if arr[i]:
            j = i
            while j < len(arr) and arr[j]:
                j += 1
            blocks.append((i, j - 1, j - i))
            i = j
        else:
            i += 1
    return blocks


def is_edge_gap(start_idx, end_idx, series_len):
    return start_idx == 0 or end_idx == series_len - 1


def _ranked_frame(frame, hybrid_only=None):
    if frame is None or frame.empty:
        return pd.DataFrame()

    ranked = frame.copy()
    if "RMSE" in ranked.columns:
        ranked = ranked[ranked["RMSE"].notna()]
    if "Is_Hybrid" in ranked.columns and hybrid_only is not None:
        ranked = ranked[ranked["Is_Hybrid"] == hybrid_only]
    if ranked.empty:
        return ranked
    sort_cols = [col for col in ["RMSE", "Method"] if col in ranked.columns]
    return ranked.sort_values(sort_cols).reset_index(drop=True)


def _best_row_from_frame(frame, hybrid_only=None):
    ranked = _ranked_frame(frame, hybrid_only=hybrid_only)
    if ranked.empty:
        return None
    return ranked.iloc[0]


def _best_fn_for(col, gc, per_class_dfs, hybrid_only=None):
    """Return the best-performing imputation function for a given column and gap class."""
    pc_df = per_class_dfs[col]
    best_name = _best_method_name_from_df(pc_df, gc, hybrid_only=hybrid_only)
    if best_name is None:
        filter_label = " hybrid" if hybrid_only is True else ""
        print(f"  [WARN] WARNING: No valid{filter_label} RMSE results for {col}/{gc} "
              f"-- falling back to {DEFAULT_HYBRID_FALLBACK}.")
        best_name = DEFAULT_HYBRID_FALLBACK
    return METHOD_REGISTRY[best_name]["fn"]


def _best_method_name_from_df(pc_df, gc, hybrid_only=None):
    best_row = _best_row_from_frame(
        _ranked_methods_for_class(pc_df, gc, hybrid_only=hybrid_only)
    )
    if best_row is None:
        return None
    return best_row["Method"]


def _ranked_methods_for_class(pc_df, gc, hybrid_only=None):
    if pc_df is None or pc_df.empty:
        return pd.DataFrame()
    sub = pc_df[pc_df["Gap_Class"] == gc].copy()
    return _ranked_frame(sub, hybrid_only=hybrid_only)


def _extreme_candidate_names(extreme_df, rmse_tolerance=EXTREME_REALISM_RMSE_TOLERANCE,
                             limit=EXTREME_REALISM_CANDIDATE_LIMIT):
    ranked = _ranked_methods_for_class(extreme_df, "Extreme")
    if ranked.empty:
        return []

    best_rmse = float(ranked.iloc[0]["RMSE"])
    max_rmse = best_rmse * (1 + rmse_tolerance) if best_rmse > 0 else best_rmse + rmse_tolerance
    within_tolerance = ranked[ranked["RMSE"] <= max_rmse]["Method"].tolist()
    if within_tolerance:
        return within_tolerance[:limit]
    return ranked["Method"].tolist()[:limit]


def _ranked_method_names_for_class(pc_df, gc, hybrid_only=None):
    ranked = _ranked_methods_for_class(pc_df, gc, hybrid_only=hybrid_only)
    if ranked.empty:
        return []
    return ranked["Method"].tolist()


def _max_gap_size_for_class(per_class_df, gap_class):
    if per_class_df is None or per_class_df.empty or "Gap_Size_Max" not in per_class_df.columns:
        return np.nan

    rows = per_class_df[
        (per_class_df["Gap_Class"] == gap_class)
        & per_class_df["Gap_Size_Max"].notna()
    ]
    if rows.empty:
        return np.nan
    return float(rows["Gap_Size_Max"].max())


def _build_selection_policy(per_class_dfs):
    selected = {}
    for col in EVAL_COLUMNS:
        pc_df = per_class_dfs.get(col, pd.DataFrame())
        selected_hybrids = []
        baseline_reference = []

        for gc, _, _ in GAP_SPECS:
            hybrid_gc = _ranked_methods_for_class(pc_df, gc, hybrid_only=True)
            if not hybrid_gc.empty:
                selected_hybrids.append(hybrid_gc.iloc[[0]].copy())

            baseline_gc = _ranked_methods_for_class(pc_df, gc, hybrid_only=False)
            if not baseline_gc.empty:
                baseline_reference.append(baseline_gc.iloc[[0]].copy())

        selected[col] = {
            "selected_hybrids": (
                pd.concat(selected_hybrids, ignore_index=True) if selected_hybrids else pd.DataFrame()
            ),
            "baseline_reference": (
                pd.concat(baseline_reference, ignore_index=True) if baseline_reference else pd.DataFrame()
            ),
            "all_methods": pc_df.copy(),
        }
    return selected


def _internal_extreme_blocks(blocks, long_validated_cap, series_len):
    if pd.isna(long_validated_cap):
        return []
    return [
        (start, end, size)
        for start, end, size in blocks
        if size > long_validated_cap and not is_edge_gap(start, end, series_len)
    ]


def _day_profile_metrics(series, blocks):
    if not isinstance(series.index, pd.DatetimeIndex) or not blocks:
        return {
            "daily_std_median": np.nan,
            "adj_day_diff_median": np.nan,
            "adj_day_corr_median": np.nan,
            "day_count": 0,
            "adjacent_pairs": 0,
        }

    min_points = max(1, int(POINTS_PER_DAY * DAY_PROFILE_MIN_COVERAGE_RATIO))
    daily_stds = []
    adjacent_diffs = []
    adjacent_corrs = []

    for start, end, _ in blocks:
        seg = pd.DataFrame({"value": series.iloc[start:end + 1].to_numpy(dtype=float)}, index=series.index[start:end + 1])
        seg = seg.dropna()
        if seg.empty:
            continue
        seg["day"] = seg.index.floor("D")

        day_vectors = []
        for _, group in seg.groupby("day", sort=True):
            values = group["value"].to_numpy(dtype=float)
            if values.size >= min_points:
                day_vectors.append(values)
                daily_stds.append(float(np.std(values)))

        for first, second in zip(day_vectors, day_vectors[1:]):
            n = min(len(first), len(second), POINTS_PER_DAY)
            if n < min_points:
                continue
            first_vals = first[:n]
            second_vals = second[:n]
            scale = max(float(np.std(first_vals)), float(np.std(second_vals)), EXTREME_REALISM_ZERO_STD_EPS)
            adjacent_diffs.append(float(np.mean(np.abs(first_vals - second_vals)) / scale))
            if np.std(first_vals) > EXTREME_REALISM_ZERO_STD_EPS and np.std(second_vals) > EXTREME_REALISM_ZERO_STD_EPS:
                adjacent_corrs.append(float(np.corrcoef(first_vals, second_vals)[0, 1]))

    return {
        "daily_std_median": float(np.median(daily_stds)) if daily_stds else np.nan,
        "adj_day_diff_median": float(np.median(adjacent_diffs)) if adjacent_diffs else np.nan,
        "adj_day_corr_median": float(np.median(adjacent_corrs)) if adjacent_corrs else np.nan,
        "day_count": len(daily_stds),
        "adjacent_pairs": len(adjacent_diffs),
    }


def _extreme_prediction_audit(predicted, extreme_blocks, observed_std, observed_profile=None):
    if not extreme_blocks:
        return {
            "block_count": 0,
            "median_std": np.nan,
            "min_std": np.nan,
            "variability_ratio": np.nan,
            "zero_var_blocks": 0,
            "daily_std_median": np.nan,
            "daily_std_ratio": np.nan,
            "adj_day_diff_median": np.nan,
            "adj_day_diff_ratio": np.nan,
            "adj_day_corr_median": np.nan,
            "acceptable": True,
            "reason": "No internal over-cap gaps in the branch dataset.",
        }

    segment_stds = []
    zero_var_blocks = 0
    for start, end, _ in extreme_blocks:
        segment = predicted.iloc[start:end + 1].to_numpy(dtype=float)
        segment = segment[~np.isnan(segment)]
        std = float(np.std(segment)) if segment.size else np.nan
        segment_stds.append(std)
        if np.isfinite(std) and std <= EXTREME_REALISM_ZERO_STD_EPS:
            zero_var_blocks += 1

    finite_stds = [std for std in segment_stds if np.isfinite(std)]
    median_std = float(np.median(finite_stds)) if finite_stds else np.nan
    min_std = float(np.min(finite_stds)) if finite_stds else np.nan
    if np.isfinite(observed_std) and observed_std > EXTREME_REALISM_ZERO_STD_EPS and np.isfinite(median_std):
        variability_ratio = float(median_std / observed_std)
    else:
        variability_ratio = np.nan

    observed_profile = observed_profile or {}
    daily_std_ratio = np.nan
    adj_day_diff_ratio = np.nan
    adj_day_corr_median = np.nan
    daily_std_median = np.nan
    adj_day_diff_median = np.nan
    if hasattr(predicted, "_extreme_observed_profile"):
        observed_profile = predicted._extreme_observed_profile
    predicted_profile = _day_profile_metrics(predicted, extreme_blocks)
    daily_std_median = predicted_profile["daily_std_median"]
    adj_day_diff_median = predicted_profile["adj_day_diff_median"]
    adj_day_corr_median = predicted_profile["adj_day_corr_median"]
    observed_daily_std = observed_profile.get("daily_std_median", np.nan)
    observed_adj_diff = observed_profile.get("adj_day_diff_median", np.nan)
    if np.isfinite(observed_daily_std) and observed_daily_std > EXTREME_REALISM_ZERO_STD_EPS and np.isfinite(daily_std_median):
        daily_std_ratio = float(daily_std_median / observed_daily_std)
    if np.isfinite(observed_adj_diff) and observed_adj_diff > EXTREME_REALISM_ZERO_STD_EPS and np.isfinite(adj_day_diff_median):
        adj_day_diff_ratio = float(adj_day_diff_median / observed_adj_diff)

    acceptable = (
        zero_var_blocks == 0
        and (
            not np.isfinite(variability_ratio)
            or variability_ratio >= EXTREME_REALISM_MIN_VARIABILITY_RATIO
        )
        and (
            not np.isfinite(daily_std_ratio)
            or daily_std_ratio >= EXTREME_REALISM_MIN_DAILY_STD_RATIO
        )
        and (
            not np.isfinite(adj_day_diff_ratio)
            or adj_day_diff_ratio >= EXTREME_REALISM_MIN_ADJ_DAY_DIFF_RATIO
        )
        and (
            not np.isfinite(adj_day_corr_median)
            or adj_day_corr_median <= EXTREME_REALISM_MAX_ADJ_DAY_CORR
        )
    )
    if zero_var_blocks > 0:
        reason = f"Rejected: {zero_var_blocks} over-cap block(s) became flat."
    elif np.isfinite(variability_ratio) and variability_ratio < EXTREME_REALISM_MIN_VARIABILITY_RATIO:
        reason = (
            "Rejected: median variability over over-cap blocks "
            f"({variability_ratio:.3f}x observed std) is too low."
        )
    elif np.isfinite(daily_std_ratio) and daily_std_ratio < EXTREME_REALISM_MIN_DAILY_STD_RATIO:
        reason = (
            "Rejected: median within-day variability over over-cap blocks "
            f"({daily_std_ratio:.3f}x observed daily std) is too low."
        )
    elif np.isfinite(adj_day_diff_ratio) and adj_day_diff_ratio < EXTREME_REALISM_MIN_ADJ_DAY_DIFF_RATIO:
        reason = (
            "Rejected: adjacent-day shape changes over over-cap blocks "
            f"({adj_day_diff_ratio:.3f}x observed day-to-day change) are too weak."
        )
    elif np.isfinite(adj_day_corr_median) and adj_day_corr_median > EXTREME_REALISM_MAX_ADJ_DAY_CORR:
        reason = (
            "Rejected: adjacent-day profiles over over-cap blocks are too repetitive "
            f"(median corr={adj_day_corr_median:.3f})."
        )
    else:
        reason = "Accepted: variability over over-cap blocks looks realistic."

    return {
        "block_count": len(extreme_blocks),
        "median_std": median_std,
        "min_std": min_std,
        "variability_ratio": variability_ratio,
        "zero_var_blocks": zero_var_blocks,
        "daily_std_median": daily_std_median,
        "daily_std_ratio": daily_std_ratio,
        "adj_day_diff_median": adj_day_diff_median,
        "adj_day_diff_ratio": adj_day_diff_ratio,
        "adj_day_corr_median": adj_day_corr_median,
        "acceptable": acceptable,
        "reason": reason,
    }


def _select_extreme_application_method(col, series, extreme_df, blocks, long_validated_cap):
    benchmark_method = _best_method_name_from_df(extreme_df, "Extreme")
    if benchmark_method is None:
        return None, None, {
            "reason": "No extreme benchmark winner available; using long-gap method.",
        }

    extreme_blocks = _internal_extreme_blocks(blocks, long_validated_cap, len(series))
    if not extreme_blocks:
        return benchmark_method, None, {
            "benchmark_method": benchmark_method,
            "selected_method": benchmark_method,
            "reason": "No internal over-cap gaps to override in the full dataset.",
            "block_count": 0,
        }

    observed_std = float(series.dropna().std()) if series.notna().sum() > 1 else np.nan
    observed_profile = _day_profile_metrics(series, _observed_blocks(series))
    primary_candidates = _extreme_candidate_names(extreme_df)
    ordered_candidates = []
    for method_name in [benchmark_method] + primary_candidates + _ranked_method_names_for_class(extreme_df, "Extreme"):
        if method_name and method_name not in ordered_candidates:
            ordered_candidates.append(method_name)
    primary_candidate_set = set([benchmark_method] + primary_candidates)

    benchmark_audit = None
    prediction_cache = {}
    for method_name in ordered_candidates:
        fn = METHOD_REGISTRY[method_name]["fn"]
        predicted = _finalize_applied_prediction(fn(series.copy(), gc="Long"))
        prediction_cache[method_name] = predicted
        audit = _extreme_prediction_audit(predicted, extreme_blocks, observed_std, observed_profile)
        if method_name == benchmark_method:
            benchmark_audit = audit
        if audit["acceptable"]:
            reason = audit["reason"]
            if method_name != benchmark_method and benchmark_audit is not None:
                reason = (
                    f"Override benchmark winner '{benchmark_method}' -> '{method_name}'. "
                    f"{benchmark_audit['reason']}"
                )
            if method_name not in primary_candidate_set:
                reason = "Expanded search beyond near-best RMSE shortlist. " + reason
            return method_name, predicted, {
                "benchmark_method": benchmark_method,
                "selected_method": method_name,
                "reason": reason,
                "block_count": audit["block_count"],
                "median_std": audit["median_std"],
                "min_std": audit["min_std"],
                "variability_ratio": audit["variability_ratio"],
                "zero_var_blocks": audit["zero_var_blocks"],
                "daily_std_median": audit["daily_std_median"],
                "daily_std_ratio": audit["daily_std_ratio"],
                "adj_day_diff_median": audit["adj_day_diff_median"],
                "adj_day_diff_ratio": audit["adj_day_diff_ratio"],
                "adj_day_corr_median": audit["adj_day_corr_median"],
            }

    benchmark_prediction = prediction_cache.get(benchmark_method)
    benchmark_audit = benchmark_audit or _extreme_prediction_audit(
        benchmark_prediction,
        extreme_blocks,
        observed_std,
        observed_profile,
    )
    return benchmark_method, benchmark_prediction, {
        "benchmark_method": benchmark_method,
        "selected_method": benchmark_method,
        "reason": "No acceptable alternative found; keeping benchmark winner. "
                  + benchmark_audit["reason"],
        "block_count": benchmark_audit["block_count"],
        "median_std": benchmark_audit["median_std"],
        "min_std": benchmark_audit["min_std"],
        "variability_ratio": benchmark_audit["variability_ratio"],
        "zero_var_blocks": benchmark_audit["zero_var_blocks"],
        "daily_std_median": benchmark_audit["daily_std_median"],
        "daily_std_ratio": benchmark_audit["daily_std_ratio"],
        "adj_day_diff_median": benchmark_audit["adj_day_diff_median"],
        "adj_day_diff_ratio": benchmark_audit["adj_day_diff_ratio"],
        "adj_day_corr_median": benchmark_audit["adj_day_corr_median"],
    }


def _application_gap_class_from_size(size):
    if size <= GAP_SIZE_BY_CLASS["Short"]:
        return "Short"
    if size <= GAP_SIZE_BY_CLASS["Medium"]:
        return "Medium"
    return "Long"


def _selection_policy_rows(selection_policy):
    rows = []
    for col, policy in selection_policy.items():
        selected_df = policy.get("selected_hybrids", pd.DataFrame())
        baseline_df = policy.get("baseline_reference", pd.DataFrame())
        for gc, _, _ in GAP_SPECS:
            hybrid_subset = selected_df[selected_df["Gap_Class"] == gc] if not selected_df.empty else pd.DataFrame()
            baseline_subset = baseline_df[baseline_df["Gap_Class"] == gc] if not baseline_df.empty else pd.DataFrame()
            hybrid_row = _best_row_from_frame(hybrid_subset)
            baseline_row = _best_row_from_frame(baseline_subset)
            selected_rmse = hybrid_row["RMSE"] if hybrid_row is not None else np.nan
            baseline_rmse = baseline_row["RMSE"] if baseline_row is not None else np.nan
            rows.append({
                "Column": col,
                "Gap_Class": gc,
                "Selected_Hybrid_Method": hybrid_row["Method"] if hybrid_row is not None else DEFAULT_HYBRID_FALLBACK,
                "Selected_Hybrid_Family": hybrid_row["Family"] if hybrid_row is not None else METHOD_REGISTRY[DEFAULT_HYBRID_FALLBACK]["family"],
                "Selected_Hybrid_RMSE": selected_rmse,
                "Selected_Hybrid_R2": hybrid_row["R2"] if hybrid_row is not None and "R2" in hybrid_row.index else np.nan,
                "Best_Baseline_Method": baseline_row["Method"] if baseline_row is not None else None,
                "Best_Baseline_RMSE": baseline_rmse,
                "RMSE_Delta_Hybrid_minus_Baseline": (
                    selected_rmse - baseline_rmse
                    if pd.notna(selected_rmse) and pd.notna(baseline_rmse) else np.nan
                ),
            })
    return pd.DataFrame(rows)


def _validate_selection_policy(selection_policy):
    for col in EVAL_COLUMNS:
        selected_df = selection_policy[col]["selected_hybrids"]
        for gc, _, _ in GAP_SPECS:
            if _best_method_name_from_df(selected_df, gc, hybrid_only=True) is None:
                raise ValueError(
                    f"No hybrid winner available for {col}/{gc}; cannot build the final policy."
                )
    print("  [OK] Selection coverage passed -- each column/gap class has a hybrid winner.")


def _validate_imputed_dataset(df_out):
    for col in EVAL_COLUMNS:
        remaining = int(df_out[col].isna().sum())
        if remaining != 0:
            raise ValueError(f"Final imputed dataset still contains {remaining} NaN value(s) in {col}.")
    print("  [OK] Final dataset validation passed -- no remaining NaN values in modeled columns.")


def _apply_best_pipeline(df, selection_policy, selection_label):
    print(f"\n\n{'='*72}")
    print(f"  APPLYING LOCKED BEST-METHOD PIPELINE TO FULL DATASET -- {ACTIVE_BRANCH}")
    print(f"  Selection protocol -> {selection_label}")
    print("  Application map -> Short <= 6 intervals | Medium 7-72 intervals | Long > 72 intervals")
    print(f"{'='*72}")

    df_out = df.copy()

    for col in ["Inbound", "Outbound"]:
        s = df_out[col].copy()
        col_policy = selection_policy[col]
        selected_df = col_policy["selected_hybrids"]
        baseline_df = col_policy["baseline_reference"]
        blocks = get_gap_blocks(s)
        class_counts = {
            gc: sum(1 for _, _, sz in blocks if _application_gap_class_from_size(sz) == gc)
            for gc, _, _ in GAP_SPECS
        }
        print(f"\n  {col}: {class_counts['Short']} short | {class_counts['Medium']} medium | {class_counts['Long']} long")

        filled_by_class = {}
        selected_names = {}
        for gc, _, _ in GAP_SPECS:
            method_name = _best_method_name_from_df(selected_df, gc, hybrid_only=True) or DEFAULT_HYBRID_FALLBACK
            baseline_name = _best_method_name_from_df(baseline_df, gc, hybrid_only=False)
            method_fn = METHOD_REGISTRY[method_name]["fn"]
            selected_names[gc] = method_name
            filled_by_class[gc] = _finalize_applied_prediction(method_fn(s.copy(), gc=gc))
            print(f"    {gc:<6} selected hybrid : {method_name}")
            if baseline_name:
                print(f"    {gc:<6} baseline ref    : {baseline_name}")

        s_work = s.copy()
        for start, end, sz in blocks:
            src = filled_by_class[_application_gap_class_from_size(sz)]
            s_work.iloc[start:end + 1] = src.iloc[start:end + 1]

        if s_work.isna().sum() > 0:
            print("  ! Residual NaN -> applying selected long-gap hybrid as safety fallback")
            long_fn = METHOD_REGISTRY[selected_names["Long"]]["fn"]
            s_work = _merge_missing_values(
                s_work,
                _finalize_applied_prediction(long_fn(s_work.copy(), gc="Long")),
            )
        if s_work.isna().sum() > 0:
            s_work = _finalize_applied_prediction(s_work)

        df_out[col] = s_work
        print(f"  -> Remaining NaN: {df_out[col].isna().sum()}")

        # [FIX C-14] Flat-run audit -- show ALL runs, not just top 5
        vals = df_out[col].values
        flat_runs = []
        i = 0
        while i < len(vals):
            j = i + 1
            while j < len(vals) and vals[j] == vals[i]:
                j += 1
            if j - i >= 12:
                flat_runs.append((j - i, vals[i]))
            i = j
        if flat_runs:
            flat_runs.sort(reverse=True)
            print(f"  ! Flat runs >=12 intervals ({len(flat_runs)} total):")
            for rlen, rval in flat_runs:
                print(f"      len={rlen} ({rlen*5/60:.1f}h) val={rval:.2f}")
        else:
            print(f"  OK No flat runs >=12 intervals")

    return df_out


# ---------------------------------------------------------------------------
# 10. Export evaluation CSVs
# ---------------------------------------------------------------------------

def _protocol_realized_rows(run_df):
    rows = []
    if run_df.empty:
        return rows
    for gap_class, grp in run_df.groupby("Gap_Class"):
        agg_map = {
            "Gap_Size": "median",
            "Gap_Size_Min": "min",
            "Gap_Size_Median": "median",
            "Gap_Size_Max": "max",
            "Requested_Gaps": "first",
            "Realized_Gaps": "first",
            "Test_Points": "first",
            "Edge_Gaps": "first",
            "Interior_Gaps": "first",
        }
        if "Coverage_Ratio" in grp.columns:
            agg_map["Coverage_Ratio"] = "median"
        per_seed = grp.groupby("Seed", as_index=False).agg(agg_map)
        gap_size_fixed = _first_if_unique(grp["Gap_Size"])
        rows.append({
            "gap_class": gap_class,
            "gap_size": int(gap_size_fixed) if pd.notna(gap_size_fixed) else None,
            "gap_size_min": float(per_seed["Gap_Size_Min"].min()) if per_seed["Gap_Size_Min"].notna().any() else None,
            "gap_size_median": float(per_seed["Gap_Size_Median"].median()) if per_seed["Gap_Size_Median"].notna().any() else None,
            "gap_size_max": float(per_seed["Gap_Size_Max"].max()) if per_seed["Gap_Size_Max"].notna().any() else None,
            "requested_gaps_per_run": sorted(float(v) for v in per_seed["Requested_Gaps"].dropna().unique().tolist()),
            "realized_gaps_per_run": sorted(int(v) for v in per_seed["Realized_Gaps"].dropna().unique().tolist()),
            "test_points_per_run": sorted(int(v) for v in per_seed["Test_Points"].dropna().unique().tolist()),
            "edge_gaps_per_run": sorted(int(v) for v in per_seed["Edge_Gaps"].dropna().unique().tolist()),
            "interior_gaps_per_run": sorted(int(v) for v in per_seed["Interior_Gaps"].dropna().unique().tolist()),
            "coverage_ratio": float(per_seed["Coverage_Ratio"].median()) if "Coverage_Ratio" in per_seed.columns and per_seed["Coverage_Ratio"].notna().any() else None,
            "seeds_evaluated": int(per_seed["Seed"].nunique()),
        })
    return rows


def _best_overall_rows(overall_dfs, hybrid_only=None):
    rows = {}
    for col, odf in overall_dfs.items():
        best = _best_row_from_frame(odf, hybrid_only=hybrid_only)
        if best is None:
            continue
        rows[col] = {
            "method": best["Method"],
            "family": best["Family"],
            "rmse": round(float(best["RMSE"]), 6),
            "rmse_ci95": round(float(best["RMSE_CI95"]), 6),
            "smape": round(float(best["sMAPE"]), 6),
            "r2": round(float(best["R2"]), 6),
        }
    return rows


def _build_run_metadata(
    df,
    controlled_overall_dfs,
    controlled_run_dfs,
    controlled_baseline_reference,
    selection_policy,
    selection_label,
):
    selected_policy_rows = _selection_policy_rows(selection_policy)
    metadata = {
        "branch": ACTIVE_BRANCH,
        "input_path": str(INPUT_PATH),
        "output_dir": str(OUTPUT_DIR),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": _get_git_commit(),
        "mc_runs": MC_RUNS,
        "base_seed": BASE_SEED,
        "rows": int(len(df)),
        "missing_pct": {
            col: round(float(df[col].isna().mean() * 100), 4)
            for col in EVAL_COLUMNS
        },
        "selection_policy": selection_label,
        "selection_thresholds": {},
        "gap_protocol": {
            "requested": [
                {"gap_class": gap_class, "gap_size": gap_size, "requested_gaps_per_run": n_gaps}
                for gap_class, gap_size, n_gaps in GAP_SPECS
            ],
            "realized": {},
        },
        "best_hybrid_overall": _best_overall_rows(controlled_overall_dfs, hybrid_only=True),
        "best_baseline_overall": _best_overall_rows(controlled_overall_dfs, hybrid_only=False),
        "application_gap_mapping": {
            "Short": {"max_gap_size": GAP_SIZE_BY_CLASS["Short"]},
            "Medium": {
                "min_gap_size": GAP_SIZE_BY_CLASS["Short"] + 1,
                "max_gap_size": GAP_SIZE_BY_CLASS["Medium"],
            },
            "Long": {"min_gap_size": GAP_SIZE_BY_CLASS["Medium"] + 1},
        },
        "selected_hybrid_policy": selected_policy_rows.to_dict(orient="records"),
        "hybrid_baseline_reference": {
            col: frame.to_dict(orient="records")
            for col, frame in controlled_baseline_reference.items()
        },
    }
    for col, run_df in controlled_run_dfs.items():
        metadata["gap_protocol"]["realized"][col] = _protocol_realized_rows(run_df)
    return metadata


def _write_protocol_results(protocol_label, file_map, overall_dfs, per_class_dfs, run_dfs, significance_dfs,
                            baseline_reference_dfs=None):
    for col, overall_df in overall_dfs.items():
        col_tag = col.lower()
        exports = [
            ("Overall", overall_df, file_map["overall"][col_tag]),
            ("PerClass", per_class_dfs[col], file_map["per_class"][col_tag]),
            ("PerRun", run_dfs[col], file_map["per_run"][col_tag]),
            ("Signif.", significance_dfs[col], file_map["significance"][col_tag]),
        ]
        if baseline_reference_dfs is not None and "baseline_reference" in file_map:
            exports.append(
                ("RefComp", baseline_reference_dfs[col], file_map["baseline_reference"][col_tag])
            )
        for artifact_label, frame, filename in exports:
            path = OUTPUT_DIR / filename
            frame.to_csv(path, index=False)
            print(f"  {protocol_label:<9} {artifact_label:<8} ({col}) -> {path}")


def _export_results(
    df,
    df_out,
    controlled_overall_dfs,
    controlled_per_class_dfs,
    controlled_run_dfs,
    controlled_significance,
    controlled_baseline_reference,
    selection_policy,
    selection_label,
):
    imputed_csv = OUTPUT_DIR / OUTPUT_FILE
    df_out.reset_index().to_csv(imputed_csv, index=False)
    print(f"\n  Imputed data -> {imputed_csv}")

    _write_protocol_results(
        "Hybrid",
        CONTROLLED_RESULTS,
        controlled_overall_dfs,
        controlled_per_class_dfs,
        controlled_run_dfs,
        controlled_significance,
        baseline_reference_dfs=controlled_baseline_reference,
    )

    policy_path = OUTPUT_DIR / SELECTED_POLICY_FILE
    _selection_policy_rows(selection_policy).to_csv(policy_path, index=False)
    print(f"  Policy matrix    -> {policy_path}")

    metadata = _build_run_metadata(
        df,
        controlled_overall_dfs,
        controlled_run_dfs,
        controlled_baseline_reference,
        selection_policy,
        selection_label,
    )
    metadata_path = OUTPUT_DIR / RUN_METADATA_FILE
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"  Metadata        -> {metadata_path}")


# ---------------------------------------------------------------------------
# [FIX X-1] main() guard -- ALL executable code now lives inside main().
# Previously sections 1, 7, 8, 9, 10 ran at module level, firing immediately
# on any import of this file. Now safely guarded: only
# `python C_hybridimputation.py` triggers execution.
# ---------------------------------------------------------------------------

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load data
    if not Path(INPUT_PATH).exists():
        raise FileNotFoundError(
            f"\n  X Cleaned CSV not found:\n    {INPUT_PATH}\n"
            f"  Please run B_DataCleaning.py first."
        )

    df = pd.read_csv(INPUT_PATH, parse_dates=["Date"])
    df = df.sort_values("Date").reset_index(drop=True).set_index("Date")

    print("=" * 72)
    print(f"  HYBRID IMPUTATION -- {ACTIVE_BRANCH}")
    print("  Families: Single Method Baseline | Component Blending | Sequential Pipeline | Weighted Ensemble")
    print("=" * 72)
    print(f"\n  Input file  : {INPUT_PATH}")
    print(f"  Output dir  : {OUTPUT_DIR}")
    print(f"  Total rows  : {len(df)}")
    print(f"  Date range  : {df.index.min()} -> {df.index.max()}")
    print(f"  Missing Inbound  : {df['Inbound'].isna().sum()} ({df['Inbound'].isna().mean()*100:.1f}%)")
    print(f"  Missing Outbound : {df['Outbound'].isna().sum()} ({df['Outbound'].isna().mean()*100:.1f}%)")

    MIN_ROWS = 576
    if len(df) < MIN_ROWS:
        raise ValueError(
            f"  X Dataset too small ({len(df)} rows). Need at least {MIN_ROWS} rows."
        )

    # 7. Evaluate all methods under the controlled fixed-gap benchmark
    controlled_overall, controlled_per_class, controlled_runs, controlled_errors = _run_evaluation(
        df,
        _generate_evaluation_runs,
        "Controlled fixed-gap Monte Carlo",
        GAP_SPECS,
    )

    # 8. Primary hybrid-only significance plus secondary hybrid-vs-baseline reference
    controlled_significance = _run_significance(
        controlled_per_class,
        controlled_errors,
        "Controlled fixed-gap Monte Carlo",
        GAP_SPECS,
    )
    controlled_baseline_reference = _run_hybrid_baseline_reference(
        controlled_per_class,
        controlled_errors,
        "Controlled fixed-gap Monte Carlo",
        GAP_SPECS,
    )

    # 9. Build and validate the final branch-level hybrid policy
    selection_policy = _build_selection_policy(controlled_per_class)
    _validate_selection_policy(selection_policy)
    selection_label = "Controlled fixed-gap best-hybrid policy by branch, direction, and gap class"
    df_out = _apply_best_pipeline(df, selection_policy, selection_label)
    _validate_imputed_dataset(df_out)

    # 10. Export results
    _export_results(
        df,
        df_out,
        controlled_overall,
        controlled_per_class,
        controlled_runs,
        controlled_significance,
        controlled_baseline_reference,
        selection_policy,
        selection_label,
    )

    print(f"\n  Hybrid Imputation complete -- {ACTIVE_BRANCH}")
    print(f"  Next step: run D_DataVisualization.py\n")


if __name__ == "__main__":
    main()
