"""
Data Cleaning Script
============================
Processes network traffic CSV files:
1. Discovers CSV files in input directory
2. Removes metadata rows
3. Converts bps to Mbps
4. Merges all files into single dataset
5. Reindexes to complete 5-minute intervals (00:00-23:55)
6. Preserves existing data (no overwriting)

Run order: Step 1 of 3
  A_project_config.py     <- shared settings
  B_DataCleaning.py       <- YOU ARE HERE
  C_hybridimputation.py
  D_DataVisualization.py
"""

import pandas as pd
import os
import sys
from pathlib import Path

from A_project_config import DATA_CLEANING, RESULTS_ROOT, RUN_LABEL, ACTIVE_BRANCH


# ---------------------------------------------------------------------------
# Configuration (all values come from project_config.py)
# ---------------------------------------------------------------------------

INPUT_DIR  = str(DATA_CLEANING["input_dir"])
OUTPUT_FILE = DATA_CLEANING["output_file"]
SKIP_FILES  = DATA_CLEANING["skip_files"]
OUTPUT_DIR  = RESULTS_ROOT / RUN_LABEL / "01_data_cleaning"
HEADER_MARKERS = {
    "Date,Inbound,Outbound",
    '"Date","Inbound","Outbound"',
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def discover_csv_files(input_dir):
    """Find all CSV files in the input directory and its immediate subdirectories.

    [FIX B-1 updated] Data CSVs live inside monthly subfolders (e.g. Branch A/APRIL/),
    so we search both the top level and one level of subdirectories.
    We do NOT go deeper than one level to avoid accidentally picking up
    previously-generated output CSVs stored in nested Results_Hybrid folders.
    """
    input_path = Path(input_dir)

    # Top-level CSVs
    top_level = list(input_path.glob("*.csv"))
    # One level deep -- immediate subdirectory CSVs (e.g. APRIL/, MAY/, ...)
    one_deep  = list(input_path.glob("*/*.csv"))

    all_files = sorted(set(top_level + one_deep))

    return [
        str(f) for f in all_files
        if f.name not in SKIP_FILES
        and f.name != OUTPUT_FILE
    ]


def load_and_clean_data(filepath):
    """Load CSV and strip metadata rows above the header."""
    with open(filepath, "r", encoding="utf-8") as f:
        lines = f.readlines()

    skiprows = 0
    for i, line in enumerate(lines):
        if line.strip() in HEADER_MARKERS:
            skiprows = i
            break

    df = pd.read_csv(filepath, skiprows=skiprows)
    df.columns = df.columns.str.strip().str.strip('"')

    for col in df.columns:
        if df[col].dtype == "object":
            df[col] = df[col].astype(str).str.strip().str.strip('"')

    df = df.dropna(how="all").dropna(subset=["Date"])
    print(f"  - Loaded {len(df)} rows from {os.path.basename(filepath)}")
    return df


def convert_bps_to_mbps(df):
    """Convert bps columns to Mbps and clip negative values."""
    df["Inbound"]  = (pd.to_numeric(df["Inbound"],  errors="coerce") / 1_000_000).round(2)
    df["Outbound"] = (pd.to_numeric(df["Outbound"], errors="coerce") / 1_000_000).round(2)

    # Clip negative values -- network traffic cannot be negative (sensor artefacts)
    neg_in  = (df["Inbound"]  < 0).sum()
    neg_out = (df["Outbound"] < 0).sum()
    if neg_in > 0 or neg_out > 0:
        print(f"    [WARN] Negative values clipped -> Inbound: {neg_in}, Outbound: {neg_out}")
        df["Inbound"]  = df["Inbound"].clip(lower=0)
        df["Outbound"] = df["Outbound"].clip(lower=0)

    return df


def parse_dates(df):
    """Parse Date column to datetime.

    [FIX B-3] The original fallback (pd.to_datetime with no format) was
    silent on failure. Now raises a clear ValueError with guidance.
    """
    for fmt in ["%m/%d/%Y %H:%M", "%m/%d/%Y %H:%M:%S",
                "%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M"]:
        try:
            df["Date"] = pd.to_datetime(df["Date"], format=fmt)
            return df
        except Exception:
            continue
    try:
        df["Date"] = pd.to_datetime(df["Date"], dayfirst=False)
        print("    [WARN] Date parsed using flexible fallback -- verify format is correct.")
        return df
    except Exception as e:
        raise ValueError(
            f"Unable to parse Date column with any known format. "
            f"First values: {df['Date'].head(3).tolist()}\n  Error: {e}"
        )


def reindex_to_5min_intervals(df):
    """Reindex to complete 5-minute intervals; gaps become NaN.

    [FIX B-4] Replaced the fragile pd.date_range(...)[:-1] pattern with an
    explicit end boundary so the last slot is always 23:55 on the final day,
    regardless of future edits.
    """
    print("\n  Reindexing to 5-minute intervals...")
    df = df.set_index("Date")
    if df.index.has_duplicates:
        df = df[~df.index.duplicated(keep="first")]

    start = df.index.min().normalize()                     # 00:00 of first day
    end   = df.index.max().normalize() + pd.Timedelta(days=1) - pd.Timedelta(minutes=5)
    full_range = pd.date_range(start=start, end=end, freq="5min")

    original_count = df["Inbound"].notna().sum()
    df = df.reindex(full_range)
    df.index.name = "Date"
    df = df.reset_index()

    print(f"    - Original data points : {original_count}")
    print(f"    - Total time slots     : {len(df)}")
    print(f"    - Missing time slots   : {df['Inbound'].isna().sum()}")
    return df


def merge_datasets(dataframes):
    """Concatenate and de-duplicate multiple dataframes."""
    print("\n" + "=" * 50)
    print("Merging Datasets")
    print("=" * 50)

    if not dataframes:
        return pd.DataFrame(columns=["Date", "Inbound", "Outbound"])

    merged = pd.concat(dataframes, ignore_index=True).sort_values("Date").reset_index(drop=True)
    before = len(merged)
    merged = merged.drop_duplicates(subset=["Date"], keep="first")
    print(f"  - Total rows            : {len(merged)}")
    print(f"  - Date range            : {merged['Date'].min()} -> {merged['Date'].max()}")
    print(f"  - Duplicates removed    : {before - len(merged)}")
    return merged


def display_summary(df):
    """Print dataset statistics."""
    print("\n" + "=" * 50)
    print("Summary Statistics")
    print("=" * 50)
    print(f"  Total rows      : {len(df)}")
    print(f"  Date range      : {df['Date'].min()} -> {df['Date'].max()}")
    print(f"  Missing Inbound : {df['Inbound'].isna().sum()}")
    print(f"  Missing Outbound: {df['Outbound'].isna().sum()}")
    print(f"  Complete rows   : {df.dropna().shape[0]}")
    print(f"  Negative Inbound (after clip) : {(df['Inbound'] < 0).sum()}")
    print(f"  Negative Outbound (after clip): {(df['Outbound'] < 0).sum()}")
    if df["Inbound"].notna().any():
        print(f"  Inbound  (Mbps): min={df['Inbound'].min():.2f}  max={df['Inbound'].max():.2f}  mean={df['Inbound'].mean():.2f}")
    if df["Outbound"].notna().any():
        print(f"  Outbound (Mbps): min={df['Outbound'].min():.2f}  max={df['Outbound'].max():.2f}  mean={df['Outbound'].mean():.2f}")


def characterise_missing_data(df):
    """
    Analyse and report the missingness pattern after reindexing.
    Covers missing rate, gap size distribution, longest gap,
    and time-of-day concentration as a descriptive signal only.
    """
    print("\n" + "=" * 55)
    print("  Missing Data Characterisation")
    print("=" * 55)

    total = len(df)

    for col in ["Inbound", "Outbound"]:
        missing = df[col].isna().sum()
        rate    = missing / total * 100
        print(f"\n  [{col}]")
        print(f"    Total intervals  : {total}")
        print(f"    Missing intervals: {missing} ({rate:.2f}%)")
        print(f"    Present intervals: {total - missing} ({100 - rate:.2f}%)")

        if missing == 0:
            print(f"    No missing values -- gap analysis skipped.")
            continue

        # Gap block analysis
        is_nan   = df[col].isna().astype(int)
        gap_flag = (is_nan != is_nan.shift()).cumsum()
        gaps     = (
            df[col].isna()
            .groupby(gap_flag)
            .agg(["sum", "first"])
            .rename(columns={"sum": "size", "first": "is_gap"})
        )
        gaps = gaps[gaps["is_gap"]].copy()
        gaps["duration_hrs"] = gaps["size"] * 5 / 60

        n_gaps  = len(gaps)
        longest = gaps["size"].max()
        median  = gaps["size"].median()

        print(f"    Total gap blocks : {n_gaps}")
        print(f"    Longest gap      : {longest} intervals ({longest * 5 / 60:.1f} hrs)")
        print(f"    Median gap size  : {median:.0f} intervals ({median * 5 / 60:.1f} hrs)")

        # Gap size classification
        short_gaps  = (gaps["size"] <= 12).sum()
        medium_gaps = ((gaps["size"] > 12) & (gaps["size"] <= 288)).sum()
        long_gaps   = (gaps["size"] > 288).sum()
        print(f"    Short  (<=1 hr)   : {short_gaps} gaps")
        print(f"    Medium (1-24 hr) : {medium_gaps} gaps")
        print(f"    Long   (>24 hr)  : {long_gaps} gaps")

        # Time-of-day missingness pattern. This is descriptive rather than a
        # formal MCAR/MAR test, so we avoid over-claiming causal mechanism.
        df_tmp = df[["Date", col]].copy()
        df_tmp["hour"]    = df_tmp["Date"].dt.hour
        df_tmp["is_miss"] = df_tmp[col].isna().astype(int)
        hourly_miss = df_tmp.groupby("hour")["is_miss"].mean() * 100
        peak_hour   = hourly_miss.idxmax()
        peak_rate   = hourly_miss.max()
        min_rate    = hourly_miss.min()
        spread      = peak_rate - min_rate

        print(f"    Missingness by hour -- peak: {peak_hour:02d}:00 ({peak_rate:.1f}%), "
              f"min: {min_rate:.1f}%, spread: {spread:.1f}%")
        if spread > 10:
            print(f"    [WARN] Uneven hourly spread ({spread:.1f}%) suggests "
                  f"time-dependent missingness structure.")
        else:
            print(f"    [INFO] Hourly spread is fairly even ({spread:.1f}%), "
                  f"but this is not a formal MCAR test.")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=" * 55)
    print(f"  Network Data Cleaning -- {ACTIVE_BRANCH}")
    print("=" * 55)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / OUTPUT_FILE

    # [FIX B-6] Warn the user when an existing output will be overwritten,
    # so reruns are always visible rather than silent.
    if output_path.exists():
        print(f"\n  [WARN] Output already exists and will be overwritten:\n    {output_path}")

    if not os.path.exists(INPUT_DIR):
        print(f"Error: directory '{INPUT_DIR}' not found.")
        sys.exit(1)

    print(f"\n  Input  : {INPUT_DIR}")
    print(f"  Output : {output_path}")

    csv_files = discover_csv_files(INPUT_DIR)
    if not csv_files:
        print("Error: no CSV files found.")
        sys.exit(1)

    print(f"\n  Found {len(csv_files)} file(s):")
    for f in csv_files:
        print(f"    ? {os.path.basename(f)}")

    print("\n" + "=" * 55)
    print("  Processing Files")
    print("=" * 55)

    dfs, total_rows = [], 0
    for filepath in csv_files:
        try:
            print(f"\n  {os.path.basename(filepath)}:")
            df = load_and_clean_data(filepath)
            df = parse_dates(df)
            df = convert_bps_to_mbps(df)
            total_rows += len(df)
            dfs.append(df)
            print(f"    [OK] {len(df)} rows")
        except Exception as e:
            print(f"    [ERR] Error: {e}")

    if not dfs:
        print("Error: no files processed successfully.")
        sys.exit(1)

    print(f"\n  Total loaded: {total_rows} rows")

    merged = merge_datasets(dfs)
    merged = reindex_to_5min_intervals(merged)
    characterise_missing_data(merged)

    merged.to_csv(output_path, index=False)
    print(f"\n  [SAVED] Saved -> {output_path}")

    display_summary(merged)

    print("\n" + "=" * 55)
    print("  Data Cleaning Complete!")
    print("=" * 55)
    print(f"\n  --> Next step: run C_hybridimputation.py")


if __name__ == "__main__":
    main()
