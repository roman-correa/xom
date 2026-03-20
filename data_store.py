"""
data_store.py — Merge price features + macro features + sentiment into one
                training-ready dataset. Handles train/val/test splits.

Output schema (parquet):
  index:         UTC timestamp (hourly)
  price_*:       Technical indicators from feature_engineering.py
  macro_*:       Aligned macro signals from macro_signals.py
  sentiment_*:   FinBERT scores (zeros until Phase 2)
  label_fwd_*:   Forward return labels (4h, 8h, 24h)
"""

from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
from loguru import logger
from sklearn.preprocessing import RobustScaler

from config import FEATURES_DIR, SYMBOL

FINAL_DATASET_PATH = FEATURES_DIR / f"{SYMBOL}_dataset_final.parquet"
SCALER_META_PATH   = FEATURES_DIR / f"{SYMBOL}_scaler_meta.parquet"


# ── Merge ─────────────────────────────────────────────────────────────────────

def merge_all(
    price_features: pd.DataFrame,
    macro_features: pd.DataFrame,
) -> pd.DataFrame:
    """
    Join price and macro features on UTC timestamp index.
    Uses outer join then forward-fills to handle differing bar counts.
    """
    logger.info("Merging price + macro features...")

    # Prefix columns to avoid name collisions
    price = price_features.copy()
    macro = macro_features.copy()

    macro.columns = [
        c if c.startswith("macro_") else f"macro_{c}"
        for c in macro.columns
    ]

    merged = price.join(macro, how="left")
    merged = merged.ffill()

    # Drop any rows still missing after ffill (beginning of series)
    n_before = len(merged)
    merged = merged.dropna(subset=[c for c in merged.columns
                                    if not c.startswith("label_")])
    logger.info(f"Dropped {n_before - len(merged)} rows with NaN features.")

    merged.to_parquet(FINAL_DATASET_PATH)
    logger.success(f"Final dataset: {merged.shape} → {FINAL_DATASET_PATH}")
    return merged


# ── Train / Val / Test split ──────────────────────────────────────────────────

def time_split(
    df: pd.DataFrame,
    val_months: int = 6,
    test_months: int = 3,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Temporal split — never shuffle time series data.
    Returns (train, val, test) DataFrames.

    Default: last 3 months = test, prior 6 months = val, rest = train.
    """
    end        = df.index.max()
    test_start = end - pd.DateOffset(months=test_months)
    val_start  = test_start - pd.DateOffset(months=val_months)

    train = df[df.index < val_start]
    val   = df[(df.index >= val_start) & (df.index < test_start)]
    test  = df[df.index >= test_start]

    logger.info(
        f"Split → train: {len(train):,}  val: {len(val):,}  test: {len(test):,}"
    )
    logger.info(
        f"  Train: {train.index.min().date()} → {train.index.max().date()}"
    )
    logger.info(
        f"  Val:   {val.index.min().date()} → {val.index.max().date()}"
    )
    logger.info(
        f"  Test:  {test.index.min().date()} → {test.index.max().date()}"
    )

    return train, val, test


# ── Feature scaling ───────────────────────────────────────────────────────────

LABEL_COLS = [c for c in [] if c.startswith("label_")]
EXCLUDE_FROM_SCALING = [
    "hour_of_day", "day_of_week", "is_open_hour", "is_power_hour",
    "vix_regime", "opec_shock_flag",
    "label_fwd_4h", "label_fwd_8h", "label_fwd_24h",
    "label_dir_4h", "label_dir_8h", "label_dir_24h",
    "label_up_4h",  "label_up_8h",  "label_up_24h",
]


def fit_scaler(train: pd.DataFrame) -> Tuple[pd.DataFrame, RobustScaler, list]:
    """
    Fit RobustScaler on training data only.
    Returns (scaled_train, scaler, feature_cols).

    RobustScaler uses median/IQR — much less sensitive to fat-tailed
    price distributions than StandardScaler.
    """
    feature_cols = [
        c for c in train.columns
        if c not in EXCLUDE_FROM_SCALING
        and not c.startswith("label_")
        and train[c].dtype in [np.float32, np.float64]
    ]

    scaler = RobustScaler()
    scaled_vals = scaler.fit_transform(train[feature_cols])
    scaled_df   = train.copy()
    scaled_df[feature_cols] = scaled_vals

    # Save column list for inference-time alignment
    meta = pd.DataFrame({"feature_col": feature_cols})
    meta.to_parquet(SCALER_META_PATH)

    logger.info(f"Scaler fitted on {len(feature_cols)} feature columns.")
    return scaled_df, scaler, feature_cols


def apply_scaler(
    df: pd.DataFrame,
    scaler: RobustScaler,
    feature_cols: list,
) -> pd.DataFrame:
    """Apply a pre-fitted scaler to val/test or live inference data."""
    scaled_df = df.copy()
    # Only scale columns that exist in this df
    cols_present = [c for c in feature_cols if c in df.columns]
    scaled_df[cols_present] = scaler.transform(df[cols_present])
    return scaled_df


# ── Quick load ────────────────────────────────────────────────────────────────

def load_dataset() -> pd.DataFrame:
    if not FINAL_DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found at {FINAL_DATASET_PATH}. Run the pipeline first."
        )
    return pd.read_parquet(FINAL_DATASET_PATH)


def dataset_summary(df: pd.DataFrame) -> None:
    """Print key dataset statistics."""
    label_cols = [c for c in df.columns if c.startswith("label_")]
    feature_cols = [c for c in df.columns if not c.startswith("label_")]

    print(f"\n{'='*55}")
    print(f"  Dataset: {SYMBOL} — {len(df):,} hourly bars")
    print(f"  Date range: {df.index.min().date()} → {df.index.max().date()}")
    print(f"  Features: {len(feature_cols)}    Labels: {len(label_cols)}")
    print(f"{'='*55}")

    if "label_up_4h" in df.columns:
        up_rate = df["label_up_4h"].mean() * 100
        print(f"  4h up-rate:  {up_rate:.1f}%  (base rate for classifier)")
    if "label_fwd_4h" in df.columns:
        fwd = df["label_fwd_4h"]
        print(f"  4h fwd ret:  mean={fwd.mean()*100:.3f}%  std={fwd.std()*100:.3f}%")

    null_pct = df[feature_cols].isnull().mean()
    bad_cols = null_pct[null_pct > 0.01]
    if not bad_cols.empty:
        print(f"\n  WARNING — columns with >1% nulls:")
        for col, pct in bad_cols.items():
            print(f"    {col}: {pct*100:.1f}%")
    print(f"{'='*55}\n")
