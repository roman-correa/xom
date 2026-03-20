"""
yfinance_ingest.py — Fetch XOM historical bars via yfinance (no API key needed).

Drop-in replacement for alpaca_ingest.py.
Exposes the same three functions: fetch_historical(), fetch_incremental(), load_bars()
so the rest of the pipeline (feature_engineering, macro_signals, pipeline.py) works
without any other changes.

yfinance hourly data:
  - Available for the last ~730 days (2 years) at 1h resolution
  - Daily data available for 10+ years
  - Strategy: pull 2 years of hourly + fill older history with daily bars
    resampled to match, giving a full 5-year dataset.
"""

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import yfinance as yf
from loguru import logger

from config import SYMBOL, HIST_YEARS, RAW_DIR

RAW_BARS_PATH = RAW_DIR / f"{SYMBOL}_bars_1h.parquet"


# ── Internal helpers ──────────────────────────────────────────────────────────

def _download_hourly(symbol: str, period_days: int = 729) -> pd.DataFrame:
    """
    Download up to 729 days of 1h bars (yfinance hard limit).
    Returns UTC-indexed OHLCV DataFrame.
    """
    ticker = yf.Ticker(symbol)
    end    = datetime.now(timezone.utc)
    start  = end - timedelta(days=min(period_days, 729))

    raw = ticker.history(
        start=start.strftime("%Y-%m-%d"),
        end=end.strftime("%Y-%m-%d"),
        interval="1h",
        auto_adjust=True,
        prepost=False,
    )

    if raw.empty:
        raise RuntimeError(f"yfinance returned no hourly data for {symbol}.")

    df = _normalise(raw)
    logger.info(f"  Hourly bars: {len(df):,}  ({df.index.min().date()} → {df.index.max().date()})")
    return df


def _download_daily(symbol: str, years: int = 5) -> pd.DataFrame:
    """
    Download daily OHLCV and resample to hourly by forward-filling each day's
    open as the first bar and close as the last, with NaN for mid-session hours.
    Used to extend history beyond the 2-year hourly limit.
    """
    ticker = yf.Ticker(symbol)
    start  = (datetime.now(timezone.utc) - timedelta(days=365 * years)).strftime("%Y-%m-%d")

    raw = ticker.history(
        start=start,
        interval="1d",
        auto_adjust=True,
        prepost=False,
    )

    if raw.empty:
        raise RuntimeError(f"yfinance returned no daily data for {symbol}.")

    df = _normalise(raw)

    # Resample daily → hourly by reindexing to hourly frequency and forward-filling
    # This is an approximation for the older history — the model will weight
    # recent (true hourly) data more heavily via recency in training anyway.
    hourly_index = pd.date_range(
        start=df.index.min(),
        end=df.index.max(),
        freq="1h",
        tz="UTC",
    )
    df_hourly = df.reindex(hourly_index).ffill()

    # Mark these as synthetic so we can optionally filter them later
    df_hourly["is_synthetic"] = 1.0

    logger.info(f"  Daily→hourly (synthetic): {len(df_hourly):,} bars")
    return df_hourly


def _normalise(raw: pd.DataFrame) -> pd.DataFrame:
    """Standardise yfinance output to our canonical column names."""
    df = raw.copy()

    # yfinance column names vary slightly — normalise to lowercase
    df.columns = [c.lower().replace(" ", "_") for c in df.columns]

    rename = {
        "dividends": "dividends",
        "stock_splits": "stock_splits",
    }
    df = df.rename(columns=rename)

    # Keep only OHLCV + vwap if present
    keep = [c for c in ["open", "high", "low", "close", "volume"] if c in df.columns]
    df   = df[keep]

    # Ensure UTC timezone
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
    else:
        df.index = df.index.tz_convert("UTC")

    df.index.name = "timestamp"

    # Drop zero-volume / zero-price rows (market closed hours yfinance sometimes includes)
    df = df[(df["close"] > 0) & (df["volume"] > 0)]
    df = df[~df.index.duplicated(keep="last")]

    return df.sort_index()


def _merge_daily_and_hourly(daily_df: pd.DataFrame, hourly_df: pd.DataFrame) -> pd.DataFrame:
    """
    Combine older daily-resampled bars with recent true hourly bars.
    Hourly data takes precedence for any overlapping timestamps.
    """
    hourly_start = hourly_df.index.min()

    # Keep only the older daily rows (before hourly data begins)
    old_daily = daily_df[daily_df.index < hourly_start].copy()

    combined = pd.concat([old_daily, hourly_df])
    combined = combined[~combined.index.duplicated(keep="last")]
    combined = combined.sort_index()

    # Fill synthetic flag for real hourly rows
    if "is_synthetic" not in combined.columns:
        combined["is_synthetic"] = 0.0
    combined["is_synthetic"] = combined["is_synthetic"].fillna(0.0)

    return combined


# ── Public API (mirrors alpaca_ingest.py) ─────────────────────────────────────

def fetch_historical() -> pd.DataFrame:
    """
    Build a full 5-year hourly dataset for SYMBOL using yfinance.
    - Last 2 years: true 1h bars
    - Older history: daily bars resampled to hourly

    Saves to parquet and returns the DataFrame.
    Skips re-download if cached file is < 24h old.
    """
    if RAW_BARS_PATH.exists():
        age = datetime.now() - datetime.fromtimestamp(RAW_BARS_PATH.stat().st_mtime)
        if age < timedelta(hours=24):
            logger.info(f"Loading cached bars from {RAW_BARS_PATH}")
            return pd.read_parquet(RAW_BARS_PATH)

    logger.info(f"Fetching {HIST_YEARS}y of hourly bars for {SYMBOL} via yfinance...")

    hourly = _download_hourly(SYMBOL, period_days=729)
    daily  = _download_daily(SYMBOL, years=HIST_YEARS)
    df     = _merge_daily_and_hourly(daily, hourly)

    df.to_parquet(RAW_BARS_PATH)
    logger.success(f"Saved {len(df):,} bars → {RAW_BARS_PATH}")
    return df


def fetch_incremental() -> pd.DataFrame:
    """
    Fetch only bars newer than the last stored timestamp and append.
    Returns the updated full DataFrame.
    """
    if not RAW_BARS_PATH.exists():
        logger.info("No existing data — running full historical fetch.")
        return fetch_historical()

    existing = pd.read_parquet(RAW_BARS_PATH)
    last_ts  = existing.index.max()

    if datetime.now(timezone.utc) - last_ts < timedelta(hours=1):
        logger.info("Data is already up to date.")
        return existing

    logger.info(f"Fetching incremental bars since {last_ts.date()}...")

    # yfinance hourly only goes back 729 days — just re-pull last 7 days
    new_hourly = _download_hourly(SYMBOL, period_days=7)

    combined = pd.concat([existing, new_hourly])
    combined = combined[~combined.index.duplicated(keep="last")]
    combined = combined.sort_index()

    combined.to_parquet(RAW_BARS_PATH)
    n_new = len(combined) - len(existing)
    logger.success(f"Added {n_new} new bars. Total: {len(combined):,}")
    return combined


def load_bars() -> pd.DataFrame:
    """Load stored bars from parquet (no network call)."""
    if not RAW_BARS_PATH.exists():
        raise FileNotFoundError(
            f"No bar data at {RAW_BARS_PATH}. Run fetch_historical() first."
        )
    return pd.read_parquet(RAW_BARS_PATH)
