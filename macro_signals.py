"""
macro_signals.py — Fetch and align macro signals with XOM bar timestamps.

Sources (all via yfinance — no extra API key needed):
  - WTI crude oil futures  (CL=F)
  - VIX volatility index   (^VIX)
  - US Dollar index        (DX-Y.NYB)
  - Natural gas futures    (NG=F)
  - XLE energy ETF         (XLE)

All signals are:
  1. Fetched hourly where available, daily as fallback
  2. Resampled to 1h and forward-filled
  3. Aligned to XOM bar index via merge_asof (no look-ahead)
  4. Normalised (pct_change or z-score)
"""

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import yfinance as yf
from loguru import logger

from config import (
    MACRO_TICKERS,
    HIST_YEARS,
    RAW_DIR,
    FEATURES_DIR,
    SYMBOL,
)

MACRO_RAW_PATH  = RAW_DIR / "macro_raw.parquet"
MACRO_FEAT_PATH = FEATURES_DIR / "macro_features.parquet"


# ── Download helpers ───────────────────────────────────────────────────────────

def _fetch_ticker_close(name: str, ticker: str, start_str: str) -> pd.Series:
    """
    Try hourly first, fall back to daily if hourly fails or returns empty.
    Returns a UTC-indexed Series of close prices, or None on total failure.
    """
    for interval in ["1h", "1d"]:
        try:
            raw = yf.download(
                ticker,
                start=start_str,
                interval=interval,
                auto_adjust=True,
                progress=False,
                multi_level_index=False,
            )

            if raw is None or raw.empty:
                continue

            # Flatten MultiIndex columns if still present
            if isinstance(raw.columns, pd.MultiIndex):
                raw.columns = [
                    "_".join([str(c) for c in col]).strip()
                    for col in raw.columns.values
                ]

            raw.columns = [c.lower() for c in raw.columns]

            close_col = next((c for c in raw.columns if "close" in c), None)
            if close_col is None:
                continue

            raw.index = pd.to_datetime(raw.index)
            if raw.index.tz is None:
                raw.index = raw.index.tz_localize("UTC")
            else:
                raw.index = raw.index.tz_convert("UTC")

            series = raw[close_col].dropna()
            if series.empty:
                continue

            logger.info(f"  {name} ({ticker}): {len(series):,} bars via {interval}")
            return series.rename(f"{name}_close")

        except Exception as e:
            logger.warning(f"  {name} ({ticker}) interval={interval} error: {e}")
            continue

    logger.warning(f"  Could not fetch {name} ({ticker}) — skipping.")
    return None


def fetch_macro_raw() -> pd.DataFrame:
    """
    Download close prices for each macro ticker.
    Returns a wide UTC-indexed hourly DataFrame.
    Falls back gracefully — if some tickers fail, continues with the rest.
    """
    if MACRO_RAW_PATH.exists():
        age = datetime.now() - datetime.fromtimestamp(MACRO_RAW_PATH.stat().st_mtime)
        if age < timedelta(hours=12):
            logger.info("Loading cached macro data.")
            return pd.read_parquet(MACRO_RAW_PATH)

    start_str = (
        datetime.now(timezone.utc) - timedelta(days=365 * HIST_YEARS + 30)
    ).strftime("%Y-%m-%d")

    all_series = []
    for name, ticker in MACRO_TICKERS.items():
        logger.info(f"  Fetching {name} ({ticker})...")
        s = _fetch_ticker_close(name, ticker, start_str)
        if s is not None:
            all_series.append(s)

    if not all_series:
        raise RuntimeError(
            "Could not fetch any macro data.\n"
            "Try: pip install --upgrade yfinance"
        )

    macro = pd.concat(all_series, axis=1).sort_index()
    macro = macro.resample("1h").last().ffill()

    macro.to_parquet(MACRO_RAW_PATH)
    logger.success(
        f"Macro raw data saved: {macro.shape}  "
        f"columns: {macro.columns.tolist()}"
    )
    return macro


# ── Feature computation ───────────────────────────────────────────────────────

def compute_macro_features(xom_index: pd.DatetimeIndex) -> pd.DataFrame:
    """
    Align macro signals to XOM hourly bar timestamps.
    Returns a DataFrame indexed identically to xom_index.
    """
    raw  = fetch_macro_raw()
    feat = pd.DataFrame(index=raw.index)

    for col in raw.columns:
        series = raw[col].ffill()
        name   = col.replace("_close", "")

        feat[f"{name}_ret_1h"]  = series.pct_change(1)
        feat[f"{name}_ret_24h"] = series.pct_change(24)

        mu  = series.rolling(168, min_periods=24).mean()
        std = series.rolling(168, min_periods=24).std()
        feat[f"{name}_zscore"] = (series - mu) / (std + 1e-8)
        feat[f"{name}_level"]  = series

    # OPEC shock flag — crude moves >2% in a single bar
    if "wti_crude_ret_1h" in feat.columns:
        feat["opec_shock_flag"] = (
            feat["wti_crude_ret_1h"].abs() > 0.02
        ).astype(float)

    # VIX regime: 0=calm(<18), 1=elevated(18-25), 2=fear(>25)
    if "vix_level" in feat.columns:
        feat["vix_regime"] = pd.cut(
            feat["vix_level"],
            bins=[-np.inf, 18, 25, np.inf],
            labels=[0, 1, 2],
        ).astype(float)

    # XLE vs WTI relative strength
    if "xle_etf_ret_1h" in feat.columns and "wti_crude_ret_1h" in feat.columns:
        feat["sector_rel_strength"] = (
            feat["xle_etf_ret_1h"] - feat["wti_crude_ret_1h"]
        )

    # Align to XOM bar index via merge_asof — no look-ahead
    feat_reset = feat.reset_index()
    # Handle both "index" and timestamp column names
    ts_col = feat_reset.columns[0]
    feat_reset = feat_reset.rename(columns={ts_col: "timestamp"})

    xom_df  = pd.DataFrame({"timestamp": xom_index})
    aligned = pd.merge_asof(
        xom_df.sort_values("timestamp"),
        feat_reset.sort_values("timestamp"),
        on="timestamp",
        direction="backward",
    )
    aligned = aligned.set_index("timestamp").sort_index()
    aligned.index = pd.to_datetime(aligned.index, utc=True)
    aligned = aligned.ffill()

    aligned.to_parquet(MACRO_FEAT_PATH)
    logger.success(f"Macro features saved: {aligned.shape}")
    return aligned


def load_macro_features() -> pd.DataFrame:
    if not MACRO_FEAT_PATH.exists():
        raise FileNotFoundError(
            f"No macro features at {MACRO_FEAT_PATH}. Run compute_macro_features() first."
        )
    return pd.read_parquet(MACRO_FEAT_PATH)
