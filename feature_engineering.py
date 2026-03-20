"""
feature_engineering.py — Compute all technical features from raw OHLCV bars.

Features produced:
  Price-derived:   log_return, rolling returns (1h/4h/8h/1d/2d/1w)
  Trend:           EMA_12, EMA_26, MACD line + signal + histogram
  Momentum:        RSI_14
  Volatility:      ATR_14, Bollinger %B, BB width, realised_vol_24h
  Volume:          volume_zscore, vwap_spread
  Regime:          hour_of_day, day_of_week, is_market_open (NYC hours)
  Targets:         fwd_return_4h, fwd_return_8h, fwd_return_24h (for training labels)
"""

import numpy as np
import pandas as pd
from loguru import logger

import ta  # technical analysis library

from config import (
    RSI_WINDOW,
    MACD_FAST, MACD_SLOW, MACD_SIGNAL,
    BB_WINDOW, BB_STD,
    ATR_WINDOW,
    RETURN_WINDOWS,
    VOL_ZSCORE_WINDOW,
    FEATURES_DIR,
    SYMBOL,
)

FEATURES_PATH = FEATURES_DIR / f"{SYMBOL}_features.parquet"


# ── Helpers ───────────────────────────────────────────────────────────────────

def _log_return(series: pd.Series) -> pd.Series:
    return np.log(series / series.shift(1))


def _rolling_return(close: pd.Series, window: int) -> pd.Series:
    return close.pct_change(window).rename(f"return_{window}h")


def _ewm_normalise(series: pd.Series, span: int = 168) -> pd.Series:
    """Z-score using exponentially weighted mean/std — more weight to recent."""
    mu  = series.ewm(span=span, min_periods=20).mean()
    std = series.ewm(span=span, min_periods=20).std()
    return (series - mu) / (std + 1e-8)


# ── Main feature builder ──────────────────────────────────────────────────────

def compute_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Takes raw OHLCV DataFrame (UTC-indexed hourly bars).
    Returns a DataFrame of all engineered features + forward-return labels.
    """
    logger.info(f"Computing features for {len(df):,} bars...")
    feat = pd.DataFrame(index=df.index)

    close  = df["close"]
    high   = df["high"]
    low    = df["low"]
    open_  = df["open"]
    volume = df["volume"]

    # ── 1. Log return ─────────────────────────────────────────────────────────
    feat["log_return"] = _log_return(close)

    # ── 2. Rolling returns ────────────────────────────────────────────────────
    for w in RETURN_WINDOWS:
        feat[f"return_{w}h"] = _rolling_return(close, w)

    # ── 3. EMA trend ──────────────────────────────────────────────────────────
    feat["ema_12"] = close.ewm(span=MACD_FAST,   adjust=False).mean()
    feat["ema_26"] = close.ewm(span=MACD_SLOW,   adjust=False).mean()
    feat["ema_spread"] = (feat["ema_12"] - feat["ema_26"]) / close   # normalised

    # ── 4. MACD ───────────────────────────────────────────────────────────────
    macd_ind        = ta.trend.MACD(close, MACD_FAST, MACD_SLOW, MACD_SIGNAL)
    feat["macd"]    = macd_ind.macd() / close
    feat["macd_sig"] = macd_ind.macd_signal() / close
    feat["macd_hist"] = macd_ind.macd_diff() / close

    # ── 5. RSI ────────────────────────────────────────────────────────────────
    feat["rsi"] = ta.momentum.RSIIndicator(close, RSI_WINDOW).rsi() / 100.0
    # Normalise: 0.5 = neutral, >0.5 = overbought territory
    feat["rsi_centered"] = feat["rsi"] - 0.5

    # ── 6. Bollinger Bands ────────────────────────────────────────────────────
    bb = ta.volatility.BollingerBands(close, BB_WINDOW, BB_STD)
    feat["bb_pct"]   = bb.bollinger_pband()          # %B: 0=lower band, 1=upper band
    feat["bb_width"] = bb.bollinger_wband() / close  # band width normalised by price

    # ── 7. ATR (Average True Range) ───────────────────────────────────────────
    atr = ta.volatility.AverageTrueRange(high, low, close, ATR_WINDOW)
    feat["atr"]       = atr.average_true_range()
    feat["atr_pct"]   = feat["atr"] / close          # ATR as % of price

    # ── 8. Realised volatility (rolling std of log returns) ───────────────────
    feat["realised_vol_24h"]  = feat["log_return"].rolling(24).std()
    feat["realised_vol_168h"] = feat["log_return"].rolling(168).std()

    # ── 9. Volume features ────────────────────────────────────────────────────
    vol_mean = volume.rolling(VOL_ZSCORE_WINDOW).mean()
    vol_std  = volume.rolling(VOL_ZSCORE_WINDOW).std()
    feat["volume_zscore"] = (volume - vol_mean) / (vol_std + 1)

    if "vwap" in df.columns:
        feat["vwap_spread"] = (close - df["vwap"]) / close   # price vs VWAP

    if "trade_count" in df.columns:
        feat["trade_count_zscore"] = _ewm_normalise(df["trade_count"])

    # ── 10. Candle body / wick features ───────────────────────────────────────
    body     = close - open_
    candle_range = high - low + 1e-8
    feat["body_pct"]       = body / candle_range      # +1 = full bull, -1 = full bear
    feat["upper_wick_pct"] = (high - close.clip(lower=open_)) / candle_range
    feat["lower_wick_pct"] = (close.clip(upper=open_) - low)  / candle_range

    # ── 11. Price position within daily range ─────────────────────────────────
    daily_high = high.resample("1D").transform("max")
    daily_low  = low.resample("1D").transform("min")
    feat["daily_range_pos"] = (close - daily_low) / (daily_high - daily_low + 1e-8)

    # ── 12. Calendar / regime features ───────────────────────────────────────
    ny_time = df.index.tz_convert("America/New_York")
    feat["hour_of_day"]  = ny_time.hour / 23.0           # normalised 0-1
    feat["day_of_week"]  = ny_time.dayofweek / 4.0       # Mon=0, Fri=1
    feat["is_open_hour"] = (
        ((ny_time.hour >= 9) & (ny_time.minute >= 30) & (ny_time.hour < 16))
    ).astype(float)
    # Power hours: first + last hour of session are highest volume
    feat["is_power_hour"] = (
        ((ny_time.hour == 9) | (ny_time.hour == 15))
    ).astype(float)

    # ── 13. Forward return labels (for training) ───────────────────────────────
    # We predict direction over 4h, 8h, and 24h horizons
    for h in [4, 8, 24]:
        fwd = close.shift(-h) / close - 1
        feat[f"label_fwd_{h}h"]     = fwd
        feat[f"label_dir_{h}h"]     = np.sign(fwd)   # -1/0/+1 for classification
        feat[f"label_up_{h}h"]      = (fwd > 0).astype(float)   # binary

    # ── 14. Sentiment placeholder (filled by Phase 2 FinBERT pipeline) ────────
    feat["sentiment_score"] = 0.0         # neutral until FinBERT is wired in
    feat["sentiment_volume"] = 0.0        # number of articles in window

    # ── Clean up ──────────────────────────────────────────────────────────────
    n_before = len(feat)
    # Drop the first ~200 bars where rolling indicators are still warming up
    feat = feat.iloc[200:]
    # Also drop the last 24 bars — no forward label available yet
    feat = feat.iloc[:-24]

    n_dropped = n_before - len(feat)
    logger.info(f"Dropped {n_dropped} warm-up/label rows. Final: {len(feat):,} rows.")

    feat.to_parquet(FEATURES_PATH)
    logger.success(f"Features saved to {FEATURES_PATH}")
    return feat


def load_features() -> pd.DataFrame:
    if not FEATURES_PATH.exists():
        raise FileNotFoundError(
            f"No features found at {FEATURES_PATH}. Run compute_features() first."
        )
    return pd.read_parquet(FEATURES_PATH)


def feature_summary(feat: pd.DataFrame) -> pd.DataFrame:
    """Print a quick summary of feature completeness and value ranges."""
    summary = pd.DataFrame({
        "dtype":    feat.dtypes,
        "null_pct": (feat.isnull().mean() * 100).round(2),
        "mean":     feat.mean().round(4),
        "std":      feat.std().round(4),
        "min":      feat.min().round(4),
        "max":      feat.max().round(4),
    })
    return summary
