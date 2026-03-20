"""
config.py — Central configuration for the XOM ML pipeline.
Copy .env.example to .env and fill in your keys.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR   = Path(__file__).parent
DATA_DIR   = BASE_DIR / "data"
RAW_DIR    = DATA_DIR / "raw"
FEATURES_DIR = DATA_DIR / "features"

for d in [RAW_DIR, FEATURES_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ── Alpaca ─────────────────────────────────────────────────────────────────────
ALPACA_API_KEY    = os.getenv("ALPACA_API_KEY", "")
ALPACA_SECRET_KEY = os.getenv("ALPACA_SECRET_KEY", "")
ALPACA_BASE_URL   = os.getenv("ALPACA_BASE_URL", "https://paper-api.alpaca.markets")

# ── Target asset ──────────────────────────────────────────────────────────────
SYMBOL     = "XOM"
BAR_TIMEFRAME = "1Hour"          # Alpaca timeframe string
HIST_YEARS    = 5                # years of history to pull

# ── Feature engineering ───────────────────────────────────────────────────────
# RSI
RSI_WINDOW = 14

# MACD
MACD_FAST   = 12
MACD_SLOW   = 26
MACD_SIGNAL = 9

# Bollinger Bands
BB_WINDOW = 20
BB_STD    = 2.0

# ATR (Average True Range — volatility)
ATR_WINDOW = 14

# Rolling return windows (in bars, 1 bar = 1 hour)
RETURN_WINDOWS = [1, 4, 8, 24, 48, 168]   # 1h, 4h, 8h, 1d, 2d, 1w

# Volume z-score window
VOL_ZSCORE_WINDOW = 168   # 1 week of hours

# ── Macro signals ─────────────────────────────────────────────────────────────
# Fetched via yfinance (no API key required)
MACRO_TICKERS = {
    "wti_crude": "CL=F",     # WTI crude futures
    "vix":       "^VIX",     # CBOE Volatility Index
    "usd_index": "DX-Y.NYB", # Dollar index
    "nat_gas":   "NG=F",     # Natural gas futures
    "xle_etf":   "XLE",      # Energy sector ETF (XOM peer proxy)
}

# ── Sentiment placeholder (Phase 2 will fill this) ────────────────────────────
SENTIMENT_DEFAULT = 0.0   # neutral until FinBERT is live
