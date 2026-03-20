"""
pipeline.py — Top-level orchestrator for the XOM data pipeline.

Usage:
    python pipeline.py --mode full      # full historical build
    python pipeline.py --mode update    # incremental update (run daily via cron)
    python pipeline.py --mode status    # print dataset stats only

The pipeline runs in this order:
    1. Alpaca historical / incremental bar fetch
    2. Technical feature engineering
    3. Macro signal fetch + alignment
    4. Merge into final dataset
    5. Train/val/test split + scaling report
"""

import argparse
import sys
from pathlib import Path

from loguru import logger

import yfinance_ingest    as ai
import feature_engineering as fe
import macro_signals       as ms
import data_store          as ds


def run_full_pipeline() -> None:
    """Build the complete dataset from scratch."""
    logger.info("=" * 55)
    logger.info("  XOM ML Pipeline — FULL BUILD")
    logger.info("=" * 55)

    # 1. Alpaca bars
    logger.info("[1/4] Fetching Alpaca historical bars...")
    bars = ai.fetch_historical()

    # 2. Technical features
    logger.info("[2/4] Computing technical features...")
    price_features = fe.compute_features(bars)

    # 3. Macro signals
    logger.info("[3/4] Fetching + aligning macro signals...")
    macro_features = ms.compute_macro_features(price_features.index)

    # 4. Merge
    logger.info("[4/4] Merging into final dataset...")
    dataset = ds.merge_all(price_features, macro_features)

    # 5. Summary + split
    ds.dataset_summary(dataset)
    train, val, test = ds.time_split(dataset)
    scaled_train, scaler, feat_cols = ds.fit_scaler(train)

    logger.success("Full pipeline complete.")
    return dataset


def run_update_pipeline() -> None:
    """Incremental update — fetch new bars and recompute features."""
    logger.info("=" * 55)
    logger.info("  XOM ML Pipeline — INCREMENTAL UPDATE")
    logger.info("=" * 55)

    bars           = ai.fetch_incremental()
    price_features = fe.compute_features(bars)
    macro_features = ms.compute_macro_features(price_features.index)
    dataset        = ds.merge_all(price_features, macro_features)

    ds.dataset_summary(dataset)
    logger.success("Incremental update complete.")
    return dataset


def run_status() -> None:
    """Print status of existing dataset without recomputing."""
    try:
        dataset = ds.load_dataset()
        ds.dataset_summary(dataset)
    except FileNotFoundError as e:
        logger.error(str(e))
        logger.info("Run: python pipeline.py --mode full")
        sys.exit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="XOM ML Data Pipeline")
    parser.add_argument(
        "--mode",
        choices=["full", "update", "status"],
        default="full",
        help="Pipeline mode: full=rebuild all, update=incremental, status=report only",
    )
    args = parser.parse_args()

    if args.mode == "full":
        run_full_pipeline()
    elif args.mode == "update":
        run_update_pipeline()
    elif args.mode == "status":
        run_status()
