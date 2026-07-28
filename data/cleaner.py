"""
Data cleaning utilities for raw market data.

Handles missing values, duplicates, datetime conversion, and extracts
a clean close-price pivot table for downstream analytics.
"""

import logging
from typing import List, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def clean_prices(df: pd.DataFrame) -> pd.DataFrame:
    """Clean raw OHLCV DataFrame from yfinance.

    Operations performed:
        1. Ensure DatetimeIndex.
        2. Sort by date (ascending).
        3. Remove duplicate index entries.
        4. Forward-fill then back-fill small gaps.
        5. Drop rows that are still entirely NaN.

    Args:
        df: Raw DataFrame from :func:`data.downloader.download_prices`.

    Returns:
        Cleaned DataFrame with the same structure.
    """
    result = df.copy()

    # 1. Ensure DatetimeIndex
    if not isinstance(result.index, pd.DatetimeIndex):
        result.index = pd.to_datetime(result.index)
        logger.info("Converted index to DatetimeIndex.")

    # 2. Sort
    result.sort_index(inplace=True)

    # 3. Remove duplicate dates
    n_dupes = result.index.duplicated().sum()
    if n_dupes > 0:
        result = result[~result.index.duplicated(keep="last")]
        logger.info("Removed %d duplicate date entries.", n_dupes)

    # 4. Forward-fill then back-fill (handles weekends/holidays in
    #    multi-market data; limited to 5 consecutive gaps to avoid
    #    propagating stale prices over long outages).
    result = result.ffill(limit=5).bfill(limit=5)

    # 5. Drop rows that are still fully NaN
    before = len(result)
    result.dropna(how="all", inplace=True)
    dropped = before - len(result)
    if dropped > 0:
        logger.info("Dropped %d fully-NaN rows.", dropped)

    logger.info(
        "Cleaned data: %d rows × %d columns (%s → %s)",
        len(result),
        len(result.columns),
        result.index.min().strftime("%Y-%m-%d"),
        result.index.max().strftime("%Y-%m-%d"),
    )

    return result


def get_close_prices(
    df: pd.DataFrame,
    tickers: Optional[List[str]] = None,
) -> pd.DataFrame:
    """Extract adjusted close prices into a (Date × Ticker) pivot table.

    Args:
        df: Cleaned MultiIndex DataFrame from yfinance (columns are
            MultiIndex of (Price, Ticker)).
        tickers: Optional subset of tickers to include. If None, include
            all available tickers.

    Returns:
        DataFrame with DatetimeIndex and one column per ticker, values
        are adjusted close prices. Rows with any NaN are dropped to
        ensure all tickers share the same date range.
    """
    # Handle MultiIndex columns (multi-ticker download)
    if isinstance(df.columns, pd.MultiIndex):
        if "Close" in df.columns.get_level_values(0):
            close_df = df["Close"].copy()
        elif "Adj Close" in df.columns.get_level_values(0):
            close_df = df["Adj Close"].copy()
        else:
            raise KeyError(
                "DataFrame has MultiIndex columns but no 'Close' or "
                "'Adj Close' level. Available levels: "
                f"{df.columns.get_level_values(0).unique().tolist()}"
            )
    else:
        # Single-ticker DataFrame — just grab Close
        if "Close" in df.columns:
            close_df = df[["Close"]].copy()
        elif "Adj Close" in df.columns:
            close_df = df[["Adj Close"]].copy()
        else:
            raise KeyError(
                f"No 'Close' column found. Available: {df.columns.tolist()}"
            )

    # Subset tickers if requested
    if tickers is not None:
        available = [t for t in tickers if t in close_df.columns]
        missing = [t for t in tickers if t not in close_df.columns]
        if missing:
            logger.warning(
                "Tickers not found in data and will be skipped: %s", missing
            )
        close_df = close_df[available]

    # Drop rows where any ticker has NaN (ensures aligned date range)
    before = len(close_df)
    close_df.dropna(inplace=True)
    dropped = before - len(close_df)
    if dropped > 0:
        logger.info(
            "Dropped %d rows with partial NaN to align date ranges.", dropped
        )

    logger.info(
        "Close price matrix: %d dates × %d tickers.",
        len(close_df),
        len(close_df.columns),
    )

    return close_df


def get_log_prices(close_prices: pd.DataFrame) -> pd.DataFrame:
    """Compute natural log of close prices.

    Log prices are used for regression and cointegration analysis because:
    - Log-price differences approximate percentage returns.
    - Cointegration of log prices implies the *ratio* of prices is
      mean-reverting, which is the economic relationship we exploit.

    Args:
        close_prices: DataFrame of close prices (Date × Ticker).

    Returns:
        DataFrame of log(close_prices) with the same shape.
    """
    log_prices = np.log(close_prices)
    logger.info("Computed log prices for %d tickers.", len(log_prices.columns))
    return log_prices
