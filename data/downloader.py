"""
Market data downloader using yfinance.

Downloads OHLCV data for a list of equity tickers and returns a clean
pandas DataFrame suitable for downstream analytics.
"""

import logging
from typing import List, Optional

import pandas as pd
import yfinance as yf

logger = logging.getLogger(__name__)


def download_prices(
    tickers: List[str],
    period: str = "2y",
    interval: str = "1d",
) -> pd.DataFrame:
    """Download historical OHLCV data for multiple tickers via yfinance.

    Args:
        tickers: List of equity ticker symbols (e.g. ['AAPL', 'MSFT']).
        period: Lookback period string accepted by yfinance
            (e.g. '1y', '2y', '5y', 'max').
        interval: Bar interval ('1d', '1wk', '1mo').

    Returns:
        DataFrame with a DatetimeIndex and MultiIndex columns
        (Price, Ticker) containing Open, High, Low, Close, Volume.

    Raises:
        ValueError: If tickers list is empty.
        RuntimeError: If yfinance returns no data at all.
    """
    if not tickers:
        raise ValueError("Tickers list must not be empty.")

    logger.info(
        "Downloading %d tickers | period=%s | interval=%s",
        len(tickers),
        period,
        interval,
    )

    # yf.download returns MultiIndex columns: (Price, Ticker)
    df: pd.DataFrame = yf.download(
        tickers=tickers,
        period=period,
        interval=interval,
        group_by="column",
        auto_adjust=True,
        threads=True,
    )

    if df.empty:
        raise RuntimeError(
            f"yfinance returned no data for tickers={tickers}, "
            f"period={period}, interval={interval}."
        )

    logger.info(
        "Downloaded %d rows × %d columns (%s → %s)",
        len(df),
        len(df.columns),
        df.index.min().strftime("%Y-%m-%d"),
        df.index.max().strftime("%Y-%m-%d"),
    )

    return df


def download_single(
    ticker: str,
    period: str = "2y",
    interval: str = "1d",
) -> pd.DataFrame:
    """Download OHLCV data for a single ticker.

    Convenience wrapper around :func:`download_prices` that returns a
    simple (non-MultiIndex) DataFrame.

    Args:
        ticker: Equity ticker symbol.
        period: Lookback period string.
        interval: Bar interval.

    Returns:
        DataFrame with columns [Open, High, Low, Close, Volume].
    """
    df = download_prices([ticker], period=period, interval=interval)

    # Flatten MultiIndex columns for single-ticker case
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.droplevel(1)

    return df


def get_available_tickers(
    tickers: List[str],
    period: str = "2y",
) -> List[str]:
    """Filter tickers to only those with available data on yfinance.

    Args:
        tickers: Candidate ticker symbols to check.
        period: Lookback period to test against.

    Returns:
        List of tickers that returned non-empty data.
    """
    available: List[str] = []
    for ticker in tickers:
        try:
            info = yf.Ticker(ticker)
            hist = info.history(period="5d")
            if not hist.empty:
                available.append(ticker)
            else:
                logger.warning("No data for %s — skipping.", ticker)
        except Exception as exc:
            logger.warning("Error checking %s: %s — skipping.", ticker, exc)

    logger.info(
        "%d / %d tickers available.", len(available), len(tickers)
    )
    return available
