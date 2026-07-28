"""
Correlation analysis for equity pairs.
"""

from typing import List, Tuple
import numpy as np
import pandas as pd


def compute_correlation_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Compute Pearson correlation matrix for asset series.

    Args:
        df: DataFrame of prices or returns (Date x Ticker).

    Returns:
        Square correlation matrix (Ticker x Ticker).
    """
    return df.corr(method="pearson")


def find_correlated_pairs(
    data: pd.DataFrame,
    min_corr: float = 0.5,
) -> List[Tuple[str, str, float]]:
    """Find pairs of assets with correlation above specified threshold.

    Args:
        data: Price/returns DataFrame or precomputed correlation matrix.
        min_corr: Minimum absolute correlation threshold.

    Returns:
        List of tuples (ticker_a, ticker_b, correlation), sorted by
        correlation descending. Excludes self-pairs (A, A).
    """
    # Check if data is already a correlation matrix
    is_corr = (
        data.shape[0] == data.shape[1]
        and list(data.index) == list(data.columns)
        and np.allclose(np.diag(data.values), 1.0, equal_nan=True)
    )

    corr_matrix = data if is_corr else compute_correlation_matrix(data)

    pairs: List[Tuple[str, str, float]] = []
    cols = list(corr_matrix.columns)
    n = len(cols)

    for i in range(n):
        for j in range(i + 1, n):
            t1, t2 = cols[i], cols[j]
            corr_val = float(corr_matrix.loc[t1, t2])
            if abs(corr_val) >= min_corr:
                pairs.append((t1, t2, corr_val))

    # Sort descending by correlation value (or abs correlation value)
    pairs.sort(key=lambda x: x[2], reverse=True)
    return pairs


def compute_rolling_correlation(
    returns: pd.DataFrame,
    ticker_a: str,
    ticker_b: str,
    window: int = 60,
) -> pd.Series:
    """Compute rolling Pearson correlation between two return series.

    Args:
        returns: DataFrame of returns (Date × Ticker).
        ticker_a: First ticker symbol.
        ticker_b: Second ticker symbol.
        window: Rolling window size in trading days.

    Returns:
        Series of rolling correlation values. First (window - 1)
        entries are NaN.

    Raises:
        KeyError: If either ticker is not in the DataFrame.
    """
    if ticker_a not in returns.columns:
        raise KeyError(f"Ticker '{ticker_a}' not found in returns DataFrame.")
    if ticker_b not in returns.columns:
        raise KeyError(f"Ticker '{ticker_b}' not found in returns DataFrame.")

    return returns[ticker_a].rolling(window=window).corr(returns[ticker_b])
