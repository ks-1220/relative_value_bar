"""
Z-score calculation utilities for spread residuals and time series.
"""

from typing import Optional
import numpy as np
import pandas as pd


def compute_zscore(
    series: pd.Series,
    window: Optional[int] = None,
) -> pd.Series:
    """Compute Z-score for a given time series.

    Args:
        series: Pandas Series of values (e.g. spread residuals).
        window: Rolling window size. If None, computes static Z-score
            over the entire series.

    Returns:
        Pandas Series of Z-scores. First (window - 1) entries are NaN if
        rolling window is specified. Handles zero standard deviation by
        returning 0.0 instead of NaN/Inf.
    """
    if window is not None and window > 0:
        roll_mean = series.rolling(window=window).mean()
        roll_std = series.rolling(window=window).std(ddof=0)

        # Handle zero standard deviation
        with np.errstate(divide="ignore", invalid="ignore"):
            z = (series - roll_mean) / roll_std
            # Replace where std is zero with 0.0
            z = z.where((roll_std != 0) & roll_std.notna(), 0.0)
            # Retain NaNs where rolling mean is NaN (e.g. first window-1 elements)
            z[roll_mean.isna()] = np.nan
        return z

    # Static Z-score over entire series
    mean = series.mean()
    std = series.std(ddof=0)

    if pd.isna(std) or std == 0:
        res = pd.Series(0.0, index=series.index)
        res[series.isna()] = np.nan
        return res

    z = (series - mean) / std
    return z
