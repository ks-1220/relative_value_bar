"""
Return calculation utilities for prices and asset series.
"""

from typing import Union
import numpy as np
import pandas as pd


def calculate_returns(
    prices: Union[pd.Series, pd.DataFrame]
) -> Union[pd.Series, pd.DataFrame]:
    """Compute simple percentage change returns.

    Args:
        prices: Price series or DataFrame.

    Returns:
        Percentage returns with the same shape as input. First row is NaN.
    """
    return prices.pct_change()


def calculate_log_returns(
    prices: Union[pd.Series, pd.DataFrame]
) -> Union[pd.Series, pd.DataFrame]:
    """Compute natural log returns.

    Args:
        prices: Price series or DataFrame.

    Returns:
        Log returns with the same shape as input. First row is NaN.
    """
    return np.log(prices / prices.shift(1))


def calculate_cumulative_returns(
    returns: Union[pd.Series, pd.DataFrame]
) -> Union[pd.Series, pd.DataFrame]:
    """Compute cumulative returns from simple percentage returns.

    Args:
        returns: Simple returns series or DataFrame.

    Returns:
        Cumulative returns series or DataFrame.
    """
    # Fill initial NaN with 0 for cumulative calculation, but preserve overall shape
    cum_ret = (1.0 + returns.fillna(0.0)).cumprod() - 1.0
    if isinstance(returns, pd.Series):
        if returns.empty:
            return cum_ret
        if pd.isna(returns.iloc[0]):
            cum_ret.iloc[0] = np.nan
    elif isinstance(returns, pd.DataFrame):
        if returns.empty:
            return cum_ret
        # Mask where original returns were all NaN at row 0 if desired, or keep as calculated
        cum_ret.iloc[0] = np.where(returns.iloc[0].isna(), np.nan, cum_ret.iloc[0])
    return cum_ret
