"""
Unit tests for analytics.returns module.

Verifies percentage change, log returns, cumulative returns, and output shapes
using synthetic deterministic data.
"""

import numpy as np
import pandas as pd
import pytest

from analytics.returns import (
    calculate_returns,
    calculate_log_returns,
    calculate_cumulative_returns,
)


@pytest.fixture
def sample_prices_series() -> pd.Series:
    """Fixture providing simple price series [100, 102, 101]."""
    return pd.Series([100.0, 102.0, 101.0], name="Price")


@pytest.fixture
def sample_prices_df() -> pd.DataFrame:
    """Fixture providing multi-column price DataFrame."""
    dates = pd.date_range(start="2024-01-01", periods=5, freq="D")
    data = {
        "StockA": [100.0, 102.0, 101.0, 105.0, 104.0],
        "StockB": [50.0, 51.0, 52.0, 51.5, 53.0],
    }
    return pd.DataFrame(data, index=dates)


def test_pct_change_known_values(sample_prices_series: pd.Series):
    """Test percentage returns calculation on known price values [100, 102, 101]."""
    returns = calculate_returns(sample_prices_series)

    assert pd.isna(returns.iloc[0]), "First element must be NaN"
    expected = np.array([0.02, -1.0 / 102.0])
    np.testing.assert_allclose(returns.iloc[1:].values, expected, rtol=1e-6)


def test_log_returns_known_values(sample_prices_series: pd.Series):
    """Test log returns calculation against analytical formula log(P_t / P_{t-1})."""
    log_returns = calculate_log_returns(sample_prices_series)

    assert pd.isna(log_returns.iloc[0]), "First element must be NaN"
    expected = np.array([np.log(102.0 / 100.0), np.log(101.0 / 102.0)])
    np.testing.assert_allclose(log_returns.iloc[1:].values, expected, rtol=1e-6)


def test_cumulative_returns(sample_prices_series: pd.Series):
    """Test cumulative returns calculation (1 + r).cumprod() - 1."""
    pct_returns = calculate_returns(sample_prices_series)
    cum_returns = calculate_cumulative_returns(pct_returns)

    # Price relative to starting price 100: 102/100 - 1 = 0.02, 101/100 - 1 = 0.01
    expected_cum = np.array([0.02, 0.01])
    np.testing.assert_allclose(cum_returns.iloc[1:].values, expected_cum, rtol=1e-6)


def test_returns_shape(sample_prices_df: pd.DataFrame):
    """Verify that return output DataFrames match input DataFrame shape."""
    pct_ret = calculate_returns(sample_prices_df)
    log_ret = calculate_log_returns(sample_prices_df)
    cum_ret = calculate_cumulative_returns(pct_ret)

    assert pct_ret.shape == sample_prices_df.shape
    assert log_ret.shape == sample_prices_df.shape
    assert cum_ret.shape == sample_prices_df.shape


def test_returns_first_row_nan(sample_prices_df: pd.DataFrame):
    """Verify that first row of simple and log return DataFrames is entirely NaN."""
    pct_ret = calculate_returns(sample_prices_df)
    log_ret = calculate_log_returns(sample_prices_df)

    assert pct_ret.iloc[0].isna().all(), "First row of pct_returns should be NaN"
    assert log_ret.iloc[0].isna().all(), "First row of log_returns should be NaN"
