"""
Unit tests for analytics.regression module.

Verifies OLS fitting, dataclass output structure, residual calculations,
and rolling window regression properties.
"""

from typing import Tuple
import numpy as np
import pandas as pd
import pytest

from analytics.regression import fit_ols, rolling_ols, RegressionResult


@pytest.fixture
def linear_series() -> Tuple[pd.Series, pd.Series]:
    """Fixture providing perfect linear relationship y = 2*x + 1."""
    x = pd.Series(np.linspace(1.0, 10.0, 100), name="StockA")
    y = 2.0 * x + 1.0
    y.name = "StockB"
    return x, y


def test_perfect_linear(linear_series: Tuple[pd.Series, pd.Series]):
    """Verify OLS parameter estimation for perfect linear relationship y = 2*x + 1."""
    x, y = linear_series
    result = fit_ols(x, y)

    np.testing.assert_allclose(result.alpha, 1.0, atol=1e-5)
    np.testing.assert_allclose(result.beta, 2.0, atol=1e-5)
    np.testing.assert_allclose(result.r_squared, 1.0, atol=1e-5)


def test_fit_ols_returns_dataclass(linear_series: Tuple[pd.Series, pd.Series]):
    """Verify that fit_ols returns an instance of RegressionResult dataclass."""
    x, y = linear_series
    result = fit_ols(x, y)

    assert isinstance(result, RegressionResult)
    assert hasattr(result, "alpha")
    assert hasattr(result, "beta")
    assert hasattr(result, "r_squared")
    assert hasattr(result, "residuals")
    assert hasattr(result, "fitted_values")


def test_residuals_near_zero(linear_series: Tuple[pd.Series, pd.Series]):
    """Verify that residuals for perfect linear data are numerically zero."""
    x, y = linear_series
    result = fit_ols(x, y)

    np.testing.assert_allclose(
        result.residuals.values,
        np.zeros_like(result.residuals.values),
        atol=1e-5,
    )


def test_rolling_ols_output_columns(linear_series: Tuple[pd.Series, pd.Series]):
    """Verify that rolling_ols DataFrame contains required columns."""
    x, y = linear_series
    result_df = rolling_ols(x, y, window=20)

    expected_cols = ["alpha", "beta", "predicted", "residual"]
    assert list(result_df.columns) == expected_cols


def test_rolling_ols_window_nans(linear_series: Tuple[pd.Series, pd.Series]):
    """Verify that first window rows of rolling OLS are NaN for out_of_sample, or window - 1 for in-sample."""
    x, y = linear_series
    window = 20

    # Test out_of_sample=True (default)
    result_df_oos = rolling_ols(x, y, window=window, out_of_sample=True)
    first_nans_oos = result_df_oos.iloc[:window]
    assert first_nans_oos.isna().all().all(), f"First {window} rows should be NaN for OOS"
    valid_part_oos = result_df_oos.iloc[window:]
    assert not valid_part_oos.isna().any().any(), "Rows after window should not be NaN for OOS"

    # Test out_of_sample=False
    result_df_is = rolling_ols(x, y, window=window, out_of_sample=False)
    first_nans_is = result_df_is.iloc[:window - 1]
    assert first_nans_is.isna().all().all(), f"First {window-1} rows should be NaN for in-sample"
    valid_part_is = result_df_is.iloc[window - 1:]
    assert not valid_part_is.isna().any().any(), "Rows after window-1 should not be NaN for in-sample"


def test_rolling_ols_shape(linear_series: Tuple[pd.Series, pd.Series]):
    """Verify output DataFrame length matches input series length."""
    x, y = linear_series
    result_df = rolling_ols(x, y, window=20)

    assert len(result_df) == len(x)
