"""
Unit tests for analytics.zscore module.

Tests static and rolling Z-score calculations, zero-variance handling,
boundedness, and window behavior.
"""

import numpy as np
import pandas as pd
import pytest

from analytics.zscore import compute_zscore


@pytest.fixture
def standard_normal_series() -> pd.Series:
    """Fixture providing 1000 samples from standard normal distribution N(0, 1)."""
    np.random.seed(42)
    return pd.Series(np.random.randn(1000), name="Residuals")


@pytest.fixture
def small_known_series() -> pd.Series:
    """Fixture providing simple arithmetic progression [10, 20, 30, 40, 50]."""
    return pd.Series([10.0, 20.0, 30.0, 40.0, 50.0], name="Spread")


def test_zscore_standard_normal(standard_normal_series: pd.Series):
    """Verify Z-scores calculated from standard normal series are reasonably bounded."""
    z_scores = compute_zscore(standard_normal_series)

    # Standard normal Z-scores should mostly lie within [-4.0, 4.0]
    valid_z = z_scores.dropna()
    assert (valid_z.abs() < 4.5).all(), f"Z-scores exceeded expected bounds: max={valid_z.abs().max()}"


def test_zscore_constant():
    """Verify that constant series yields Z-scores of 0.0 without NaNs or division by zero."""
    constant_series = pd.Series([5.0, 5.0, 5.0, 5.0, 5.0])

    z_static = compute_zscore(constant_series)
    np.testing.assert_allclose(z_static.values, np.zeros(5), rtol=1e-6)

    z_rolling = compute_zscore(constant_series, window=3)
    # First 2 should be NaN due to window, rest should be 0.0
    assert z_rolling.iloc[:2].isna().all()
    np.testing.assert_allclose(z_rolling.iloc[2:].values, np.zeros(3), rtol=1e-6)


def test_zscore_known_values(small_known_series: pd.Series):
    """Verify Z-score computation against manually calculated expected values."""
    # Series: [10, 20, 30, 40, 50]
    # Mean = 30, Std (ddof=0) = sqrt(200) = 14.14213562...
    mean = 30.0
    std = np.sqrt(200.0)
    expected = (small_known_series.values - mean) / std

    z_calc = compute_zscore(small_known_series)
    np.testing.assert_allclose(z_calc.values, expected, rtol=1e-5)


def test_zscore_shape(standard_normal_series: pd.Series):
    """Verify output series length matches input series length for both static and rolling Z-scores."""
    z_static = compute_zscore(standard_normal_series)
    z_rolling = compute_zscore(standard_normal_series, window=20)

    assert len(z_static) == len(standard_normal_series)
    assert len(z_rolling) == len(standard_normal_series)


def test_zscore_initial_nans(standard_normal_series: pd.Series):
    """Verify that first (window - 1) entries are NaN in rolling Z-score."""
    window = 15
    z_rolling = compute_zscore(standard_normal_series, window=window)

    assert z_rolling.iloc[: window - 1].isna().all(), f"First {window-1} values must be NaN"
    assert not z_rolling.iloc[window - 1 :].isna().any(), "Values after window should not be NaN"
