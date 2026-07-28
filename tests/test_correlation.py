"""
Unit tests for analytics.correlation module.

Tests correlation matrix computation and candidate pair filtering on synthetic data.
"""

import numpy as np
import pandas as pd
import pytest

from analytics.correlation import compute_correlation_matrix, find_correlated_pairs


@pytest.fixture
def perfect_corr_df() -> pd.DataFrame:
    """Fixture with perfectly correlated, perfectly anti-correlated, and uncorrelated series."""
    np.random.seed(42)
    t = np.linspace(0, 10, 100)
    series_a = 2.0 * t + 5.0
    series_b = series_a.copy()
    series_c = -1.0 * series_a
    # Uncorrelated noise around zero mean
    series_d = np.random.randn(100)

    df = pd.DataFrame(
        {
            "AssetA": series_a,
            "AssetB": series_b,
            "AssetC": series_c,
            "AssetD": series_d,
        }
    )
    return df


def test_perfect_correlation(perfect_corr_df: pd.DataFrame):
    """Verify that identical series yield correlation of exactly 1.0."""
    corr = compute_correlation_matrix(perfect_corr_df)
    np.testing.assert_allclose(corr.loc["AssetA", "AssetB"], 1.0, rtol=1e-6)


def test_perfect_negative_correlation(perfect_corr_df: pd.DataFrame):
    """Verify that inverted series yield correlation of -1.0."""
    corr = compute_correlation_matrix(perfect_corr_df)
    np.testing.assert_allclose(corr.loc["AssetA", "AssetC"], -1.0, rtol=1e-6)


def test_uncorrelated(perfect_corr_df: pd.DataFrame):
    """Verify that independent random noise yields correlation close to zero (< 0.2)."""
    corr = compute_correlation_matrix(perfect_corr_df)
    corr_ad = abs(corr.loc["AssetA", "AssetD"])
    assert corr_ad < 0.2, f"Expected low correlation between AssetA and AssetD, got {corr_ad}"


def test_find_pairs_threshold(perfect_corr_df: pd.DataFrame):
    """Verify filtering of candidate pairs at different min_corr thresholds."""
    # High threshold 0.95 -> includes AssetA-AssetB (corr 1.0) and AssetA-AssetC (corr -1.0 if abs used)
    high_pairs = find_correlated_pairs(perfect_corr_df, min_corr=0.95)
    high_pair_names = {(p[0], p[1]) for p in high_pairs}

    assert ("AssetA", "AssetB") in high_pair_names or ("AssetB", "AssetA") in high_pair_names

    # Ensure AssetA-AssetD (low corr) is NOT included in high threshold
    assert ("AssetA", "AssetD") not in high_pair_names
    assert ("AssetD", "AssetA") not in high_pair_names


def test_pairs_sorted_descending(perfect_corr_df: pd.DataFrame):
    """Verify pairs returned by find_correlated_pairs are sorted by correlation descending."""
    pairs = find_correlated_pairs(perfect_corr_df, min_corr=0.0)

    for i in range(len(pairs) - 1):
        assert pairs[i][2] >= pairs[i + 1][2], (
            f"Pairs not sorted descending: {pairs[i][2]} vs {pairs[i+1][2]}"
        )


def test_no_self_pairs(perfect_corr_df: pd.DataFrame):
    """Ensure no self-pairs (AssetA, AssetA) are present in results."""
    pairs = find_correlated_pairs(perfect_corr_df, min_corr=0.0)

    for t1, t2, _ in pairs:
        assert t1 != t2, f"Self-pair found: ({t1}, {t2})"
