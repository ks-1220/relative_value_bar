"""
Module for performing bi-directional Engle-Granger cointegration tests and
Benjamini-Hochberg (FDR) multiple testing corrections on financial time series.
"""

import logging
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional
import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import coint
from statsmodels.stats.multitest import multipletests

logger = logging.getLogger(__name__)


@dataclass
class CointegrationResult:
    """Dataclass for cointegration test results."""

    t_statistic: float
    p_value: float
    critical_values: Dict[str, float]
    is_cointegrated: bool
    direction: str = "Y_on_X"  # "Y_on_X" or "X_on_Y"
    adjusted_p_value: Optional[float] = None


def test_cointegration(
    y: pd.Series,
    x: pd.Series,
    significance: float = 0.05,
    bidirectional: bool = True,
) -> CointegrationResult:
    """Test for cointegration between two series using the Engle-Granger method.

    Engle-Granger is order-dependent (coint(y, x) != coint(x, y)). When bidirectional=True,
    it tests both directions (y ~ x and x ~ y) and returns the stronger relationship
    (the one with the minimum p-value).

    WARNING: Testing cointegration on the full sample and generating signals on the same
    window introduces look-ahead bias. For backtesting, use walk-forward validation:
    test cointegration on window N, generate signals on window N+1.

    Args:
        y: First time series (log price of stock Y).
        x: Second time series (log price of stock X).
        significance: Maximum p-value to accept cointegration (default 0.05).
        bidirectional: If True, tests both y~x and x~y and takes min p-value.

    Returns:
        CointegrationResult dataclass with test statistics and direction.
    """
    df = pd.concat([y, x], axis=1).dropna()
    df.columns = ["y", "x"]

    if len(df) < 10:
        logger.error("Insufficient data for cointegration test.")
        return CointegrationResult(np.nan, np.nan, {}, False)

    try:
        # Test Direction 1: Y on X
        t1, p1, crit1 = coint(df["y"], df["x"])
        res1 = CointegrationResult(
            t_statistic=float(t1),
            p_value=float(p1),
            critical_values={"1%": crit1[0], "5%": crit1[1], "10%": crit1[2]},
            is_cointegrated=bool(p1 < significance),
            direction="Y_on_X",
        )

        if not bidirectional:
            return res1

        # Test Direction 2: X on Y
        t2, p2, crit2 = coint(df["x"], df["y"])
        res2 = CointegrationResult(
            t_statistic=float(t2),
            p_value=float(p2),
            critical_values={"1%": crit2[0], "5%": crit2[1], "10%": crit2[2]},
            is_cointegrated=bool(p2 < significance),
            direction="X_on_Y",
        )

        # Return the stronger relationship (lower p-value)
        return res1 if res1.p_value <= res2.p_value else res2

    except Exception as exc:
        logger.error("Error testing cointegration: %s", exc)
        return CointegrationResult(np.nan, np.nan, {}, False)


def apply_fdr_correction(
    p_values: List[float], alpha: float = 0.05, method: str = "fdr_bh"
) -> Tuple[np.ndarray, np.ndarray]:
    """Apply Benjamini-Hochberg False Discovery Rate (FDR) correction across multiple p-values.

    Adjusts p-values to control FDR when scanning multiple candidate pairs simultaneously
    (e.g., 45 pairs created from 10 tickers), preventing false positive cointegration claims.

    Args:
        p_values: List of raw p-values from pair cointegration tests.
        alpha: Target false discovery rate threshold.
        method: Correction method ('fdr_bh' for Benjamini-Hochberg, 'bonferroni' for FWER).

    Returns:
        Tuple of (reject_mask, adjusted_p_values).
    """
    valid_mask = [not pd.isna(p) for p in p_values]
    valid_pvals = [p for p in p_values if not pd.isna(p)]

    if not valid_pvals:
        return np.array([]), np.array([])

    rejected_valid, adj_pvals_valid, _, _ = multipletests(
        valid_pvals, alpha=alpha, method=method
    )

    # Reconstruct full length arrays matching input p_values
    full_rejected = np.zeros(len(p_values), dtype=bool)
    full_adj_pvals = np.full(len(p_values), np.nan)

    valid_idx = 0
    for i, is_valid in enumerate(valid_mask):
        if is_valid:
            full_rejected[i] = rejected_valid[valid_idx]
            full_adj_pvals[i] = adj_pvals_valid[valid_idx]
            valid_idx += 1

    return full_rejected, full_adj_pvals


def filter_cointegrated_pairs(
    close_prices: pd.DataFrame,
    pairs: List[Tuple[str, str]],
    significance: float = 0.05,
    use_fdr: bool = True,
) -> List[Tuple[str, str, CointegrationResult]]:
    """Filter candidate pairs for statistically significant cointegration on log prices.

    Args:
        close_prices: DataFrame of close prices.
        pairs: Candidate ticker pairs (ticker_a, ticker_b).
        significance: Maximum acceptable p-value (or adjusted p-value if FDR enabled).
        use_fdr: If True, applies Benjamini-Hochberg adjustment across all candidate pairs.

    Returns:
        List of tuples (ticker_a, ticker_b, CointegrationResult) passing significance.
    """
    log_prices = np.log(close_prices.replace(0, np.nan).dropna(axis=1, how="all"))
    results: List[Tuple[str, str, CointegrationResult]] = []

    for ticker_a, ticker_b in pairs:
        if ticker_a not in log_prices.columns or ticker_b not in log_prices.columns:
            continue

        res = test_cointegration(
            log_prices[ticker_a], log_prices[ticker_b], significance=significance
        )
        results.append((ticker_a, ticker_b, res))

    if use_fdr and results:
        raw_pvals = [res.p_value for _, _, res in results]
        _, adj_pvals = apply_fdr_correction(raw_pvals, alpha=significance)

        surviving: List[Tuple[str, str, CointegrationResult]] = []
        for i, (ta, tb, res) in enumerate(results):
            res.adjusted_p_value = float(adj_pvals[i])
            if not pd.isna(adj_pvals[i]) and adj_pvals[i] < significance:
                res.is_cointegrated = True
                surviving.append((ta, tb, res))
            else:
                res.is_cointegrated = False
        return surviving

    return [(ta, tb, res) for ta, tb, res in results if res.is_cointegrated]
