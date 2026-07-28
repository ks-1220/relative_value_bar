"""
Analytics package for Pairs Trading & Relative Value Scanner.
"""

from analytics.returns import calculate_returns, calculate_log_returns, calculate_cumulative_returns
from analytics.correlation import compute_correlation_matrix, find_correlated_pairs, compute_rolling_correlation
from analytics.regression import fit_ols, rolling_ols, RegressionResult
from analytics.residuals import compute_residuals, compute_rolling_residuals, compute_ou_half_life
from analytics.zscore import compute_zscore
from analytics.cointegration import test_cointegration, filter_cointegrated_pairs, CointegrationResult, apply_fdr_correction
from analytics.scanner import scan_all_pairs, generate_signal
from analytics.backtest import run_pair_backtest, BacktestResult

__all__ = [
    "calculate_returns",
    "calculate_log_returns",
    "calculate_cumulative_returns",
    "compute_correlation_matrix",
    "find_correlated_pairs",
    "compute_rolling_correlation",
    "fit_ols",
    "rolling_ols",
    "RegressionResult",
    "compute_residuals",
    "compute_rolling_residuals",
    "compute_ou_half_life",
    "compute_zscore",
    "test_cointegration",
    "filter_cointegrated_pairs",
    "CointegrationResult",
    "apply_fdr_correction",
    "scan_all_pairs",
    "generate_signal",
    "run_pair_backtest",
    "BacktestResult",
]
