"""
Module containing the main Pairs Trading and Relative Value Scanner pipeline.

Scans equity pairs using correlation on returns, bi-directional Engle-Granger
cointegration on log prices, FDR (Benjamini-Hochberg) multiple testing correction,
out-of-sample rolling OLS, spread residuals, OU half-life, and rolling Z-scores.
"""

import logging
from typing import List, Tuple, Union
import numpy as np
import pandas as pd

from utils.config import ScannerConfig
from analytics.returns import calculate_returns
from analytics.correlation import compute_correlation_matrix
from analytics.cointegration import test_cointegration, apply_fdr_correction
from analytics.residuals import compute_rolling_residuals, compute_ou_half_life
from analytics.zscore import compute_zscore

logger = logging.getLogger(__name__)


def generate_signal(
    zscore: Union[float, pd.Series],
    threshold: float = 2.0,
) -> Union[str, pd.Series]:
    """Generate trading signal based on Z-score threshold.

    Rules:
        - Z-score > +threshold -> 'SELL' (spread is overpriced / Asset A overvalued vs Asset B)
        - Z-score < -threshold -> 'BUY'  (spread is underpriced / Asset A undervalued vs Asset B)
        - -threshold <= Z-score <= +threshold -> 'HOLD' (spread within normal range)

    Args:
        zscore: Z-score value (float or NaN) or pandas Series of Z-scores.
        threshold: Absolute Z-score boundary for triggering signals (default 2.0).

    Returns:
        Signal string ('BUY', 'SELL', or 'HOLD') for scalar input, or pandas Series
        of signal strings for Series input.
    """
    if isinstance(zscore, (int, float, np.number)):
        if pd.isna(zscore):
            return "HOLD"
        if zscore > threshold:
            return "SELL"
        elif zscore < -threshold:
            return "BUY"
        else:
            return "HOLD"

    if isinstance(zscore, pd.Series):
        conditions = [zscore > threshold, zscore < -threshold]
        choices = ["SELL", "BUY"]
        signals = np.select(conditions, choices, default="HOLD")
        return pd.Series(signals, index=zscore.index)

    raise TypeError(f"Unsupported type for zscore: {type(zscore)}")


def scan_all_pairs(close_prices: pd.DataFrame, config: ScannerConfig) -> pd.DataFrame:
    """Main engine to scan and analyze all pairs based on configuration.

    Pipeline:
        1. Form initial pairs (same-sector if config.filter_by_sector is True, else all).
        2. Filter pairs by Pearson correlation on daily RETURNS >= config.min_correlation.
        3. Bi-directional Engle-Granger cointegration test on LOG PRICES.
        4. Benjamini-Hochberg (FDR) p-value adjustment across all candidate pairs.
        5. Out-of-sample rolling OLS regression on LOG PRICES (rolling_window).
        6. Extract spread residuals and calculate Ornstein-Uhlenbeck (OU) half-life.
        7. Calculate rolling Z-score and generate current BUY/SELL/HOLD signal.
        8. Rank pairs by absolute Z-score descending.

    Args:
        close_prices: DataFrame of adjusted close prices (Date x Ticker).
        config: ScannerConfig dataclass with pipeline parameters.

    Returns:
        DataFrame with columns:
        [Pair, Ticker_A, Ticker_B, Correlation, Cointegrated, Direction, P_Value, FDR_P_Value, Beta, Z_Score, Signal, Half_Life, Last_Updated]
    """
    if getattr(config, "filter_by_sector", True):
        initial_pairs = config.get_sector_pairs()
    else:
        initial_pairs = config.get_all_pairs()

    if not initial_pairs:
        logger.warning("No initial pairs found to scan.")
        return pd.DataFrame()

    # Step 1: Correlation on simple percentage returns
    returns = calculate_returns(close_prices)
    corr_matrix = compute_correlation_matrix(returns)
    min_corr = getattr(config, "min_correlation", 0.5)

    correlated_pairs: List[Tuple[str, str, float]] = []
    for ticker_a, ticker_b in initial_pairs:
        if ticker_a in corr_matrix.columns and ticker_b in corr_matrix.columns:
            corr_val = float(corr_matrix.loc[ticker_a, ticker_b])
            if not pd.isna(corr_val) and abs(corr_val) >= min_corr:
                correlated_pairs.append((ticker_a, ticker_b, corr_val))

    if not correlated_pairs:
        logger.warning("No pairs passed correlation filter (min_corr=%.2f).", min_corr)
        return pd.DataFrame(columns=[
            "Pair", "Ticker_A", "Ticker_B", "Correlation", "Cointegrated",
            "Direction", "P_Value", "FDR_P_Value", "Beta", "Z_Score", "Signal", "Half_Life", "Last_Updated"
        ])

    # Step 2: Bi-directional Cointegration on LOG PRICES
    log_prices = np.log(close_prices.replace(0, np.nan).dropna(axis=1, how="all"))

    coint_pvalue_thresh = getattr(config, "cointegration_pvalue", 0.05)
    filter_by_coint = getattr(config, "filter_by_cointegration", True)

    raw_coint_results = []
    for ticker_a, ticker_b, corr in correlated_pairs:
        if ticker_a not in log_prices.columns or ticker_b not in log_prices.columns:
            continue

        log_a = log_prices[ticker_a]
        log_b = log_prices[ticker_b]

        # Bi-directional Engle-Granger
        coint_res = test_cointegration(log_a, log_b, significance=coint_pvalue_thresh, bidirectional=True)
        raw_coint_results.append((ticker_a, ticker_b, corr, coint_res))

    if not raw_coint_results:
        return pd.DataFrame()

    # Step 3: Benjamini-Hochberg Multiple Testing Correction (FDR)
    raw_pvalues = [coint_res.p_value for _, _, _, coint_res in raw_coint_results]
    _, adj_pvalues = apply_fdr_correction(raw_pvalues, alpha=coint_pvalue_thresh, method="fdr_bh")

    # Step 4: Rolling Regression, Residuals, Z-Scores & Signals
    rolling_win = getattr(config, "rolling_window", 60)
    z_thresh = getattr(config, "zscore_threshold", 2.0)
    ou_max = getattr(config, "ou_half_life_max", 120.0)
    last_date = close_prices.index[-1] if not close_prices.empty else None

    results: List[dict] = []

    for idx, (ticker_a, ticker_b, corr, coint_res) in enumerate(raw_coint_results):
        adj_p = float(adj_pvalues[idx]) if idx < len(adj_pvalues) else np.nan
        is_cointegrated = bool(adj_p < coint_pvalue_thresh) if not pd.isna(adj_p) else coint_res.is_cointegrated

        if filter_by_coint and not is_cointegrated:
            continue

        # Adjust Y and X depending on optimal cointegration direction
        if coint_res.direction == "X_on_Y":
            dep_ticker, indep_ticker = ticker_b, ticker_a
        else:
            dep_ticker, indep_ticker = ticker_a, ticker_b

        log_y = log_prices[dep_ticker]
        log_x = log_prices[indep_ticker]

        # Out-of-sample rolling OLS regression
        rolling_res = compute_rolling_residuals(log_y, log_x, window=rolling_win)

        if rolling_res.empty or "residual" not in rolling_res.columns:
            continue

        residuals = rolling_res["residual"]

        # OU Half-Life calculation
        half_life = compute_ou_half_life(residuals)
        if half_life > ou_max:
            continue

        # Rolling Z-Score calculation
        zscores = compute_zscore(residuals, window=rolling_win)
        latest_z = float(zscores.iloc[-1]) if not zscores.empty and not pd.isna(zscores.iloc[-1]) else np.nan
        latest_beta = float(rolling_res["beta"].iloc[-1]) if not rolling_res.empty and "beta" in rolling_res.columns and not pd.isna(rolling_res["beta"].iloc[-1]) else np.nan

        signal = generate_signal(latest_z, threshold=z_thresh)

        results.append({
            "Pair": f"{dep_ticker}-{indep_ticker}",
            "Ticker_A": dep_ticker,
            "Ticker_B": indep_ticker,
            "Correlation": corr,
            "Cointegrated": is_cointegrated,
            "Direction": coint_res.direction,
            "P_Value": coint_res.p_value,
            "FDR_P_Value": adj_p,
            "Beta": latest_beta,
            "Z_Score": latest_z,
            "Signal": signal,
            "Half_Life": half_life,
            "Last_Updated": last_date.strftime("%Y-%m-%d") if isinstance(last_date, pd.Timestamp) else str(last_date),
        })

    df_results = pd.DataFrame(results)

    if df_results.empty:
        return pd.DataFrame(columns=[
            "Pair", "Ticker_A", "Ticker_B", "Correlation", "Cointegrated",
            "Direction", "P_Value", "FDR_P_Value", "Beta", "Z_Score", "Signal", "Half_Life", "Last_Updated"
        ])

    # Rank by |Z-Score| descending
    df_results["Abs_Z"] = df_results["Z_Score"].abs()
    df_results = df_results.sort_values(by="Abs_Z", ascending=False).drop(columns=["Abs_Z"]).reset_index(drop=True)

    return df_results
