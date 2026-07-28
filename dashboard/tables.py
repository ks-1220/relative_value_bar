"""
Table formatting utilities for the Pairs Trading & Relative Value Scanner.

Provides styled formatters for scanner results, pair statistics, and
backtest summaries with signal badge rendering.
"""

import pandas as pd


def format_scanner_results(scan_df: pd.DataFrame) -> pd.DataFrame:
    """Format scanner results DataFrame for display.

    Rounds numeric columns and formats signal column for readability.

    Args:
        scan_df: Raw scanner results DataFrame.

    Returns:
        Formatted copy of the DataFrame.
    """
    df = scan_df.copy()
    if 'Z_Score' in df.columns:
        df['Z_Score'] = df['Z_Score'].round(2)
    if 'Correlation' in df.columns:
        df['Correlation'] = df['Correlation'].round(3)
    if 'Beta' in df.columns:
        df['Beta'] = df['Beta'].round(4)
    if 'P_Value' in df.columns:
        df['P_Value'] = df['P_Value'].round(4)
    if 'FDR_P_Value' in df.columns:
        df['FDR_P_Value'] = df['FDR_P_Value'].round(4)
    if 'Half_Life' in df.columns:
        df['Half_Life'] = df['Half_Life'].round(1)
    return df


def format_pair_statistics(regression_result, coint_result, half_life: float) -> dict:
    """Format pair statistics into a display-ready dictionary.

    Args:
        regression_result: RegressionResult dataclass instance.
        coint_result: CointegrationResult dataclass instance.
        half_life: Ornstein-Uhlenbeck half-life in days.

    Returns:
        Dictionary of statistic name to formatted value.
    """
    return {
        "Alpha (α)": round(regression_result.alpha, 4),
        "Beta (β)": round(regression_result.beta, 4),
        "R-Squared (R²)": round(regression_result.r_squared, 4),
        "Alpha P-Value": round(getattr(regression_result, 'p_value_alpha', 0.0), 4),
        "Beta P-Value": round(getattr(regression_result, 'p_value_beta', 0.0), 4),
        "Coint. T-Statistic": round(coint_result.t_statistic, 4),
        "Coint. P-Value": round(coint_result.p_value, 4),
        "FDR Adj. P-Value": round(coint_result.adjusted_p_value, 4) if getattr(coint_result, 'adjusted_p_value', None) is not None else "N/A",
        "Direction": getattr(coint_result, 'direction', 'Y_on_X'),
        "Is Cointegrated": coint_result.is_cointegrated,
        "Half-Life (days)": round(half_life, 1),
    }


def format_backtest_statistics(bt_result) -> dict:
    """Format backtest results into a display-ready dictionary.

    Args:
        bt_result: BacktestResult dataclass instance.

    Returns:
        Dictionary of metric name to formatted value.
    """
    return {
        "Total Return": f"{bt_result.total_return * 100:+.2f}%",
        "Annualized Return": f"{bt_result.annualized_return * 100:+.2f}%",
        "Sharpe Ratio": round(bt_result.sharpe_ratio, 2),
        "Max Drawdown": f"{bt_result.max_drawdown * 100:.2f}%",
        "Win Rate": f"{bt_result.win_rate * 100:.1f}%",
        "Number of Trades": bt_result.num_trades,
        "Avg Holding (days)": round(bt_result.avg_trade_holding_days, 1),
    }


def get_signal_column_config() -> dict:
    """Return Streamlit column_config for styled signal display.

    Returns:
        Dictionary for st.dataframe column_config parameter.
    """
    import streamlit as st

    return {
        "Signal": st.column_config.TextColumn(
            "Signal",
            help="BUY = spread underpriced, SELL = spread overpriced, HOLD = neutral",
            width="small",
        ),
        "Z_Score": st.column_config.NumberColumn(
            "Z-Score",
            format="%.2f",
            help="Standard deviations from rolling mean of the spread",
        ),
        "Correlation": st.column_config.NumberColumn(
            "Corr.",
            format="%.3f",
        ),
        "Beta": st.column_config.NumberColumn(
            "β",
            format="%.4f",
            help="Hedge ratio from rolling OLS regression",
        ),
        "P_Value": st.column_config.NumberColumn(
            "P-Value",
            format="%.4f",
            help="Cointegration test p-value",
        ),
        "FDR_P_Value": st.column_config.NumberColumn(
            "FDR P-Val",
            format="%.4f",
            help="Benjamini-Hochberg adjusted p-value",
        ),
        "Half_Life": st.column_config.NumberColumn(
            "Half-Life",
            format="%.1f",
            help="Ornstein-Uhlenbeck mean-reversion half-life (days)",
        ),
    }
