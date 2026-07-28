"""
Backtesting module for Pairs Trading & Relative Value signals.

Simulates statistical arbitrage performance (buying/selling mean-reverting spreads),
accounting for transaction costs, position holding periods, equity curves,
Sharpe ratio, and drawdown analytics.
"""

import logging
from dataclasses import dataclass
from typing import Optional, Union
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class BacktestResult:
    """Dataclass holding historical pairs trading backtest results."""

    equity_curve: pd.Series
    daily_pnl: pd.Series
    positions: pd.Series
    total_return: float
    annualized_return: float
    sharpe_ratio: float
    max_drawdown: float
    win_rate: float
    num_trades: int
    avg_trade_holding_days: float


def run_pair_backtest(
    close_prices: pd.DataFrame,
    ticker_y: str,
    ticker_x: str,
    beta: Union[float, pd.Series],
    zscores: pd.Series,
    entry_threshold: float = 2.0,
    exit_threshold: float = 0.0,
    transaction_cost_bps: float = 5.0,  # 5 bps per trade
) -> BacktestResult:
    """Simulate a pairs trading strategy on historical data.

    Strategy Rules:
        - Enter Long Spread (Buy Y, Short beta*X) when Z-score < -entry_threshold
        - Enter Short Spread (Short Y, Buy beta*X) when Z-score > +entry_threshold
        - Exit position when Z-score crosses zero (|Z| <= exit_threshold)

    Args:
        close_prices: DataFrame of close prices (must contain ticker_y and ticker_x).
        ticker_y: Dependent asset symbol.
        ticker_x: Independent asset symbol.
        beta: Constant beta float or Series of rolling beta values.
        zscores: Series of rolling Z-scores for the spread.
        entry_threshold: Z-score level to enter a trade (default 2.0).
        exit_threshold: Z-score level to exit a trade (default 0.0).
        transaction_cost_bps: One-way transaction cost in basis points (default 5.0).

    Returns:
        BacktestResult object with equity curve, Sharpe ratio, drawdown, and trade stats.
    """
    if ticker_y not in close_prices.columns or ticker_x not in close_prices.columns:
        empty_ser = pd.Series(dtype=float)
        return BacktestResult(
            equity_curve=empty_ser,
            daily_pnl=empty_ser,
            positions=empty_ser,
            total_return=0.0,
            annualized_return=0.0,
            sharpe_ratio=0.0,
            max_drawdown=0.0,
            win_rate=0.0,
            num_trades=0,
            avg_trade_holding_days=0.0,
        )

    # Align dates
    df = pd.DataFrame(
        {
            "price_y": close_prices[ticker_y],
            "price_x": close_prices[ticker_x],
            "zscore": zscores,
        }
    ).dropna()

    if isinstance(beta, pd.Series):
        df["beta"] = beta.reindex(df.index).ffill()
    else:
        df["beta"] = float(beta)

    # Calculate asset simple returns
    df["ret_y"] = df["price_y"].pct_change().fillna(0.0)
    df["ret_x"] = df["price_x"].pct_change().fillna(0.0)

    # Un-hedged spread return: R_y - beta * R_x
    df["spread_ret"] = df["ret_y"] - df["beta"] * df["ret_x"]

    # Position State Machine: +1 (Long Spread), -1 (Short Spread), 0 (Neutral)
    n = len(df)
    positions = np.zeros(n)
    current_pos = 0.0

    z_vals = df["zscore"].values
    cost_pct = transaction_cost_bps / 10000.0

    trades = 0
    trade_lengths = []
    current_trade_len = 0

    for i in range(n):
        z = z_vals[i]

        if current_pos == 0:
            if z < -entry_threshold:
                current_pos = 1.0  # Buy spread (Y cheap, X expensive)
                trades += 1
                current_trade_len = 1
            elif z > entry_threshold:
                current_pos = -1.0  # Short spread (Y expensive, X cheap)
                trades += 1
                current_trade_len = 1
        else:
            current_trade_len += 1
            # Check exit conditions
            if current_pos == 1.0 and z >= -exit_threshold:
                current_pos = 0.0
                trade_lengths.append(current_trade_len)
            elif current_pos == -1.0 and z <= exit_threshold:
                current_pos = 0.0
                trade_lengths.append(current_trade_len)

        positions[i] = current_pos

    df["position"] = positions

    # Lag positions by 1 bar to prevent lookahead (enter today, earn tomorrow's return)
    df["lagged_position"] = df["position"].shift(1).fillna(0.0)

    # Detect trade changes for transaction costs
    df["pos_change"] = (df["position"] != df["position"].shift(1)).astype(int)
    df["transaction_costs"] = df["pos_change"] * cost_pct

    # Strategy daily PnL
    df["daily_pnl"] = (df["lagged_position"] * df["spread_ret"]) - df["transaction_costs"]

    # Cumulative equity curve
    df["equity_curve"] = (1.0 + df["daily_pnl"]).cumprod() - 1.0

    # Key Performance Metrics
    total_ret = float(df["equity_curve"].iloc[-1]) if len(df) > 0 else 0.0
    num_years = max(1.0 / 252.0, len(df) / 252.0)
    ann_ret = float((1.0 + total_ret) ** (1.0 / num_years) - 1.0)

    mean_pnl = df["daily_pnl"].mean()
    std_pnl = df["daily_pnl"].std()

    if std_pnl > 0:
        sharpe = float((mean_pnl / std_pnl) * np.sqrt(252.0))
    else:
        sharpe = 0.0

    # Max Drawdown
    cum_wealth = (1.0 + df["daily_pnl"]).cumprod()
    peak = cum_wealth.cummax()
    drawdown = (cum_wealth - peak) / peak
    max_dd = float(abs(drawdown.min())) if len(drawdown) > 0 else 0.0

    # Win rate (proportion of non-zero PnL trading days that are positive)
    trading_days_pnl = df.loc[df["lagged_position"] != 0, "daily_pnl"]
    if len(trading_days_pnl) > 0:
        win_rate = float((trading_days_pnl > 0).sum() / len(trading_days_pnl))
    else:
        win_rate = 0.0

    avg_holding = float(np.mean(trade_lengths)) if trade_lengths else 0.0

    return BacktestResult(
        equity_curve=df["equity_curve"],
        daily_pnl=df["daily_pnl"],
        positions=df["position"],
        total_return=total_ret,
        annualized_return=ann_ret,
        sharpe_ratio=sharpe,
        max_drawdown=max_dd,
        win_rate=win_rate,
        num_trades=trades,
        avg_trade_holding_days=avg_holding,
    )
