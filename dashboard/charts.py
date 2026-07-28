"""
Plotly charts for the Pairs Trading & Relative Value Scanner.

All charts use a premium dark-mode color palette matching the Lovable app:
  - Root bg: #090D16
  - Card surface: #111827
  - Grid lines: #1E293B
  - Primary: Indigo #6366F1
  - Secondary: Cyan #06B6D4
  - Positive: Emerald #10B981
  - Negative: Rose #F43F5E
  - Neutral: Amber #F59E0B
"""

import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ---------------------------------------------------------------------------
# Design Tokens
# ---------------------------------------------------------------------------
_BG_ROOT = "#090D16"
_BG_CARD = "#111827"
_GRID = "#1E293B"
_TEXT = "#CBD5E1"
_TEXT_MUTED = "#64748B"
_INDIGO = "#6366F1"
_INDIGO_LIGHT = "#818CF8"
_CYAN = "#06B6D4"
_EMERALD = "#10B981"
_ROSE = "#F43F5E"
_AMBER = "#F59E0B"
_VIOLET = "#8B5CF6"
_TEAL = "#14B8A6"
_ORANGE = "#F97316"
_BLUE = "#3B82F6"
_PINK = "#EC4899"

_MULTI_COLORS = [_INDIGO, _CYAN, _EMERALD, _AMBER, _ROSE, _VIOLET, _PINK, _TEAL, _ORANGE, _BLUE]

_FONT = dict(family="Inter, -apple-system, sans-serif", color=_TEXT, size=13)


def apply_common_layout(fig: go.Figure) -> go.Figure:
    """Apply the premium dark-mode layout to any Plotly figure."""
    fig.update_layout(
        template=None,
        paper_bgcolor=_BG_CARD,
        plot_bgcolor=_BG_ROOT,
        font=_FONT,
        margin=dict(l=48, r=24, t=48, b=40),
        legend=dict(
            bgcolor="rgba(17,24,39,0.8)",
            bordercolor=_GRID,
            borderwidth=1,
            font=dict(color=_TEXT, size=11, family="Inter, sans-serif"),
        ),
        hoverlabel=dict(
            bgcolor="rgba(15,23,42,0.95)",
            bordercolor=_GRID,
            font=dict(color="#F8FAFC", family="JetBrains Mono, monospace", size=12),
        ),
    )
    fig.update_xaxes(
        gridcolor=_GRID, linecolor=_GRID, zerolinecolor=_GRID,
        tickfont=dict(color=_TEXT_MUTED, size=11),
        title_font=dict(color=_TEXT, size=12),
    )
    fig.update_yaxes(
        gridcolor=_GRID, linecolor=_GRID, zerolinecolor=_GRID,
        tickfont=dict(color=_TEXT_MUTED, size=11),
        title_font=dict(color=_TEXT, size=12),
    )
    return fig


def plot_correlation_heatmap(corr_matrix: pd.DataFrame) -> go.Figure:
    """Annotated correlation heatmap with Navy→Slate→Cyan gradient."""
    fig = go.Figure(data=go.Heatmap(
        z=corr_matrix.values,
        x=corr_matrix.columns,
        y=corr_matrix.index,
        colorscale=[
            [0.0, "#1E1B4B"],    # Deep indigo for -1
            [0.25, "#312E81"],
            [0.5, "#1E293B"],    # Slate for 0
            [0.75, "#0E7490"],
            [1.0, "#06B6D4"],    # Cyan for +1
        ],
        zmid=0,
        text=np.round(corr_matrix.values, 2),
        texttemplate="%{text}",
        textfont=dict(color="#F8FAFC", size=11, family="JetBrains Mono, monospace"),
        colorbar=dict(
            tickfont=dict(color=_TEXT_MUTED, size=10),
            title=dict(text="Correlation", font=dict(color=_TEXT, size=11)),
            bgcolor=_BG_CARD,
            bordercolor=_GRID,
        ),
    ))
    fig.update_layout(
        title=dict(text="Correlation Matrix", font=dict(size=16, color="#F8FAFC", family="Inter, sans-serif")),
        xaxis=dict(tickfont=dict(color=_TEXT, size=11)),
        yaxis=dict(tickfont=dict(color=_TEXT, size=11)),
    )
    return apply_common_layout(fig)


def plot_regression_scatter(y: pd.Series, x: pd.Series, regression_result, ticker_y: str, ticker_x: str) -> go.Figure:
    """Scatter plot with semi-transparent indigo dots and cyan regression line."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=x, y=y, mode="markers", name="Log Prices",
        marker=dict(color=_INDIGO_LIGHT, opacity=0.5, size=5, line=dict(width=0)),
    ))
    fig.add_trace(go.Scatter(
        x=x, y=regression_result.fitted_values, mode="lines", name="OLS Fit",
        line=dict(color=_CYAN, width=2.5),
    ))
    # R² annotation
    fig.add_annotation(
        x=0.02, y=0.98, xref="paper", yref="paper",
        text=f"R² = {regression_result.r_squared:.4f}",
        showarrow=False, font=dict(color=_CYAN, size=13, family="JetBrains Mono, monospace"),
        bgcolor="rgba(15,23,42,0.8)", bordercolor=_GRID, borderwidth=1, borderpad=6,
    )
    fig.update_layout(
        title=dict(text=f"{ticker_y} vs {ticker_x}", font=dict(size=15, color="#F8FAFC")),
        xaxis_title=f"{ticker_x} (log price)",
        yaxis_title=f"{ticker_y} (log price)",
    )
    return apply_common_layout(fig)


def plot_residual_timeseries(residuals: pd.Series, ticker_y: str, ticker_x: str) -> go.Figure:
    """Residual time series with emerald line and slate zero-line."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=residuals.index, y=residuals, mode="lines", name="Spread Residual",
        line=dict(color=_EMERALD, width=1.5),
        fill="tozeroy", fillcolor="rgba(16,185,129,0.08)",
    ))
    fig.add_hline(y=0, line_dash="dash", line_color=_TEXT_MUTED, line_width=1)
    fig.update_layout(
        title=dict(text=f"Spread Residual: {ticker_y} / {ticker_x}", font=dict(size=15, color="#F8FAFC")),
        xaxis_title="Date", yaxis_title="Residual",
    )
    return apply_common_layout(fig)


def plot_zscore_timeseries(zscore: pd.Series, threshold: float = 2.0) -> go.Figure:
    """Z-Score chart with indigo line, emerald/rose threshold bands, and area shading."""
    fig = go.Figure()

    # Shaded zone: above +threshold (SELL zone)
    zscore_clean = zscore.dropna()
    sell_zone = zscore_clean.clip(lower=threshold)
    sell_zone[sell_zone <= threshold] = threshold
    fig.add_trace(go.Scatter(
        x=zscore_clean.index, y=sell_zone, mode="lines",
        line=dict(width=0), showlegend=False,
    ))
    fig.add_trace(go.Scatter(
        x=zscore_clean.index, y=[threshold] * len(zscore_clean), mode="lines",
        line=dict(width=0), fill="tonexty", fillcolor="rgba(244,63,94,0.1)",
        showlegend=False,
    ))

    # Shaded zone: below -threshold (BUY zone)
    buy_zone = zscore_clean.clip(upper=-threshold)
    buy_zone[buy_zone >= -threshold] = -threshold
    fig.add_trace(go.Scatter(
        x=zscore_clean.index, y=buy_zone, mode="lines",
        line=dict(width=0), showlegend=False,
    ))
    fig.add_trace(go.Scatter(
        x=zscore_clean.index, y=[-threshold] * len(zscore_clean), mode="lines",
        line=dict(width=0), fill="tonexty", fillcolor="rgba(16,185,129,0.1)",
        showlegend=False,
    ))

    # Main Z-score line
    fig.add_trace(go.Scatter(
        x=zscore_clean.index, y=zscore_clean, mode="lines", name="Z-Score",
        line=dict(color=_INDIGO, width=2),
    ))

    # Threshold lines
    fig.add_hline(y=threshold, line_dash="dash", line_color=_ROSE, line_width=1,
                  annotation_text=f"+{threshold:.1f}σ", annotation_font=dict(color=_ROSE, size=10))
    fig.add_hline(y=-threshold, line_dash="dash", line_color=_EMERALD, line_width=1,
                  annotation_text=f"-{threshold:.1f}σ", annotation_font=dict(color=_EMERALD, size=10))
    fig.add_hline(y=0, line_dash="dot", line_color=_TEXT_MUTED, line_width=1)

    fig.update_layout(
        title=dict(text="Z-Score Time Series", font=dict(size=15, color="#F8FAFC")),
        xaxis_title="Date", yaxis_title="Z-Score (σ)",
    )
    return apply_common_layout(fig)


def plot_price_comparison(close_prices: pd.DataFrame, ticker_a: str, ticker_b: str) -> go.Figure:
    """Dual-axis price comparison with indigo/cyan colors."""
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    if ticker_a in close_prices.columns:
        fig.add_trace(go.Scatter(
            x=close_prices.index, y=close_prices[ticker_a], name=ticker_a,
            line=dict(color=_INDIGO, width=1.8),
        ), secondary_y=False)
    if ticker_b in close_prices.columns:
        fig.add_trace(go.Scatter(
            x=close_prices.index, y=close_prices[ticker_b], name=ticker_b,
            line=dict(color=_CYAN, width=1.8),
        ), secondary_y=True)
    fig.update_layout(
        title=dict(text=f"Price Comparison: {ticker_a} vs {ticker_b}", font=dict(size=15, color="#F8FAFC")),
    )
    fig.update_yaxes(title_text=f"{ticker_a}", secondary_y=False, title_font=dict(color=_INDIGO))
    fig.update_yaxes(title_text=f"{ticker_b}", secondary_y=True, title_font=dict(color=_CYAN))
    return apply_common_layout(fig)


def plot_rolling_beta(rolling_df: pd.DataFrame, ticker_y: str, ticker_x: str) -> go.Figure:
    """Rolling hedge ratio (β) over time in amber."""
    fig = go.Figure()
    if 'beta' in rolling_df.columns:
        fig.add_trace(go.Scatter(
            x=rolling_df.index, y=rolling_df['beta'], mode="lines", name="Rolling β",
            line=dict(color=_AMBER, width=1.8),
            fill="tozeroy", fillcolor="rgba(245,158,11,0.06)",
        ))
    fig.update_layout(
        title=dict(text=f"Rolling Hedge Ratio β: {ticker_y} / {ticker_x}", font=dict(size=15, color="#F8FAFC")),
        xaxis_title="Date", yaxis_title="Beta (β)",
    )
    return apply_common_layout(fig)


def plot_cumulative_returns(cum_returns: pd.DataFrame) -> go.Figure:
    """Multi-line cumulative returns chart with the full color palette."""
    fig = go.Figure()
    for idx, col in enumerate(cum_returns.columns):
        color = _MULTI_COLORS[idx % len(_MULTI_COLORS)]
        fig.add_trace(go.Scatter(
            x=cum_returns.index, y=cum_returns[col] * 100, mode="lines", name=col,
            line=dict(color=color, width=1.5),
        ))
    fig.add_hline(y=0, line_dash="dot", line_color=_TEXT_MUTED, line_width=1)
    fig.update_layout(
        title=dict(text="Cumulative Returns (%)", font=dict(size=15, color="#F8FAFC")),
        xaxis_title="Date", yaxis_title="Return (%)",
    )
    return apply_common_layout(fig)


def plot_rolling_correlation(rolling_corr: pd.Series, ticker_a: str, ticker_b: str) -> go.Figure:
    """Rolling correlation chart in cyan."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=rolling_corr.index, y=rolling_corr, mode="lines", name="Correlation",
        line=dict(color=_CYAN, width=1.8),
        fill="tozeroy", fillcolor="rgba(6,182,212,0.06)",
    ))
    fig.add_hline(y=0, line_dash="dot", line_color=_TEXT_MUTED, line_width=1)
    fig.update_layout(
        title=dict(text=f"Rolling Correlation: {ticker_a} & {ticker_b}", font=dict(size=15, color="#F8FAFC")),
        xaxis_title="Date", yaxis_title="Pearson Correlation",
    )
    return apply_common_layout(fig)


def plot_residual_distribution(residuals: pd.Series) -> go.Figure:
    """Residual distribution histogram with emerald bars."""
    clean_resid = residuals.dropna()
    fig = go.Figure()
    fig.add_trace(go.Histogram(
        x=clean_resid, name="Residuals", nbinsx=50,
        marker=dict(color=_EMERALD, line=dict(color="rgba(16,185,129,0.4)", width=1)),
        opacity=0.75,
    ))
    fig.update_layout(
        title=dict(text="Residual Distribution", font=dict(size=15, color="#F8FAFC")),
        xaxis_title="Residual", yaxis_title="Frequency",
    )
    return apply_common_layout(fig)


def plot_backtest_equity_curve(
    equity_curve: pd.Series, ticker_y: str, ticker_x: str
) -> go.Figure:
    """Strategy equity curve with indigo line and gradient area fill.

    Args:
        equity_curve: Series of cumulative return values.
        ticker_y: Dependent asset symbol.
        ticker_x: Independent asset symbol.

    Returns:
        Plotly Figure object.
    """
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=equity_curve.index,
            y=equity_curve * 100.0,
            mode="lines",
            name="Strategy Return (%)",
            line=dict(color=_INDIGO, width=2),
            fill="tozeroy",
            fillcolor="rgba(99,102,241,0.1)",
        )
    )
    fig.add_hline(y=0, line_dash="dash", line_color=_TEXT_MUTED, line_width=1)
    fig.update_layout(
        title=dict(text=f"Strategy Cumulative Return: {ticker_y} / {ticker_x}", font=dict(size=15, color="#F8FAFC")),
        xaxis_title="Date",
        yaxis_title="Cumulative Return (%)",
    )
    return apply_common_layout(fig)
