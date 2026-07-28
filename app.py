"""
Pairs Trading & Relative Value Scanner — Premium Streamlit Dashboard.

Design: Matches the Lovable app (relativ-v.lovable.app) with glassmorphic
dark-mode UI, indigo/cyan accent palette, Inter + JetBrains Mono fonts,
signal badges with glow effects, and premium chart styling.
"""

import sys
import os

# Ensure project root is in sys.path
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import streamlit as st
import pandas as pd
import numpy as np

try:
    from utils.config import ScannerConfig, SECTOR_MAP, DEFAULT_TICKERS
    from data.downloader import download_prices
    from data.cleaner import clean_prices, get_close_prices, get_log_prices
    from analytics.returns import calculate_returns, calculate_cumulative_returns
    from analytics.correlation import (
        compute_correlation_matrix, find_correlated_pairs, compute_rolling_correlation,
    )
    from analytics.regression import fit_ols, rolling_ols
    from analytics.residuals import compute_rolling_residuals, compute_ou_half_life
    from analytics.zscore import compute_zscore
    from analytics.cointegration import test_cointegration
    from analytics.scanner import scan_all_pairs, generate_signal
    from analytics.backtest import run_pair_backtest
    from dashboard.charts import (
        plot_correlation_heatmap, plot_regression_scatter,
        plot_residual_timeseries, plot_zscore_timeseries,
        plot_price_comparison, plot_rolling_beta,
        plot_cumulative_returns, plot_rolling_correlation,
        plot_residual_distribution, plot_backtest_equity_curve,
    )
    from dashboard.tables import (
        format_scanner_results, format_pair_statistics,
        format_backtest_statistics, get_signal_column_config,
    )
    from dashboard.theme import (
        inject_theme, render_signal_badge, render_large_signal,
        render_stat_card, render_pair_stats_card, render_empty_state,
        render_sidebar_header, render_backtest_stats_card, COLORS,
    )
except Exception as e:
    st.error(f"Error importing project modules: {e}")
    st.stop()

# ---------------------------------------------------------------------------
# Page Config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="RV Scanner — Relative Value Pair Trading Analytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Inject the premium theme
inject_theme()

# ---------------------------------------------------------------------------
# Session State
# ---------------------------------------------------------------------------
if "scan_results" not in st.session_state:
    st.session_state.scan_results = None
if "close_prices" not in st.session_state:
    st.session_state.close_prices = None

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown(render_sidebar_header(), unsafe_allow_html=True)

    with st.expander("ℹ️ Methodology", expanded=False):
        st.markdown("""
        **Quantitative Pipeline:**
        - **Bi-directional Engle-Granger** cointegration (tests both directions)
        - **FDR Correction** (Benjamini-Hochberg) controls false discoveries
        - **Out-of-sample Rolling OLS** — β trained on $[t-W, t-1]$, no look-ahead
        - **OU Half-Life** — Ornstein-Uhlenbeck mean-reversion speed
        - **Backtesting** — out-of-sample simulation with transaction costs
        """)

    st.markdown(f"""<p style="font-family:Inter,sans-serif;font-size:0.75rem;font-weight:600;
                color:#94A3B8;text-transform:uppercase;letter-spacing:0.06em;margin:16px 0 4px 0;">
                Ticker Universe</p>""", unsafe_allow_html=True)
    tickers = st.multiselect(
        "Ticker Universe",
        options=DEFAULT_TICKERS,
        default=DEFAULT_TICKERS[:10] if len(DEFAULT_TICKERS) >= 10 else DEFAULT_TICKERS,
        label_visibility="collapsed",
    )

    lookback_period = st.selectbox("Lookback Period", ['6mo', '1y', '2y', '5y'], index=2)
    rolling_window = st.slider("Rolling Window", 20, 120, 60)
    zscore_threshold = st.slider("Z-Score Threshold", 1.0, 3.0, 2.0, 0.1)
    min_correlation = st.slider("Min Correlation", 0.30, 0.90, 0.50, 0.05)
    filter_sector = st.toggle("Sector Neutrality", value=True)
    coint_filter = st.toggle("Cointegration Filter", value=True)

    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)

    if st.button("🚀 Run Scanner", type="primary", use_container_width=True):
        if len(tickers) < 2:
            st.error("Select at least 2 tickers.")
        else:
            with st.spinner("Downloading data and running scanner..."):
                try:
                    @st.cache_data(ttl=3600)
                    def get_data(t, p):
                        df = download_prices(list(t), p, '1d')
                        df = clean_prices(df)
                        return get_close_prices(df, list(t))

                    close_px = get_data(tuple(tickers), lookback_period)
                    st.session_state.close_prices = close_px

                    config = ScannerConfig(
                        tickers=list(tickers),
                        lookback_period=lookback_period,
                        rolling_window=rolling_window,
                        zscore_threshold=zscore_threshold,
                        min_correlation=min_correlation,
                        filter_by_cointegration=coint_filter,
                        filter_by_sector=filter_sector,
                    )

                    results_df = scan_all_pairs(close_px, config)
                    st.session_state.scan_results = results_df
                    st.success("Scan complete!")
                except Exception as e:
                    st.error(f"Error during scan: {e}")

# ---------------------------------------------------------------------------
# Main Content Header
# ---------------------------------------------------------------------------
st.markdown("""
<div style="margin-bottom:8px;">
    <h1 style="font-family:'Inter',sans-serif;font-size:1.8rem;font-weight:800;
               letter-spacing:-0.03em;margin:0;padding:0;">
        <span style="background:linear-gradient(135deg,#6366F1,#06B6D4);
                    -webkit-background-clip:text;-webkit-text-fill-color:transparent;
                    background-clip:text;">Relative Value Scanner</span>
    </h1>
    <p style="font-family:'Inter',sans-serif;font-size:0.88rem;color:#94A3B8;margin:4px 0 0 0;">
        Rolling out-of-sample hedge ratios, residual Z-scores and Engle-Granger cointegration
        across an equity universe.
    </p>
</div>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Pre-scan empty state
# ---------------------------------------------------------------------------
if st.session_state.scan_results is None or st.session_state.close_prices is None:
    st.markdown(render_empty_state(), unsafe_allow_html=True)
    st.stop()

scan_df = st.session_state.scan_results
close_prices = st.session_state.close_prices

# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------
tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs([
    "📊 Overview", "🔗 Correlation", "📈 Regression",
    "📉 Residuals", "⚡ Z-Score & Signals", "🏆 Opportunities",
    "📈 Strategy Backtest",
])

# ===== Tab 1: Overview =====
with tab1:
    st.caption("High-level summary of the latest scanner run.")

    total_pairs = len(scan_df)
    active_signals = (
        len(scan_df[scan_df['Signal'].isin(['BUY', 'SELL'])])
        if not scan_df.empty and 'Signal' in scan_df.columns else 0
    )
    avg_zscore = (
        scan_df['Z_Score'].abs().mean()
        if not scan_df.empty and 'Z_Score' in scan_df.columns else 0
    )

    strongest_signal = "N/A"
    strongest_z = 0.0
    if not scan_df.empty and 'Z_Score' in scan_df.columns:
        idx_max = scan_df['Z_Score'].abs().idxmax()
        if pd.notna(idx_max):
            row = scan_df.loc[idx_max]
            strongest_signal = f"{row.get('Ticker_A', '')} / {row.get('Ticker_B', '')}"
            strongest_z = row['Z_Score']

    # KPI Row
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Pairs Scanned", total_pairs)
    k2.metric("Active Signals", active_signals)
    k3.metric("Avg |Z-Score|", f"{avg_zscore:.2f}σ")
    k4.metric("Strongest Signal", f"{strongest_signal} ({strongest_z:+.2f})")

    st.markdown("<div style='height:16px'></div>", unsafe_allow_html=True)

    # Top Opportunities
    st.markdown("""<h3 style="font-size:1.1rem;font-weight:700;margin:0 0 8px 0;">
    🏆 Top Opportunities</h3>""", unsafe_allow_html=True)

    if not scan_df.empty:
        top_10 = scan_df.copy()
        if 'Z_Score' in top_10.columns:
            top_10['Abs_Z'] = top_10['Z_Score'].abs()
            top_10 = top_10.sort_values('Abs_Z', ascending=False).drop(columns=['Abs_Z']).head(10)

        st.dataframe(
            format_scanner_results(top_10),
            column_config=get_signal_column_config(),
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("No pairs found matching the current criteria.")

    st.markdown("<div style='height:16px'></div>", unsafe_allow_html=True)

    st.markdown("""<h3 style="font-size:1.1rem;font-weight:700;margin:0 0 8px 0;">
    📈 Cumulative Returns</h3>""", unsafe_allow_html=True)
    try:
        returns = calculate_returns(close_prices)
        cum_returns = calculate_cumulative_returns(returns)
        st.plotly_chart(plot_cumulative_returns(cum_returns), use_container_width=True)
    except Exception as e:
        st.error(f"Could not plot returns: {e}")


# ===== Tab 2: Correlation =====
with tab2:
    st.caption("Pairwise Pearson correlation across the ticker universe.")
    try:
        returns = calculate_returns(close_prices)
        corr_matrix = compute_correlation_matrix(returns)
        st.plotly_chart(plot_correlation_heatmap(corr_matrix), use_container_width=True)

        st.markdown("<div style='height:16px'></div>", unsafe_allow_html=True)
        st.markdown("""<h3 style="font-size:1.1rem;font-weight:700;margin:0 0 8px 0;">
        🔄 Rolling Correlation</h3>""", unsafe_allow_html=True)

        col_a, col_b = st.columns(2)
        tkr_a = col_a.selectbox("Ticker A", close_prices.columns.tolist(), index=0, key="corr_a")
        tkr_b = col_b.selectbox("Ticker B", close_prices.columns.tolist(),
                                index=min(1, len(close_prices.columns) - 1), key="corr_b")

        if tkr_a and tkr_b and tkr_a != tkr_b:
            rolling_corr = compute_rolling_correlation(returns, tkr_a, tkr_b, window=rolling_window)
            st.plotly_chart(plot_rolling_correlation(rolling_corr, tkr_a, tkr_b), use_container_width=True)
    except Exception as e:
        st.error(f"Error in correlation analysis: {e}")


# ===== Tab 3: Regression =====
with tab3:
    st.caption("Out-of-sample OLS regression details for a specific pair.")
    col_a, col_b = st.columns(2)
    tkr_y = col_a.selectbox("Dependent (Y)", tickers, index=0, key="reg_y")
    tkr_x = col_b.selectbox("Independent (X)", tickers,
                             index=1 if len(tickers) > 1 else 0, key="reg_x")

    if tkr_y and tkr_x and tkr_y != tkr_x:
        try:
            log_prices = get_log_prices(close_prices)
            y = log_prices[tkr_y]
            x = log_prices[tkr_x]
            reg_result = fit_ols(y, x)
            coint_res = test_cointegration(y, x, 0.05, bidirectional=True)

            c1, c2 = st.columns([2, 1])
            with c1:
                st.plotly_chart(
                    plot_regression_scatter(y, x, reg_result, tkr_y, tkr_x),
                    use_container_width=True,
                )
            with c2:
                stats = format_pair_statistics(reg_result, coint_res, 0.0)
                st.markdown(render_pair_stats_card(stats), unsafe_allow_html=True)

            st.plotly_chart(
                plot_rolling_beta(rolling_ols(y, x, rolling_window, out_of_sample=True), tkr_y, tkr_x),
                use_container_width=True,
            )
            st.plotly_chart(
                plot_price_comparison(close_prices, tkr_y, tkr_x),
                use_container_width=True,
            )
        except Exception as e:
            st.error(f"Error in regression analysis: {e}")


# ===== Tab 4: Residuals =====
with tab4:
    st.caption("Spread residual analysis and mean-reversion diagnostics.")
    col_a, col_b = st.columns(2)
    tkr_y_res = col_a.selectbox("Dependent (Y)", tickers, index=0, key="res_y")
    tkr_x_res = col_b.selectbox("Independent (X)", tickers,
                                 index=1 if len(tickers) > 1 else 0, key="res_x")

    if tkr_y_res and tkr_x_res and tkr_y_res != tkr_x_res:
        try:
            log_prices = get_log_prices(close_prices)
            y = log_prices[tkr_y_res]
            x = log_prices[tkr_x_res]
            roll_res = compute_rolling_residuals(y, x, window=rolling_window)
            residuals = roll_res['residual']

            hl = compute_ou_half_life(residuals)

            st.markdown(
                render_stat_card("Ornstein-Uhlenbeck Half-Life", f"{hl:.1f} days", "⏱️"),
                unsafe_allow_html=True,
            )

            st.plotly_chart(
                plot_residual_timeseries(residuals, tkr_y_res, tkr_x_res),
                use_container_width=True,
            )
            st.plotly_chart(
                plot_residual_distribution(residuals),
                use_container_width=True,
            )
        except Exception as e:
            st.error(f"Error computing residuals: {e}")


# ===== Tab 5: Z-Score & Signals =====
with tab5:
    st.caption("Trading signals derived from the standardised spread residual.")
    col_a, col_b = st.columns(2)
    tkr_y_z = col_a.selectbox("Dependent (Y)", tickers, index=0, key="z_y")
    tkr_x_z = col_b.selectbox("Independent (X)", tickers,
                               index=1 if len(tickers) > 1 else 0, key="z_x")

    if tkr_y_z and tkr_x_z and tkr_y_z != tkr_x_z:
        try:
            log_prices = get_log_prices(close_prices)
            y = log_prices[tkr_y_z]
            x = log_prices[tkr_x_z]
            roll_res = compute_rolling_residuals(y, x, rolling_window)
            zscore = compute_zscore(roll_res['residual'], rolling_window)

            current_z = float(zscore.iloc[-1]) if not zscore.empty else 0.0
            signal = generate_signal(current_z, zscore_threshold)

            st.markdown(render_large_signal(signal, current_z), unsafe_allow_html=True)

            st.plotly_chart(
                plot_zscore_timeseries(zscore, zscore_threshold),
                use_container_width=True,
            )

            # Signal statistics
            st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)
            s1, s2, s3 = st.columns(3)
            z_clean = zscore.dropna()
            s1.metric("Mean Z-Score", f"{z_clean.mean():.2f}σ")
            s2.metric("Std Z-Score", f"{z_clean.std():.2f}σ")
            s3.metric("% Time in Signal",
                       f"{(z_clean.abs() > zscore_threshold).mean() * 100:.1f}%")
        except Exception as e:
            st.error(f"Error computing Z-Score: {e}")


# ===== Tab 6: Opportunities =====
with tab6:
    st.caption("Full scanner results with signal filtering.")

    if not scan_df.empty:
        signal_filter = st.multiselect(
            "Filter by Signal", options=["BUY", "SELL", "HOLD"],
            default=["BUY", "SELL", "HOLD"], key="opp_filter",
        )
        filtered_df = (
            scan_df[scan_df['Signal'].isin(signal_filter)]
            if 'Signal' in scan_df.columns else scan_df
        )

        # Summary row
        s1, s2, s3, s4 = st.columns(4)
        s1.metric("Showing Pairs", len(filtered_df))
        buy_count = len(filtered_df[filtered_df['Signal'] == 'BUY']) if 'Signal' in filtered_df.columns else 0
        sell_count = len(filtered_df[filtered_df['Signal'] == 'SELL']) if 'Signal' in filtered_df.columns else 0
        s2.metric("BUY Signals", buy_count)
        s3.metric("SELL Signals", sell_count)
        s4.metric("Avg Half-Life",
                  f"{filtered_df['Half_Life'].mean():.1f}d" if 'Half_Life' in filtered_df.columns and not filtered_df.empty else "N/A")

        st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)

        st.dataframe(
            format_scanner_results(filtered_df),
            column_config=get_signal_column_config(),
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("No results to display.")


# ===== Tab 7: Strategy Backtest =====
with tab7:
    st.caption("Out-of-sample backtest simulation with transaction costs and equity curve.")
    col_a, col_b = st.columns(2)
    tkr_y_bt = col_a.selectbox("Dependent (Y)", tickers, index=0, key="bt_y")
    tkr_x_bt = col_b.selectbox("Independent (X)", tickers,
                                index=1 if len(tickers) > 1 else 0, key="bt_x")

    c_e, c_x, c_cost = st.columns(3)
    bt_entry = c_e.slider("Entry Z-Threshold", 1.0, 3.0, float(zscore_threshold), 0.1, key="bt_entry")
    bt_exit = c_x.slider("Exit Z-Threshold", 0.0, 1.0, 0.0, 0.1, key="bt_exit")
    bt_cost = c_cost.slider("Txn Cost (bps)", 0.0, 20.0, 5.0, 1.0, key="bt_cost")

    if tkr_y_bt and tkr_x_bt and tkr_y_bt != tkr_x_bt:
        try:
            log_prices = get_log_prices(close_prices)
            y = log_prices[tkr_y_bt]
            x = log_prices[tkr_x_bt]

            roll_res = compute_rolling_residuals(y, x, window=rolling_window)
            residuals = roll_res['residual']
            zscore = compute_zscore(residuals, rolling_window)
            beta_series = roll_res['beta']

            bt_res = run_pair_backtest(
                close_prices=close_prices,
                ticker_y=tkr_y_bt,
                ticker_x=tkr_x_bt,
                beta=beta_series,
                zscores=zscore,
                entry_threshold=bt_entry,
                exit_threshold=bt_exit,
                transaction_cost_bps=bt_cost,
            )

            # KPI Row
            k1, k2, k3, k4, k5 = st.columns(5)
            k1.metric("Total Return", f"{bt_res.total_return * 100:+.2f}%")
            k2.metric("Sharpe Ratio", f"{bt_res.sharpe_ratio:.2f}")
            k3.metric("Max Drawdown", f"{bt_res.max_drawdown * 100:.2f}%")
            k4.metric("Win Rate", f"{bt_res.win_rate * 100:.1f}%")
            k5.metric("Trades", f"{bt_res.num_trades}")

            st.plotly_chart(
                plot_backtest_equity_curve(bt_res.equity_curve, tkr_y_bt, tkr_x_bt),
                use_container_width=True,
            )

            with st.expander("📊 Detailed Backtest Summary"):
                stats = format_backtest_statistics(bt_res)
                st.markdown(render_backtest_stats_card(stats), unsafe_allow_html=True)

        except Exception as e:
            st.error(f"Error executing backtest: {e}")
