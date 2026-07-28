"""
Premium dark-mode theme for the Pairs Trading & Relative Value Scanner.

Injects custom CSS matching the Lovable app design:
  - Glassmorphic card surfaces
  - Google Fonts (Inter + JetBrains Mono)
  - Indigo/Cyan accent palette
  - Signal badges with glow (BUY=emerald, SELL=rose, HOLD=amber)
  - Styled metric cards, tabs, tables, sidebar
"""

import streamlit as st

# ---------------------------------------------------------------------------
# Design Tokens
# ---------------------------------------------------------------------------

COLORS = {
    "bg_root": "#090D16",
    "bg_card": "#111827",
    "bg_sidebar": "#0B0F19",
    "border": "#1E293B",
    "border_hover": "#334155",
    "primary": "#6366F1",       # Indigo
    "primary_light": "#818CF8",
    "secondary": "#06B6D4",     # Cyan
    "buy": "#10B981",           # Emerald
    "buy_bg": "rgba(16,185,129,0.12)",
    "buy_border": "rgba(16,185,129,0.3)",
    "sell": "#F43F5E",          # Rose
    "sell_bg": "rgba(244,63,94,0.12)",
    "sell_border": "rgba(244,63,94,0.3)",
    "hold": "#F59E0B",          # Amber
    "hold_bg": "rgba(245,158,11,0.12)",
    "hold_border": "rgba(245,158,11,0.3)",
    "text_primary": "#F8FAFC",
    "text_secondary": "#94A3B8",
    "text_muted": "#64748B",
}

# Plotly chart color sequence matching Lovable palette
CHART_COLORS = [
    "#6366F1",  # Indigo
    "#06B6D4",  # Cyan
    "#10B981",  # Emerald
    "#F59E0B",  # Amber
    "#F43F5E",  # Rose
    "#8B5CF6",  # Violet
    "#EC4899",  # Pink
    "#14B8A6",  # Teal
    "#F97316",  # Orange
    "#3B82F6",  # Blue
]


def inject_theme():
    """Inject the full premium CSS theme into the Streamlit app."""

    st.markdown("""
    <style>
    /* ===== Google Fonts ===== */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&family=JetBrains+Mono:wght@400;500;600;700&display=swap');

    /* ===== Root Dark Background ===== */
    .stApp, .main .block-container {
        background-color: #090D16 !important;
        color: #F8FAFC !important;
    }

    /* ===== Sidebar ===== */
    section[data-testid="stSidebar"] {
        background-color: #0B0F19 !important;
        border-right: 1px solid #1E293B !important;
    }
    section[data-testid="stSidebar"] .stMarkdown p,
    section[data-testid="stSidebar"] label {
        color: #CBD5E1 !important;
    }
    section[data-testid="stSidebar"] .stSelectbox label,
    section[data-testid="stSidebar"] .stMultiSelect label,
    section[data-testid="stSidebar"] .stSlider label {
        color: #94A3B8 !important;
        font-weight: 600 !important;
    }

    /* ===== Sidebar Button ===== */
    section[data-testid="stSidebar"] .stButton > button[kind="primary"],
    section[data-testid="stSidebar"] .stButton > button {
        background: linear-gradient(135deg, #6366F1, #06B6D4) !important;
        color: white !important;
        border: none !important;
        border-radius: 10px !important;
        font-weight: 700 !important;
        padding: 0.6rem 1.5rem !important;
        width: 100% !important;
        transition: all 0.2s ease !important;
        box-shadow: 0 4px 15px rgba(99,102,241,0.25) !important;
    }
    section[data-testid="stSidebar"] .stButton > button:hover {
        transform: translateY(-1px) !important;
        box-shadow: 0 6px 20px rgba(99,102,241,0.35) !important;
    }

    /* ===== Tabs ===== */
    .stTabs [data-baseweb="tab-list"] {
        gap: 0 !important;
        background-color: #0F172A !important;
        border-radius: 12px !important;
        padding: 4px !important;
        border: 1px solid #1E293B !important;
    }
    .stTabs [data-baseweb="tab"] {
        color: #94A3B8 !important;
        font-family: 'Inter', sans-serif !important;
        font-weight: 500 !important;
        font-size: 0.85rem !important;
        border-radius: 8px !important;
        padding: 8px 16px !important;
        transition: all 0.2s ease !important;
    }
    .stTabs [aria-selected="true"] {
        background-color: #1E293B !important;
        color: #F8FAFC !important;
        font-weight: 600 !important;
        box-shadow: 0 2px 8px rgba(99,102,241,0.2) !important;
    }
    .stTabs [data-baseweb="tab-highlight"] {
        background-color: #6366F1 !important;
        height: 3px !important;
        border-radius: 3px !important;
    }
    .stTabs [data-baseweb="tab-border"] {
        display: none !important;
    }

    /* ===== Metric Cards (native st.metric) ===== */
    div[data-testid="stMetric"] {
        background: linear-gradient(145deg, rgba(17,24,39,0.8), rgba(15,23,42,0.6)) !important;
        border: 1px solid #1E293B !important;
        border-radius: 14px !important;
        padding: 20px 24px !important;
        backdrop-filter: blur(12px) !important;
        -webkit-backdrop-filter: blur(12px) !important;
        transition: all 0.25s ease !important;
    }
    div[data-testid="stMetric"]:hover {
        border-color: #334155 !important;
        transform: translateY(-2px) !important;
        box-shadow: 0 8px 25px rgba(0,0,0,0.3) !important;
    }
    div[data-testid="stMetric"] label {
        color: #94A3B8 !important;
        font-family: 'Inter', sans-serif !important;
        font-size: 0.75rem !important;
        font-weight: 600 !important;
        text-transform: uppercase !important;
        letter-spacing: 0.06em !important;
    }
    div[data-testid="stMetric"] div[data-testid="stMetricValue"] {
        color: #F8FAFC !important;
        font-family: 'JetBrains Mono', monospace !important;
        font-size: 1.8rem !important;
        font-weight: 700 !important;
    }
    div[data-testid="stMetric"] div[data-testid="stMetricDelta"] {
        font-family: 'JetBrains Mono', monospace !important;
    }

    /* ===== DataFrames / Tables ===== */
    .stDataFrame, div[data-testid="stDataFrame"] {
        border-radius: 12px !important;
        overflow: hidden !important;
        border: 1px solid #1E293B !important;
    }
    div[data-testid="stDataFrame"] > div {
        background-color: #111827 !important;
    }

    /* ===== Expander ===== */
    .streamlit-expanderHeader {
        background-color: #111827 !important;
        border: 1px solid #1E293B !important;
        border-radius: 10px !important;
        color: #CBD5E1 !important;
        font-family: 'Inter', sans-serif !important;
        font-weight: 600 !important;
    }
    .streamlit-expanderContent {
        background-color: #0F172A !important;
        border: 1px solid #1E293B !important;
        border-top: none !important;
        border-radius: 0 0 10px 10px !important;
        color: #CBD5E1 !important;
    }

    /* ===== Inputs / Selects ===== */
    .stSelectbox > div > div,
    .stMultiSelect > div > div,
    .stTextInput > div > div > input {
        background-color: #1E293B !important;
        color: #F8FAFC !important;
        border: 1px solid #334155 !important;
        border-radius: 8px !important;
        font-family: 'Inter', sans-serif !important;
    }

    /* ===== Slider ===== */
    .stSlider > div > div > div > div {
        background-color: #6366F1 !important;
    }

    /* ===== Toggle ===== */
    div[data-testid="stToggle"] label span {
        color: #94A3B8 !important;
    }

    /* ===== Info / Success / Error boxes ===== */
    .stAlert {
        background-color: #111827 !important;
        border: 1px solid #1E293B !important;
        border-radius: 10px !important;
        color: #CBD5E1 !important;
        font-family: 'Inter', sans-serif !important;
    }

    /* ===== Spinner ===== */
    .stSpinner > div {
        border-top-color: #6366F1 !important;
    }

    /* ===== Scrollbar ===== */
    ::-webkit-scrollbar {
        width: 6px;
        height: 6px;
    }
    ::-webkit-scrollbar-track {
        background: #0B0F19;
    }
    ::-webkit-scrollbar-thumb {
        background: #334155;
        border-radius: 3px;
    }
    ::-webkit-scrollbar-thumb:hover {
        background: #475569;
    }

    /* ===== Captions ===== */
    .stCaption, .stMarkdown small {
        color: #64748B !important;
        font-family: 'Inter', sans-serif !important;
    }

    /* ===== Headers ===== */
    h1, h2, h3, h4, h5, h6 {
        color: #F8FAFC !important;
        font-family: 'Inter', sans-serif !important;
    }
    h1 { font-weight: 800 !important; letter-spacing: -0.02em !important; }
    h2 { font-weight: 700 !important; }
    h3 { font-weight: 600 !important; }

    /* ===== Links ===== */
    a { color: #06B6D4 !important; }
    a:hover { color: #22D3EE !important; }

    /* ===== Plotly chart containers ===== */
    .js-plotly-plot .plotly .modebar {
        background: transparent !important;
    }
    .js-plotly-plot .plotly .modebar-btn path {
        fill: #64748B !important;
    }
    .js-plotly-plot .plotly .modebar-btn:hover path {
        fill: #CBD5E1 !important;
    }

    /* ===== Hide Streamlit branding ===== */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header[data-testid="stHeader"] {
        background-color: #090D16 !important;
        border-bottom: 1px solid #1E293B !important;
    }
    </style>
    """, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Reusable HTML Components
# ---------------------------------------------------------------------------

def render_signal_badge(signal: str) -> str:
    """Return HTML for a glowing signal badge.

    Args:
        signal: 'BUY', 'SELL', or 'HOLD'.

    Returns:
        HTML string for the badge.
    """
    styles = {
        "BUY": f"background:{COLORS['buy_bg']};color:{COLORS['buy']};border:1px solid {COLORS['buy_border']};box-shadow:0 0 12px {COLORS['buy_border']};",
        "SELL": f"background:{COLORS['sell_bg']};color:{COLORS['sell']};border:1px solid {COLORS['sell_border']};box-shadow:0 0 12px {COLORS['sell_border']};",
        "HOLD": f"background:{COLORS['hold_bg']};color:{COLORS['hold']};border:1px solid {COLORS['hold_border']};box-shadow:0 0 8px {COLORS['hold_border']};",
    }
    style = styles.get(signal, styles["HOLD"])
    return (
        f'<span style="display:inline-block;padding:4px 14px;border-radius:20px;'
        f'font-family:Inter,sans-serif;font-size:0.75rem;font-weight:700;'
        f'text-transform:uppercase;letter-spacing:0.08em;{style}">'
        f'{signal}</span>'
    )


def render_large_signal(signal: str, zscore: float) -> str:
    """Return HTML for a large centered signal display with glow.

    Args:
        signal: 'BUY', 'SELL', or 'HOLD'.
        zscore: Current Z-Score value.

    Returns:
        HTML string for full-width signal card.
    """
    color_map = {"BUY": COLORS["buy"], "SELL": COLORS["sell"], "HOLD": COLORS["hold"]}
    bg_map = {"BUY": COLORS["buy_bg"], "SELL": COLORS["sell_bg"], "HOLD": COLORS["hold_bg"]}
    border_map = {"BUY": COLORS["buy_border"], "SELL": COLORS["sell_border"], "HOLD": COLORS["hold_border"]}

    color = color_map.get(signal, COLORS["hold"])
    bg = bg_map.get(signal, COLORS["hold_bg"])
    border = border_map.get(signal, COLORS["hold_border"])

    return f"""
    <div style="
        text-align:center;
        padding:32px 24px;
        margin:16px 0;
        border-radius:16px;
        background:linear-gradient(145deg, {bg}, rgba(17,24,39,0.6));
        border:1px solid {border};
        box-shadow:0 0 30px {border};
        backdrop-filter:blur(12px);
    ">
        <div style="font-family:'Inter',sans-serif;font-size:0.8rem;font-weight:600;
                    color:#94A3B8;text-transform:uppercase;letter-spacing:0.1em;margin-bottom:8px;">
            Current Signal
        </div>
        <div style="font-family:'JetBrains Mono',monospace;font-size:3rem;font-weight:800;
                    color:{color};text-shadow:0 0 20px {border};letter-spacing:-0.02em;">
            {signal}
        </div>
        <div style="font-family:'JetBrains Mono',monospace;font-size:1.2rem;font-weight:500;
                    color:#94A3B8;margin-top:8px;">
            Z-Score: <span style="color:{color};font-weight:700;">{zscore:+.2f}σ</span>
        </div>
    </div>
    """


def render_stat_card(label: str, value: str, icon: str = "📊") -> str:
    """Return HTML for a glassmorphic statistics card.

    Args:
        label: Card title/label.
        value: Displayed value.
        icon: Emoji icon.

    Returns:
        HTML string for the card.
    """
    return f"""
    <div style="
        background:linear-gradient(145deg, rgba(17,24,39,0.8), rgba(15,23,42,0.6));
        border:1px solid #1E293B;
        border-radius:14px;
        padding:20px 24px;
        backdrop-filter:blur(12px);
        -webkit-backdrop-filter:blur(12px);
        transition:all 0.25s ease;
        margin-bottom:12px;
    ">
        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">
            <span style="font-family:'Inter',sans-serif;font-size:0.75rem;font-weight:600;
                        color:#94A3B8;text-transform:uppercase;letter-spacing:0.06em;">
                {label}
            </span>
            <span style="background:rgba(99,102,241,0.1);padding:6px 8px;border-radius:8px;font-size:1rem;">
                {icon}
            </span>
        </div>
        <div style="font-family:'JetBrains Mono',monospace;font-size:1.6rem;font-weight:700;
                    color:#F8FAFC;letter-spacing:-0.01em;">
            {value}
        </div>
    </div>
    """


def render_pair_stats_card(stats: dict) -> str:
    """Return HTML for a detailed pair statistics card.

    Args:
        stats: Dictionary of statistic name -> value pairs.

    Returns:
        HTML string for the stats card.
    """
    rows = ""
    for key, val in stats.items():
        # Color cointegrated status
        if isinstance(val, bool):
            val_color = COLORS["buy"] if val else COLORS["sell"]
            val_str = "Yes ✓" if val else "No ✗"
        elif key == "Direction":
            val_color = COLORS["secondary"]
            val_str = str(val)
        else:
            val_color = "#F8FAFC"
            val_str = str(val)

        rows += f"""
        <div style="display:flex;justify-content:space-between;align-items:center;
                    padding:10px 0;border-bottom:1px solid rgba(30,41,59,0.5);">
            <span style="font-family:'Inter',sans-serif;font-size:0.82rem;font-weight:500;color:#94A3B8;">
                {key}
            </span>
            <span style="font-family:'JetBrains Mono',monospace;font-size:0.85rem;font-weight:600;color:{val_color};">
                {val_str}
            </span>
        </div>
        """

    return f"""
    <div style="
        background:linear-gradient(145deg, rgba(17,24,39,0.8), rgba(15,23,42,0.6));
        border:1px solid #1E293B;
        border-radius:14px;
        padding:20px 24px;
        backdrop-filter:blur(12px);
        -webkit-backdrop-filter:blur(12px);
    ">
        <div style="font-family:'Inter',sans-serif;font-size:0.9rem;font-weight:700;
                    color:#F8FAFC;margin-bottom:12px;padding-bottom:8px;
                    border-bottom:2px solid rgba(99,102,241,0.3);">
            📋 Pair Statistics
        </div>
        {rows}
    </div>
    """


def render_empty_state() -> str:
    """Return HTML for the empty/pre-scan state card."""
    return """
    <div style="
        text-align:center;
        padding:80px 40px;
        margin:40px auto;
        max-width:640px;
        border-radius:20px;
        background:linear-gradient(145deg, rgba(17,24,39,0.6), rgba(15,23,42,0.4));
        border:1px solid #1E293B;
        backdrop-filter:blur(12px);
    ">
        <div style="font-size:3rem;margin-bottom:16px;">📊</div>
        <div style="font-family:'Inter',sans-serif;font-size:1.4rem;font-weight:700;
                    color:#F8FAFC;margin-bottom:12px;">
            Nothing scanned yet
        </div>
        <div style="font-family:'Inter',sans-serif;font-size:0.9rem;font-weight:400;
                    color:#94A3B8;line-height:1.6;max-width:480px;margin:0 auto;">
            Configure the universe and parameters in the sidebar, then hit
            <span style="color:#6366F1;font-weight:600;">Run Scanner</span>
            to download adjusted closes and build every pair.
        </div>
    </div>
    """


def render_sidebar_header() -> str:
    """Return HTML for the branded sidebar header."""
    return """
    <div style="padding:8px 0 20px 0;margin-bottom:16px;border-bottom:1px solid #1E293B;">
        <div style="font-family:'Inter',sans-serif;font-size:1.5rem;font-weight:800;
                    letter-spacing:-0.03em;">
            <span style="background:linear-gradient(135deg,#6366F1,#06B6D4);
                        -webkit-background-clip:text;-webkit-text-fill-color:transparent;
                        background-clip:text;">
                RV Scanner
            </span>
        </div>
        <div style="display:flex;align-items:center;gap:8px;margin-top:8px;">
            <span style="display:inline-block;padding:2px 10px;border-radius:20px;
                        font-family:'JetBrains Mono',monospace;font-size:0.65rem;font-weight:600;
                        background:rgba(99,102,241,0.15);color:#818CF8;border:1px solid rgba(99,102,241,0.3);">
                v2.0-live
            </span>
            <span style="display:flex;align-items:center;gap:4px;font-family:'Inter',sans-serif;
                        font-size:0.7rem;color:#94A3B8;">
                <span style="position:relative;display:inline-flex;width:8px;height:8px;">
                    <span style="position:absolute;display:inline-flex;width:100%;height:100%;
                                border-radius:50%;background:#10B981;opacity:0.6;
                                animation:ping 1.5s cubic-bezier(0,0,0.2,1) infinite;"></span>
                    <span style="position:relative;display:inline-flex;width:8px;height:8px;
                                border-radius:50%;background:#10B981;"></span>
                </span>
                Market Data: Active
            </span>
        </div>
    </div>
    <style>
    @keyframes ping {
        75%, 100% { transform: scale(2); opacity: 0; }
    }
    </style>
    """


def render_backtest_stats_card(stats: dict) -> str:
    """Return HTML for backtest statistics in a styled card.

    Args:
        stats: Dictionary of stat name -> value.

    Returns:
        HTML string.
    """
    rows = ""
    for key, val in stats.items():
        val_str = str(val)
        # Color positive green, negative red
        if "%" in val_str:
            try:
                num = float(val_str.replace("%", ""))
                val_color = COLORS["buy"] if num >= 0 else COLORS["sell"]
            except ValueError:
                val_color = "#F8FAFC"
        elif key == "Sharpe Ratio":
            try:
                num = float(val)
                val_color = COLORS["buy"] if num >= 0 else COLORS["sell"]
            except (ValueError, TypeError):
                val_color = "#F8FAFC"
        else:
            val_color = "#F8FAFC"

        rows += f"""
        <div style="display:flex;justify-content:space-between;align-items:center;
                    padding:10px 0;border-bottom:1px solid rgba(30,41,59,0.5);">
            <span style="font-family:'Inter',sans-serif;font-size:0.82rem;font-weight:500;color:#94A3B8;">
                {key}
            </span>
            <span style="font-family:'JetBrains Mono',monospace;font-size:0.85rem;font-weight:600;color:{val_color};">
                {val_str}
            </span>
        </div>
        """

    return f"""
    <div style="
        background:linear-gradient(145deg, rgba(17,24,39,0.8), rgba(15,23,42,0.6));
        border:1px solid #1E293B;
        border-radius:14px;
        padding:20px 24px;
        backdrop-filter:blur(12px);
        -webkit-backdrop-filter:blur(12px);
    ">
        <div style="font-family:'Inter',sans-serif;font-size:0.9rem;font-weight:700;
                    color:#F8FAFC;margin-bottom:12px;padding-bottom:8px;
                    border-bottom:2px solid rgba(99,102,241,0.3);">
            📊 Detailed Backtest Summary
        </div>
        {rows}
    </div>
    """
