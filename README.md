# 📊 Pairs Trading & Relative Value Scanner

A Python-based quantitative finance tool that identifies relative mispricing between statistically correlated equity pairs using rolling linear regression, residual analysis, Z-score normalisation, cointegration testing, and Ornstein-Uhlenbeck half-life estimation. Built with an interactive Streamlit dashboard for real-time market analytics and automated signal generation.

---

## What is Relative Value / Pairs Trading?

Instead of predicting whether a stock will go up or down, pairs trading asks:

> **Is Stock A expensive *relative to* Stock B?**

If Apple and Microsoft historically move together (same sector, similar macro exposure), and Apple suddenly diverges upward while Microsoft stays flat — statistics can identify this as a temporary dislocation rather than a fundamental shift.

This scanner automates that analysis across an entire equity universe.

---

## Architecture

```
relative-value-scanner/
│
├── app.py                     # Streamlit dashboard (6 interactive tabs)
├── requirements.txt           # Dependencies
├── README.md
│
├── data/                      # Data layer
│   ├── downloader.py          # yfinance batch downloader
│   └── cleaner.py             # Missing values, datetime, log prices
│
├── analytics/                 # Quantitative engine
│   ├── returns.py             # Daily / log / cumulative returns
│   ├── correlation.py         # Pearson correlation matrix & pairs
│   ├── regression.py          # Static & rolling OLS (on log prices)
│   ├── residuals.py           # Residual analysis + OU half-life
│   ├── zscore.py              # Rolling Z-score normalisation
│   ├── cointegration.py       # Engle-Granger cointegration test
│   └── scanner.py             # Full pair scanning pipeline
│
├── dashboard/                 # Visualisation layer
│   ├── charts.py              # Plotly chart library
│   └── tables.py              # Table formatting utilities
│
├── utils/
│   └── config.py              # Centralised config (ScannerConfig dataclass)
│
└── tests/                     # Pytest suite (synthetic data only)
    ├── test_returns.py
    ├── test_correlation.py
    ├── test_regression.py
    ├── test_zscore.py
    └── test_scanner.py
```

---

## Methodology

### Pipeline

```
Market Data (yfinance)
    ↓
Clean & Align Prices
    ↓
Compute Log Prices ← regression & cointegration operate here
    ↓
Correlation Matrix (on returns) → Filter Correlated Pairs
    ↓
Cointegration Test (Engle-Granger on log prices) → Filter Cointegrated Pairs
    ↓
Rolling OLS Regression (on log prices) → Time-varying α, β
    ↓
Residuals = Actual − Predicted
    ↓
OU Half-Life (Ornstein-Uhlenbeck) → Mean reversion speed
    ↓
Rolling Z-Score = (Residual − μ) / σ
    ↓
Signal: Z > +2 → SELL | Z < −2 → BUY | else → HOLD
    ↓
Scan All Pairs → Rank by |Z-Score|
```

### Key Design Decisions

| Decision | Rationale |
|----------|-----------|
| **Regression on log prices** (not returns) | Cointegration requires non-stationary price levels; the spread must be stationary even though individual prices are not |
| **Sector-first pair filtering** | Pairs trading works because of common risk factor exposure; same-sector pairs are methodologically defensible |
| **Engle-Granger cointegration** | Filters pairs where the statistical relationship is spurious vs. genuinely mean-reverting |
| **OU half-life** | Quantifies *how fast* the spread reverts — "this spread should normalise in ~X days" |
| **Rolling regression** (not static) | Relationships evolve; a 60-day rolling window adapts to regime changes |

### Look-Ahead Bias Warning

Testing cointegration on the full sample and generating signals on the same window introduces look-ahead bias. For backtesting, use walk-forward validation: test cointegration on window N, generate signals on window N+1.

---

## Quick Start

### Prerequisites

- Python 3.10+
- pip

### Installation

```bash
# Clone the repository
git clone <repo-url>
cd relative-value-scanner

# Install dependencies
pip install -r requirements.txt
```

### Run the Dashboard

```bash
streamlit run app.py
```

### Run Tests

```bash
python -m pytest tests/ -v
```

---

## Dashboard Tabs

| Tab | Description |
|-----|-------------|
| 📊 **Overview** | Market summary, top opportunities, cumulative returns |
| 🔗 **Correlation** | Interactive heatmap, top correlated pairs, rolling correlation |
| 📈 **Regression** | Scatter plot with OLS line, rolling β, price comparison |
| 📉 **Residuals** | Residual time series, distribution, OU half-life |
| ⚡ **Z-Score & Signals** | Z-score with ±2 threshold bands, current signal |
| 🏆 **Opportunities** | Full scanner results, filter by signal, top 20 mispriced |

---

## Configuration

All parameters are configurable via sidebar controls or the `ScannerConfig` dataclass:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `lookback_period` | `2y` | Historical data window |
| `rolling_window` | `60` | Rolling regression window (trading days) |
| `zscore_threshold` | `2.0` | Signal trigger threshold |
| `min_correlation` | `0.5` | Minimum Pearson correlation for pair selection |
| `cointegration_pvalue` | `0.05` | Engle-Granger significance level |
| `filter_by_sector` | `True` | Only form intra-sector pairs |
| `ou_half_life_max` | `120.0` | Maximum acceptable mean reversion half-life (days) |

---

## Tech Stack

| Category | Tools |
|----------|-------|
| **Data** | pandas, NumPy, yfinance |
| **Statistics** | statsmodels, scipy, scikit-learn |
| **Visualisation** | Plotly |
| **Dashboard** | Streamlit |
| **Testing** | pytest |

---

## License

This project is for educational and portfolio purposes.

---

*Developed as a quantitative finance portfolio project demonstrating statistical arbitrage methodology, clean software architecture, and interactive data visualisation.*
