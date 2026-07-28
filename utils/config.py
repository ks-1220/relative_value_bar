"""
Centralized configuration for the Pairs Trading & Relative Value Scanner.

All tunable parameters are exposed via the ScannerConfig dataclass.
Sector mapping enables methodologically sound same-sector pair filtering.
"""

from dataclasses import dataclass, field
from typing import Dict, List


# ---------------------------------------------------------------------------
# Sector Mapping
# ---------------------------------------------------------------------------
# Pairs trading works because stocks in the same sector share common risk
# factor exposure (macro, industry cycles, regulatory). Grouping by sector
# first is more defensible than blindly correlating the full universe.
# ---------------------------------------------------------------------------

SECTOR_MAP: Dict[str, List[str]] = {
    "Technology": ["AAPL", "MSFT", "GOOGL", "META", "NVDA"],
    "E-Commerce": ["AMZN"],
    "Financials": ["JPM", "BAC", "GS", "V", "MA"],
    "Healthcare": ["JNJ", "UNH", "PFE", "ABBV"],
    "Energy": ["XOM", "CVX", "COP"],
    "Consumer": ["KO", "PEP", "PG", "WMT"],
}

# Flat list of all default tickers (derived from sector map)
DEFAULT_TICKERS: List[str] = sorted(
    {ticker for tickers in SECTOR_MAP.values() for ticker in tickers}
)


# ---------------------------------------------------------------------------
# Scanner Configuration
# ---------------------------------------------------------------------------

@dataclass
class ScannerConfig:
    """Immutable configuration object for the scanner pipeline.

    Attributes:
        tickers: List of equity tickers to include in the scan.
        lookback_period: yfinance period string for historical data window.
        rolling_window: Number of trading days for rolling regression.
        zscore_window: Number of trading days for rolling Z-score calculation.
        zscore_threshold: Absolute Z-score level that triggers a signal.
        min_correlation: Minimum Pearson correlation to consider a pair.
        cointegration_pvalue: Maximum p-value to accept Engle-Granger
            cointegration (lower = stricter).
        filter_by_sector: If True, only form pairs within the same sector.
        filter_by_cointegration: If True, discard pairs that fail the
            cointegration test.
        ou_half_life_max: Maximum acceptable OU half-life (days). Pairs with
            slower mean reversion are less attractive for trading.
    """

    tickers: List[str] = field(default_factory=lambda: DEFAULT_TICKERS.copy())
    lookback_period: str = "2y"
    rolling_window: int = 60
    zscore_window: int = 60
    zscore_threshold: float = 2.0
    min_correlation: float = 0.5
    cointegration_pvalue: float = 0.05
    filter_by_sector: bool = True
    filter_by_cointegration: bool = True
    ou_half_life_max: float = 120.0

    def get_sector(self, ticker: str) -> str:
        """Return the sector name for a given ticker.

        Args:
            ticker: Equity ticker symbol.

        Returns:
            Sector name, or 'Other' if not found in SECTOR_MAP.
        """
        for sector, tickers in SECTOR_MAP.items():
            if ticker in tickers:
                return sector
        return "Other"

    def get_sector_pairs(self) -> List[tuple]:
        """Generate all unique intra-sector pairs from the ticker universe.

        Returns:
            List of (ticker_a, ticker_b) tuples within the same sector.
        """
        pairs: List[tuple] = []
        for _sector, sector_tickers in SECTOR_MAP.items():
            # Only include tickers that are in our active universe
            active = [t for t in sector_tickers if t in self.tickers]
            for i in range(len(active)):
                for j in range(i + 1, len(active)):
                    pairs.append((active[i], active[j]))
        return pairs

    def get_all_pairs(self) -> List[tuple]:
        """Generate all unique pairs (cross-sector) from the ticker universe.

        Returns:
            List of (ticker_a, ticker_b) tuples.
        """
        pairs: List[tuple] = []
        tickers = sorted(self.tickers)
        for i in range(len(tickers)):
            for j in range(i + 1, len(tickers)):
                pairs.append((tickers[i], tickers[j]))
        return pairs
