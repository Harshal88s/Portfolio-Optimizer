"""Price data: download from Yahoo Finance and cache to CSV.

Prices are split- and dividend-adjusted closes (``auto_adjust=True``), so
daily percentage changes are total returns.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

# The four stocks used in the original analysis, plus the Nifty 50 index
# as a benchmark. Keys are Yahoo Finance symbols.
DEFAULT_TICKERS: dict[str, str] = {
    "INTENTECH.NS": "Intense Technologies",
    "TCS.NS": "TCS",
    "HDFCBANK.NS": "HDFC Bank",
    "INFY.NS": "Infosys",
}
BENCHMARK = "^NSEI"
BENCHMARK_NAME = "Nifty 50"


def download_prices(tickers: list[str], start: str, end: str) -> pd.DataFrame:
    """Download adjusted daily closes; one column per ticker."""
    import yfinance as yf  # imported lazily so tests and cached runs work offline

    prices = yf.download(
        tickers=tickers, start=start, end=end, auto_adjust=True, progress=False
    )["Close"]
    if isinstance(prices, pd.Series):  # single ticker
        prices = prices.to_frame(tickers[0])
    prices = prices[tickers]
    missing = [t for t in tickers if prices[t].isna().all()]
    if missing:
        raise ValueError(f"No price data returned for: {', '.join(missing)}")
    prices.index = pd.to_datetime(prices.index).tz_localize(None)
    prices.index.name = "date"
    return prices


def save_prices(prices: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    prices.to_csv(path, float_format="%.4f")


def load_prices(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, index_col="date", parse_dates=True)


def get_prices(
    tickers: list[str],
    start: str,
    end: str,
    cache_path: Path,
    refresh: bool = False,
) -> pd.DataFrame:
    """Return prices from the CSV cache, downloading when needed.

    The cache is reused only if it holds every requested ticker and covers
    the requested window; otherwise the data is downloaded again.
    """
    if cache_path.exists() and not refresh:
        cached = load_prices(cache_path)
        covers = (
            set(tickers) <= set(cached.columns)
            and cached.index.min() <= pd.Timestamp(start) + pd.Timedelta(days=7)
            and cached.index.max() >= pd.Timestamp(end) - pd.Timedelta(days=7)
        )
        if covers:
            window = cached.loc[start:end, tickers]
            return window
    prices = download_prices(tickers, start, end)
    save_prices(prices, cache_path)
    return prices


def to_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Simple daily returns. Rows with any missing price are dropped so every
    asset is measured over the same trading days."""
    return prices.dropna().pct_change().dropna()
