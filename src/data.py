"""Data: download (yfinance), cleaning, daily returns, caching to Parquet.

Prices are downloaded only if the cached price file does not exist and the caller
explicitly asks for it (download=True). Yahoo rate-limits heavily.
"""
import hashlib
import time
from pathlib import Path

import pandas as pd

START = "2015-01-01"
END = "2026-12-01"          # yfinance `end` is exclusive -> last day is 2026-11-30
BTC = "BTC-USD"

STOCKS = {
    "Technology":              ["AAPL", "MSFT", "NVDA", "ORCL", "CSCO", "ADBE"],
    "Communication":           ["GOOGL", "META", "VZ", "TMUS", "DIS"],
    "Financials":              ["JPM", "BAC", "WFC", "GS", "AXP"],
    "Health care":             ["JNJ", "PFE", "MRK", "UNH", "ABT", "LLY"],
    "Consumer staples":        ["PG", "KO", "PEP", "WMT", "COST"],
    "Consumer discretionary":  ["AMZN", "HD", "MCD", "NKE"],
    "Energy":                  ["XOM", "CVX", "COP", "SLB"],
    "Industrials":             ["CAT", "UNP", "LMT", "DE", "UPS"],
    "Utilities":               ["NEE", "DUK", "SO"],
    "Materials / real estate": ["SHW", "AMT"],
}
TICKERS = [t for group in STOCKS.values() for t in group]
SECTOR_OF = {t: s for s, group in STOCKS.items() for t in group}
SECTOR_OF[BTC] = "Crypto"

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"


# ---------------------------------------------------------------- file names

def list_tag(tickers=TICKERS):
    # first 6 chars of the md5 hash of the sorted ticker list (a new list gets a new file)
    return hashlib.md5(",".join(sorted(tickers)).encode()).hexdigest()[:6]


def prices_path(start=START, end=END, tickers=TICKERS, data_dir=DATA_DIR):
    return Path(data_dir) / f"prices_{start}_{end}_{list_tag(tickers)}.parquet"


def returns_path(include_btc=False, start=START, end=END, tickers=TICKERS, data_dir=DATA_DIR):
    kind = "btc" if include_btc else "stocks"
    return Path(data_dir) / f"returns_{start}_{end}_{list_tag(tickers)}_{kind}.parquet"


# ---------------------------------------------------------------- download

def download_prices(tickers, start=START, end=END, max_tries=3, wait_seconds=60):
    """Adjusted (splits, dividends) daily closes; rows: dates, columns: tickers."""
    import yfinance as yf   # only needed for downloading

    for attempt in range(1, max_tries + 1):
        try:
            data = yf.download(tickers, start=start, end=end, auto_adjust=True,
                               progress=False, threads=False)
            close = data["Close"]
            if isinstance(close, pd.Series):
                close = close.to_frame(tickers[0])
            close = close.dropna(how="all")
            missing = [t for t in tickers if t not in close.columns or close[t].isna().all()]
            if len(missing) > len(tickers) / 2:
                raise RuntimeError(f"no data for {len(missing)} tickers (probably rate-limited)")
            if missing:
                print("Warning, no data for:", missing)
            close.index = pd.to_datetime(close.index).tz_localize(None)
            return close[[t for t in tickers if t in close.columns]]
        except Exception as e:
            print(f"Attempt {attempt} failed: {e}")
            if attempt < max_tries:
                time.sleep(wait_seconds)
    raise RuntimeError("Download failed. Try again later.")


def load_prices(start=START, end=END, tickers=TICKERS, data_dir=DATA_DIR, download=False):
    """Raw prices from the cached Parquet file; if missing and download=True, download (incl. BTC) and cache."""
    path = prices_path(start, end, tickers, data_dir)
    if path.exists():
        return pd.read_parquet(path)
    if not download:
        raise FileNotFoundError(f"{path} does not exist. Run once with download=True.")
    prices_raw = download_prices(list(tickers) + [BTC], start, end)
    path.parent.mkdir(parents=True, exist_ok=True)
    prices_raw.to_parquet(path)
    return prices_raw


# ---------------------------------------------------------------- cleaning, returns

def clean_prices(prices_raw, tickers=TICKERS, include_btc=False, max_missing=0.01, ffill_limit=3):
    """Price matrix aligned to trading days, without gaps.

    - trading day: at least half of the stocks have a price (BTC's weekend rows drop out),
    - stocks with more than max_missing missing data are dropped,
    - gaps of up to ffill_limit days are forward-filled, remaining incomplete rows are dropped,
    - BTC prices are aligned to trading days *before* returns are computed
      (Monday's return then includes the weekend).

    Returns (prices, dropped), where dropped holds the missing share of the dropped stocks.
    """
    stock_cols = [t for t in tickers if t in prices_raw.columns]
    stock_prices = prices_raw[stock_cols]
    is_trading_day = stock_prices.notna().sum(axis=1) >= len(stock_cols) / 2
    stock_prices = stock_prices.loc[is_trading_day]

    missing_share = stock_prices.isna().mean()
    dropped = missing_share[missing_share > max_missing].sort_values(ascending=False)
    prices = stock_prices.drop(columns=dropped.index).ffill(limit=ffill_limit).dropna()

    if include_btc and BTC in prices_raw.columns:
        prices[BTC] = prices_raw[BTC].ffill().reindex(prices.index)
        prices = prices.dropna()
    return prices, dropped


def compute_returns(prices):
    # simple (not log) daily returns
    return prices.pct_change().dropna()


def load_returns(include_btc=False, start=START, end=END, tickers=TICKERS, data_dir=DATA_DIR,
                 download=False):
    """Daily return matrix (T x n). Loads the cached returns file, or builds it from prices and caches it."""
    path = returns_path(include_btc, start, end, tickers, data_dir)
    if path.exists():
        return pd.read_parquet(path)
    prices_raw = load_prices(start, end, tickers, data_dir, download=download)
    prices, _ = clean_prices(prices_raw, tickers, include_btc)
    returns = compute_returns(prices)
    returns.to_parquet(path)
    return returns


def estimation_window(returns, T, end=None):
    """The last T rows of returns up to and including `end` (a date string; None = last available day)."""
    sub = returns if end is None else returns.loc[:end]
    if len(sub) < T:
        raise ValueError(f"only {len(sub)} days available up to {end}, need {T}")
    return sub.iloc[-T:]


def find_big_moves(returns, threshold=0.25):
    # absolute daily returns above threshold, indexed by (date, ticker), sorted ascending
    moves = returns.stack()
    return moves[moves.abs() > threshold].sort_values()
