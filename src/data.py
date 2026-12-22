"""Data loading, caching, and return/covariance statistics for NSE assets."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd

TRADING_DAYS_PER_YEAR = 252

# Diverse pool of 45 liquid NSE equities across sectors + Gold ETF (GOLDBEES.NS).
# The subset selector automatically chooses the best combination from this pool.
CANDIDATE_POOL: Dict[str, str] = {
    # Original README assets (kept for continuity)
    "Reliance": "RELIANCE.NS",
    "L&T": "LT.NS",
    "Airtel": "BHARTIARTL.NS",
    "ITI": "ITI.NS",
    "Mahindra": "M&M.NS",
    "SBI": "SBIN.NS",
    "Maruti Suzuki": "MARUTI.NS",
    "Eternal (Zomato)": "ETERNAL.NS",
    "Adani Power": "ADANIPOWER.NS",
    "Gold": "GOLDBEES.NS",
    # IT & Tech
    "TCS": "TCS.NS",
    "Infosys": "INFY.NS",
    "HCL Tech": "HCLTECH.NS",
    "Wipro": "WIPRO.NS",
    "Tech Mahindra": "TECHM.NS",
    # Banking & Financials
    "HDFC Bank": "HDFCBANK.NS",
    "ICICI Bank": "ICICIBANK.NS",
    "Kotak Bank": "KOTAKBANK.NS",
    "Axis Bank": "AXISBANK.NS",
    "Bajaj Finance": "BAJFINANCE.NS",
    "Bajaj Finserv": "BAJAJFINSV.NS",
    # Pharma & Healthcare
    "Sun Pharma": "SUNPHARMA.NS",
    "Dr Reddy's": "DRREDDY.NS",
    "Cipla": "CIPLA.NS",
    "Apollo Hospitals": "APOLLOHOSP.NS",
    # FMCG & Consumer
    "ITC": "ITC.NS",
    "HUL": "HINDUNILVR.NS",
    "Nestle India": "NESTLEIND.NS",
    "Titan": "TITAN.NS",
    "Asian Paints": "ASIANPAINT.NS",
    # Auto
    "Tata Motors": "TATAMOTORS.NS",
    "Bajaj Auto": "BAJAJ-AUTO.NS",
    "Eicher Motors": "EICHERMOT.NS",
    # Energy, Power & Infra
    "NTPC": "NTPC.NS",
    "Power Grid": "POWERGRID.NS",
    "ONGC": "ONGC.NS",
    "Coal India": "COALINDIA.NS",
    "UltraTech Cement": "ULTRACEMCO.NS",
    "Adani Ports": "ADANIPORTS.NS",
    # Metals & Materials
    "Tata Steel": "TATASTEEL.NS",
    "JSW Steel": "JSWSTEEL.NS",
    "Hindalco": "HINDALCO.NS",
    # Conglomerate / Insurance / Defence
    "BEL": "BEL.NS",
    "HAL": "HAL.NS",
    "HDFC Life": "HDFCLIFE.NS",
}

DEFAULT_CACHE_PATH = Path("data") / "prices_cache.csv"


@dataclass
class MarketStats:
    """Summary return and risk statistics for a universe of assets."""

    assets: list[str]
    latest_prices: np.ndarray
    daily_returns: pd.DataFrame
    expected_returns: np.ndarray  # annualized arithmetic mean return
    cagr: np.ndarray  # annualized geometric return over window
    ann_volatility: np.ndarray
    cov_matrix: np.ndarray  # annualized sample covariance matrix
    trading_days: int


def fetch_price_data(
    pool: Optional[Dict[str, str]] = None,
    period: str = "12mo",
    cache_path: Path | str = DEFAULT_CACHE_PATH,
    use_cache: bool = True,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """Batch-download closing prices via yfinance with local CSV caching."""
    pool = pool or CANDIDATE_POOL
    cache_file = Path(cache_path)

    if use_cache and not force_refresh and cache_file.exists():
        df = pd.read_csv(cache_file, index_col=0, parse_dates=True)
        if not df.empty:
            return df

    import yfinance as yf  # imported lazily so tests/offline mode don't require it

    ticker_list = list(pool.values())
    ticker_to_name = {v: k for k, v in pool.items()}

    raw = yf.download(
        tickers=ticker_list,
        period=period,
        auto_adjust=True,
        progress=False,
        threads=True,
    )

    if raw.empty:
        raise RuntimeError(
            "Failed to download price data from yfinance (empty response). "
            "Check your internet connection or run with --synthetic for an offline demo."
        )

    if isinstance(raw.columns, pd.MultiIndex):
        close = raw["Close"].copy()
    else:
        close = raw[["Close"]].copy()
        close.columns = [ticker_list[0]]

    # Rename ticker symbols to readable names and drop mostly-empty columns
    close = close.rename(columns=ticker_to_name)
    min_valid_rows = int(0.85 * len(close))
    close = close.dropna(axis=1, thresh=min_valid_rows)
    close = close.ffill().dropna(axis=0, how="any")

    if close.shape[1] < 2:
        raise RuntimeError("Fewer than 2 valid assets survived data cleaning.")

    cache_file.parent.mkdir(parents=True, exist_ok=True)
    close.to_csv(cache_file)
    return close


def generate_synthetic_market_data(
    pool: Optional[Dict[str, str]] = None,
    n_days: int = 252,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate realistic correlated asset prices for offline demos and tests."""
    pool = pool or CANDIDATE_POOL
    rng = np.random.default_rng(seed)
    names = list(pool.keys())
    n = len(names)

    # 3 latent market/sector factors + asset-specific noise
    n_factors = 3
    loadings = rng.normal(0.0, 0.006, size=(n, n_factors))
    # Give market factor a positive tilt for equities, lower tilt for Gold
    loadings[:, 0] = np.abs(loadings[:, 0]) + 0.004
    if "Gold" in names:
        gold_idx = names.index("Gold")
        loadings[gold_idx, :] = np.array([0.001, -0.002, 0.003])

    factor_returns = rng.normal(0.0, 1.0, size=(n_days, n_factors))
    idio_vol = rng.uniform(0.006, 0.018, size=n)
    idio_returns = rng.normal(0.0, 1.0, size=(n_days, n)) * idio_vol

    # Diverse annualized drifts from ~6% to ~32%
    annual_drifts = rng.uniform(0.06, 0.32, size=n)
    if "Gold" in names:
        annual_drifts[names.index("Gold")] = 0.14
    daily_drifts = annual_drifts / TRADING_DAYS_PER_YEAR

    daily_ret = daily_drifts + factor_returns @ loadings.T + idio_returns
    base_prices = rng.uniform(150.0, 4000.0, size=n)
    prices = base_prices * np.cumprod(1.0 + daily_ret, axis=0)

    dates = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=n_days)
    return pd.DataFrame(prices, index=dates, columns=names)


def compute_statistics(price_data: pd.DataFrame) -> MarketStats:
    """Compute annualized return, volatility, and sample covariance statistics."""
    daily_returns = price_data.pct_change().dropna(how="any")
    n_days = len(daily_returns)
    if n_days < 2:
        raise ValueError("Need at least 2 daily return observations.")

    expected_returns = daily_returns.mean().to_numpy(dtype=float) * TRADING_DAYS_PER_YEAR
    total_ratio = (price_data.iloc[-1] / price_data.iloc[0]).to_numpy(dtype=float)
    cagr = np.power(np.maximum(total_ratio, 1e-12), TRADING_DAYS_PER_YEAR / n_days) - 1.0
    ann_volatility = daily_returns.std(ddof=1).to_numpy(dtype=float) * np.sqrt(TRADING_DAYS_PER_YEAR)
    cov_matrix = daily_returns.cov(ddof=1).to_numpy(dtype=float) * TRADING_DAYS_PER_YEAR

    # Symmetrize to remove tiny floating-point asymmetry
    cov_matrix = 0.5 * (cov_matrix + cov_matrix.T)

    return MarketStats(
        assets=list(price_data.columns),
        latest_prices=price_data.iloc[-1].to_numpy(dtype=float),
        daily_returns=daily_returns,
        expected_returns=expected_returns,
        cagr=cagr,
        ann_volatility=ann_volatility,
        cov_matrix=cov_matrix,
        trading_days=n_days,
    )
