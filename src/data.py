"""Market data retrieval with clean adjusted prices and ticker metadata."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
import yfinance as yf


@dataclass(frozen=True)
class MarketData:
    """Adjusted historical price series and minimal metadata for a ticker."""

    ticker: str
    name: str
    currency: str
    prices: pd.Series  # DatetimeIndex -> adjusted close prices (float)


def fetch_market_data(ticker: str, period: str = "5y") -> MarketData:
    """Fetch dividend- and split-adjusted daily close prices via yfinance."""
    symbol = ticker.strip().upper()
    if not symbol:
        raise ValueError("Ticker symbol cannot be empty.")

    yt = yf.Ticker(symbol)
    hist = yt.history(period=period, interval="1d", auto_adjust=True)
    if hist is None or hist.empty or "Close" not in hist.columns:
        raise ValueError(
            f"No historical price data found for '{symbol}' over period '{period}'. "
            "Check the ticker symbol (e.g., AAPL, MSFT, SPY, RELIANCE.NS)."
        )

    close = hist["Close"].dropna().astype(float)
    close = close[close > 0]
    if close.size < 30:
        raise ValueError(
            f"Insufficient trading history for '{symbol}' ({close.size} days). "
            "Choose a longer lookback period."
        )

    # Remove timezone info for clean Plotly alignment with future trading dates
    if getattr(close.index, "tz", None) is not None:
        close.index = close.index.tz_localize(None)

    name = symbol
    currency = "USD"
    try:
        info = yt.info
        if isinstance(info, dict):
            short_name = info.get("shortName") or info.get("longName")
            if short_name:
                name = str(short_name)
            if info.get("currency"):
                currency = str(info["currency"])
    except Exception:
        pass

    return MarketData(ticker=symbol, name=name, currency=currency, prices=close)


def generate_future_business_dates(last_date: pd.Timestamp, horizon_days: int) -> pd.DatetimeIndex:
    """Generate trading-day-style business dates immediately following last_date."""
    start = pd.Timestamp(last_date) + pd.offsets.BDay(1)
    future = pd.bdate_range(start=start, periods=horizon_days)
    return pd.DatetimeIndex([pd.Timestamp(last_date)]).append(future)


def currency_symbol(currency: str) -> str:
    """Map common ISO currency codes to display symbols."""
    return {
        "USD": "$",
        "EUR": "€",
        "GBP": "£",
        "INR": "₹",
        "JPY": "¥",
        "CAD": "C$",
        "AUD": "A$",
        "CHF": "CHF ",
        "HKD": "HK$",
    }.get(currency.upper(), f"{currency.upper()} ")
