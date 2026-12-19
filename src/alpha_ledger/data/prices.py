"""Daily prices: yfinance first, Stooq as fallback.

The canonical price table is long format with one row per (date, ticker):

    date, ticker, open, high, low, close, adj_close, volume, source

``open/high/low/close/volume`` are raw (as traded). ``adj_close`` is adjusted for
splits and dividends and is what returns are computed from. Adjusted OHLC is
derived by scaling raw OHLC by ``adj_close / close``.
"""

from __future__ import annotations

import io
import logging

import numpy as np
import pandas as pd

from alpha_ledger.data.http import get_text

log = logging.getLogger(__name__)

PRICE_COLUMNS = ["date", "ticker", "open", "high", "low", "close", "adj_close", "volume", "source"]


def _stooq_symbol(ticker: str) -> str:
    if ticker.startswith("^"):
        return ticker.lower()
    return f"{ticker.lower()}.us"


def fetch_yfinance(tickers: list[str], start: str, end: str | None = None) -> pd.DataFrame:
    import yfinance as yf

    raw = yf.download(
        tickers,
        start=start,
        end=end,
        auto_adjust=False,
        actions=False,
        progress=False,
        group_by="ticker",
        threads=True,
    )
    frames = []
    for t in tickers:
        if isinstance(raw.columns, pd.MultiIndex):
            if t not in raw.columns.get_level_values(0):
                continue
            df = raw[t].copy()
        else:
            df = raw.copy()
        df = df.rename(
            columns={
                "Open": "open",
                "High": "high",
                "Low": "low",
                "Close": "close",
                "Adj Close": "adj_close",
                "Volume": "volume",
            }
        )
        df = df.dropna(subset=["close"])
        if df.empty:
            continue
        if "adj_close" not in df:
            df["adj_close"] = df["close"]
        df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
        df = df.reset_index(names="date")
        df["ticker"] = t
        df["source"] = "yfinance"
        frames.append(df[PRICE_COLUMNS])
    if not frames:
        return pd.DataFrame(columns=PRICE_COLUMNS)
    return pd.concat(frames, ignore_index=True)


def fetch_stooq(ticker: str, start: str, timeout: float = 30) -> pd.DataFrame:
    """Stooq daily CSV. Stooq prices are already split/dividend adjusted, so
    raw and adjusted close are the same column here (recorded in ``source``)."""
    text = get_text(
        "https://stooq.com/q/d/l/", params={"s": _stooq_symbol(ticker), "i": "d"}, timeout=timeout
    )
    if not text.startswith("Date"):
        raise RuntimeError(f"Stooq returned no data for {ticker}")
    df = pd.read_csv(io.StringIO(text))
    df = df.rename(columns=str.lower)
    df["date"] = pd.to_datetime(df["date"])
    df = df[df["date"] >= pd.Timestamp(start)]
    df["adj_close"] = df["close"]
    if "volume" not in df:
        df["volume"] = np.nan
    df["ticker"] = ticker
    df["source"] = "stooq_adjusted"
    return df[PRICE_COLUMNS]


def fetch_prices(tickers: list[str], start: str, end: str | None = None) -> pd.DataFrame:
    """Fetch prices for all tickers, falling back to Stooq per missing ticker."""
    try:
        df = fetch_yfinance(tickers, start, end)
    except Exception as e:  # yfinance raises many error types
        log.warning("yfinance failed entirely: %s", e)
        df = pd.DataFrame(columns=PRICE_COLUMNS)
    missing = sorted(set(tickers) - set(df["ticker"].unique()))
    for t in missing:
        log.warning("Falling back to Stooq for %s", t)
        try:
            df = pd.concat([df, fetch_stooq(t, start)], ignore_index=True)
        except Exception as e:
            log.error("Stooq failed for %s: %s", t, e)
    return clean_prices(df)


def clean_prices(df: pd.DataFrame) -> pd.DataFrame:
    """Basic sanity checks. Rows with impossible values are dropped, not patched."""
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    num = ["open", "high", "low", "close", "adj_close", "volume"]
    df[num] = df[num].apply(pd.to_numeric, errors="coerce")
    bad = (
        (df[["open", "high", "low", "close", "adj_close"]] <= 0).any(axis=1)
        | (df["high"] < df[["open", "close", "low"]].max(axis=1) * (1 - 1e-6))
        | (df["low"] > df[["open", "close", "high"]].min(axis=1) * (1 + 1e-6))
        | df[["open", "high", "low", "close", "adj_close"]].isna().any(axis=1)
    )
    if bad.any():
        log.warning("Dropping %d bad price rows", int(bad.sum()))
    df = df[~bad]
    df = df.drop_duplicates(["date", "ticker"], keep="last")
    return df.sort_values(["ticker", "date"]).reset_index(drop=True)


def adjusted_ohlc(df: pd.DataFrame) -> pd.DataFrame:
    """Add adj_open/adj_high/adj_low by scaling raw OHLC with the adjustment factor."""
    out = df.copy()
    factor = out["adj_close"] / out["close"]
    for c in ["open", "high", "low"]:
        out[f"adj_{c}"] = out[c] * factor
    return out
