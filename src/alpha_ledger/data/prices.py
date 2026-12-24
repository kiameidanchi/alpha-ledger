"""Daily prices: yfinance first, Stooq as fallback.

The canonical price table is long format with one row per (date, ticker):

    date, ticker, open, high, low, close, adj_close, volume, source

``open/high/low/close/volume`` are raw (as traded). ``adj_close`` is adjusted for
splits and dividends and is what returns are computed from. Adjusted OHLC is
derived by scaling raw OHLC by ``adj_close / close``.

Yahoo sometimes leaves a whole day blank (it did for every symbol on 2026-12-22).
Everything downstream works row by row, so a missing day would silently turn a
two-day move into a one-day one. ``fill_missing`` rebuilds such a day from hourly
prices and marks the rows ``REBUILT``: they may feed a forecast, but a forecast is
only ever scored against official daily prices.
"""

from __future__ import annotations

import io
import logging
import time
from collections import Counter

import numpy as np
import pandas as pd

from alpha_ledger.calendar import previous_session, session_close_utc, session_open_utc, sessions
from alpha_ledger.data.http import get_text

log = logging.getLogger(__name__)

PRICE_COLUMNS = ["date", "ticker", "open", "high", "low", "close", "adj_close", "volume", "source"]
REBUILT = "yfinance_hourly"
HISTORY = 253  # sessions the longest feature window looks back over
MAX_GAP = 5  # sessions; a longer gap is a broken feed, not a blank day


def _stooq_symbol(ticker: str) -> str:
    if ticker.startswith("^"):
        return ticker.lower()
    return f"{ticker.lower()}.us"


def _yahoo(tickers: list[str], pause: float = 2.0, **kw) -> dict[str, pd.DataFrame]:
    """One frame per ticker, asking again for any ticker that came back empty.

    yfinance downloads in threads that share a small cache file. Now and then a
    thread finds the file locked and gives up on its ticker without an error, as
    happened to AMZN on 2026-12-24. So whatever is missing is asked for again,
    this time without threads.
    """
    import yfinance as yf

    out: dict[str, pd.DataFrame] = {}
    for attempt in range(3):
        left = [t for t in tickers if t not in out]
        if not left:
            break
        if attempt:
            log.warning("Asking Yahoo again for %s", ", ".join(left))
            time.sleep(pause * attempt)
        try:
            raw = yf.download(
                left,
                auto_adjust=False,
                progress=False,
                group_by="ticker",
                threads=attempt == 0,
                **kw,
            )
        except Exception as e:  # yfinance raises many error types
            log.warning("Yahoo failed: %s", e)
            continue
        if raw is None or raw.empty:
            continue
        for t in left:
            if isinstance(raw.columns, pd.MultiIndex):
                if t not in raw.columns.get_level_values(0):
                    continue
                df = raw[t]
            else:
                df = raw
            df = df.dropna(subset=["Close"])
            if len(df):
                out[t] = df
    return out


def fetch_yfinance(tickers: list[str], start: str, end: str | None = None) -> pd.DataFrame:
    frames = []
    for t, raw in _yahoo(tickers, start=start, end=end, actions=False).items():
        df = raw.rename(
            columns={
                "Open": "open",
                "High": "high",
                "Low": "low",
                "Close": "close",
                "Adj Close": "adj_close",
                "Volume": "volume",
            }
        )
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


def missing_sessions(
    df: pd.DataFrame, tickers: list[str], last: pd.Timestamp, lookback: int = HISTORY
) -> list[tuple[pd.Timestamp, str]]:
    """(day, ticker) pairs with no price in the ``lookback`` sessions up to ``last``."""
    days = sessions(last - pd.Timedelta(days=2 * lookback), last)[-lookback:]
    recent = df[df["date"] >= days[0]]
    have = set(zip(recent["date"], recent["ticker"], strict=True))
    return [(d, t) for d in days for t in tickers if (d, t) not in have]


def _whole_session(h: pd.DataFrame, day: pd.Timestamp) -> dict | None:
    """One daily bar from hourly ones, or None if they don't span the session."""
    start, end = session_open_utc(day), session_close_utc(day)
    h = h[(h.index >= start) & (h.index < end)]
    if h.empty or h.index[0] > start or h.index[-1] < end - pd.Timedelta(hours=1):
        return None
    return {
        "open": h["Open"].iloc[0],
        "high": h["High"].max(),
        "low": h["Low"].min(),
        "close": h["Close"].iloc[-1],
        "volume": h["Volume"].sum(),
    }


def fetch_hourly(tickers: list[str], start: pd.Timestamp, end: pd.Timestamp) -> dict:
    """Hourly prices per ticker (UTC index), regular hours only, ``end`` exclusive."""
    out = _yahoo(tickers, start=start, end=end, interval="1h", prepost=False)
    for h in out.values():
        at = pd.DatetimeIndex(h.index)
        h.index = at.tz_localize("UTC") if at.tz is None else at.tz_convert("UTC")
    return out


def fill_missing(
    df: pd.DataFrame, tickers: list[str], last: pd.Timestamp, hourly=fetch_hourly
) -> pd.DataFrame:
    """Rebuild blank sessions from hourly prices.

    On ordinary days the rebuilt highs and lows equal the official ones and the
    close is within a few basis points (it misses the closing auction). As a
    check, the session before the gap is rebuilt the same way, and a ticker is
    left out unless that close is within 1% of the official one. The same day
    gives the factor that scales hourly volume, which also misses the auctions.
    A ticker with more than ``MAX_GAP`` blank sessions is left alone.
    """
    holes = missing_sessions(df, tickers, last)
    broken = sorted(t for t, n in Counter(t for _, t in holes).items() if n > MAX_GAP)
    if broken:
        log.warning("%s: over %d sessions missing, not rebuilt", ", ".join(broken), MAX_GAP)
        holes = [(d, t) for d, t in holes if t not in broken]
    for day in sorted({d for d, _ in holes}):
        names = [t for d, t in holes if d == day]
        log.warning("No daily price on %s for %d symbols", day.date(), len(names))
        before = previous_session(day)
        try:
            bars = hourly(names, before, day + pd.Timedelta(days=1))
        except Exception as e:  # yfinance raises many error types
            log.warning("Hourly prices failed: %s", e)
            continue
        rows = []
        for t in names:
            g = df[df["ticker"] == t]
            ref = g[g["date"] == before]
            if t not in bars or ref.empty:
                continue
            bar, check = _whole_session(bars[t], day), _whole_session(bars[t], before)
            ref = ref.iloc[0]
            if bar is None or check is None or abs(check["close"] / ref["close"] - 1) > 0.01:
                continue
            # The dividend factor of the next day, unless a dividend or split falls
            # between the two neighbours: then the right factor can't be known yet.
            after = g[g["date"] > day].sort_values("date").head(1)
            factor = 1.0
            if len(after):
                factor = float((after["adj_close"] / after["close"]).iloc[0])
                if abs(ref["adj_close"] / ref["close"] / factor - 1) > 1e-5:
                    log.warning("%s has a dividend or split next to %s; left out", t, day.date())
                    continue
            if check["volume"] > 0 and ref["volume"] > 0:
                bar["volume"] *= ref["volume"] / check["volume"]
            adj = bar["close"] * factor
            rows.append({"date": day, "ticker": t, **bar, "adj_close": adj, "source": REBUILT})
        if rows:
            log.warning("Rebuilt %d of %d from hourly prices", len(rows), len(names))
            df = pd.concat([df, pd.DataFrame(rows)[PRICE_COLUMNS]], ignore_index=True)
    return df.sort_values(["ticker", "date"]).reset_index(drop=True)
