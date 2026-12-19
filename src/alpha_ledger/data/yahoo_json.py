"""Parse Yahoo Finance chart API JSON (v8/finance/chart) into the price table.

The same JSON shape comes from yfinance's backend, from a browser export of the
chart endpoint, and from the daily job. Keeping one parser means the backtest
snapshot and the live job read prices identically.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from alpha_ledger.data.prices import PRICE_COLUMNS, clean_prices


def chart_result_to_frame(ticker: str, result: dict, source: str = "yahoo_chart") -> pd.DataFrame:
    ts = result.get("timestamp") or []
    if not ts:
        return pd.DataFrame(columns=PRICE_COLUMNS)
    tz = result.get("meta", {}).get("exchangeTimezoneName", "America/New_York")
    q = result["indicators"]["quote"][0]
    adj = result["indicators"].get("adjclose", [{}])[0].get("adjclose")
    # Daily bars are stamped at the session open; convert to the local trading date.
    dates = pd.to_datetime(ts, unit="s", utc=True).tz_convert(tz).tz_localize(None).normalize()
    df = pd.DataFrame(
        {
            "date": dates,
            "ticker": ticker,
            "open": q.get("open"),
            "high": q.get("high"),
            "low": q.get("low"),
            "close": q.get("close"),
            "adj_close": adj if adj is not None else q.get("close"),
            "volume": q.get("volume"),
            "source": source,
        }
    )
    return df[PRICE_COLUMNS]


def load_chart_export(path: str | Path) -> tuple[pd.DataFrame, dict]:
    """Load a multi-ticker export: {"fetched_at":..., "data": {ticker: result}}."""
    with open(path, encoding="utf-8") as f:
        payload = json.load(f)
    frames = [chart_result_to_frame(t, r) for t, r in payload["data"].items() if r]
    meta = {k: v for k, v in payload.items() if k != "data"}
    return clean_prices(pd.concat(frames, ignore_index=True)), meta


def corporate_actions(payload_data: dict) -> pd.DataFrame:
    """Dividends and splits from a chart export, for the record and for checks."""
    rows = []
    for t, r in payload_data.items():
        ev = (r or {}).get("events", {})
        for d in ev.get("dividends", {}).values():
            rows.append({"ticker": t, "ts": d["date"], "kind": "dividend", "value": d["amount"]})
        for s in ev.get("splits", {}).values():
            rows.append(
                {
                    "ticker": t,
                    "ts": s["date"],
                    "kind": "split",
                    "value": s["numerator"] / s["denominator"],
                }
            )
    df = pd.DataFrame(rows, columns=["ticker", "ts", "kind", "value"])
    if not df.empty:
        df["date"] = (
            pd.to_datetime(df["ts"], unit="s", utc=True)
            .dt.tz_convert("America/New_York")
            .dt.tz_localize(None)
            .dt.normalize()
        )
    return df
