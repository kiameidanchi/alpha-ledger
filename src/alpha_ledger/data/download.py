"""Download everything into the local cache, and write the offline sample."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from alpha_ledger.calendar import latest_closed_session
from alpha_ledger.config import Config, load_config
from alpha_ledger.data import macro, prices, store, treasury
from alpha_ledger.data.invented import invented_prices

log = logging.getLogger(__name__)


def all_price_symbols(cfg: Config) -> list[str]:
    return cfg.tickers + list(cfg["data"]["market_series"].values())


def download_all(
    cfg: Config | None = None, end: str | None = None
) -> tuple[pd.DataFrame, pd.DataFrame]:
    cfg = cfg or load_config()
    start = cfg["data"]["start"]
    px = prices.fetch_prices(all_price_symbols(cfg), start, end)
    if end is None:
        # A session that is still trading isn't data yet, and a blank day is rebuilt.
        # The dollar index keeps its own calendar and is lagged a day, so it is left as is.
        last = latest_closed_session()
        dollar = cfg["data"]["market_series"].get("DXY")
        px = px[px["date"] <= last]
        px = prices.fill_missing(px, [s for s in all_price_symbols(cfg) if s != dollar], last)
    missing = set(all_price_symbols(cfg)) - set(px["ticker"].unique())
    if missing:
        raise RuntimeError(f"No price data for: {sorted(missing)}")
    spec = cfg["data"]["macro"]
    allobs = fetch_macro(list(spec), int(start[:4]), cfg)
    frames = [
        macro.add_availability(allobs[allobs["series"] == sid], int(s["lag"]))
        for sid, s in spec.items()
    ]
    mac = pd.concat(frames, ignore_index=True)
    d = store.cache_dir(cfg)
    store.write_table(px, "prices", d)
    store.write_table(mac, "macro", d)
    log.info("Cached %d price rows and %d macro rows in %s", len(px), len(mac), d)
    return px, mac


def fetch_macro(
    series: list[str], first_year: int, cfg: Config, last_year: int | None = None
) -> pd.DataFrame:
    """Treasury feed first; FRED's CSV as fallback if the Treasury feed fails."""
    last_year = last_year or pd.Timestamp.now(tz="UTC").year
    timeout, retries = cfg["data"]["http_timeout"], cfg["data"]["retries"]
    try:
        obs = treasury.fetch_years(first_year, last_year, timeout, retries)
        obs["source"] = "treasury"
    except RuntimeError as e:
        log.warning("Treasury feed failed (%s); trying FRED", e)
        obs = macro.fetch_fred_many(series, timeout, retries)
        obs["source"] = "fred"
    missing = set(series) - set(obs["series"])
    if missing:
        raise RuntimeError(f"No macro data for {sorted(missing)}")
    return obs[obs["series"].isin(series)]


def build_sample(cfg: Config | None = None) -> Path:
    """Write the small committed sample: a few symbols, three years, invented prices.

    The Treasury yields next to them (macro.parquet) are real and public.
    """
    cfg = cfg or load_config()
    out = cfg.path(cfg["data"]["sample_dir"])
    store.write_table(invented_prices(cfg), "prices", out)
    return out
