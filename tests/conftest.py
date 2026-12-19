"""Shared fixtures. Tests use a synthetic market so they run offline and fast;
the committed real-data sample (data/sample) is used where it exists."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from alpha_ledger.calendar import sessions
from alpha_ledger.config import load_config
from alpha_ledger.data.macro import add_availability


def make_synthetic_prices(
    n_days: int = 700, seed: int = 7, start: str = "2018-01-02"
) -> pd.DataFrame:
    cfg = load_config()
    rng = np.random.default_rng(seed)
    dates = sessions(start, pd.Timestamp(start) + pd.Timedelta(days=int(n_days * 1.6)))[:n_days]
    symbols = cfg.tickers + list(cfg["data"]["market_series"].values())
    mkt = rng.normal(0.0003, 0.01, n_days)
    frames = []
    for i, sym in enumerate(symbols):
        vol = 0.01 + 0.01 * rng.random()
        beta = 0.5 + rng.random()
        r = beta * mkt + rng.normal(0, vol, n_days)
        close = 50 * (1 + i / 10) * np.exp(np.cumsum(r))
        gap = rng.normal(0, vol / 3, n_days)
        open_ = close * np.exp(-r + gap)  # previous close moved by the gap
        open_[0] = close[0]
        hi = np.maximum(open_, close) * np.exp(np.abs(rng.normal(0, vol / 2, n_days)))
        lo = np.minimum(open_, close) * np.exp(-np.abs(rng.normal(0, vol / 2, n_days)))
        div = np.ones(n_days)
        div[: n_days // 2] = 0.98  # one dividend-style adjustment halfway
        frames.append(
            pd.DataFrame(
                {
                    "date": dates,
                    "ticker": sym,
                    "open": open_,
                    "high": hi,
                    "low": lo,
                    "close": close,
                    "adj_close": close * div,
                    "volume": rng.integers(1_000_000, 5_000_000, n_days).astype(float),
                    "source": "synthetic",
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def make_synthetic_macro(prices: pd.DataFrame, seed: int = 3) -> pd.DataFrame:
    cfg = load_config()
    rng = np.random.default_rng(seed)
    dates = pd.DatetimeIndex(sorted(prices["date"].unique()))
    out = []
    for sid, spec in cfg["data"]["macro"].items():
        obs = pd.DataFrame(
            {
                "obs_date": dates,
                "value": 3 + np.cumsum(rng.normal(0, 0.03, len(dates))),
                "series": sid,
            }
        )
        out.append(add_availability(obs, int(spec["lag"])))
    return pd.concat(out, ignore_index=True)


@pytest.fixture(scope="session")
def synth_prices() -> pd.DataFrame:
    return make_synthetic_prices()


@pytest.fixture(scope="session")
def synth_macro(synth_prices) -> pd.DataFrame:
    return make_synthetic_macro(synth_prices)
