"""Invented prices for the bundled sample.

Yahoo's prices are for personal use, so the repository doesn't pass any on. The
sample has the real trading days and the usual symbols, but every price is made
up: a shared market move, a move of each stock's own, and volatility that comes
and goes in waves, so the volatility models have something to find.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from alpha_ledger.calendar import sessions
from alpha_ledger.config import Config

STEPS = 26  # quarter hours in a session, enough for a day's high and low
# How much each market series swings in a day, next to the average share.
CALM = {"DX-Y.NYB": 0.28, "HYG": 0.25, "LQD": 0.25, "IEF": 0.25}


def _waves(rng: np.random.Generator, n: int, persistence: float, size: float) -> np.ndarray:
    """A multiplier for each day's volatility that wanders slowly around one."""
    x = np.zeros(n)
    for t in range(1, n):
        x[t] = persistence * x[t - 1] + rng.normal(0, size)
    return np.exp(x - x.var() / 2)


def invented_prices(cfg: Config, seed: int = 20261224) -> pd.DataFrame:
    dc = cfg["data"]
    days = pd.DatetimeIndex(sessions(dc["sample_start"], dc["sample_end"]))
    n, rng = len(days), np.random.default_rng(seed)
    market_vol = 0.010 * _waves(rng, n, 0.97, 0.10)
    market = rng.normal(0, 1, (n, STEPS)) * market_vol[:, None] / np.sqrt(STEPS) + 0.0003 / STEPS
    vix = dc["market_series"]["VIX"]
    frames = []
    for symbol in [*dc["sample_tickers"], *dc["market_series"].values()]:
        if symbol == vix:
            close = 100 * market_vol * np.sqrt(252) * 1.15 * np.exp(rng.normal(0, 0.04, n))
            path = close[:, None] * np.exp(rng.normal(0, 0.012, (n, STEPS)))
            path[:, -1] = close
        else:
            own_vol = 0.009 * _waves(rng, n, 0.95, 0.12)
            beta, own = (1.0, 0.1) if symbol == "SPY" else (rng.uniform(0.7, 1.4), 1.0)
            own_moves = rng.normal(0, 1, (n, STEPS)) * own_vol[:, None] / np.sqrt(STEPS)
            moves = (beta * market + own * own_moves) * CALM.get(symbol, 1.0)
            path = 100 * np.exp(np.cumsum(moves.ravel())).reshape(n, STEPS)
        path = path.round(2)
        volume = 1e7 * np.exp(rng.normal(0, 0.25, n)) * market_vol / market_vol.mean()
        frames.append(
            pd.DataFrame(
                {
                    "date": days,
                    "ticker": symbol,
                    "open": path[:, 0],
                    "high": path.max(axis=1),
                    "low": path.min(axis=1),
                    "close": path[:, -1],
                    "adj_close": path[:, -1],
                    "volume": 0.0 if symbol == vix else volume.round(),
                    "source": "invented",
                }
            )
        )
    return pd.concat(frames, ignore_index=True).sort_values(["ticker", "date"], ignore_index=True)
