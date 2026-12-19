"""Simulated $10,000 paper portfolio. No real money, ever.

Timing (the part most backtests get wrong):

* Predictions are made after the close of day t, from data up to that close.
* Orders are filled at the *open* of day t+1, the first price anyone could
  actually trade at after seeing the prediction.
* Positions are held until the next open, so each day's return is
  open(t+1) -> open(t+2). Costs are charged on every change in position.

Sizing: hold stocks whose P(up) clears the entry threshold, weight each by
inverse predicted volatility, then scale the whole book so its predicted
volatility (using a 63-day covariance of past returns) hits the target.
Long only, no leverage, max 20% in one stock. Cash earns nothing, which is
conservative.

An "idealised" variant (fill at the close of t, no costs) is reported next to
the real one, only to show how much of any paper edge is timing and costs.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from alpha_ledger.validation.metrics import sharpe


@dataclass
class PortfolioConfig:
    initial_capital: float = 10_000.0
    cost_bps: float = 5.0
    slippage_bps: float = 5.0
    target_vol: float = 0.15
    max_weight: float = 0.20
    entry_threshold: float = 0.52
    rebalance_band: float = 0.02
    execution: str = "next_open"  # or "close" (idealised)

    @classmethod
    def from_cfg(cls, d: dict, **over) -> PortfolioConfig:
        keys = cls.__dataclass_fields__
        return cls(**{**{k: v for k, v in d.items() if k in keys}, **over})


def target_weights(
    p_up: pd.Series, var_pred: pd.Series, cov: np.ndarray | None, pc: PortfolioConfig
) -> pd.Series:
    """Weights for one day. Index = tickers."""
    sel = p_up[p_up > pc.entry_threshold].index
    w = pd.Series(0.0, index=p_up.index)
    if len(sel) == 0:
        return w
    inv = 1.0 / np.sqrt(var_pred.reindex(sel).clip(lower=1e-8))
    raw = inv / inv.sum()
    if cov is not None:
        idx = [p_up.index.get_loc(s) for s in sel]
        c = cov[np.ix_(idx, idx)]
        pvol = float(np.sqrt(max(raw.to_numpy() @ c @ raw.to_numpy(), 1e-12)) * np.sqrt(252))
        scale = pc.target_vol / pvol if pvol > 0 else 1.0
    else:
        scale = 1.0
    raw = (raw * scale).clip(upper=pc.max_weight)
    if raw.sum() > 1.0:
        raw = raw / raw.sum()
    w.loc[sel] = raw
    return w


def simulate(
    signals: pd.DataFrame,
    prices: pd.DataFrame,
    pc: PortfolioConfig,
    tickers: list[str],
    benchmark: str = "SPY",
) -> dict:
    """``signals``: date, ticker, p_up, var_pred (made after close of date)."""
    px = prices[prices["ticker"].isin([*tickers, benchmark])].copy()
    factor = px["adj_close"] / px["close"]
    px["adj_open"] = px["open"] * factor
    close = px.pivot(index="date", columns="ticker", values="adj_close").sort_index()
    open_ = px.pivot(index="date", columns="ticker", values="adj_open").sort_index()
    r_cc = close.pct_change()
    if pc.execution == "next_open":
        # Weight decided at close t earns open(t+1) -> open(t+2), booked on t+1.
        period_ret = (open_.shift(-1) / open_ - 1).shift(-1)
    else:
        period_ret = r_cc.shift(-1)  # idealised: close(t) -> close(t+1)

    p = signals.pivot(index="date", columns="ticker", values="p_up").reindex(columns=tickers)
    v = signals.pivot(index="date", columns="ticker", values="var_pred").reindex(columns=tickers)
    dates = p.index.intersection(period_ret.dropna(how="all").index)
    cost_rate = (pc.cost_bps + pc.slippage_bps) / 1e4 if pc.execution == "next_open" else 0.0

    w_prev = pd.Series(0.0, index=tickers)
    rows = []
    for d in dates:
        hist = r_cc.loc[:d, tickers].iloc[-63:]
        cov = hist.cov().to_numpy() if len(hist) >= 40 else None
        if cov is not None:
            cov = np.nan_to_num(cov)
        w = target_weights(p.loc[d].dropna(), v.loc[d], cov, pc).reindex(tickers).fillna(0.0)
        # Skip tiny trades: keep the old weight where the change is inside the band.
        small = (w - w_prev).abs() < pc.rebalance_band
        w = w.where(~small, w_prev)
        trade = float((w - w_prev).abs().sum())
        ret = float((w * period_ret.loc[d, tickers].fillna(0.0)).sum()) - trade * cost_rate
        rows.append(
            {
                "date": d,
                "ret": ret,
                "turnover": trade,
                "gross": float(w.sum()),
                "n_positions": int((w > 0).sum()),
            }
        )
        # Weights drift with prices until the next rebalance.
        grown = w * (1 + period_ret.loc[d, tickers].fillna(0.0))
        w_prev = grown / (1 + ret) if (1 + ret) > 0 else grown
    book = pd.DataFrame(rows).set_index("date")
    # Report P&L on the day it is realised.
    book.index = [period_ret.index[period_ret.index.get_loc(d) + 1] for d in book.index]
    book["equity"] = pc.initial_capital * (1 + book["ret"]).cumprod()
    bench = close[benchmark].pct_change().reindex(book.index).fillna(0.0)
    book["spy_equity"] = pc.initial_capital * (1 + bench).cumprod()
    book["spy_ret"] = bench
    return {
        "book": book,
        "stats": stats(book["ret"], book["turnover"]),
        "spy_stats": stats(bench, None),
    }


def max_drawdown(r: pd.Series) -> float:
    eq = (1 + r).cumprod()
    return float((eq / eq.cummax() - 1).min())


def stats(r: pd.Series, turnover: pd.Series | None) -> dict:
    r = r.dropna()
    years = len(r) / 252
    total = float((1 + r).prod() - 1)
    downside = r[r < 0].std(ddof=1) * np.sqrt(252)
    out = {
        "total_return": total,
        "cagr": float((1 + total) ** (1 / years) - 1) if years > 0 else np.nan,
        "ann_vol": float(r.std(ddof=1) * np.sqrt(252)),
        "sharpe": sharpe(r.to_numpy()),
        "sortino": float(r.mean() * 252 / downside) if downside > 0 else np.nan,
        "max_drawdown": max_drawdown(r),
        "days": len(r),
    }
    if turnover is not None:
        out["turnover_annual"] = float(turnover.mean() * 252)
    return out
