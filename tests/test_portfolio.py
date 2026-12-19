import numpy as np
import pandas as pd

from alpha_ledger.portfolio.sim import PortfolioConfig, simulate, target_weights

TICKERS = ["AAPL", "MSFT", "JPM", "XOM"]


def _signals(prices, p_fn):
    px = prices[prices["ticker"].isin(TICKERS)].sort_values(["ticker", "date"]).copy()
    px["next_ret"] = px.groupby("ticker")["adj_close"].pct_change().shift(-1)
    px["p_up"] = p_fn(px)
    px["var_pred"] = 0.0002
    return px[["date", "ticker", "p_up", "var_pred"]]


def test_no_signal_means_flat_equity(synth_prices):
    sig = _signals(synth_prices, lambda d: np.full(len(d), 0.4))
    res = simulate(sig, synth_prices, PortfolioConfig(), TICKERS)
    assert np.allclose(res["book"]["equity"], 10_000)
    assert res["stats"]["turnover_annual"] == 0


def test_hindsight_signal_is_captured(synth_prices):
    """Plumbing check: a signal that knows tomorrow's return must make a fortune.
    If it doesn't, returns are misaligned with signals."""
    sig = _signals(synth_prices, lambda d: (d["next_ret"] > 0).astype(float).fillna(0) * 0.9)
    ideal = simulate(sig, synth_prices, PortfolioConfig(execution="close"), TICKERS)
    assert ideal["stats"]["sharpe"] > 5


def test_signal_from_known_data_has_no_free_lunch(synth_prices):
    """Timing check: on a random walk, a signal built from today's already-known
    return must not show a large edge. A big Sharpe here would mean the
    simulator lets a trade earn a return that happened before the fill."""

    def today_up(d):
        r = d.groupby("ticker")["adj_close"].pct_change()
        return (r > 0).astype(float).fillna(0) * 0.9

    px = synth_prices[synth_prices["ticker"].isin(TICKERS)].sort_values(["ticker", "date"])
    sig = px[["date", "ticker"]].assign(p_up=today_up(px).to_numpy(), var_pred=0.0002)
    for mode in ["close", "next_open"]:
        res = simulate(sig, synth_prices, PortfolioConfig(execution=mode), TICKERS)
        assert abs(res["stats"]["sharpe"]) < 2, mode


def test_costs_reduce_returns(synth_prices):
    rng = np.random.default_rng(0)
    sig = _signals(synth_prices, lambda d: rng.uniform(0.4, 0.7, len(d)))
    cheap = simulate(sig, synth_prices, PortfolioConfig(cost_bps=0, slippage_bps=0), TICKERS)
    dear = simulate(sig, synth_prices, PortfolioConfig(cost_bps=20, slippage_bps=20), TICKERS)
    assert dear["stats"]["total_return"] < cheap["stats"]["total_return"]


def test_weights_respect_caps():
    p = pd.Series([0.9, 0.9, 0.1], index=["A", "B", "C"])
    v = pd.Series([1e-6, 1e-4, 1e-4], index=["A", "B", "C"])
    w = target_weights(p, v, np.eye(3) * 1e-6, PortfolioConfig(max_weight=0.2))
    assert w["C"] == 0 and (w <= 0.2 + 1e-12).all() and w.sum() <= 1 + 1e-12
