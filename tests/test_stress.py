"""The tougher rival, the trading costs and the waiting time (validation/stress.py)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from alpha_ledger.validation.splits import walk_forward
from alpha_ledger.validation.stress import (
    INPUTS,
    days_needed,
    log_har,
    ranking_by_half,
    ranking_costs,
)


@pytest.fixture
def panel():
    rng = np.random.default_rng(5)
    dates = pd.bdate_range("2020-01-01", periods=400)
    rows = pd.MultiIndex.from_product([dates, ["A", "B", "C"]], names=["date", "ticker"])
    p = pd.DataFrame(index=rows).reset_index()
    for c in INPUTS:
        p[c] = np.exp(rng.normal(-9, 0.6, len(p)))
    signal = np.exp(-1 + 0.3 * np.log(p[INPUTS]).sum(axis=1))
    p["y_var1"] = signal * np.exp(rng.normal(0, 0.8, len(p)))
    return p


def folds_of(panel):
    return list(walk_forward(pd.DatetimeIndex(panel["date"].unique()), "2020-01-01", 50, 5, 200))


def test_log_har_finds_the_pattern_and_the_level(panel):
    pred = log_har(panel, folds_of(panel), "var1")
    y = panel.set_index(["date", "ticker"])["y_var1"].reindex(pred.index)
    assert np.corrcoef(np.log(pred), np.log(y))[0, 1] > 0.3
    assert (y / pred).mean() == pytest.approx(1, abs=0.15)  # not the median, which is 27% lower


def test_log_har_never_sees_the_future(panel):
    folds = folds_of(panel)
    before = log_har(panel, folds[:1], "var1")
    changed = panel.copy()
    later = changed["date"] > folds[0].train_dates[-1]
    changed.loc[later, "y_var1"] *= 1000
    pd.testing.assert_series_equal(before, log_har(changed, folds[:1], "var1"))


def test_ranking_costs_by_hand():
    days = pd.to_datetime(["2024-01-02", "2024-01-03"])
    names = list("ABCD")
    preds = pd.DataFrame(
        {
            "date": np.repeat(days, 4),
            "ticker": names * 2,
            "task": "relative",
            "pred": [4, 3, 2, 1, 1, 3, 2, 4],
        }
    )
    returns = pd.DataFrame(
        {
            "date": np.repeat(days, 4),
            "ticker": names * 2,
            "y_ret": np.log1p([0.02, 0, 0, 0.01, 0.01, 0, 0, 0.02]),
        }
    )
    out = ranking_costs(returns, preds, k=1)
    # +2% against +1% on both days; on day two both positions swap, which trades 4 units
    assert out["annual_before_costs"] == pytest.approx(0.01 * 252)
    assert out["traded_per_day"] == pytest.approx(4)
    assert out["break_even_cost_per_trade"] == pytest.approx(0.0025)


def test_a_signal_that_faded_shows_in_the_second_half():
    days = pd.bdate_range("2024-01-01", periods=81)
    rng = np.random.default_rng(3)
    both = pd.DataFrame(
        {
            "date": np.repeat(days, 6),
            "ticker": list("ABCDEF") * 81,
            "task": "relative",
            "model": "ensemble",
            "pred": np.concatenate([rng.permutation(6) for _ in days]),
        }
    )
    right = both["date"] < days[40]  # right every day in the first half, then always wrong
    both["y_ret"] = np.log1p(np.where(right, 1, -1) * both["pred"] / 100)
    early, late = ranking_by_half(both, both.drop(columns="y_ret"), k=1)
    assert (early["days"], late["days"]) == (40, 41)
    assert (early["from"], late["from"]) == (str(days[0].date()), str(days[40].date()))
    assert early["ic"] == pytest.approx(1) and late["ic"] == pytest.approx(-1)
    assert early["annual_before_costs"] == pytest.approx(0.05 * 252)
    assert late["annual_before_costs"] == pytest.approx(-0.05 * 252)


def test_a_weaker_edge_needs_more_patience():
    assert days_needed(-9.37, 3447, 0.5) == 151
    assert days_needed(1.96, 1000, 0.5) == 1000
    assert days_needed(5, 1000, 0.8) > days_needed(5, 1000, 0.5) > days_needed(10, 1000, 0.5)
