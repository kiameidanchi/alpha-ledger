"""Model-level tests: no model may use data after its prediction date."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from alpha_ledger.features.build import build_features
from alpha_ledger.features.labels import add_labels
from alpha_ledger.models.base import FitContext
from alpha_ledger.models.baselines import AlwaysUp, HistoricalUpRate, Momentum, YesterdayVol
from alpha_ledger.models.regime import RegimeHMM
from alpha_ledger.models.volatility import HARRV, fit_params, forecast_path


@pytest.fixture(scope="module")
def panel(synth_prices, synth_macro):
    return add_labels(build_features(synth_prices, synth_macro))


def test_garch_forecast_does_not_change_when_future_is_added(panel):
    end1 = panel["date"].sort_values().unique()[600]
    end2 = panel["date"].max()
    p = fit_params("garch", panel, "AAPL", pd.Timestamp(end1), 1500, "t")
    assert p is not None
    start = panel["date"].sort_values().unique()[580]
    a = forecast_path("garch", p, panel, "AAPL", start, end1, 1, "t")
    b = forecast_path("garch", p, panel, "AAPL", start, end2, 1, "t").reindex(a.index)
    assert np.allclose(a, b)


def test_regime_probability_is_filtered_not_smoothed(panel):
    """Smoothed HMM probabilities change when future data arrives; filtered ones
    must not. This is the leak hmmlearn's predict_proba would introduce."""
    spy = panel[panel["ticker"] == "SPY"].set_index("date")
    hmm = RegimeHMM(2, seed=0).fit(spy.iloc[:500])
    cut = spy.index[550]
    short = hmm.filtered_high_prob(spy.loc[:cut])
    full = hmm.filtered_high_prob(spy)
    assert np.allclose(short.dropna(), full.loc[short.dropna().index])
    smoothed = hmm.hmm.predict_proba(
        ((np.column_stack([spy["r1"], np.log(spy["var_d"])]))[1:] - hmm.mu_) / hmm.sd_
    )
    smoothed_short = hmm.hmm.predict_proba(
        ((np.column_stack([spy.loc[:cut, "r1"], np.log(spy.loc[:cut, "var_d"])]))[1:] - hmm.mu_)
        / hmm.sd_
    )
    # Control: the smoothed version does change, so this test can tell them apart.
    assert not np.allclose(smoothed[: len(smoothed_short)], smoothed_short)


def test_baselines_are_sane(panel):
    tr = panel.dropna(subset=["y_up"]).iloc[:5000]
    te = panel.iloc[5000:5100]
    ctx = FitContext(panel=panel, train_end=tr["date"].max(), test_end=te["date"].max())
    for m in [AlwaysUp(), HistoricalUpRate(), Momentum(21)]:
        m.fit(tr, ctx)
        p = m.predict(te, ctx)
        assert ((p > 0) & (p < 1)).all()
    assert (AlwaysUp().predict(te, ctx) > 0.5).all()
    for m in [YesterdayVol("var1"), HARRV("var1")]:
        m.fit(tr.dropna(subset=["y_var1"]), ctx)
        assert (m.predict(te, ctx) > 0).all()
