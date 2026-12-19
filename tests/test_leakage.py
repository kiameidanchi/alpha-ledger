"""Leakage tests. These are designed to be able to fail.

1. Every real feature at date t must be identical whether or not the data after
   t exists (truncation test).
2. A deliberately leaky feature (tomorrow's return shifted in) must be caught
   by both detectors. If the detectors ever stop catching it, this fails.
3. Walk-forward and purged k-fold splits must never let a training label
   overlap a test date.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from alpha_ledger.features.build import build_features, feature_columns
from alpha_ledger.features.labels import HORIZON, add_labels
from alpha_ledger.validation.leakage import label_correlation_leaks, truncation_leaks
from alpha_ledger.validation.splits import purged_kfold, walk_forward


def leaky_build(prices, macro):
    """Real features plus one feature that peeks at tomorrow."""
    df = build_features(prices, macro).sort_values(["ticker", "date"])
    df["leak_tomorrow"] = df.groupby("ticker")["r1"].shift(-1)
    return df


@pytest.fixture(scope="module")
def cut_dates(synth_prices):
    d = pd.DatetimeIndex(sorted(synth_prices["date"].unique()))
    return [d[300], d[450], d[600]]


@pytest.mark.slow
def test_real_features_use_only_past_data(synth_prices, synth_macro, cut_dates):
    bad = truncation_leaks(build_features, synth_prices, synth_macro, cut_dates)
    assert bad == {}, f"features that see the future: {sorted(bad)}"


@pytest.mark.slow
def test_leaky_feature_is_caught_by_truncation(synth_prices, synth_macro, cut_dates):
    bad = truncation_leaks(leaky_build, synth_prices, synth_macro, cut_dates)
    assert "leak_tomorrow" in bad
    assert set(bad) == {"leak_tomorrow"}


def test_leaky_feature_is_caught_by_label_correlation(synth_prices, synth_macro):
    df = add_labels(leaky_build(synth_prices, synth_macro))
    cols = feature_columns(df)
    flagged = label_correlation_leaks(df, cols)
    assert "leak_tomorrow" in flagged
    assert set(flagged) == {"leak_tomorrow"}, f"unexpected: {flagged}"


def test_macro_backfill_would_be_caught(synth_prices, synth_macro, cut_dates):
    """Joining macro on observation date instead of publication date is a leak."""
    cheat = synth_macro.assign(avail_date=synth_macro["obs_date"])  # pretend instant release
    honest_t = cut_dates[1]
    honest = build_features(synth_prices, synth_macro).set_index(["date", "ticker"])
    cheated = build_features(synth_prices, cheat).set_index(["date", "ticker"])
    a = honest.xs(honest_t, level="date")["macro_DGS10"]
    b = cheated.xs(honest_t, level="date")["macro_DGS10"]
    assert not np.allclose(a, b), "lag must change what is known at t"


def _label_overlaps(train_dates, test_dates, all_dates, horizon):
    pos = {d: i for i, d in enumerate(all_dates)}
    test_pos = np.array([pos[d] for d in test_dates])
    lo = test_pos.min()
    for d in train_dates:
        p = pos[d]
        # Label of a row at p covers p+1 .. p+horizon.
        if p < lo and p + horizon >= lo:
            return True
    return False


def test_walk_forward_purges_overlapping_labels(synth_prices):
    dates = pd.DatetimeIndex(sorted(synth_prices["date"].unique()))
    h = max(HORIZON.values())
    folds = list(walk_forward(dates, dates[400], step=63, purge=h, min_train=200))
    assert folds
    for f in folds:
        assert f.train_dates.max() < f.test_dates.min()
        assert not _label_overlaps(f.train_dates, f.test_dates, list(dates), h)


def test_walk_forward_without_purge_does_leak(synth_prices):
    """Control: with purge=0 the overlap check must fire, proving it can fail."""
    dates = pd.DatetimeIndex(sorted(synth_prices["date"].unique()))
    f = next(iter(walk_forward(dates, dates[400], step=63, purge=0, min_train=200)))
    assert _label_overlaps(f.train_dates, f.test_dates, list(dates), 5)


def test_purged_kfold_purges_and_embargoes(synth_prices):
    dates = pd.DatetimeIndex(sorted(synth_prices["date"].unique()))
    pos = {d: i for i, d in enumerate(dates)}
    for f in purged_kfold(dates, k=4, purge=5, embargo=5):
        lo = pos[f.test_dates.min()]
        hi = pos[f.test_dates.max()]
        tr = np.array([pos[d] for d in f.train_dates])
        assert not ((tr >= lo - 5) & (tr <= hi + 5)).any()
        assert not set(f.train_dates) & set(f.test_dates)
