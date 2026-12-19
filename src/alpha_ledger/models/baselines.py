"""Baselines every real model has to beat.

Direction: always up, historical up-rate, momentum.
Volatility: yesterday's variance, EWMA (RiskMetrics). GARCH and HAR live in
volatility.py because they are also used as features.

Volatility baselines get one honest adjustment: a single scale factor fitted on
the training window (mean target / mean forecast). The target is a range-based
variance proxy, and a close-to-close estimator is on a slightly different scale.
Without the factor, any model trained on the target would "beat" the baselines
for a trivial reason. Every volatility model gets the same treatment.
"""

from __future__ import annotations

import numpy as np

from alpha_ledger.models.base import Model, clip_prob, clip_var


class AlwaysUp(Model):
    """Predicts up every day. Probability is set just above 0.5 so that the
    hard call is "up" while log loss stays finite (ln 2 per day)."""

    name, family = "always_up", "baseline"

    def fit(self, train, ctx):
        pass

    def predict(self, test, ctx):
        return np.full(len(test), 0.5 + 1e-6)


class HistoricalUpRate(Model):
    """Each stock's fraction of up days in the training window."""

    name, family = "hist_up_rate", "baseline"

    def __init__(self, task: str = "direction"):
        self.task = task

    def fit(self, train, ctx):
        self.rate = train.groupby("ticker")[self.target].mean()
        self.pooled = float(train[self.target].mean())

    def predict(self, test, ctx):
        return clip_prob(test["ticker"].map(self.rate).fillna(self.pooled).to_numpy())


class Momentum(Model):
    """Up-rate in the training window conditional on the sign of the past
    ``window``-day return. A calibrated version of "the trend continues"."""

    name, family = "momentum", "baseline"

    def __init__(self, window: int = 21, task: str = "direction", col: str | None = None):
        self.window, self.task = window, task
        self.col = col or f"ret_{window}"

    def settings(self):
        return {"window": self.window}

    def fit(self, train, ctx):
        up = train[self.col] > 0
        self.p_pos = float(train.loc[up, self.target].mean())
        self.p_neg = float(train.loc[~up, self.target].mean())

    def predict(self, test, ctx):
        return clip_prob(np.where(test[self.col] > 0, self.p_pos, self.p_neg))


class _ScaledVol(Model):
    family = "baseline"
    raw_col = ""

    def fit(self, train, ctx):
        x = train[self.raw_col].to_numpy()
        y = train[self.target].to_numpy()
        ok = np.isfinite(x) & np.isfinite(y)
        self.scale = float(y[ok].mean() / x[ok].mean())

    def settings(self):
        return {"input": self.raw_col, "scale": "train mean ratio"}

    def predict(self, test, ctx):
        x = test[self.raw_col].to_numpy()
        # Fall back to the cross-sectional median on the rare missing day.
        x = np.where(np.isfinite(x), x, np.nanmedian(x))
        return clip_var(self.scale * x)


class YesterdayVol(_ScaledVol):
    name, raw_col = "yesterday_vol", "var_d"

    def __init__(self, task: str = "var1"):
        self.task = task


class EWMAVol(_ScaledVol):
    name, raw_col = "ewma_vol", "ewma_var"

    def __init__(self, task: str = "var1"):
        self.task = task


def direction_baselines() -> list[Model]:
    return [AlwaysUp(), HistoricalUpRate(), Momentum(21)]


class CoinFlip(Model):
    """Exactly 50%: for the relative task, half the stocks beat the market."""

    name, family, task = "coin_flip", "baseline", "relative"

    def fit(self, train, ctx):
        pass

    def predict(self, test, ctx):
        return np.full(len(test), 0.5)


def relative_baselines() -> list[Model]:
    """v2 task. Relative momentum: did the stock beat the market over 21 days?"""
    return [
        CoinFlip(),
        HistoricalUpRate("relative"),
        Momentum(21, task="relative", col="rel_ret_21"),
    ]


def vol_baselines(task: str) -> list[Model]:
    return [YesterdayVol(task), EWMAVol(task)]
