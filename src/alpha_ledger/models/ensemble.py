"""Stacked ensemble over base-model predictions.

Inputs are out-of-sample predictions only (from the walk-forward engine, or
from the live ledger), so the meta-model never learns from a base model's
in-sample fit, which would make overfit models look trustworthy.

Direction: logistic regression on each base model's log-odds, plus the
filtered regime probability and a regime x momentum interaction (the regime
acts as a soft gate on the trend signal).
Volatility: ridge regression of log realised variance on each base model's
log forecast, mapped back with the smearing estimator.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge

from alpha_ledger.models.base import PROB_TASKS, clip_prob, clip_var

# Constant predictors carry no information for a meta-model.
SKIP = {"direction": {"always_up"}, "var1": set(), "var5": set(), "relative": {"coin_flip"}}


def meta_features(task: str, wide: pd.DataFrame, regime: pd.Series | None) -> pd.DataFrame:
    """``wide``: index (date, ticker), one column per base model's prediction."""
    cols = [c for c in wide.columns if c not in SKIP[task]]
    if task in PROB_TASKS:
        P = clip_prob(wide[cols].to_numpy())
        X = pd.DataFrame(np.log(P / (1 - P)), index=wide.index, columns=cols)
        reg = None if regime is None else regime.reindex(wide.index.get_level_values("date"))
        X["regime_high"] = 0.5 if reg is None else np.nan_to_num(reg.to_numpy(), nan=0.5)
        if "momentum" in X:
            X["regime_x_mom"] = X["regime_high"] * X["momentum"]
        return X
    return pd.DataFrame(np.log(clip_var(wide[cols].to_numpy())), index=wide.index, columns=cols)


class StackedEnsemble:
    name, version, family = "ensemble", "1", "ensemble"

    def __init__(self, task: str):
        self.task = task

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> StackedEnsemble:
        self.columns = list(X.columns)
        Xf = X.fillna(0.0)
        if self.task in PROB_TASKS:
            self.meta = LogisticRegression(C=1.0, max_iter=500).fit(Xf, y.astype(int))
        else:
            ly = np.log(clip_var(y))
            self.meta = Ridge(alpha=1.0).fit(Xf, ly)
            self.smear = float(np.mean(np.exp(ly - self.meta.predict(Xf))))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        Xf = X.reindex(columns=self.columns).fillna(0.0)
        if self.task in PROB_TASKS:
            return clip_prob(self.meta.predict_proba(Xf)[:, 1])
        return clip_var(np.exp(self.meta.predict(Xf)) * self.smear)

    def weights(self) -> dict[str, float]:
        coef = self.meta.coef_.ravel()
        return dict(zip(self.columns, map(float, coef), strict=True))
