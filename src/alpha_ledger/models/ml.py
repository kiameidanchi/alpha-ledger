"""Classic machine learning: regularised linear models and LightGBM.

One pooled model across all stocks (a panel model), with stock identity
entering only through features such as sector context and cross-sectional
ranks. Hyperparameters are chosen inside each training window by purged,
embargoed k-fold (nested), never on the test period.

Volatility models are fitted to log variance and mapped back with Duan's
smearing estimator (mean of exp(residual) on the training window), so the
forecast targets E[variance] rather than the median.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from alpha_ledger.models.base import PROB_TASKS, FitContext, Model, clip_prob, clip_var
from alpha_ledger.validation.splits import purged_kfold

# Calendar codes are categorical; trees can use them, linear models should not.
LINEAR_EXCLUDE = {"dow", "month"}
CORE = ["ret_63", "vol_cc_63", "har_m"]


def usable(train: pd.DataFrame) -> pd.DataFrame:
    return train.dropna(subset=CORE)


def log_loss(y: np.ndarray, p: np.ndarray) -> float:
    p = clip_prob(p)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def qlike(y: np.ndarray, f: np.ndarray) -> float:
    f = clip_var(f)
    y = clip_var(y)
    return float(np.mean(y / f - np.log(y / f) - 1))


class _Tuned(Model):
    """Shared nested-CV machinery. Subclasses define _make(params) and grid."""

    family = "classic_ml"

    def __init__(self, task: str, features: list[str], grid: list[dict], cv: dict, seed: int):
        self.task, self.features, self.grid, self.cv, self.seed = task, features, grid, cv, seed
        self.best: dict | None = None

    def settings(self):
        return {"grid": self.grid, "cv": self.cv, "n_features": len(self.features)}

    def _xy(self, df: pd.DataFrame):
        X = df[self.features].to_numpy(dtype=float)
        y = df[self.target].to_numpy(dtype=float)
        return X, y

    def _fit_one(self, df: pd.DataFrame, params: dict):  # pragma: no cover
        raise NotImplementedError

    def _predict_one(self, est, df: pd.DataFrame) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError

    def _score(self, y: np.ndarray, pred: np.ndarray) -> float:
        return log_loss(y, pred) if self.task in PROB_TASKS else qlike(y, pred)

    def _tune(self, train: pd.DataFrame) -> dict:
        if len(self.grid) == 1:
            return self.grid[0]
        dates = pd.DatetimeIndex(sorted(train["date"].unique()))
        scores = np.zeros(len(self.grid))
        for fold in purged_kfold(dates, self.cv["k"], self.cv["purge"], self.cv["embargo"]):
            tr = train[train["date"].isin(fold.train_dates)]
            te = train[train["date"].isin(fold.test_dates)]
            for i, params in enumerate(self.grid):
                est = self._fit_one(tr, params)
                scores[i] += self._score(te[self.target].to_numpy(), self._predict_one(est, te))
        return self.grid[int(np.argmin(scores))]

    def fit(self, train: pd.DataFrame, ctx: FitContext) -> None:
        train = usable(train.dropna(subset=[self.target]))
        if ctx.tune or self.best is None:
            self.best = self._tune(train)
        self.est = self._fit_one(train, self.best)

    def predict(self, test: pd.DataFrame, ctx: FitContext) -> np.ndarray:
        return self._predict_one(self.est, test)


class Logistic(_Tuned):
    name = "logistic_l2"

    def _fit_one(self, df, params):
        X, y = self._xy(df)
        est = make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(C=params["C"], max_iter=500),
        )
        return est.fit(X, y.astype(int))

    def _predict_one(self, est, df):
        return clip_prob(est.predict_proba(df[self.features].to_numpy(dtype=float))[:, 1])


class _LogVarRegressor(_Tuned):
    def _fit_one(self, df, params):
        X, y = self._xy(df)
        ly = np.log(clip_var(y))
        est = self._estimator(params).fit(X, ly)
        resid = ly - est.predict(X)
        est.smear_ = float(np.mean(np.exp(resid)))
        return est

    def _predict_one(self, est, df):
        return clip_var(np.exp(est.predict(df[self.features].to_numpy(dtype=float))) * est.smear_)


class RidgeVol(_LogVarRegressor):
    name = "ridge_logvar"

    def _estimator(self, params):
        return make_pipeline(
            SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=params["alpha"])
        )


class LGBMDirection(_Tuned):
    name, family = "lgbm_direction", "classic_ml"

    def __init__(self, *a, common: dict | None = None, **k):
        super().__init__(*a, **k)
        self.common = common or {}

    def settings(self):
        return {**super().settings(), "common": self.common}

    def _fit_one(self, df, params):
        import lightgbm as lgb

        X, y = self._xy(df)
        est = lgb.LGBMClassifier(
            **params, **self.common, random_state=self.seed, n_jobs=2, verbose=-1
        )
        return est.fit(X, y.astype(int))

    def _predict_one(self, est, df):
        return clip_prob(est.predict_proba(df[self.features].to_numpy(dtype=float))[:, 1])


class LGBMVol(_LogVarRegressor):
    name = "lgbm_logvar"

    def __init__(self, *a, common: dict | None = None, **k):
        super().__init__(*a, **k)
        self.common = common or {}

    def settings(self):
        return {**super().settings(), "common": self.common}

    def _estimator(self, params):
        import lightgbm as lgb

        return lgb.LGBMRegressor(
            **params, **self.common, random_state=self.seed, n_jobs=2, verbose=-1
        )


def ml_models(task: str, features: list[str], cfg) -> list[Model]:
    m = cfg["models"]
    v = cfg["validation"]
    cv = {"k": v["inner_folds"], "purge": v["purge_days"], "embargo": v["embargo_days"]}
    seed = cfg.seed
    linear = [f for f in features if f not in LINEAR_EXCLUDE]
    if task in PROB_TASKS:
        return [
            Logistic(task, linear, [{"C": c} for c in m["logistic"]["C_grid"]], cv, seed),
            LGBMDirection(
                task, features, m["lightgbm"]["grid"], cv, seed, common=m["lightgbm"]["common"]
            ),
        ]
    return [
        RidgeVol(task, linear, [{"alpha": a} for a in m["ridge"]["alpha_grid"]], cv, seed),
        LGBMVol(task, features, m["lightgbm"]["grid"], cv, seed, common=m["lightgbm"]["common"]),
    ]
