"""GARCH family and HAR-RV volatility models.

GARCH variants are fitted per stock on the last ``window`` daily returns of the
training window, then *filtered* forward with fixed parameters: the forecast
made at date t uses returns up to t only (arch's ``fix`` + ``forecast(start=)``).

HAR-RV (Corsi, 2009) regresses the next-period variance on the average
variance of the last day, week and month, per stock, by OLS.
"""

from __future__ import annotations

import logging
import warnings

import numpy as np
import pandas as pd

from alpha_ledger.models.base import HORIZON, FitContext, Model, clip_var

log = logging.getLogger(__name__)

# (kind, ticker, train_end) -> fitted parameter Series. Shared by the var1 and
# var5 models and the GARCH feature so each stock is fitted once per fold.
_FIT_CACHE: dict[tuple[str, str, pd.Timestamp], pd.Series | None] = {}

SPEC = {
    "garch": {"vol": "GARCH", "p": 1, "o": 0, "q": 1},
    "gjr": {"vol": "GARCH", "p": 1, "o": 1, "q": 1},
    "egarch": {"vol": "EGARCH", "p": 1, "o": 1, "q": 1},
}


def _returns(panel: pd.DataFrame, ticker: str, end: pd.Timestamp) -> pd.Series:
    g = panel[(panel["ticker"] == ticker) & (panel["date"] <= end)]
    return g.set_index("date")["r1"].dropna() * 100.0  # percent returns for stability


def _model(kind: str, r: pd.Series, dist: str):
    from arch import arch_model

    return arch_model(r, mean="Constant", dist=dist, rescale=False, **SPEC[kind])


def fit_params(
    kind: str, panel: pd.DataFrame, ticker: str, train_end: pd.Timestamp, window: int, dist: str
) -> pd.Series | None:
    key = (kind, ticker, pd.Timestamp(train_end))
    if key in _FIT_CACHE:
        return _FIT_CACHE[key]
    r = _returns(panel, ticker, train_end).iloc[-window:]
    params = None
    if len(r) >= 500:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                res = _model(kind, r, dist).fit(disp="off", show_warning=False)
                if res.convergence_flag == 0:
                    params = res.params
            except Exception as e:  # numerical failures are recorded, not hidden
                log.warning("%s fit failed for %s at %s: %s", kind, ticker, train_end, e)
    _FIT_CACHE[key] = params
    return params


def forecast_path(
    kind: str,
    params: pd.Series,
    panel: pd.DataFrame,
    ticker: str,
    start: pd.Timestamp,
    end: pd.Timestamp,
    horizon: int,
    dist: str,
    burn: int = 1000,
) -> pd.Series:
    """Mean daily variance over the next ``horizon`` days, forecast at each date
    in [start, end] using returns up to that date only. Raw (not percent) units."""
    r = _returns(panel, ticker, end)
    first = int(r.index.searchsorted(pd.Timestamp(start)))
    lo = max(0, first - burn)
    r = r.iloc[lo:]
    pos = first - lo
    if pos >= len(r):
        return pd.Series(dtype=float)
    res = _model(kind, r, dist).fix(params)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if kind == "egarch" and horizon > 1:
            # EGARCH has no closed-form multi-step forecast, and simulated paths
            # can explode for persistent fits (one stock's 5-day forecast reached
            # 10^5 times its realised variance). Use the one-step forecast and
            # let log variance revert at the fitted persistence instead:
            # E[log s2(t+k)] = omega + beta * E[log s2(t+k-1)].
            fc = res.forecast(horizon=1, start=pos, reindex=False, method="analytic")
            ls = np.log(fc.variance.iloc[:, 0].to_numpy())
            omega, beta = float(params["omega"]), float(params["beta[1]"])
            path = [ls]
            for _ in range(horizon - 1):
                path.append(omega + beta * path[-1])
            v = pd.Series(np.exp(np.vstack(path)).mean(axis=0), index=fc.variance.index)
            return v / 1e4
        fc = res.forecast(horizon=horizon, start=pos, reindex=False, method="analytic")
    return fc.variance.mean(axis=1) / 1e4


class GarchVol(Model):
    family = "volatility"

    def __init__(
        self, kind: str = "garch", task: str = "var1", window: int = 1500, dist: str = "t"
    ):
        self.kind, self.task, self.window, self.dist = kind, task, window, dist
        self.name = {"garch": "garch11", "gjr": "gjr_garch", "egarch": "egarch"}[kind]

    def settings(self):
        return {"kind": self.kind, "window": self.window, "dist": self.dist, **SPEC[self.kind]}

    def fit(self, train: pd.DataFrame, ctx: FitContext) -> None:
        self.params = {}
        num, den = 0.0, 0.0
        tr_dates = pd.DatetimeIndex(sorted(train["date"].unique()))
        calib_start = tr_dates[max(0, len(tr_dates) - 252)]
        for t in train["ticker"].unique():
            p = fit_params(self.kind, ctx.panel, t, ctx.train_end, self.window, self.dist)
            self.params[t] = p
            if p is None:
                continue
            f = forecast_path(
                self.kind,
                p,
                ctx.panel,
                t,
                calib_start,
                ctx.train_end,
                HORIZON[self.task],
                self.dist,
            )
            y = train[train["ticker"] == t].set_index("date")[self.target].reindex(f.index)
            ok = np.isfinite(y.to_numpy()) & np.isfinite(f.to_numpy())
            num += y.to_numpy()[ok].sum()
            den += f.to_numpy()[ok].sum()
        self.scale = num / den if den > 0 else 1.0

    def predict(self, test: pd.DataFrame, ctx: FitContext) -> np.ndarray:
        out = pd.Series(np.nan, index=test.index)
        start = test["date"].min()
        for t, g in test.groupby("ticker"):
            p = self.params.get(t)
            if p is None:
                continue
            f = forecast_path(
                self.kind, p, ctx.panel, t, start, g["date"].max(), HORIZON[self.task], self.dist
            )
            out.loc[g.index] = f.reindex(g["date"]).to_numpy()
        # Stocks without enough history (or a failed fit) fall back to EWMA.
        fb = test["ewma_var"].to_numpy()
        vals = np.where(np.isfinite(out.to_numpy()), self.scale * out.to_numpy(), fb)
        return clip_var(vals)


class HARRV(Model):
    family = "volatility"
    name = "har_rv"

    def __init__(self, task: str = "var1"):
        self.task = task

    def settings(self):
        return {"regressors": ["har_d", "har_w", "har_m"], "estimator": "OLS per stock"}

    def fit(self, train, ctx):
        cols = ["har_d", "har_w", "har_m"]
        self.coef = {}
        sub = train.dropna(subset=[*cols, self.target])
        for t, g in sub.groupby("ticker"):
            if len(g) < 250:
                continue
            X = np.column_stack([np.ones(len(g)), g[cols].to_numpy()])
            self.coef[t] = np.linalg.lstsq(X, g[self.target].to_numpy(), rcond=None)[0]
        X = np.column_stack([np.ones(len(sub)), sub[cols].to_numpy()])
        self.pooled = np.linalg.lstsq(X, sub[self.target].to_numpy(), rcond=None)[0]

    def predict(self, test, ctx):
        cols = ["har_d", "har_w", "har_m"]
        X = np.column_stack([np.ones(len(test)), test[cols].fillna(test["ewma_var"].median())])
        B = np.vstack([self.coef.get(t, self.pooled) for t in test["ticker"]])
        pred = (X * B).sum(axis=1)
        # OLS in levels can go negative after a calm spell; floor at a fraction of EWMA.
        return clip_var(np.maximum(pred, 0.1 * test["ewma_var"].to_numpy()))


def garch_feature(
    panel: pd.DataFrame, rows: pd.DataFrame, train_end: pd.Timestamp, window: int, dist: str
) -> pd.Series:
    """One-step GARCH(1,1) variance forecast for each row, with parameters fitted
    on data up to ``train_end`` only. Used as an input to the ML models."""
    out = pd.Series(np.nan, index=rows.index)
    for t, g in rows.groupby("ticker"):
        p = fit_params("garch", panel, t, train_end, window, dist)
        if p is None:
            continue
        f = forecast_path(
            "garch", p, panel, t, g["date"].min(), g["date"].max(), 1, dist, burn=10_000
        )
        out.loc[g.index] = f.reindex(g["date"]).to_numpy()
    return out


def vol_models(task: str, cfg: dict) -> list[Model]:
    g = cfg["models"]["garch"]
    return [
        GarchVol("garch", task, g["window"], g["dist"]),
        GarchVol("gjr", task, g["window"], g["dist"]),
        GarchVol("egarch", task, g["window"], g["dist"]),
        HARRV(task),
    ]
