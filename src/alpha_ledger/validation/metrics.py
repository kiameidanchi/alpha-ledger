"""Evaluation metrics and significance tests.

Significance is judged on the time series of *daily average* loss differences.
Averaging across stocks first matters: the 21 stocks on one day are strongly
correlated, so treating 21 rows as 21 independent observations would overstate
significance about twentyfold. The daily series is then tested with a
Diebold-Mariano test using a Newey-West (HAC) variance.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

EPS = 1e-6


def _clip(p):
    return np.clip(np.asarray(p, float), EPS, 1 - EPS)


def direction_losses(y: np.ndarray, p: np.ndarray) -> dict[str, np.ndarray]:
    p = _clip(p)
    return {
        "logloss": -(y * np.log(p) + (1 - y) * np.log(1 - p)),
        "brier": (p - y) ** 2,
        "error": ((p > 0.5).astype(float) != y).astype(float),
    }


def direction_metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    y = np.asarray(y, float)
    p = _clip(p)
    hard = (p > 0.5).astype(float)
    tpr = hard[y == 1].mean() if (y == 1).any() else np.nan
    tnr = (1 - hard[y == 0]).mean() if (y == 0).any() else np.nan
    try:
        auc = float(roc_auc_score(y, p)) if len(np.unique(p)) > 1 else 0.5
    except ValueError:
        auc = np.nan
    return {
        "n": len(y),
        "accuracy": float((hard == y).mean()),
        "balanced_accuracy": float(np.nanmean([tpr, tnr])),
        "logloss": float(direction_losses(y, p)["logloss"].mean()),
        "brier": float(((p - y) ** 2).mean()),
        "auc": auc,
        "up_rate": float(y.mean()),
    }


def vol_losses(y: np.ndarray, f: np.ndarray) -> dict[str, np.ndarray]:
    y = np.clip(np.asarray(y, float), 1e-12, None)
    f = np.clip(np.asarray(f, float), 1e-12, None)
    return {"qlike": y / f - np.log(y / f) - 1, "sq_vol_err": (np.sqrt(f) - np.sqrt(y)) ** 2}


def vol_metrics(y: np.ndarray, f: np.ndarray) -> dict[str, float]:
    loss = vol_losses(y, f)
    return {
        "n": len(y),
        "qlike": float(loss["qlike"].mean()),
        # RMSE on volatility (square root of variance), in daily units.
        "rmse_vol": float(np.sqrt(loss["sq_vol_err"].mean())),
    }


def newey_west_var(x: np.ndarray, lags: int | None = None) -> float:
    """HAC long-run variance of the mean of x."""
    x = np.asarray(x, float) - np.mean(x)
    n = len(x)
    lags = math.floor(4 * (n / 100) ** (2 / 9)) if lags is None else lags
    gamma0 = x @ x / n
    s = gamma0
    for k in range(1, lags + 1):
        w = 1 - k / (lags + 1)
        s += 2 * w * (x[k:] @ x[:-k]) / n
    return s / n


def diebold_mariano(loss_a: pd.Series, loss_b: pd.Series, horizon: int = 1) -> dict[str, float]:
    """DM test on daily mean losses. Negative stat means model A has lower loss.

    Uses the Harvey-Leybourne-Newbold small-sample correction and a t
    distribution. ``loss_*`` are Series indexed by date (already averaged).
    """
    d = (loss_a - loss_b).dropna()
    n = len(d)
    if n < 30:
        return {"dm_stat": np.nan, "p_value": np.nan, "n_days": n, "mean_diff": np.nan}
    var = newey_west_var(d.to_numpy(), lags=max(horizon - 1, int(4 * (n / 100) ** (2 / 9))))
    stat = d.mean() / math.sqrt(var) if var > 0 else 0.0
    hln = math.sqrt((n + 1 - 2 * horizon + horizon * (horizon - 1) / n) / n)
    stat *= hln
    p = 2 * stats.t.sf(abs(stat), df=n - 1)
    return {"dm_stat": float(stat), "p_value": float(p), "n_days": n, "mean_diff": float(d.mean())}


def daily_mean(df: pd.DataFrame, col: str) -> pd.Series:
    return df.groupby("date")[col].mean()


# ---------------------------------------------------------------- Sharpe stats


def sharpe(returns: np.ndarray, periods: int = 252) -> float:
    r = np.asarray(returns, float)
    sd = r.std(ddof=1)
    return float(r.mean() / sd * math.sqrt(periods)) if sd > 0 else 0.0


def probabilistic_sharpe(sr: float, sr_benchmark: float, n: int, skew: float, kurt: float) -> float:
    """Bailey & Lopez de Prado (2012). Sharpe ratios here are per period."""
    denom = math.sqrt(max(1 - skew * sr + (kurt - 1) / 4 * sr**2, 1e-12))
    return float(stats.norm.cdf((sr - sr_benchmark) * math.sqrt(n - 1) / denom))


def deflated_sharpe(returns: np.ndarray, trial_sharpes: list[float]) -> dict[str, float]:
    """Deflated Sharpe ratio (Bailey & Lopez de Prado, 2014).

    ``trial_sharpes`` are the per-period Sharpe ratios of every strategy
    variant that was tried. The benchmark is the Sharpe one would expect from
    the best of that many tries if none had any skill.
    """
    r = np.asarray(returns, float)
    n = len(r)
    sr = r.mean() / r.std(ddof=1) if r.std(ddof=1) > 0 else 0.0
    k = max(len(trial_sharpes), 1)
    var_sr = float(np.var(trial_sharpes, ddof=1)) if k > 1 else 1.0 / n
    gamma = 0.5772156649
    if k > 1:
        e_max = math.sqrt(var_sr) * (
            (1 - gamma) * stats.norm.ppf(1 - 1 / k) + gamma * stats.norm.ppf(1 - 1 / (k * math.e))
        )
    else:
        e_max = 0.0
    dsr = probabilistic_sharpe(
        sr, e_max, n, float(stats.skew(r)), float(stats.kurtosis(r, fisher=False))
    )
    return {
        "sharpe_annual": sr * math.sqrt(252),
        "sr0_annual": e_max * math.sqrt(252),
        "n_trials": k,
        "dsr": dsr,
    }
