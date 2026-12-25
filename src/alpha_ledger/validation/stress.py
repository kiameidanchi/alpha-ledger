"""Four harder questions about the headline results.

1. A tougher rival. GARCH(1,1) is the textbook standard, but a regression of
   log variance on its last day, week and month (log-HAR) is just as simple and
   better. How much of the gain over GARCH is left against it?
2. Trading costs. The ranking's spread is quoted before costs. How cheap would
   a trade have to be for anything to remain?
3. Patience. If the live edge is as large as in the backtest, how many trading
   days does the live record need before it shows?
4. Has it lasted? An average over 13 years can hide a signal that has faded, so
   the gain over log-HAR and the ranking are measured in both halves of the test.

``uv run alpha-ledger stress`` answers them on the same data and test blocks as
the backtest and writes results/backtest/stress.json.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy import stats

from alpha_ledger.config import Config, load_config
from alpha_ledger.data.store import load_dataset
from alpha_ledger.models.base import HORIZON, TARGET, clip_var
from alpha_ledger.validation import metrics as M
from alpha_ledger.validation.backtest import folds_for, prepare_panel
from alpha_ledger.validation.evaluate import ranking_metrics
from alpha_ledger.validation.splits import Fold

INPUTS = ["har_d", "har_w", "har_m"]


def _design(rows: pd.DataFrame) -> np.ndarray:
    return np.column_stack([np.ones(len(rows)), np.log(rows[INPUTS].clip(lower=1e-10))])


def log_har(panel: pd.DataFrame, folds: list[Fold], task: str) -> pd.Series:
    """Out-of-sample log-HAR variance forecasts, by (date, ticker).

    One regression for all stocks, refitted on each training window. Undoing the
    logs gives a median, so one factor, also from the training window, restores
    the mean.
    """
    y = TARGET[task]
    out = []
    for fold in folds:
        train = panel[panel["date"].isin(fold.train_dates)].dropna(subset=[*INPUTS, y])
        test = panel[panel["date"].isin(fold.test_dates)].dropna(subset=INPUTS)
        actual = train[y].clip(lower=1e-10).to_numpy()
        beta = np.linalg.lstsq(_design(train), np.log(actual), rcond=None)[0]
        scale = float(np.mean(actual / np.exp(_design(train) @ beta)))
        pred = clip_var(scale * np.exp(_design(test) @ beta))
        out.append(pd.Series(pred, index=pd.MultiIndex.from_frame(test[["date", "ticker"]])))
    return pd.concat(out)


def _middle(dates) -> pd.Timestamp:
    days = np.sort(pd.unique(pd.DatetimeIndex(dates)))
    return pd.Timestamp(days[len(days) // 2])


def against_log_har(panel, folds, ensemble: pd.DataFrame, garch_qlike: float, task: str) -> dict:
    ens = ensemble[ensemble["task"] == task].set_index(["date", "ticker"])["pred"]
    actual = panel.set_index(["date", "ticker"])[TARGET[task]]
    rows = pd.DataFrame({"ens": ens, "har": log_har(panel, folds, task), "y": actual}).dropna()
    loss = pd.DataFrame(
        {
            k: M.vol_losses(rows["y"].to_numpy(), rows[k].to_numpy())["qlike"]
            for k in ("ens", "har")
        },
        index=rows.index.get_level_values("date"),
    )
    daily = loss.groupby(level=0).mean()
    dm = M.diebold_mariano(daily["ens"], daily["har"], horizon=HORIZON[task])
    middle = _middle(daily.index)
    halves = [daily[daily.index < middle].mean(), daily[daily.index >= middle].mean()]
    q = loss.mean()
    return {
        "qlike_log_har": float(q["har"]),
        "qlike_ensemble": float(q["ens"]),
        "log_har_vs_garch": float(q["har"] / garch_qlike - 1),
        "ensemble_vs_log_har": float(q["ens"] / q["har"] - 1),
        "ensemble_vs_log_har_by_half": [float(h["ens"] / h["har"] - 1) for h in halves],
        "dm_t": dm["dm_stat"],
        "days": dm["n_days"],
    }


def ranking_costs(panel: pd.DataFrame, ensemble: pd.DataFrame, k: int = 5) -> dict:
    """Top ``k`` minus bottom ``k``, equal weights, traded every day."""
    preds = ensemble[ensemble["task"] == "relative"].merge(
        panel[["date", "ticker", "y_ret"]].dropna(), on=["date", "ticker"]
    )
    rank = preds.groupby("date")["pred"].rank(method="first")
    n = preds.groupby("date")["pred"].transform("size")
    weight = np.where(rank > n - k, 1 / k, np.where(rank <= k, -1 / k, 0.0))
    held = preds.assign(w=weight).pivot(index="date", columns="ticker", values="w").fillna(0.0)
    gross = (preds.assign(r=weight * np.expm1(preds["y_ret"])).groupby("date")["r"].sum()).mean()
    traded = held.diff().abs().sum(axis=1).iloc[1:].mean()
    return {
        "annual_before_costs": float(gross * 252),
        "traded_per_day": float(traded),
        "break_even_cost_per_trade": float(gross / traded),
    }


def ranking_by_half(panel: pd.DataFrame, ensemble: pd.DataFrame, k: int = 5) -> list[dict]:
    """The ranking's daily IC and its spread before costs, early and late."""
    preds = ensemble[ensemble["task"] == "relative"].merge(
        panel[["date", "ticker", "y_ret"]].dropna(), on=["date", "ticker"]
    )
    preds = preds.rename(columns={"y_ret": "y"})  # ranking_metrics wants a label on each row
    middle = _middle(preds["date"])
    out = []
    for half in (preds[preds["date"] < middle], preds[preds["date"] >= middle]):
        row = ranking_metrics(half, panel, k=k).loc["ensemble"]
        out.append(
            {
                "from": str(half["date"].min().date()),
                "to": str(half["date"].max().date()),
                "days": int(half["date"].nunique()),
                "ic": float(row["ic_mean"]),
                "ic_t": float(row["ic_t"]),
                "annual_before_costs": float(row["ls_annual"]),
            }
        )
    return out


def days_needed(t: float, days: int, power: float) -> int:
    """Days until an edge this strong reaches p < 0.05 with the given probability."""
    z = stats.norm.ppf(0.975) + stats.norm.ppf(power)
    return int(np.ceil(days * (z / abs(t)) ** 2))


def run(source: str = "auto", cfg: Config | None = None) -> dict:
    cfg = cfg or load_config()
    prices, macro, label = load_dataset(source, cfg)
    panel = prepare_panel(prices, macro, cfg)
    folds = folds_for(panel, cfg)
    results = cfg.path("results/backtest")
    summary = json.loads((results / "summary.json").read_text(encoding="utf-8"))
    ensemble = pd.read_parquet(results / "ensemble_predictions.parquet")
    ensemble["date"] = pd.to_datetime(ensemble["date"])
    score = {(t, r["model"]): r for t, rows in summary["tasks"].items() for r in rows}
    rival = {
        t: against_log_har(panel, folds, ensemble, score[t, "garch11"]["qlike"], t)
        for t in ("var1", "var5")
    }
    vol, rank = score["var1", "ensemble"], score["relative", "ensemble"]
    halves = ranking_by_half(panel, ensemble)
    out = {
        "data": label,
        "rival": rival,
        "ranking": {**ranking_costs(panel, ensemble), "by_half": halves},
        "live_days_needed": {
            name: {"even_chance": days_needed(t, n, 0.5), "80_percent": days_needed(t, n, 0.8)}
            for name, t, n in (
                ("volatility_vs_garch", vol["dm_stat"], vol["n_days"]),
                ("volatility_vs_log_har", rival["var1"]["dm_t"], rival["var1"]["days"]),
                ("ranking", rank["ic_t"], rank["n_days"]),
                ("ranking_as_in_second_half", halves[1]["ic_t"], halves[1]["days"]),
            )
        },
    }
    (results / "stress.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return out
