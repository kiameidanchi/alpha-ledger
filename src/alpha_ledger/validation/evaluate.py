"""Score out-of-sample predictions and test them against baselines."""

from __future__ import annotations

import numpy as np
import pandas as pd

from alpha_ledger.models.base import PROB_TASKS
from alpha_ledger.validation import metrics as M

DIRECTION_BASELINES = ["always_up", "hist_up_rate", "momentum", "coin_flip"]
VOL_REFERENCE = "garch11"


def common_rows(preds: pd.DataFrame, task: str) -> pd.DataFrame:
    """Rows where every model of the task has a prediction and the label exists,
    so every model is scored on exactly the same days and stocks."""
    sub = preds[(preds["task"] == task) & preds["y"].notna() & preds["pred"].notna()]
    n_models = sub["model"].nunique()
    counts = sub.groupby(["date", "ticker"])["model"].transform("nunique")
    return sub[counts == n_models]


def evaluate_task(preds: pd.DataFrame, task: str) -> pd.DataFrame:
    sub = common_rows(preds, task)
    rows = []
    loss_col = "logloss" if task in PROB_TASKS else "qlike"
    daily: dict[str, pd.Series] = {}
    for model, g in sub.groupby("model"):
        if task in PROB_TASKS:
            m = M.direction_metrics(g["y"].to_numpy(), g["pred"].to_numpy())
            losses = M.direction_losses(g["y"].to_numpy(), g["pred"].to_numpy())
        else:
            m = M.vol_metrics(g["y"].to_numpy(), g["pred"].to_numpy())
            losses = M.vol_losses(g["y"].to_numpy(), g["pred"].to_numpy())
        tmp = g[["date"]].assign(**{k: v for k, v in losses.items()})
        daily[model] = tmp.groupby("date")[loss_col].mean()
        if task in PROB_TASKS:
            daily[f"{model}__error"] = tmp.groupby("date")["error"].mean()
        rows.append(
            {
                "model": model,
                "version": str(g["version"].iloc[0]),
                "family": g["family"].iloc[0],
                **m,
            }
        )
    table = pd.DataFrame(rows).set_index("model")
    if task in PROB_TASKS:
        base = [b for b in DIRECTION_BASELINES if b in table.index]
        ref = table.loc[base, "logloss"].idxmin()
    else:
        ref = VOL_REFERENCE if VOL_REFERENCE in table.index else table[loss_col].idxmin()
    table["reference"] = ref
    table[f"{loss_col}_ratio"] = table[loss_col] / table.loc[ref, loss_col]
    h = 5 if task == "var5" else 1
    for model in table.index:
        dm = M.diebold_mariano(daily[model], daily[ref], horizon=h)
        table.loc[model, "dm_stat"] = dm["dm_stat"]
        table.loc[model, "dm_p"] = dm["p_value"]
        if task in PROB_TASKS:
            acc = M.diebold_mariano(daily[f"{model}__error"], daily[f"{ref}__error"])
            table.loc[model, "acc_dm_p"] = acc["p_value"]
    table["start"] = sub["date"].min()
    table["end"] = sub["date"].max()
    table["n_days"] = sub["date"].nunique()
    return table.sort_values(loss_col)


def passes_gate(row: pd.Series, task: str, gate: dict) -> bool:
    """A model may enter the live ledger if it beats its reference with
    statistical support. Baselines and the reference itself always enter:
    they are the yardstick."""
    if row["family"] == "baseline" or row.name == row["reference"]:
        return True
    if task in PROB_TASKS:
        ratio_ok = row["logloss_ratio"] < gate["direction_max_logloss_ratio"]
    else:
        ratio_ok = row["qlike_ratio"] < gate["vol_max_qlike_ratio"]
    sig_ok = np.isfinite(row["dm_p"]) and row["dm_p"] < gate["max_p_value"] and row["dm_stat"] < 0
    return bool(ratio_ok and sig_ok)


def by_year(preds: pd.DataFrame, task: str) -> pd.DataFrame:
    sub = common_rows(preds, task).assign(year=lambda d: d["date"].dt.year)
    out = []
    for (model, year), g in sub.groupby(["model", "year"]):
        if task in PROB_TASKS:
            m = M.direction_metrics(g["y"].to_numpy(), g["pred"].to_numpy())
            out.append(
                {"model": model, "year": year, "accuracy": m["accuracy"], "logloss": m["logloss"]}
            )
        else:
            m = M.vol_metrics(g["y"].to_numpy(), g["pred"].to_numpy())
            out.append({"model": model, "year": year, "qlike": m["qlike"]})
    return pd.DataFrame(out)


def ranking_metrics(
    preds: pd.DataFrame, panel: pd.DataFrame, task: str = "relative", k: int = 5
) -> pd.DataFrame:
    """How well each model ranks stocks against each other, day by day.

    * ``ic_mean``: average daily Spearman rank correlation between the
      prediction and the next-day return (the information coefficient), with a
      Newey-West t-statistic.
    * ``ls_annual``: annualised average return of holding the top ``k`` stocks
      and shorting the bottom ``k`` each day, equal-weighted, before costs.
    """
    sub = common_rows(preds, task)
    ret = panel[["date", "ticker", "y_ret"]]
    sub = sub.merge(ret, on=["date", "ticker"], how="left").dropna(subset=["y_ret"])
    rows = []
    for model, g in sub.groupby("model"):
        daily_ic = g.groupby("date").apply(
            lambda d: d["pred"].rank().corr(d["y_ret"].rank()) if d["pred"].nunique() > 1 else 0.0,
            include_groups=False,
        )

        def spread(d):
            d = d.sort_values("pred")
            return np.expm1(d["y_ret"].tail(k)).mean() - np.expm1(d["y_ret"].head(k)).mean()

        ls = g.groupby("date").apply(spread, include_groups=False)
        ic = daily_ic.dropna()
        t = ic.mean() / np.sqrt(M.newey_west_var(ic.to_numpy())) if len(ic) > 30 else np.nan
        rows.append(
            {
                "model": model,
                "ic_mean": float(ic.mean()),
                "ic_t": float(t),
                "ic_positive_days": float((ic > 0).mean()),
                "ls_annual": float(ls.mean() * 252),
                "ls_sharpe": float(M.sharpe(ls.to_numpy())),
            }
        )
    return pd.DataFrame(rows).set_index("model")
