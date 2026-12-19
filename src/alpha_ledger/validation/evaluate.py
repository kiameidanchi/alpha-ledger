"""Score out-of-sample predictions and test them against baselines."""

from __future__ import annotations

import numpy as np
import pandas as pd

from alpha_ledger.validation import metrics as M

DIRECTION_BASELINES = ["always_up", "hist_up_rate", "momentum"]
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
    loss_col = "logloss" if task == "direction" else "qlike"
    daily: dict[str, pd.Series] = {}
    for model, g in sub.groupby("model"):
        if task == "direction":
            m = M.direction_metrics(g["y"].to_numpy(), g["pred"].to_numpy())
            losses = M.direction_losses(g["y"].to_numpy(), g["pred"].to_numpy())
        else:
            m = M.vol_metrics(g["y"].to_numpy(), g["pred"].to_numpy())
            losses = M.vol_losses(g["y"].to_numpy(), g["pred"].to_numpy())
        tmp = g[["date"]].assign(**{k: v for k, v in losses.items()})
        daily[model] = tmp.groupby("date")[loss_col].mean()
        if task == "direction":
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
    if task == "direction":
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
        if task == "direction":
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
    if task == "direction":
        ratio_ok = row["logloss_ratio"] < gate["direction_max_logloss_ratio"]
    else:
        ratio_ok = row["qlike_ratio"] < gate["vol_max_qlike_ratio"]
    sig_ok = np.isfinite(row["dm_p"]) and row["dm_p"] < gate["max_p_value"] and row["dm_stat"] < 0
    return bool(ratio_ok and sig_ok)


def by_year(preds: pd.DataFrame, task: str) -> pd.DataFrame:
    sub = common_rows(preds, task).assign(year=lambda d: d["date"].dt.year)
    out = []
    for (model, year), g in sub.groupby(["model", "year"]):
        if task == "direction":
            m = M.direction_metrics(g["y"].to_numpy(), g["pred"].to_numpy())
            out.append(
                {"model": model, "year": year, "accuracy": m["accuracy"], "logloss": m["logloss"]}
            )
        else:
            m = M.vol_metrics(g["y"].to_numpy(), g["pred"].to_numpy())
            out.append({"model": model, "year": year, "qlike": m["qlike"]})
    return pd.DataFrame(out)
