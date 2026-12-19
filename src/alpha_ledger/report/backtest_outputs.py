"""Everything derived from a finished backtest: the simulated portfolio, the
monthly scores used by the README chart, and the dashboard's history files."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from alpha_ledger.config import Config, load_config
from alpha_ledger.portfolio.sim import PortfolioConfig, simulate
from alpha_ledger.validation import metrics as M
from alpha_ledger.validation.evaluate import common_rows

log = logging.getLogger(__name__)


def signals_from(preds: pd.DataFrame, model: str = "ensemble") -> pd.DataFrame:
    d = preds[(preds["model"] == model) & (preds["task"] == "direction")]
    v = preds[(preds["model"] == model) & (preds["task"] == "var1")]
    sig = (
        d[["date", "ticker", "pred"]]
        .rename(columns={"pred": "p_up"})
        .merge(
            v[["date", "ticker", "pred"]].rename(columns={"pred": "var_pred"}),
            on=["date", "ticker"],
        )
    )
    return sig


def run_portfolios(preds: pd.DataFrame, prices: pd.DataFrame, cfg: Config) -> dict:
    base = cfg["portfolio"]
    stocks = [t for t in cfg.tickers if t != cfg["universe"]["benchmark"]]
    sig = signals_from(preds)
    variants = {
        "main": PortfolioConfig.from_cfg(base),
        "threshold_0.50": PortfolioConfig.from_cfg(base, entry_threshold=0.50),
        "threshold_0.55": PortfolioConfig.from_cfg(base, entry_threshold=0.55),
        "idealised_close_no_costs": PortfolioConfig.from_cfg(base, execution="close"),
    }
    results = {k: simulate(sig, prices, pc, stocks) for k, pc in variants.items()}
    # Deflated Sharpe: count every variant tried as a trial (only the honest,
    # tradeable ones; the idealised variant is not a strategy anyone could run).
    tradeable = [k for k in results if k != "idealised_close_no_costs"]
    trial_sr = [M.sharpe(results[k]["book"]["ret"].to_numpy()) / np.sqrt(252) for k in tradeable]
    dsr = M.deflated_sharpe(results["main"]["book"]["ret"].to_numpy(), trial_sr)
    return {
        "results": results,
        "dsr": dsr,
        "variants": {k: v.__dict__ for k, v in variants.items()},
    }


def monthly_scores(preds: pd.DataFrame, task: str) -> pd.DataFrame:
    sub = common_rows(preds, task)
    if task == "direction":
        loss = M.direction_losses(sub["y"].to_numpy(), sub["pred"].to_numpy())
        sub = sub.assign(loss=loss["logloss"], hit=1 - loss["error"])
    else:
        sub = sub.assign(
            loss=M.vol_losses(sub["y"].to_numpy(), sub["pred"].to_numpy())["qlike"], hit=np.nan
        )
    sub = sub.assign(month=sub["date"].dt.to_period("M").dt.to_timestamp())
    g = sub.groupby(["model", "version", "month"]).agg(
        loss=("loss", "mean"), hit=("hit", "mean"), n=("loss", "size")
    )
    return g.reset_index()


def write(preds: pd.DataFrame, prices: pd.DataFrame, cfg: Config | None = None) -> dict:
    cfg = cfg or load_config()
    out = cfg.path("results/backtest")
    site = cfg.path(cfg["site"]["data_dir"]) / "backtest"
    site.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)

    # The ensemble's out-of-sample predictions, kept in the repo for the /trades
    # page's history and for anyone who wants to check the backtest.
    ens = preds[(preds["model"] == "ensemble") & preds["task"].isin(["direction", "var1"])]
    ens[["date", "ticker", "model", "task", "pred"]].astype({"pred": "float32"}).to_parquet(
        out / "ensemble_predictions.parquet", index=False
    )
    for task in ["direction", "var1", "var5"]:
        monthly_scores(preds, task).to_csv(
            out / f"monthly_{task}.csv", index=False, float_format="%.6g"
        )

    pf = run_portfolios(preds, prices, cfg)
    summary = {
        k: {"stats": r["stats"], "spy_stats": r["spy_stats"]} for k, r in pf["results"].items()
    }
    summary["deflated_sharpe_main"] = pf["dsr"]
    summary["variants"] = pf["variants"]
    (out / "portfolio.json").write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8"
    )
    main = pf["results"]["main"]["book"]
    weekly = main[["equity", "spy_equity"]].resample("W-FRI").last().dropna()
    _dump(
        site / "portfolio.json",
        {
            "dates": [d.strftime("%Y-%m-%d") for d in weekly.index],
            "equity": weekly["equity"].round(2).tolist(),
            "spy": weekly["spy_equity"].round(2).tolist(),
            "stats": pf["results"]["main"]["stats"],
            "spy_stats": pf["results"]["main"]["spy_stats"],
        },
    )
    _write_stock_history(preds, cfg, site)
    from alpha_ledger.report.charts import line_chart

    line_chart(
        {
            "Simulated portfolio (next-open fills, costs)": weekly["equity"],
            "Buy and hold SPY": weekly["spy_equity"],
        },
        cfg.path("results/figures/backtest-portfolio"),
        "Simulated $10,000 portfolio vs SPY, walk-forward backtest",
        "value ($)",
    )
    return summary


def _clean(o):
    """Replace NaN and infinities with null: browsers reject NaN in JSON."""
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, list | tuple):
        return [_clean(v) for v in o]
    if isinstance(o, float | np.floating):
        return float(o) if np.isfinite(o) else None
    return o


def _dump(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(_clean(obj), separators=(",", ":"), default=_jsonable, allow_nan=False)
    path.write_text(text, encoding="utf-8")


def _jsonable(o):
    if isinstance(o, float | np.floating):
        return None if not np.isfinite(o) else round(float(o), 6)
    if isinstance(o, pd.Timestamp):
        return o.strftime("%Y-%m-%d")
    return str(o)


def _write_stock_history(preds: pd.DataFrame, cfg: Config, site: Path, days: int = 504) -> None:
    """Last two years of out-of-sample predictions per stock, for the dashboard."""
    ens = preds[preds["model"] == "ensemble"]
    last_dates = sorted(ens["date"].unique())[-days:]
    ens = ens[ens["date"].isin(last_dates)]
    for t in cfg.tickers:
        d = ens[(ens["ticker"] == t) & (ens["task"] == "direction")].set_index("date")
        v = ens[(ens["ticker"] == t) & (ens["task"] == "var1")].set_index("date")
        idx = d.index.union(v.index)
        d, v = d.reindex(idx), v.reindex(idx)
        _dump(
            site / "stocks" / f"{t}.json",
            {
                "ticker": t,
                "dates": [x.strftime("%Y-%m-%d") for x in idx],
                "p_up": d["pred"].round(4).tolist(),
                "actual_up": d["y"].tolist(),
                "pred_vol": np.sqrt(v["pred"]).round(5).tolist(),
                "actual_vol": np.sqrt(v["y"]).round(5).tolist(),
            },
        )
