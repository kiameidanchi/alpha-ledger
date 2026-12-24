"""Publish the live record: dashboard JSON, README scoreboard, charts."""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from alpha_ledger.calendar import next_session, sessions
from alpha_ledger.config import Config, load_config
from alpha_ledger.ledger import store
from alpha_ledger.models.base import PROB_TASKS
from alpha_ledger.portfolio.sim import PortfolioConfig, simulate
from alpha_ledger.report.backtest_outputs import _dump
from alpha_ledger.report.charts import line_chart, picture_tag

START, END = "<!-- SCOREBOARD:START -->", "<!-- SCOREBOARD:END -->"
BADGE_START, BADGE_END = "<!-- LEDGER-BADGE:START -->", "<!-- LEDGER-BADGE:END -->"
REFERENCE = {"direction": "momentum", "var1": "garch11", "var5": "garch11", "relative": "coin_flip"}
TASK_LABEL = {
    "direction": "Next-day direction",
    "var1": "Next-day volatility",
    "var5": "5-day volatility",
    "relative": "Beats the market (v2)",
}
NICE = {
    "always_up": "Always up",
    "coin_flip": "Coin flip",
    "hist_up_rate": "Historical up-rate",
    "momentum": "Momentum",
    "logistic_l2": "Logistic (L2)",
    "lgbm_direction": "LightGBM",
    "ensemble": "Ensemble",
    "yesterday_vol": "Yesterday's vol",
    "ewma_vol": "EWMA",
    "garch11": "GARCH(1,1)",
    "gjr_garch": "GJR-GARCH",
    "egarch": "EGARCH",
    "har_rv": "HAR-RV",
    "ridge_logvar": "Ridge",
    "lgbm_logvar": "LightGBM",
    "lstm": "LSTM",
    "tcn": "TCN",
    "transformer": "Transformer",
}


def nice(m: str) -> str:
    return NICE.get(m, m)


def live_scoreboard(scores: pd.DataFrame) -> pd.DataFrame:
    """Per live model: days scored, accuracy or QLIKE, and the same metric for the
    reference baseline on exactly the same (day, stock) rows."""
    if scores.empty:
        return pd.DataFrame()
    s = scores.copy()
    s["loss"] = s["loss"].astype(float)
    s["hit"] = pd.to_numeric(s["hit"], errors="coerce")
    rows = []
    for (task, model, version), g in s.groupby(["task", "model", "version"]):
        ref = s[(s["task"] == task) & (s["model"] == REFERENCE[task])]
        both = g.merge(
            ref[["as_of", "ticker", "loss", "hit"]], on=["as_of", "ticker"], suffixes=("", "_ref")
        )
        row = {
            "task": task,
            "model": model,
            "version": version,
            # the first session that was predicted, not the close the forecast was made after
            "since": str(next_session(pd.Timestamp(g["as_of"].min())).date()),
            "days": g["as_of"].nunique(),
            "loss": g["loss"].mean(),
            "ref_loss": both["loss_ref"].mean() if len(both) else np.nan,
        }
        if task in PROB_TASKS:
            row["accuracy"] = g["hit"].mean()
            row["ref_accuracy"] = both["hit_ref"].mean() if len(both) else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def missed_sessions(preds: pd.DataFrame) -> list[str]:
    """Sessions since launch that never got a forecast. They can't be filled in later."""
    if preds.empty:
        return []
    done = set(preds["target_date"])
    days = [d.strftime("%Y-%m-%d") for d in sessions(min(done), max(done))]
    return [d for d in days if d not in done]


def live_portfolio(preds: pd.DataFrame, prices: pd.DataFrame, cfg: Config) -> dict | None:
    ens = preds[preds["model"] == "ensemble"]
    if ens.empty:
        return None
    ens = ens.assign(date=pd.to_datetime(ens["as_of"]), pred=ens["pred"].astype(float))
    sig = ens[ens["task"] == "direction"][["date", "ticker", "pred"]].rename(
        columns={"pred": "p_up"}
    )
    sig = sig.merge(
        ens[ens["task"] == "var1"][["date", "ticker", "pred"]].rename(columns={"pred": "var_pred"}),
        on=["date", "ticker"],
    )
    stocks = [t for t in cfg.tickers if t != cfg["universe"]["benchmark"]]
    try:
        res = simulate(sig, prices, PortfolioConfig.from_cfg(cfg["portfolio"]), stocks)
    except (KeyError, IndexError, ValueError):
        return None  # not enough live days yet to realise a trade
    return res


def _fmt_pct(x: float, digits: int = 1) -> str:
    return "n/a" if x is None or not np.isfinite(x) else f"{100 * x:.{digits}f}%"


def _score_cells(task: str, r, b: dict) -> tuple[str, str, str]:
    if task in PROB_TASKS:
        live = _fmt_pct(r["accuracy"]) if r is not None else "pending"
        ref = _fmt_pct(r["ref_accuracy"]) if r is not None else "pending"
        return live, ref, _fmt_pct(b.get("accuracy", np.nan))
    live = f"{r['loss']:.3f}" if r is not None else "pending"
    ref = f"{r['ref_loss']:.3f}" if r is not None else "pending"
    return live, ref, f"{b.get('qlike', np.nan):.3f}"


def scoreboard_markdown(
    cfg: Config,
    board: pd.DataFrame,
    bt: dict,
    pf_live: dict | None,
    as_of: str,
    versions: dict,
    missed: list[str] | None = None,
) -> str:
    """A three-row headline table (the ensemble on each target against its
    reference), then every live model in a collapsible table."""
    days = int(board["days"].max()) if len(board) else 0
    since = min((m["since"] for m in versions.get("models", [])), default="")
    lines = []
    if days:
        lines.append(
            f"*Live record: {days} trading day{'s' if days > 1 else ''} scored. "
            f"Newest forecast: made after the close of {as_of}.*"
        )
    else:
        lines.append(
            f"*The live record starts with the session of {since}. Until then, "
            "the right-hand column is the backtest.*"
        )
    if missed:
        lines += ["", f"*No forecast was published before the open on: {', '.join(missed)}.*"]
    lines += [
        "",
        "| Target | Model | Live days | Live | Reference, same days | Backtest |",
        "|:--|:--|--:|--:|--:|--:|",
    ]
    bt_rows = {(t, r["model"]): r for t, rows in bt.get("tasks", {}).items() for r in rows}
    status = {(m["task"], m["model"]): m["status"] for m in versions.get("models", [])}
    unit = {"direction": "accuracy", "var1": "QLIKE", "var5": "QLIKE", "relative": "accuracy"}
    for task in TASK_LABEL:
        sel = (
            board[(board["task"] == task) & (board["model"] == "ensemble")] if len(board) else board
        )
        r = sel.iloc[0] if len(sel) else None
        live, ref, btv = _score_cells(task, r, bt_rows.get((task, "ensemble"), {}))
        tag = "" if status.get((task, "ensemble")) == "live" else " (shadow)"
        n = int(r["days"]) if r is not None else 0
        lines.append(
            f"| {TASK_LABEL[task]}, {unit[task]} | Ensemble{tag} | {n} | {live} | "
            f"{ref} ({nice(REFERENCE[task])}) | {btv} |"
        )
    lines += [
        "",
        "Lower QLIKE is better. *Shadow* means the model failed the backtest gate: its "
        "calls are still logged before the open, in a separate ledger, but it doesn't count "
        "as live.",
        "",
    ]
    lines += [
        "<details>",
        "<summary>Every live model</summary>",
        "",
        "| Target | Model | Since | Days | Live | Reference, same days | Backtest |",
        "|:--|:--|:--|--:|--:|--:|--:|",
    ]
    live_models = [m for m in versions.get("models", []) if m["status"] == "live"]
    for m in sorted(live_models, key=lambda m: (list(TASK_LABEL).index(m["task"]), m["model"])):
        task, model, version = m["task"], m["model"], m["version"]
        sel = (
            board[
                (board["task"] == task) & (board["model"] == model) & (board["version"] == version)
            ]
            if len(board)
            else board
        )
        r = sel.iloc[0] if len(sel) else None
        live, ref, btv = _score_cells(task, r, bt_rows.get((task, model), {}))
        n = int(r["days"]) if r is not None else 0
        lines.append(
            f"| {TASK_LABEL[task]} | {nice(model)} v{version} | {m['since']} | {n} | "
            f"{live} | {ref} | {btv} |"
        )
    lines += ["", "</details>", ""]
    if pf_live is not None:
        s, b = pf_live["stats"], pf_live["spy_stats"]
        lines.append(
            f"**Simulated portfolio, live:** {_fmt_pct(s['total_return'])} against SPY's "
            f"{_fmt_pct(b['total_return'])} since the first live trade."
        )
    else:
        lines.append("**Simulated portfolio, live:** starts trading after the first live session.")
    lines += [
        "",
        picture_tag(
            "results/figures/live-by-version",
            "Direction accuracy by model version, backtest then live",
        ),
    ]
    if versions.get("changelog"):
        lines += ["", "<details>", "<summary>Model version changelog</summary>", ""]
        for c in versions["changelog"][::-1]:
            lines.append(f"- `{c['date']}` {c['text']}")
        lines += ["", "</details>"]
    return "\n".join(lines)


def replace_between(text: str, start: str, end: str, body: str) -> str:
    pat = re.compile(re.escape(start) + r".*?" + re.escape(end), re.S)
    if not pat.search(text):
        raise ValueError(f"marker {start} not found")
    return pat.sub(lambda _: f"{start}\n{body}\n{end}", text)


def by_version_chart(cfg: Config, scores: pd.DataFrame, live_start: pd.Timestamp | None) -> None:
    """Rolling accuracy (direction) and QLIKE ratio vs GARCH (volatility), by
    model version, backtest months then live months."""
    bt = cfg.path("results/backtest")
    series = {}
    md = (
        pd.read_csv(bt / "monthly_direction.csv", parse_dates=["month"])
        if (bt / "monthly_direction.csv").exists()
        else pd.DataFrame()
    )
    mv = (
        pd.read_csv(bt / "monthly_var1.csv", parse_dates=["month"])
        if (bt / "monthly_var1.csv").exists()
        else pd.DataFrame()
    )
    if len(scores):
        s = scores.assign(
            month=pd.to_datetime(scores["as_of"]).dt.to_period("M").dt.to_timestamp(),
            loss=scores["loss"].astype(float),
            hit=pd.to_numeric(scores["hit"], errors="coerce"),
        )
        live_m = (
            s.groupby(["task", "model", "version", "month"])
            .agg(loss=("loss", "mean"), hit=("hit", "mean"), n=("loss", "size"))
            .reset_index()
        )
        md = pd.concat([md, live_m[live_m["task"] == "direction"].drop(columns="task")])
        mv = pd.concat([mv, live_m[live_m["task"] == "var1"].drop(columns="task")])
    if len(md):
        for model in ["ensemble", "lgbm_direction", "logistic_l2", "hist_up_rate"]:
            g = md[md["model"] == model]
            for ver, gv in g.groupby(g["version"].astype(str)):
                series[f"{nice(model)} v{ver}"] = (
                    gv.set_index("month")["hit"].rolling(12, min_periods=3).mean()
                )
        line_chart(
            series,
            cfg.path("results/figures/live-by-version"),
            "Direction accuracy by model version (12-month rolling)",
            "accuracy",
            live_start=live_start,
            hline=0.5,
            pct=True,
        )
    if len(mv):
        ref = mv[mv["model"] == "garch11"].groupby("month")["loss"].mean()
        vs = {}
        for model in ["ensemble", "lgbm_logvar", "har_rv", "ewma_vol"]:
            g = mv[mv["model"] == model]
            for ver, gv in g.groupby(g["version"].astype(str)):
                r = gv.groupby("month")["loss"].mean() / ref.reindex(gv["month"].unique())
                vs[f"{nice(model)} v{ver}"] = r.sort_index().rolling(12, min_periods=3).mean()
        line_chart(
            vs,
            cfg.path("results/figures/vol-by-version"),
            "Volatility error relative to GARCH(1,1) (12-month rolling, below 1 is better)",
            "QLIKE ratio",
            live_start=live_start,
            hline=1.0,
        )


def publish(cfg: Config | None = None, prices: pd.DataFrame | None = None) -> None:
    cfg = cfg or load_config()
    preds = pd.DataFrame(store.read(cfg.path(cfg["ledger"]["predictions_file"])))
    scores = pd.DataFrame(store.read(cfg.path(cfg["ledger"]["scores_file"])))
    # Shadow (non-gated) models: used for the ensemble's portfolio and charts,
    # never for the scoreboard.
    shadow = pd.DataFrame(store.read(cfg.path(cfg["ledger"]["shadow_predictions_file"])))
    shadow_scores = pd.DataFrame(store.read(cfg.path(cfg["ledger"]["shadow_scores_file"])))
    all_preds = pd.concat([preds, shadow], ignore_index=True)
    all_scores = pd.concat([scores, shadow_scores], ignore_index=True)
    vpath = cfg.path(cfg["ledger"]["versions_file"])
    versions = json.loads(vpath.read_text(encoding="utf-8")) if vpath.exists() else {}
    bt_path = cfg.path("results/backtest/summary.json")
    bt = json.loads(bt_path.read_text(encoding="utf-8")) if bt_path.exists() else {}
    as_of = preds["as_of"].max() if len(preds) else "not started"
    board = live_scoreboard(all_scores)
    pf_live = (
        live_portfolio(all_preds, prices, cfg) if (prices is not None and len(all_preds)) else None
    )
    live_start = pd.Timestamp(preds["as_of"].min()) if len(preds) else None
    by_version_chart(cfg, scores, live_start)

    site = cfg.path(cfg["site"]["data_dir"])
    _dump(
        site / "live" / "scoreboard.json",
        {
            "as_of": as_of,
            "updated_utc": datetime.now(UTC).isoformat(timespec="seconds"),
            "rows": board.to_dict("records") if len(board) else [],
        },
    )
    _dump(site / "versions.json", versions)
    _dump(site / "backtest" / "summary.json", bt)
    if len(all_preds):
        _write_live_stocks(all_preds, all_scores, cfg, site / "live" / "stocks")
    if pf_live is None:
        # An empty file until the first scored session, so the page never 404s.
        _dump(site / "live" / "portfolio.json", {"dates": [], "equity": [], "spy": []})
    else:
        book = pf_live["book"]
        _dump(
            site / "live" / "portfolio.json",
            {
                "dates": [d.strftime("%Y-%m-%d") for d in book.index],
                "equity": book["equity"].round(2).tolist(),
                "spy": book["spy_equity"].round(2).tolist(),
                "stats": pf_live["stats"],
                "spy_stats": pf_live["spy_stats"],
            },
        )

    readme = cfg.path("README.md")
    text = readme.read_text(encoding="utf-8")
    if START in text:
        text = replace_between(
            text,
            START,
            END,
            scoreboard_markdown(cfg, board, bt, pf_live, as_of, versions, missed_sessions(preds)),
        )
    if BADGE_START in text:
        label = as_of.replace("-", "--")
        text = replace_between(
            text,
            BADGE_START,
            BADGE_END,
            f'<img alt="Last ledger update: {as_of}" '
            f'src="https://img.shields.io/badge/last%20ledger%20update-{label}-0072B2">',
        )
    readme.write_text(text, encoding="utf-8")


def _write_live_stocks(preds: pd.DataFrame, scores: pd.DataFrame, cfg: Config, out: Path) -> None:
    p = preds[preds["model"] == "ensemble"]
    s = scores[scores["model"] == "ensemble"] if len(scores) else scores
    for t in cfg.tickers:
        d = p[(p["ticker"] == t) & (p["task"] == "direction")].set_index("as_of")["pred"]
        v = p[(p["ticker"] == t) & (p["task"] == "var1")].set_index("as_of")["pred"]
        idx = sorted(set(d.index) | set(v.index))
        act_up = act_v = pd.Series(dtype=float)
        if len(s):
            act_up = s[(s["ticker"] == t) & (s["task"] == "direction")].set_index("as_of")["actual"]
            act_v = s[(s["ticker"] == t) & (s["task"] == "var1")].set_index("as_of")["actual"]
        f = lambda x: None if x is None or not np.isfinite(x) else x  # noqa: E731
        _dump(
            out / f"{t}.json",
            {
                "ticker": t,
                "dates": idx,
                "p_up": [f(float(d.get(i, np.nan))) for i in idx],
                "actual_up": [f(float(act_up.get(i, np.nan))) for i in idx],
                "pred_vol": [f(float(np.sqrt(float(v.get(i, np.nan))))) for i in idx],
                "actual_vol": [f(float(np.sqrt(float(act_v.get(i, np.nan))))) for i in idx],
            },
        )
