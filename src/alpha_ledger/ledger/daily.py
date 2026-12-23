"""The daily job: score yesterday, predict tomorrow, publish.

Run after the US close. Steps, in order:

1. Work out ``as_of``: the latest session whose close has happened (with a
   15-minute buffer for the closing auction to settle).
2. Download fresh data and rebuild features.
3. Score every past prediction whose target period has now finished, and
   append the scores to ledger/scores.csv. A score is permanent, so it needs
   the official daily price of every session it covers; until then the
   prediction stays pending.
4. If ``as_of`` has no predictions yet, predict the next session with every
   live model and append to ledger/predictions.csv. The workflow commits the
   file straight away, before the next open. If a session is missing from the
   recent history nothing is predicted: ``MissingDataError`` asks for a later retry.
5. Rebuild the dashboard JSON, the README scoreboard and the charts.
"""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from alpha_ledger import calendar as cal
from alpha_ledger.calendar import latest_closed_session
from alpha_ledger.config import Config, load_config
from alpha_ledger.data.prices import REBUILT, missing_sessions
from alpha_ledger.ledger import store
from alpha_ledger.validation import metrics as M

log = logging.getLogger(__name__)

PRED_COLS = [
    "made_at_utc",
    "as_of",
    "target_date",
    "target_end",
    "ticker",
    "task",
    "model",
    "version",
    "fit_id",
    "pred",
]
SCORE_COLS = [
    "scored_at_utc",
    "as_of",
    "target_end",
    "ticker",
    "task",
    "model",
    "version",
    "pred",
    "actual",
    "loss",
    "hit",
]
from alpha_ledger.models.base import HORIZON, PROB_TASKS, TARGET  # noqa: E402


class MissingDataError(RuntimeError):
    """The recent price history has a hole. Nothing is wrong with the code: try again later."""


def nth_session_after(day: pd.Timestamp, n: int) -> pd.Timestamp:
    return cal.session_path(pd.Timestamp(day), n)[-1]


def forecast_due(cfg: Config, now: datetime) -> bool:
    """True while the next session has no forecast in the ledger and hasn't opened."""
    as_of = latest_closed_session(now)
    if pd.Timestamp(now) >= cal.session_open_utc(cal.next_session(as_of)):
        return False
    day = as_of.strftime("%Y-%m-%d")
    return all(r["as_of"] != day for r in store.read(cfg.path(cfg["ledger"]["predictions_file"])))


def official_days(prices: pd.DataFrame) -> dict[str, set[pd.Timestamp]]:
    """Per ticker, the days with the vendor's own daily price."""
    ok = prices[prices["source"] != REBUILT]
    return ok.groupby("ticker")["date"].agg(set).to_dict()


def settled(preds: pd.DataFrame, official: dict[str, set], bench: str) -> np.ndarray:
    """Which predictions can be scored: every session from ``as_of`` to the end of
    the target has an official price, for the stock and, where it matters, for SPY."""
    out = []
    for r in preds.itertuples():
        path = cal.session_path(pd.Timestamp(r.as_of), HORIZON[r.task])
        names = {r.ticker, bench} if r.task == "relative" else {r.ticker}
        out.append(all(d in official.get(t, ()) for t in names for d in path))
    return np.array(out, dtype=bool)


def live_models(versions_path: Path) -> set[tuple[str, str, str]]:
    if not versions_path.exists():
        return set()
    data = json.loads(versions_path.read_text(encoding="utf-8"))
    return {(m["task"], m["model"], m["version"]) for m in data["models"] if m["status"] == "live"}


def score_pending(
    panel: pd.DataFrame,
    cfg: Config,
    now: datetime,
    shadow: bool = False,
    official: dict[str, set] | None = None,
) -> int:
    pre = "shadow_" if shadow else ""
    pred_path = cfg.path(cfg["ledger"][f"{pre}predictions_file"])
    score_path = cfg.path(cfg["ledger"][f"{pre}scores_file"])
    preds = pd.DataFrame(store.read(pred_path))
    if preds.empty:
        return 0
    scores = pd.DataFrame(store.read(score_path))
    key = ["as_of", "ticker", "task", "model", "version"]
    if not scores.empty:
        done = scores[key].apply(tuple, axis=1)
        preds = preds[~preds[key].apply(tuple, axis=1).isin(set(done))]
    preds = preds[pd.to_datetime(preds["target_end"]) <= panel["date"].max()]
    if preds.empty:
        return 0
    if official is None:
        official = panel.groupby("ticker")["date"].agg(set).to_dict()
    ok = settled(preds, official, cfg["universe"]["benchmark"])
    if not ok.all():
        days = sorted(preds.loc[~ok, "target_end"].unique())
        log.warning("%d predictions wait for official prices (targets %s)", (~ok).sum(), days)
    preds = preds[ok]
    if preds.empty:
        return 0
    lab = panel[["date", "ticker", *TARGET.values()]].copy()
    lab["as_of"] = lab["date"].dt.strftime("%Y-%m-%d")
    preds = preds.merge(lab.drop(columns="date"), on=["as_of", "ticker"], how="left")
    rows = []
    stamp = now.isoformat(timespec="seconds")
    for _, r in preds.iterrows():
        p = float(r["pred"])
        y = r[TARGET[r["task"]]]
        if r["task"] in PROB_TASKS:
            if pd.isna(y):
                continue
            loss = float(M.direction_losses(np.array([y]), np.array([p]))["logloss"][0])
            hit = int((p > 0.5) == (y == 1))
        else:
            if pd.isna(y):
                continue
            loss = float(M.vol_losses(np.array([y]), np.array([p]))["qlike"][0])
            hit = ""
        rows.append(
            {
                "scored_at_utc": stamp,
                **{k: r[k] for k in key},
                "target_end": r["target_end"],
                "pred": p,
                "actual": float(y),
                "loss": loss,
                "hit": hit,
            }
        )
    return store.append(score_path, rows, SCORE_COLS)


def predict_and_append(panel: pd.DataFrame, cfg: Config, as_of: pd.Timestamp, now: datetime) -> int:
    from alpha_ledger.ledger.live import load_latest_bundle, predict_day

    pred_path = cfg.path(cfg["ledger"]["predictions_file"])
    shadow_path = cfg.path(cfg["ledger"]["shadow_predictions_file"])
    day = as_of.strftime("%Y-%m-%d")
    # Rows already published for this session are never re-written. A model
    # that joins mid-evening (a new version) still gets its rows, as long as
    # the session hasn't opened yet.
    existing = pd.concat(
        [pd.DataFrame(store.read(pred_path)), pd.DataFrame(store.read(shadow_path))],
        ignore_index=True,
    )
    done = set()
    if not existing.empty:
        e = existing[existing["as_of"] == day]
        done = set(zip(e["task"], e["model"], e["version"], e["ticker"], strict=True))
    target_open = cal.session_open_utc(cal.next_session(as_of))
    if pd.Timestamp(now) >= target_open:
        log.info("the session after %s has opened; no new predictions for it", day)
        return 0
    holes = missing_sessions(panel, cfg.tickers, as_of)
    if holes:
        days = sorted({str(d.date()) for d, _ in holes})
        raise MissingDataError(f"no forecast yet: prices missing for {len(holes)} rows on {days}")
    bundle = load_latest_bundle(cfg.path("models/live"))
    preds = predict_day(bundle, panel, as_of)
    if done:
        key = list(
            zip(preds["task"], preds["model"], preds["version"], preds["ticker"], strict=True)
        )
        preds = preds[[k not in done for k in key]]
        if preds.empty:
            log.info("predictions for %s already in the ledger", day)
            return 0
    allowed = live_models(cfg.path(cfg["ledger"]["versions_file"]))
    is_live = np.array(
        [
            (t, m, v) in allowed
            for t, m, v in zip(preds["task"], preds["model"], preds["version"], strict=True)
        ]
    )
    target = cal.next_session(as_of)
    stamp = now.isoformat(timespec="seconds")

    def rows_of(df: pd.DataFrame) -> list[dict]:
        return [
            {
                "made_at_utc": stamp,
                "as_of": day,
                "target_date": target.strftime("%Y-%m-%d"),
                "target_end": nth_session_after(as_of, HORIZON[r["task"]]).strftime("%Y-%m-%d"),
                "ticker": r["ticker"],
                "task": r["task"],
                "model": r["model"],
                "version": r["version"],
                "fit_id": bundle["fit_id"],
                "pred": float(r["pred"]),
            }
            for _, r in df.sort_values(["task", "model", "ticker"]).iterrows()
        ]

    n = store.append(pred_path, rows_of(preds[is_live]), PRED_COLS)
    store.append(shadow_path, rows_of(preds[~is_live]), PRED_COLS)
    regime_path = cfg.path("ledger/regime.csv")
    if day not in {r["as_of"] for r in store.read(regime_path)}:
        store.append(
            regime_path,
            [{"as_of": day, "regime_high": float(preds["regime_high"].iloc[0])}],
            ["as_of", "regime_high"],
        )
    return n


def run_daily(
    cfg: Config | None = None,
    now: datetime | None = None,
    source: str = "download",
    skip_news: bool = False,
    publish_outputs: bool = True,
) -> dict:
    cfg = cfg or load_config()
    now = now or datetime.now(UTC)
    as_of = latest_closed_session(now)
    log.info("as_of session: %s", as_of.date())
    if source == "download":
        from alpha_ledger.data.download import download_all

        prices, macro = download_all(cfg)
    else:
        from alpha_ledger.data.store import load_dataset

        prices, macro, _ = load_dataset(source, cfg)
    from alpha_ledger.validation.backtest import prepare_panel

    prices = prices[prices["date"] <= as_of]  # never a session that is still trading
    panel = prepare_panel(prices, macro, cfg)
    official = official_days(prices)
    n_scored = score_pending(panel, cfg, now, official=official)
    score_pending(panel, cfg, now, shadow=True, official=official)
    n_pred = predict_and_append(panel, cfg, as_of, now)
    n_news = 0
    if not skip_news:
        n_news = collect_news(cfg, as_of, now)
    if publish_outputs:
        from alpha_ledger.report.live_report import publish

        publish(cfg, prices)
    out = {"as_of": str(as_of.date()), "scored": n_scored, "predicted": n_pred, "news": n_news}
    log.info("daily run: %s", out)
    return out


def collect_news(cfg: Config, as_of: pd.Timestamp, now: datetime) -> int:
    try:
        from alpha_ledger.data.news import NEWS_COLUMNS, FinBert, collect_daily
    except ImportError:
        return 0
    path = cfg.path("ledger/news_sentiment.csv")
    existing = pd.DataFrame(store.read(path))
    day = as_of.strftime("%Y-%m-%d")
    if not existing.empty and (existing["as_of_date"] == day).any():
        return 0
    try:
        model = FinBert(cfg["news"]["model"])
        df = collect_daily(
            as_of, cfg["news"]["query_names"], model, now, cfg["news"]["max_headlines_per_ticker"]
        )
    except Exception as e:  # news is optional; never let it block the ledger
        log.warning("news collection skipped: %s", e)
        return 0
    return store.append(path, df.to_dict("records"), NEWS_COLUMNS)
