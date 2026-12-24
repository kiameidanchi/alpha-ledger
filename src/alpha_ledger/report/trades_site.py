"""Write the data files for kiameidanchi.com/trades.

The files hold percentages and forecasts, never prices: Yahoo's data is for
personal use, so its prices aren't passed on. Each day's open, high, low and
close are thousandths of a percent against the close before, and volume is a
percentage of the stock's usual volume. Multiply every price by any number and
the files stay the same, so no price can be read back from them.

For each stock:

* the daily moves;
* what the models said about each session after the previous close: P(up), one
  standard deviation, P(beats SPY), and whether the direction was right and the
  close landed inside one and two standard deviations (a well-calibrated
  forecast should catch about 68% and 95%);
* the forecast for the next session, and a cone for the next five from the
  5-day volatility forecast: +/- sigma5 * sqrt(k) after k sessions.

The page turns P(up) and sigma into "ghost candles": one opens at the previous
close, leans by mu = (2p - 1) * sigma * sqrt(2/pi) (the expected move if its
sign follows P(up) and its size follows the volatility forecast), and has wicks
at +/- 1 sigma.

Four kinds of file in ``site/trades-data``:

* ``index.json``: the list of stocks, the ranking and the scores;
* ``record.json``: the track record, with the paper portfolio and every model;
* ``recent/<stock>.json``: from 1 January of last year, rewritten every night;
* ``history/<stock>.json``: everything before that. It changes once a year, so
  the nightly commits stay small.
"""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime
from itertools import pairwise
from pathlib import Path

import numpy as np
import pandas as pd

from alpha_ledger import calendar as cal
from alpha_ledger.config import Config, load_config
from alpha_ledger.ledger import store
from alpha_ledger.models.base import PROB_TASKS
from alpha_ledger.report.live_report import REFERENCE, live_portfolio, live_scoreboard, nice

TASKS = ["direction", "var1", "var5", "relative"]
MOVE = 100_000  # daily moves are written in thousandths of a percent
CHANCE = 10_000  # chances and standard deviations in hundredths of a percent
START_MONEY = 10_000  # what the paper portfolio begins with, in dollars
MATURE = 150  # scored days a live record needs before its yearly figures mean anything


def _day(d: pd.Timestamp) -> int:
    """Days since 1 January 1970."""
    return (pd.Timestamp(d) - pd.Timestamp("1970-01-01")).days


def daily_moves(px: pd.DataFrame) -> dict[str, list[int]]:
    """Open, high, low and close of each day in thousandths of a percent.

    Each day is measured from the rounded close before it, not from the real
    one, so rounding errors can't add up over the years. The first day has no
    close before it and is measured from its own.
    """
    out: dict[str, list[int]] = {k: [] for k in "ohlc"}
    before = float(px["close"].iloc[0])
    for row in px[["open", "high", "low", "close"]].itertuples(index=False):
        for k, x in zip("ohlc", row, strict=True):
            out[k].append(round(MOVE * (float(x) / before - 1)))
        before *= 1 + out["c"][-1] / MOVE
    return out


def _wide(df: pd.DataFrame, date_col: str, source: str) -> pd.DataFrame:
    w = df.pivot_table(index=[date_col, "ticker"], columns="task", values="pred").reset_index()
    w = w.rename(columns={date_col: "as_of"})
    for t in TASKS:
        if t not in w:
            w[t] = np.nan
    w["as_of"] = pd.to_datetime(w["as_of"])
    w["source"] = source
    return w[["as_of", "ticker", *TASKS, "source"]]


def ensemble_predictions(cfg: Config, backtest_preds: pd.DataFrame | None) -> pd.DataFrame:
    """as_of, ticker, direction, var1, var5, relative, source (backtest or live)."""
    frames = []
    if backtest_preds is not None and len(backtest_preds):
        b = backtest_preds[backtest_preds["model"] == "ensemble"]
        frames.append(_wide(b, "date", "backtest"))
    live = pd.concat(
        [
            pd.DataFrame(store.read(cfg.path(cfg["ledger"][f])))
            for f in ("predictions_file", "shadow_predictions_file")
        ],
        ignore_index=True,
    )
    if len(live):
        live = live[live["model"] == "ensemble"]
        if len(live):
            frames.append(_wide(live.assign(pred=live["pred"].astype(float)), "as_of", "live"))
    if not frames:
        return pd.DataFrame(columns=["as_of", "ticker", *TASKS, "source"])
    out = pd.concat(frames, ignore_index=True)
    # Live values win over backtest ones for the same day, column by column
    # ("live" sorts after "backtest", and last() skips missing values).
    out = out.sort_values("source").groupby(["as_of", "ticker"], as_index=False).last()
    return out.dropna(subset=["direction", "var1"])


def _r(x, n=4):
    if x is None:
        return None
    x = float(x)
    return round(x, n) if np.isfinite(x) else None


def stock_payload(t: str, px: pd.DataFrame, preds: pd.DataFrame) -> dict:
    """Everything the page shows about one stock, over the whole history."""
    px = px.sort_values("date").reset_index(drop=True)
    dates = list(px["date"])
    close = px["close"].to_numpy(float)
    pos = {d: i for i, d in enumerate(dates)}
    n = len(dates)
    out = {
        "ticker": t,
        "day": [_day(d) for d in dates],
        **daily_moves(px),
        "volume": px["volume"].fillna(0).to_numpy(float),
        "p": [None] * n,
        "s": [None] * n,
        "r": [None] * n,
        "result": [None] * n,
        "live": [False] * n,
        "next": None,
    }
    for r in preds[preds["ticker"] == t].sort_values("as_of").itertuples():
        d = pd.Timestamp(r.as_of)
        if d not in pos:
            continue
        i = pos[d] + 1  # the session the forecast is for
        prev = float(close[i - 1])
        sig = math.sqrt(max(float(r.var1), 0.0))
        rel = None if pd.isna(r.relative) else float(r.relative)
        if i < n:
            act = float(close[i])
            z = abs(math.log(act / prev)) / sig if sig > 0 else np.inf
            out["p"][i] = round(CHANCE * (float(r.direction) - 0.5))
            out["s"][i] = round(CHANCE * sig)
            out["r"][i] = None if rel is None else round(CHANCE * (rel - 0.5))
            right = (r.direction > 0.5) == (act > prev)
            out["result"][i] = int(right) + 2 * int(z <= 1) + 4 * int(z <= 2)
            out["live"][i] = r.source == "live"
        else:
            sessions = [cal.next_session(d)]
            for _ in range(4):
                sessions.append(cal.next_session(sessions[-1]))
            s5 = math.sqrt(max(float(r.var5), 0.0)) if not pd.isna(r.var5) else sig
            out["next"] = {
                "day": _day(sessions[0]),
                "date": sessions[0].strftime("%Y-%m-%d"),
                "as_of": d.strftime("%Y-%m-%d"),
                "p": round(float(r.direction), 4),
                "sigma": round(sig, 5),
                "rel": _r(rel),
                "source": r.source,
                "cone": {
                    "day": [_day(x) for x in sessions],
                    "k": [round(s5 * math.sqrt(k + 1), 5) for k in range(5)],
                },
            }
    return out


def recent_start(last_session: pd.Timestamp) -> pd.Timestamp:
    """The nightly files begin on 1 January of last year, so they always cover a full year."""
    return pd.Timestamp(year=pd.Timestamp(last_session).year - 1, month=1, day=1)


def cut(payload: dict, start: int, stop: int, usual_volume: float) -> dict:
    """One file: the sessions from ``start`` to ``stop``, written as short as possible.

    ``day`` holds the first date and then the gaps. ``p``, ``s``, ``r`` and
    ``result`` begin at the first session that had a forecast, number ``from``.
    ``result`` has one character a session: 1 for the right direction, plus 2 for
    inside one standard deviation, plus 4 for inside two, or "-".
    """
    day = payload["day"][start:stop]
    has = [i for i in range(start, stop) if payload["p"][i] is not None]
    first = has[0] if has else stop
    out = {
        "ticker": payload["ticker"],
        "day": day[:1] + [b - a for a, b in pairwise(day)],
        **{k: payload[k][start:stop] for k in "ohlc"},
        "v": [round(100 * x / usual_volume) for x in payload["volume"][start:stop]],
        "from": first - start,
        **{k: payload[k][first:stop] for k in "psr"},
        "result": "".join("-" if x is None else str(x) for x in payload["result"][first:stop]),
        "live": [i - start for i in range(start, stop) if payload["live"][i]],
    }
    if stop == len(payload["day"]):
        out["next"] = payload["next"]
    return out


def split(payload: dict, first_recent: pd.Timestamp) -> tuple[dict, dict]:
    """The yearly file with the past and the nightly file that follows on from it."""
    n = len(payload["day"])
    at = next((i for i, d in enumerate(payload["day"]) if d >= _day(first_recent)), n)
    past = payload["volume"][:at] if at else payload["volume"]
    usual = float(np.mean(past)) or 1.0
    return cut(payload, 0, at, usual), cut(payload, at, n, usual)


def live_status(preds: pd.DataFrame, last_session: pd.Timestamp) -> dict:
    """How far the live record has got.

    ``live_days`` counts sessions with a live forecast, including one published
    for a session that hasn't happened yet. ``live_scored_days`` counts only the
    sessions that have closed, so the page can say "Live from" before the first
    one and "Live since" after it.
    """
    as_of = pd.to_datetime(preds.loc[preds["source"] == "live", "as_of"]).drop_duplicates()
    if as_of.empty:
        return {"live_days": 0, "live_scored_days": 0, "first_live": None}
    # A forecast made after the close of as_of is for the next session, which
    # has closed once as_of is before the last session in the price data.
    return {
        "live_days": len(as_of),
        "live_scored_days": int((as_of < pd.Timestamp(last_session)).sum()),
        # The first session that had a live forecast published before it opened.
        "first_live": str(cal.next_session(as_of.min()).date()),
    }


def backtest_headline(path: Path) -> dict | None:
    """The volatility result against GARCH(1,1), from results/backtest/summary.json."""
    if not path.exists():
        return None
    tasks = json.loads(path.read_text(encoding="utf-8")).get("tasks", {})
    out = {}
    for task in ("var1", "var5"):
        row = next((r for r in tasks.get(task, []) if r.get("model") == "ensemble"), None)
        if row is None or row.get("reference") != "garch11":
            continue
        out[task] = {
            "vs_garch": _r(row["qlike_ratio"] - 1, 4),
            "dm_t": _r(row["dm_stat"], 2),
            "start": str(row["start"])[:10],
            "end": str(row["end"])[:10],
        }
    return out or None


def summary(
    payloads: dict[str, dict], preds: pd.DataFrame, prices: pd.DataFrame, bench: str
) -> dict:
    tick = []
    cov1, cov2, hits = [], [], []
    for t, p in payloads.items():
        year = [x for x in p["result"] if x is not None][-252:]
        hit, in1, in2 = ([int(bool(x & bit)) for x in year] for bit in (1, 2, 4))
        cov1 += in1
        cov2 += in2
        hits += hit
        nx = p["next"]
        c = prices.loc[prices["ticker"] == t].sort_values("date")["close"].to_numpy(float)
        tick.append(
            {
                "ticker": t,
                "chg": round(c[-1] / c[-2] - 1, 5),
                "next": None if nx is None else {k: nx[k] for k in ("p", "sigma", "rel", "date")},
                "hit_252": _r(np.mean(hit)) if hit else None,
                "in1_252": _r(np.mean(in1)) if in1 else None,
            }
        )
    # Leaderboards: the newest ranking, and how the previous one turned out.
    rel = preds.dropna(subset=["relative"])
    rel = rel[rel["ticker"] != bench]
    boards: dict = {}
    if len(rel):
        days = sorted(rel["as_of"].unique())
        last = rel[rel["as_of"] == days[-1]].sort_values("relative", ascending=False)
        boards["next"] = {
            "as_of": str(pd.Timestamp(days[-1]).date()),
            "rows": [
                {
                    "ticker": r.ticker,
                    "rel": _r(r.relative),
                    "p": _r(r.direction),
                    "sigma": _r(math.sqrt(r.var1), 5),
                }
                for r in last.itertuples()
            ],
        }
        close = prices.pivot(index="date", columns="ticker", values="close").sort_index()
        ret = close.pct_change().shift(-1)
        scored = [d for d in days if d in ret.index and not ret.loc[d].isna().all()]
        if scored:
            d = scored[-1]
            prev = rel[rel["as_of"] == d].sort_values("relative", ascending=False)
            r_next = ret.loc[d]
            mkt = float(r_next.get(bench, np.nan))
            rows = [
                {
                    "ticker": r.ticker,
                    "rel": _r(r.relative),
                    "ret": _r(r_next.get(r.ticker), 5),
                    "beat": int(r_next.get(r.ticker, np.nan) > mkt),
                }
                for r in prev.itertuples()
            ]
            top = np.nanmean([x["ret"] for x in rows[:5] if x["ret"] is not None])
            bot = np.nanmean([x["ret"] for x in rows[-5:] if x["ret"] is not None])
            boards["last"] = {
                "as_of": str(pd.Timestamp(d).date()),
                "target": str(ret.index[ret.index.get_loc(d) + 1].date()),
                "rows": rows,
                "spy": _r(mkt, 5),
                "top5": _r(top, 5),
                "bottom5": _r(bot, 5),
            }
        # Rank skill over the last year: daily Spearman correlation of
        # P(beats SPY) with the next day's returns.
        ics = []
        for d in scored[-252:]:
            g = rel[rel["as_of"] == d].set_index("ticker")["relative"]
            r = ret.loc[d].reindex(g.index)
            ok = r.notna()
            if ok.sum() > 5:
                ics.append(g[ok].rank().corr(r[ok].rank()))
        boards["ic_252"] = _r(np.nanmean(ics)) if ics else None
    last_session = prices["date"].max()
    return {
        "updated_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "last_session": str(last_session.date()),
        **live_status(preds, last_session),
        "coverage_1s": _r(np.mean(cov1)) if cov1 else None,
        "coverage_2s": _r(np.mean(cov2)) if cov2 else None,
        "hit_rate": _r(np.mean(hits)) if hits else None,
        "tickers": tick,
        "leaderboard": boards,
    }


def curve(dates: list, before: pd.Timestamp, ours, spy, stats: dict, spy_stats: dict) -> dict:
    """The paper portfolio next to holding SPY, in whole dollars, from the $10,000 it starts with.

    The yearly figures only mean something over a long time, so a short record
    has none of them.
    """
    day = [_day(before), *(_day(d) for d in dates)]
    keep = ["total_return"]
    if stats.get("days", 0) >= MATURE:
        keep += ["cagr", "ann_vol", "sharpe", "max_drawdown"]
    return {
        "day": day[:1] + [b - a for a, b in pairwise(day)],
        "ours": [START_MONEY, *(round(float(x)) for x in ours)],
        "spy": [START_MONEY, *(round(float(x)) for x in spy)],
        "days": int(stats.get("days", len(day) - 1)),
        "stats": {k: [_r(stats.get(k)), _r(spy_stats.get(k))] for k in keep},
    }


def track_record(cfg: Config, prices: pd.DataFrame) -> dict:
    """The paper portfolio, and every model that was tried: how it tested and how it does live."""
    ledger = cfg["ledger"]
    both = {
        kind: pd.concat(
            [pd.DataFrame(store.read(cfg.path(ledger[f]))) for f in (kind, f"shadow_{kind}")],
            ignore_index=True,
        )
        for kind in ("predictions_file", "scores_file")
    }
    board = live_scoreboard(both["scores_file"])
    live = {(r["task"], r["model"], str(r["version"])): r for r in board.to_dict("records")}
    versions = cfg.path(ledger["versions_file"])
    tried = json.loads(versions.read_text(encoding="utf-8"))["models"] if versions.exists() else []

    def right(model: str, share: float) -> float:
        """How often it was right. A coin flip is right half the time by definition."""
        return 0.5 if model == "coin_flip" else share

    models = []
    for m in tried:
        task, name, test = m["task"], m["model"], m["backtest"]
        rival = next(x for x in tried if x["task"] == task and x["model"] == REFERENCE[task])
        now = live.get((task, name, str(m["version"])))
        if task in PROB_TASKS:  # judged by how often it was right
            score = right(name, test["accuracy"])
            vs = score - right(rival["model"], rival["backtest"]["accuracy"])
            today = right(name, now["accuracy"]) if now else None
        else:  # judged by its error
            score, vs = test["qlike"], test["qlike_ratio"] - 1
            today = now["loss"] if now else None
        baseline = m["family"] == "baseline" or name == rival["model"]
        models.append(
            {
                "task": task,
                "model": nice(name),
                "state": "baseline" if baseline else m["status"],
                "rival": name == rival["model"],
                "test": _r(score),
                "vs": _r(vs),
                "live": _r(today),
                "days": int(now["days"]) if now else 0,
            }
        )
    paper = {}
    weekly = cfg.path(cfg["site"]["data_dir"]) / "backtest" / "portfolio.json"
    if weekly.exists():
        w = json.loads(weekly.read_text(encoding="utf-8"))
        dates = [pd.Timestamp(d) for d in w["dates"]]
        before = dates[0] - pd.Timedelta(days=7)
        paper["test"] = curve(dates, before, w["equity"], w["spy"], w["stats"], w["spy_stats"])
    pf = (
        live_portfolio(both["predictions_file"], prices, cfg)
        if len(both["predictions_file"])
        else None
    )
    if pf is not None:
        b = pf["book"]
        before = cal.previous_session(b.index[0])
        paper["live"] = curve(
            list(b.index), before, b["equity"], b["spy_equity"], pf["stats"], pf["spy_stats"]
        )
    return {"paper": paper, "models": models}


def build(
    prices: pd.DataFrame,
    cfg: Config | None = None,
    backtest_preds: pd.DataFrame | None = None,
    out_dir: Path | None = None,
) -> Path:
    cfg = cfg or load_config()
    out_dir = out_dir or cfg.path("site/trades-data")
    for name in ("recent", "history"):
        (out_dir / name).mkdir(parents=True, exist_ok=True)

    preds = ensemble_predictions(cfg, backtest_preds)
    prices = prices[prices["ticker"].isin(cfg.tickers)]
    payloads = {}
    for t in cfg.tickers:
        px = prices[prices["ticker"] == t]
        if len(px) > 2:
            payloads[t] = stock_payload(t, px, preds)
    meta = summary(payloads, preds, prices, cfg["universe"]["benchmark"])
    meta["backtest"] = backtest_headline(cfg.path("results/backtest/summary.json"))

    def dump(path: Path, obj) -> None:
        path.write_text(json.dumps(obj, separators=(",", ":"), allow_nan=False), encoding="utf-8")

    first_recent = recent_start(prices["date"].max())
    for t, p in payloads.items():
        history, recent = split(p, first_recent)
        dump(out_dir / "history" / f"{t}.json", history)
        dump(out_dir / "recent" / f"{t}.json", recent)
    dump(out_dir / "record.json", track_record(cfg, prices))
    dump(out_dir / "index.json", meta)
    return out_dir
