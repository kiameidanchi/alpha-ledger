"""Build the data for kiameidanchi.com/trades.

For each stock: daily candles (split-adjusted, as charting sites show them),
plus everything the models said about each session:

* a **ghost candle** per session, predicted after the previous close. It opens
  at that close, closes at close * exp(mu) with mu = (2p - 1) * sigma *
  sqrt(2/pi) (the expected move if its sign follows P(up) and its size follows
  the volatility forecast), and has wicks at +/- 1 sigma;
* whether the real close landed inside the predicted 1- and 2-sigma ranges
  (a well-calibrated forecast should catch about 68% and 95%);
* P(beats SPY) from the v2 relative model, which ranks the stocks daily;
* a **forecast cone** for the next five sessions from the 5-day volatility
  forecast: +/- sigma5 * sqrt(k) after k sessions.

Two outputs:
* the full history, bundled into the static site (``build/trades-site``);
* the last ``recent_days`` sessions, written to ``site/trades-data`` and
  committed daily. Once the repo is public the page fetches these from GitHub,
  so the static site keeps itself up to date with no deploy keys.
"""

from __future__ import annotations

import json
import math
import shutil
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from alpha_ledger import calendar as cal
from alpha_ledger.config import Config, load_config
from alpha_ledger.ledger import store

K = math.sqrt(2 / math.pi)
TASKS = ["direction", "var1", "var5", "relative"]


def ghost(prev_close: float, p: float, var: float) -> dict:
    s = math.sqrt(max(var, 0.0))
    mu = (2 * p - 1) * s * K
    return {
        "o": prev_close,
        "c": prev_close * math.exp(mu),
        "h": prev_close * math.exp(s),
        "l": prev_close * math.exp(-s),
    }


def _ts(d: pd.Timestamp) -> int:
    return int(pd.Timestamp(d).tz_localize("UTC").timestamp())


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
    px = px.sort_values("date")
    dates = list(px["date"])
    close = px["close"].to_numpy(float)
    pos = {d: i for i, d in enumerate(dates)}
    candles = {
        "t": [_ts(d) for d in dates],
        "o": px["open"].round(4).tolist(),
        "h": px["high"].round(4).tolist(),
        "l": px["low"].round(4).tolist(),
        "c": px["close"].round(4).tolist(),
        "v": px["volume"].fillna(0).astype(np.int64).tolist(),
    }
    gh = {k: [] for k in ["t", "o", "h", "l", "c", "p", "s", "rel", "src", "hit", "in1", "in2"]}
    nxt = None
    for r in preds[preds["ticker"] == t].sort_values("as_of").itertuples():
        d = pd.Timestamp(r.as_of)
        if d not in pos:
            continue
        i = pos[d]
        prev = float(close[i])
        sig = math.sqrt(max(float(r.var1), 0.0))
        gc = ghost(prev, float(r.direction), float(r.var1))
        rel = None if pd.isna(r.relative) else float(r.relative)
        if i + 1 < len(dates):
            act = float(close[i + 1])
            z = abs(math.log(act / prev)) / sig if sig > 0 else np.inf
            gh["t"].append(_ts(dates[i + 1]))
            for k in "ohlc":
                gh[k].append(round(gc[k], 4))
            gh["p"].append(round(float(r.direction), 4))
            gh["s"].append(round(sig, 5))
            gh["rel"].append(_r(rel))
            gh["src"].append("L" if r.source == "live" else "B")
            gh["hit"].append(int((r.direction > 0.5) == (act > prev)))
            gh["in1"].append(int(z <= 1))
            gh["in2"].append(int(z <= 2))
        else:
            sessions = [cal.next_session(d)]
            for _ in range(4):
                sessions.append(cal.next_session(sessions[-1]))
            s5 = math.sqrt(max(float(r.var5), 0.0)) if not pd.isna(r.var5) else sig
            nxt = {
                "t": _ts(sessions[0]),
                "date": sessions[0].strftime("%Y-%m-%d"),
                "as_of": d.strftime("%Y-%m-%d"),
                "p": round(float(r.direction), 4),
                "sigma": round(sig, 5),
                "sigma5": round(s5, 5),
                "rel": _r(rel),
                "source": r.source,
                "base": round(prev, 4),
                **{k: round(v, 4) for k, v in gc.items()},
                "cone": {
                    "t": [_ts(s) for s in sessions],
                    "k": [round(s5 * math.sqrt(k + 1), 5) for k in range(5)],
                },
            }
    return {"ticker": t, "candles": candles, "ghost": gh, "next": nxt}


def _tail(payload: dict, n: int) -> dict:
    out = dict(payload)
    out["candles"] = {k: v[-n:] for k, v in payload["candles"].items()}
    t0 = out["candles"]["t"][0]
    g = payload["ghost"]
    keep = [i for i, t in enumerate(g["t"]) if t >= t0]
    out["ghost"] = {k: [v[i] for i in keep] for k, v in g.items()}
    return out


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
        c = p["candles"]["c"]
        g = p["ghost"]
        cov1 += g["in1"][-252:]
        cov2 += g["in2"][-252:]
        hits += g["hit"][-252:]
        nx = p["next"]
        tick.append(
            {
                "ticker": t,
                "last": round(c[-1], 2),
                "chg": round(c[-1] / c[-2] - 1, 5),
                "next": None if nx is None else {k: nx[k] for k in ("p", "sigma", "rel", "date")},
                "hit_252": _r(np.mean(g["hit"][-252:])) if g["hit"] else None,
                "in1_252": _r(np.mean(g["in1"][-252:])) if g["in1"] else None,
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


def build(
    prices: pd.DataFrame,
    cfg: Config | None = None,
    backtest_preds: pd.DataFrame | None = None,
    out_dir: Path | None = None,
    recent_dir: Path | None = None,
    recent_days: int = 260,
) -> Path:
    cfg = cfg or load_config()
    out_dir = out_dir or cfg.path("build/trades-site")
    recent_dir = recent_dir or cfg.path("site/trades-data")
    site = out_dir / "trades"
    if site.exists():
        shutil.rmtree(site)
    shutil.copytree(cfg.path("trades"), site, ignore=shutil.ignore_patterns("wrangler.*", "*.md"))
    # Cache rules for Cloudflare static assets. Living at the root also keeps the
    # trades/ folder intact when the dashboard uploader unwraps a single top folder.
    (out_dir / "_headers").write_text(
        "/trades/data/*\n  Cache-Control: public, max-age=900\n"
        "/trades/*\n  X-Content-Type-Options: nosniff\n  Referrer-Policy: strict-origin-when-cross-origin\n"
    )
    data = site / "data"
    data.mkdir(parents=True, exist_ok=True)
    recent_dir.mkdir(parents=True, exist_ok=True)

    preds = ensemble_predictions(cfg, backtest_preds)
    payloads = {}
    for t in cfg.tickers:
        px = prices[prices["ticker"] == t]
        if len(px) > 2:
            payloads[t] = stock_payload(t, px, preds)
    meta = summary(
        payloads, preds, prices[prices["ticker"].isin(cfg.tickers)], cfg["universe"]["benchmark"]
    )
    meta["backtest"] = backtest_headline(cfg.path("results/backtest/summary.json"))

    def dump(path: Path, obj) -> None:
        path.write_text(json.dumps(obj, separators=(",", ":"), allow_nan=False), encoding="utf-8")

    for t, p in payloads.items():
        dump(data / f"{t}.json", p)
        dump(recent_dir / f"{t}.json", _tail(p, recent_days))
    dump(data / "index.json", meta)
    dump(recent_dir / "index.json", meta)
    return site
