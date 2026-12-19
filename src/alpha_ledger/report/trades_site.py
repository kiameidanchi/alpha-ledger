"""Build the data for kiameidanchi.com/trades.

For each stock: full daily candles (split-adjusted, as charting sites show
them) plus "ghost candles": what the ensemble predicted for each session,
drawn as a candle so it can sit next to the real one.

A ghost candle for session d+1, predicted after the close of d:

* opens at the close of d;
* closes at close(d) * exp(mu), where mu = (2p - 1) * sigma * sqrt(2/pi) is the
  expected log return if the size of the move follows the volatility forecast
  and its sign follows the direction forecast (p = P(up));
* has wicks at close(d) * exp(+/- sigma), the predicted one-standard-deviation
  range.

It is a picture of two forecasts (direction and size), not a forecast of an
exact price path, and the page says so.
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


def _ensemble_preds(cfg: Config, backtest_preds: pd.DataFrame | None) -> pd.DataFrame:
    """as_of, ticker, p_up, var_pred, source (backtest or live)."""
    frames = []
    if backtest_preds is not None and len(backtest_preds):
        b = backtest_preds[backtest_preds["model"] == "ensemble"]
        w = b.pivot_table(index=["date", "ticker"], columns="task", values="pred").reset_index()
        frames.append(
            pd.DataFrame(
                {
                    "as_of": w["date"],
                    "ticker": w["ticker"],
                    "p_up": w["direction"],
                    "var_pred": w["var1"],
                    "source": "backtest",
                }
            )
        )
    live = pd.concat(
        [
            pd.DataFrame(store.read(cfg.path(cfg["ledger"]["predictions_file"]))),
            pd.DataFrame(store.read(cfg.path(cfg["ledger"]["shadow_predictions_file"]))),
        ],
        ignore_index=True,
    )
    if len(live):
        live = live[live["model"] == "ensemble"]
        if len(live):
            live = live.assign(pred=live["pred"].astype(float))
            w = live.pivot_table(
                index=["as_of", "ticker"], columns="task", values="pred"
            ).reset_index()
            frames.append(
                pd.DataFrame(
                    {
                        "as_of": pd.to_datetime(w["as_of"]),
                        "ticker": w["ticker"],
                        "p_up": w.get("direction"),
                        "var_pred": w.get("var1"),
                        "source": "live",
                    }
                )
            )
    if not frames:
        return pd.DataFrame(columns=["as_of", "ticker", "p_up", "var_pred", "source"])
    out = pd.concat(frames, ignore_index=True)
    # A live prediction replaces a backtest one for the same day.
    out = out.sort_values("source").drop_duplicates(["as_of", "ticker"], keep="last")
    return out.dropna(subset=["p_up", "var_pred"])


def build(
    prices: pd.DataFrame,
    cfg: Config | None = None,
    backtest_preds: pd.DataFrame | None = None,
    out_dir: Path | None = None,
) -> Path:
    cfg = cfg or load_config()
    out_dir = out_dir or cfg.path("build/trades-site")
    site = out_dir / "trades"
    if site.exists():
        shutil.rmtree(site)
    shutil.copytree(cfg.path("trades"), site, ignore=shutil.ignore_patterns("wrangler.*", "*.md"))
    data = site / "data"
    data.mkdir(parents=True, exist_ok=True)

    preds = _ensemble_preds(cfg, backtest_preds)
    names = cfg["universe"]["tickers"]
    summary = []
    for t in names:
        px = prices[prices["ticker"] == t].sort_values("date")
        if px.empty:
            continue
        dates = list(px["date"])
        close = px.set_index("date")["close"]
        candles = {
            "t": [_ts(d) for d in dates],
            "o": px["open"].round(4).tolist(),
            "h": px["high"].round(4).tolist(),
            "l": px["low"].round(4).tolist(),
            "c": px["close"].round(4).tolist(),
            "v": px["volume"].fillna(0).astype(np.int64).tolist(),
        }
        g = preds[preds["ticker"] == t].sort_values("as_of")
        pos = {d: i for i, d in enumerate(dates)}
        gh = {"t": [], "o": [], "h": [], "l": [], "c": [], "p": [], "src": [], "hit": []}
        nxt = None
        for _, r in g.iterrows():
            d = pd.Timestamp(r["as_of"])
            if d not in pos:
                continue
            i = pos[d]
            prev = float(close.iloc[i])
            gc = ghost(prev, float(r["p_up"]), float(r["var_pred"]))
            if i + 1 < len(dates):
                target = dates[i + 1]
                actual_up = float(close.iloc[i + 1]) > prev
                gh["t"].append(_ts(target))
                for k in "ohlc":
                    gh[k].append(round(gc[k], 4))
                gh["p"].append(round(float(r["p_up"]), 4))
                gh["src"].append("L" if r["source"] == "live" else "B")
                gh["hit"].append(int((r["p_up"] > 0.5) == actual_up))
            else:
                target = cal.next_session(d)
                nxt = {
                    "t": _ts(target),
                    "date": target.strftime("%Y-%m-%d"),
                    "as_of": d.strftime("%Y-%m-%d"),
                    "p": round(float(r["p_up"]), 4),
                    "sigma": round(math.sqrt(float(r["var_pred"])), 5),
                    "source": r["source"],
                    **{k: round(v, 4) for k, v in gc.items()},
                }
        (data / f"{t}.json").write_text(
            json.dumps(
                {"ticker": t, "candles": candles, "ghost": gh, "next": nxt}, separators=(",", ":")
            ),
            encoding="utf-8",
        )
        last, prev = float(close.iloc[-1]), float(close.iloc[-2])
        hits = gh["hit"][-63:]
        summary.append(
            {
                "ticker": t,
                "last": round(last, 2),
                "chg": round(last / prev - 1, 5),
                "next": nxt,
                "hit_63": round(float(np.mean(hits)), 4) if hits else None,
            }
        )
    meta = {
        "updated_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "last_session": str(prices["date"].max().date()),
        "tickers": summary,
        "live_days": int((preds["source"] == "live").groupby(preds["as_of"]).any().sum())
        if len(preds)
        else 0,
    }
    (data / "index.json").write_text(json.dumps(meta, separators=(",", ":")), encoding="utf-8")
    return site
