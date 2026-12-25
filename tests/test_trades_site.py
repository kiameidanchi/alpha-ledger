"""The files behind kiameidanchi.com/trades: percentages, forecasts and the record, never prices."""

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from alpha_ledger import calendar as cal
from alpha_ledger.config import Config, load_config
from alpha_ledger.ledger import store
from alpha_ledger.report import trades_site as ts

ROOT = Path(__file__).resolve().parents[1]
FIRST, LAST = "2015-01-02", "2026-12-23"


def market(scale: float = 1.0, volume_scale: float = 1.0) -> pd.DataFrame:
    """Two invented stocks on real trading days."""
    days = [d for d in pd.date_range(FIRST, LAST) if cal.is_session(d)]
    rng = np.random.default_rng(7)
    frames = []
    for t, start in (("SPY", 203.1), ("AAPL", 27.3)):
        close = start * np.exp(np.cumsum(rng.normal(0.0004, 0.015, len(days))))
        before = np.r_[start, close[:-1]]
        open_ = before * np.exp(rng.normal(0, 0.004, len(days)))
        high = np.maximum(open_, close) * np.exp(np.abs(rng.normal(0, 0.005, len(days))))
        low = np.minimum(open_, close) * np.exp(-np.abs(rng.normal(0, 0.005, len(days))))
        volume = rng.lognormal(17, 0.4, len(days)).round()
        frames.append(
            pd.DataFrame(
                {
                    "date": days,
                    "ticker": t,
                    "open": open_ * scale,
                    "high": high * scale,
                    "low": low * scale,
                    "close": close * scale,
                    "volume": volume * volume_scale,
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def forecasts(prices: pd.DataFrame, live_from: str = "2026-12-18") -> pd.DataFrame:
    rng = np.random.default_rng(11)
    p = prices[prices["date"] >= "2016-01-04"][["date", "ticker"]].rename(columns={"date": "as_of"})
    p["direction"] = rng.normal(0.51, 0.02, len(p))
    p["var1"] = rng.uniform(0.008, 0.03, len(p)) ** 2
    p["var5"] = p["var1"] * 1.1
    p["relative"] = np.where(p["ticker"] == "SPY", np.nan, rng.normal(0.5, 0.02, len(p)))
    p["source"] = np.where(p["as_of"] >= live_from, "live", "backtest")
    return p


def closes(*files: dict) -> np.ndarray:
    """What the page does: chain the daily moves into an index."""
    level, out = 100.0, []
    for f in files:
        for c in f["c"]:
            level *= 1 + c / ts.MOVE
            out.append(level)
    return np.array(out)


@pytest.fixture(scope="module")
def files():
    prices = market()
    preds = forecasts(prices)
    out = {}
    for t in ("SPY", "AAPL"):
        px = prices[prices["ticker"] == t]
        full = ts.stock_payload(t, px, preds)
        out[t] = (px, preds[preds["ticker"] == t], full, *ts.split(full, ts.recent_start(LAST)))
    return out


def test_no_price_can_be_read_back():
    """Eight times higher prices and a third of the volume give the same files, to the byte."""
    small, big = market(), market(8, 1 / 3)
    for t in ("SPY", "AAPL"):
        texts = []
        for prices in (small, big):
            full = ts.stock_payload(t, prices[prices["ticker"] == t], forecasts(prices))
            texts.append(json.dumps(ts.split(full, ts.recent_start(LAST))))
        assert texts[0] == texts[1]


@pytest.mark.parametrize("t", ["SPY", "AAPL"])
def test_moves_chain_back_to_the_real_curve(files, t):
    px, _, _, history, recent = files[t]
    real = px["close"].to_numpy() / px["close"].iloc[0] * 100
    assert len(real) == len(history["c"]) + len(recent["c"]) > 3000
    # Half a thousandth of a percent is the rounding of a single day, a little more after a
    # fall. It never adds up.
    assert np.abs(closes(history, recent) / real - 1).max() <= 0.55e-5
    before = np.r_[100, closes(history, recent)[:-1]]
    for k, name in (("o", "open"), ("h", "high"), ("l", "low")):
        shown = before * (1 + np.array(history[k] + recent[k]) / ts.MOVE)
        assert np.abs(shown / (px[name].to_numpy() / px["close"].iloc[0] * 100) - 1).max() <= 1.1e-5


@pytest.mark.parametrize("t", ["SPY", "AAPL"])
def test_the_two_files_follow_on_from_each_other(files, t):
    px, _, _, history, recent = files[t]
    days = np.cumsum(history["day"]).tolist() + np.cumsum(recent["day"]).tolist()
    assert days == [(d - pd.Timestamp("1970-01-01")).days for d in px["date"]]
    assert pd.Timestamp("1970-01-01") + pd.Timedelta(days=recent["day"][0]) == pd.Timestamp(
        "2025-01-02"
    )
    assert "next" not in history and recent["next"]["date"] == "2026-12-24"
    assert history["live"] == [] and len(recent["live"]) == 3  # 21, 22 and 23 December
    assert recent["live"][-1] == len(recent["day"]) - 1


@pytest.mark.parametrize("t", ["SPY", "AAPL"])
def test_results_are_judged_on_real_closes(files, t):
    px, preds, _, history, recent = files[t]
    close = px.set_index("date")["close"]
    shown = history["result"] + recent["result"]
    assert history["from"] > 0 and recent["from"] == 0
    assert len(history["result"]) == len(history["p"]) == len(history["day"]) - history["from"]
    made = preds.set_index("as_of")
    for i, target in enumerate(close.index[history["from"] :]):
        as_of = close.index[close.index.get_loc(target) - 1]
        f, move = made.loc[as_of], math.log(close[target] / close[as_of])
        right = (f["direction"] > 0.5) == (close[target] > close[as_of])
        z = abs(move) / math.sqrt(f["var1"])
        assert int(shown[i]) == int(right) + 2 * (z <= 1) + 4 * (z <= 2), target


def test_a_day_without_a_forecast_is_a_gap():
    prices = market()
    preds = forecasts(prices)
    preds = preds[preds["as_of"] != "2026-12-21"]
    full = ts.stock_payload("SPY", prices[prices["ticker"] == "SPY"], preds)
    _, recent = ts.split(full, ts.recent_start(LAST))
    assert recent["result"][-2] == "-" and recent["p"][-2] is None and recent["s"][-2] is None
    assert recent["result"][-1] != "-" and "NaN" not in json.dumps(recent)


def test_build_writes_no_prices(tmp_path):
    cfg = load_config()
    prices = market()
    ts.build(prices, cfg, None, tmp_path)
    names = sorted(str(f.relative_to(tmp_path)) for f in tmp_path.rglob("*.json"))
    assert names == [
        "history/AAPL.json",
        "history/SPY.json",
        "index.json",
        "recent/AAPL.json",
        "recent/SPY.json",
        "record.json",
    ]
    index = json.loads((tmp_path / "index.json").read_text())
    assert set(index["tickers"][0]) == {"ticker", "chg", "next", "hit_252", "in1_252"}
    # Both places that say how long the live record is use the number of officially scored days.
    record = json.loads((tmp_path / "record.json").read_text())
    assert index["live_scored_days"] == max(m["days"] for m in record["models"]) > 0


def test_the_committed_files_hold_no_prices():
    """Nothing in site/trades-data is a price, today or in a later nightly run."""
    folder = ROOT / "site" / "trades-data"
    allowed = {"ticker", "day", *"ohlcvpsr", "from", "result", "live", "next"}
    files = list((folder / "recent").glob("*.json")) + list((folder / "history").glob("*.json"))
    assert len(files) >= 42
    assert {f.name for f in folder.glob("*.json")} == {"index.json", "record.json"}
    for f in files:
        data = json.loads(f.read_text())
        assert set(data) <= allowed, f.name
        assert all(isinstance(x, int) for k in "ohlcv" for x in data[k]), f.name
        assert max(abs(x) for k in "ohlc" for x in data[k]) < 60_000, f.name  # under 60% in a day
    assert "last" not in json.loads((folder / "index.json").read_text())["tickers"][0]
    # The track record's two curves are a pretend $10,000, not the price of anything.
    paper = json.loads((folder / "record.json").read_text())["paper"]
    assert all(p["ours"][0] == p["spy"][0] == 10_000 for p in paper.values())


@pytest.fixture
def invented(tmp_path):
    """A project folder with seven models and two scored days, worked out by hand below."""
    cfg = Config(raw=load_config().raw, root=tmp_path)

    def model(task, name, family, status, **backtest):
        return dict(
            task=task, model=name, version="1", family=family, status=status, backtest=backtest
        )

    put(
        cfg.path("ledger/model_versions.json"),
        {
            "models": [
                model("direction", "ensemble", "ensemble", "rejected", accuracy=0.53),
                model("direction", "momentum", "baseline", "live", accuracy=0.529),
                model("direction", "always_up", "baseline", "live", accuracy=0.52),
                model("var1", "ensemble", "ensemble", "live", qlike=0.39, qlike_ratio=0.75),
                model("var1", "garch11", "garch", "live", qlike=0.52, qlike_ratio=1.0),
                model("relative", "ensemble", "ensemble", "rejected", accuracy=0.505),
                model("relative", "coin_flip", "baseline", "live", accuracy=0.4983),
            ]
        },
    )
    put(
        cfg.path("site/data/backtest/portfolio.json"),
        {
            "dates": ["2013-04-12", "2013-04-19"],
            "equity": [10_100.4, 9_999.6],
            "spy": [10_200.0, 10_300.0],
            "stats": dict(total_return=-0.00004, cagr=0.07, ann_vol=0.1, sharpe=0.7,
                          max_drawdown=-0.01, days=3447),
            "spy_stats": dict(total_return=0.03, cagr=0.13, ann_vol=0.17, sharpe=0.8,
                              max_drawdown=0.0, days=3447),
        },
    )  # fmt: skip
    columns = ["as_of", "ticker", "task", "model", "version", "loss", "hit"]

    def score(file, rows):
        rows = [dict(zip(columns, r, strict=True)) for r in rows]
        store.append(cfg.path(f"ledger/{file}.csv"), rows, columns)

    score("scores", [
        ("2026-12-18", "SPY", "var1", "ensemble", "1", 0.2, ""),
        ("2026-12-21", "SPY", "var1", "ensemble", "1", 0.4, ""),
        ("2026-12-18", "SPY", "relative", "coin_flip", "1", 0.69, 0),
    ])  # fmt: skip
    score("shadow_scores", [
        ("2026-12-18", "SPY", "direction", "ensemble", "1", 0.7, 1),
        ("2026-12-21", "SPY", "direction", "ensemble", "1", 0.7, 0),
        ("2026-12-21", "AAPL", "direction", "ensemble", "1", 0.7, 1),
    ])  # fmt: skip
    return cfg


def put(path: Path, content) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content), encoding="utf-8")


def test_the_track_record_lists_winners_and_losers_as_they_are(invented):
    """Failed models stay on the list, and scores from both ledgers count."""
    models = ts.track_record(invented, market())["models"]
    shown = {(m["task"], m["model"]): m for m in models}
    assert len(shown) == 7
    up = shown["direction", "Ensemble"]  # right on 2 of 3 rows, over 2 days
    assert (up["state"], up["test"], up["vs"]) == ("rejected", 0.53, 0.001)
    assert (up["live"], up["days"], up["rival"]) == (0.6667, 2, False)
    assert [m["model"] for m in models if m["rival"]] == ["Momentum", "GARCH(1,1)", "Coin flip"]
    assert shown["direction", "Always up"]["vs"] == -0.009
    size = shown["var1", "Ensemble"]  # an error: 25% lower than GARCH's
    assert (size["state"], size["test"], size["vs"]) == ("live", 0.39, -0.25)
    assert size["live"] == pytest.approx(0.3)
    garch = shown["var1", "GARCH(1,1)"]
    assert (garch["state"], garch["rival"], garch["live"], garch["days"]) == (
        "baseline", True, None, 0,
    )  # fmt: skip


def test_a_coin_flip_is_right_half_the_time(invented):
    """Not 49.8%, and not 0% after one unlucky day. The others are compared with 50% too."""
    models = ts.track_record(invented, market())["models"]
    coin = next(m for m in models if m["model"] == "Coin flip")
    assert (coin["test"], coin["live"], coin["days"]) == (0.5, 0.5, 1)
    ensemble = next(m for m in models if m["task"] == "relative" and m["model"] == "Ensemble")
    assert ensemble["vs"] == 0.005


def test_the_paper_portfolio_starts_with_ten_thousand_dollars(invented):
    paper = ts.track_record(invented, market())["paper"]
    assert set(paper) == {"test"}  # nothing has been traded live yet
    test = paper["test"]
    assert (test["ours"], test["spy"]) == ([10_000, 10_100, 10_000], [10_000, 10_200, 10_300])
    assert test["day"][1:] == [7, 7]
    assert test["day"][0] == (pd.Timestamp("2013-04-05") - pd.Timestamp("1970-01-01")).days
    assert test["stats"]["cagr"] == [0.07, 0.13] and test["stats"]["max_drawdown"] == [-0.01, 0.0]


@pytest.mark.parametrize(("days", "yearly"), [(2, False), (149, False), (150, True)])
def test_a_short_record_has_no_yearly_figures(days, yearly):
    """Two good days would otherwise read as hundreds of percent a year."""
    dates = list(pd.bdate_range("2026-12-21", periods=days))
    stats = dict(total_return=0.01, cagr=3.9, ann_vol=0.2, sharpe=9.0, max_drawdown=0.0, days=days)
    out = ts.curve(
        dates, pd.Timestamp("2026-12-18"), [10_100] * days, [10_050] * days, stats, stats
    )
    assert out["days"] == days and out["stats"]["total_return"] == [0.01, 0.01]
    assert ("cagr" in out["stats"]) == ("sharpe" in out["stats"]) == yearly
