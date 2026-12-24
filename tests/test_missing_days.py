"""A blank day in the vendor's prices must never reach the permanent record.

On 2026-12-22 Yahoo published no daily price for any symbol. The old job would
have skipped the day, treated the next one as if it were the day before, and
written the wrong scores into the append-only ledger.
"""

from __future__ import annotations

import sys
from datetime import UTC, datetime

import numpy as np
import pandas as pd
import pytest

from alpha_ledger import calendar as cal
from alpha_ledger.config import load_config
from alpha_ledger.data import prices as P
from alpha_ledger.ledger import daily, store
from alpha_ledger.report.live_report import missed_sessions

CFG = load_config()


def hourly_from_daily(prices: pd.DataFrame, short: set[str] = frozenset()):
    """A stand-in for the vendor's hourly feed, consistent with the daily prices."""

    def fetch(tickers, start, end):
        out = {}
        for t in tickers:
            g = prices[(prices["ticker"] == t) & (prices["date"] >= start) & (prices["date"] < end)]
            parts = []
            for r in g.itertuples():
                at = pd.date_range(
                    cal.session_open_utc(r.date), cal.session_close_utc(r.date), freq="1h"
                )
                at = at[at < cal.session_close_utc(r.date)]
                if t in short:
                    at = at[:2]
                path = np.linspace(r.open, r.close, len(at) + 1)
                bars = pd.DataFrame({"Open": path[:-1], "Close": path[1:]}, index=at)
                bars["High"], bars["Low"] = bars.max(axis=1), bars.min(axis=1)
                bars.iloc[len(at) // 2, bars.columns.get_loc("High")] = r.high
                bars.iloc[len(at) // 2, bars.columns.get_loc("Low")] = r.low
                bars["Volume"] = 0.7 * r.volume / len(at)  # the auctions are not in it
                parts.append(bars)
            if parts:
                out[t] = pd.concat(parts)
        return out

    return fetch


@pytest.fixture
def market(synth_prices):
    days = sorted(synth_prices["date"].unique())
    return synth_prices, pd.Timestamp(days[-2]), pd.Timestamp(days[-1])


def without(prices, day):
    return prices[prices["date"] != day].reset_index(drop=True)


def test_blank_day_is_found_and_rebuilt(market):
    prices, gap, last = market
    holed = without(prices, gap)
    assert len(P.missing_sessions(holed, CFG.tickers, last)) == len(CFG.tickers)
    assert P.missing_sessions(prices, CFG.tickers, last) == []
    out = P.fill_missing(holed, CFG.tickers, last, hourly=hourly_from_daily(prices))
    assert P.missing_sessions(out, CFG.tickers, last) == []
    key = ["ticker", "open", "high", "low", "close", "adj_close", "volume"]
    got = out[(out["date"] == gap) & out["ticker"].isin(CFG.tickers)]
    want = prices[(prices["date"] == gap) & prices["ticker"].isin(CFG.tickers)]
    assert (got["source"] == P.REBUILT).all()
    pd.testing.assert_frame_equal(
        got[key].reset_index(drop=True),
        want.sort_values("ticker")[key].reset_index(drop=True),
        check_exact=False,
        rtol=1e-9,
    )


def test_half_a_day_of_hourly_prices_is_not_a_day(market):
    prices, gap, last = market
    out = P.fill_missing(
        without(prices, gap), ["SPY", "AAPL"], last, hourly=hourly_from_daily(prices, {"AAPL"})
    )
    assert P.missing_sessions(out, ["SPY", "AAPL"], last) == [(gap, "AAPL")]


def test_no_rebuild_across_a_dividend(market):
    prices, gap, last = market
    prices = prices.copy()
    prices.loc[(prices["ticker"] == "SPY") & (prices["date"] < last), "adj_close"] *= 0.99
    out = P.fill_missing(without(prices, gap), ["SPY"], last, hourly=hourly_from_daily(prices))
    assert P.missing_sessions(out, ["SPY"], last) == [(gap, "SPY")]


@pytest.fixture
def ledger(tmp_path, monkeypatch, market):
    """A ledger holding one forecast per task for the blank day."""
    _, gap, _ = market
    before = cal.previous_session(gap)
    cfg = load_config()
    monkeypatch.setattr(type(cfg), "path", lambda self, p: tmp_path / p)
    rows = [
        {
            "made_at_utc": "x",
            "as_of": before.strftime("%Y-%m-%d"),
            "target_date": gap.strftime("%Y-%m-%d"),
            "target_end": gap.strftime("%Y-%m-%d"),
            "ticker": t,
            "task": task,
            "model": "always_up",
            "version": "1",
            "fit_id": "x",
            "pred": 0.6 if task != "var1" else 1e-4,
        }
        for t in ("SPY", "AAPL")
        for task in ("direction", "var1", *(["relative"] if t != "SPY" else []))
    ]
    store.append(cfg.path(cfg["ledger"]["predictions_file"]), rows, daily.PRED_COLS)
    return cfg


def _panel(prices, synth_macro):
    from alpha_ledger.features.build import build_features
    from alpha_ledger.features.labels import add_labels

    p = add_labels(build_features(prices, synth_macro, CFG))
    return p[p["ticker"].isin(CFG.tickers)].reset_index(drop=True)


def _score(cfg, prices, synth_macro):
    panel = _panel(prices, synth_macro)
    now = datetime(2030, 1, 1, tzinfo=UTC)
    return daily.score_pending(panel, cfg, now, official=daily.official_days(prices))


def test_scores_wait_for_official_prices(ledger, market, synth_macro):
    prices, gap, last = market
    holed = without(prices, gap)
    assert _score(ledger, holed, synth_macro) == 0, "scored across a missing day"
    rebuilt = P.fill_missing(holed, CFG.tickers, last, hourly=hourly_from_daily(prices))
    assert _score(ledger, rebuilt, synth_macro) == 0, "scored against a rebuilt day"
    assert _score(ledger, prices, synth_macro) == 5, "official prices should settle all five"
    got = pd.DataFrame(store.read(ledger.path(ledger["ledger"]["scores_file"])))
    spy = prices[prices["ticker"] == "SPY"].set_index("date")["adj_close"]
    went_up = spy[gap] > spy[cal.previous_session(gap)]
    hit = got[(got["ticker"] == "SPY") & (got["task"] == "direction")]["hit"].iloc[0]
    assert hit == str(int(went_up))


def test_beating_spy_also_waits_for_spy(ledger, market, synth_macro):
    prices, gap, _ = market
    marked = prices.copy()
    marked.loc[(marked["ticker"] == "SPY") & (marked["date"] == gap), "source"] = P.REBUILT
    assert _score(ledger, marked, synth_macro) == 2, "only AAPL's own two forecasts can settle"
    got = pd.DataFrame(store.read(ledger.path(ledger["ledger"]["scores_file"])))
    assert set(zip(got["ticker"], got["task"], strict=True)) == {
        ("AAPL", "direction"),
        ("AAPL", "var1"),
    }


def test_no_forecast_from_a_history_with_a_hole(ledger, market, synth_macro):
    prices, gap, last = market
    panel = _panel(without(prices, gap), synth_macro)
    now = (cal.session_close_utc(last) + pd.Timedelta(hours=1)).to_pydatetime()
    with pytest.raises(daily.MissingDataError, match=str(gap.date())):
        daily.predict_and_append(panel, ledger, last, now)


def test_an_unfinished_session_is_never_used(monkeypatch, market, synth_macro):
    prices, _, last = market
    seen = {}

    def stop(panel, cfg, now, official=None, shadow=False):
        seen["last"] = panel["date"].max()
        raise StopIteration

    monkeypatch.setattr(daily, "score_pending", stop)
    monkeypatch.setattr(
        "alpha_ledger.data.store.load_dataset", lambda *a: (prices, synth_macro, "x")
    )
    midday = (cal.session_open_utc(last) + pd.Timedelta(hours=2)).to_pydatetime()
    with pytest.raises(StopIteration):
        daily.run_daily(cfg=load_config(), now=midday, source="x")
    assert seen["last"] == cal.previous_session(last)


def test_forecast_due_until_made_or_open(ledger):
    first = store.read(ledger.path(ledger["ledger"]["predictions_file"]))[0]
    as_of, target = pd.Timestamp(first["as_of"]), pd.Timestamp(first["target_date"])
    after_close = cal.session_close_utc(as_of) + pd.Timedelta(hours=1)
    assert not daily.forecast_due(ledger, after_close.to_pydatetime())  # already made
    next_evening = cal.session_close_utc(target) + pd.Timedelta(hours=1)
    assert daily.forecast_due(ledger, next_evening.to_pydatetime())
    too_late = cal.session_open_utc(cal.next_session(target)) + pd.Timedelta(minutes=1)
    assert not daily.forecast_due(ledger, too_late.to_pydatetime())


def test_missed_sessions_are_listed():
    preds = pd.DataFrame({"target_date": ["2026-12-21", "2026-12-22", "2026-12-24"]})
    assert missed_sessions(preds) == ["2026-12-23"]
    assert missed_sessions(preds.iloc[:2]) == []


class FakeYahoo:
    """Stands in for yfinance: ``lost`` tickers come back blank ``times`` times."""

    def __init__(self, prices, lost, times):
        self.prices, self.lost, self.times, self.calls = prices, lost, times, []

    def download(self, tickers, threads, **kw):
        self.calls.append((list(tickers), threads))
        frames = {}
        for t in tickers:
            g = self.prices[self.prices["ticker"] == t].set_index("date")
            g = g[["open", "high", "low", "close", "adj_close", "volume"]]
            g.columns = ["Open", "High", "Low", "Close", "Adj Close", "Volume"]
            blank = t in self.lost and len(self.calls) <= self.times
            frames[t] = g * np.nan if blank else g
        return pd.concat(frames, axis=1)


@pytest.fixture
def yahoo(monkeypatch, synth_prices):
    def make(lost=(), times=0):
        fake = FakeYahoo(synth_prices, lost, times)
        monkeypatch.setitem(sys.modules, "yfinance", fake)
        monkeypatch.setattr(P.time, "sleep", lambda s: None)
        return fake

    return make


def test_ticker_lost_by_a_thread_is_asked_for_again(yahoo, synth_prices):
    fake = yahoo(lost={"AMZN"}, times=1)
    out = P.fetch_yfinance(["SPY", "AMZN", "AAPL"], "2000-01-01")
    assert fake.calls == [(["SPY", "AMZN", "AAPL"], True), (["AMZN"], False)]
    for t in ("SPY", "AMZN", "AAPL"):
        want = synth_prices[synth_prices["ticker"] == t]
        got = out[out["ticker"] == t]
        assert len(got) == len(want)
        np.testing.assert_allclose(got["adj_close"], want["adj_close"])


def test_no_second_request_when_nothing_is_missing(yahoo):
    fake = yahoo()
    P.fetch_yfinance(["SPY", "AMZN"], "2000-01-01")
    assert fake.calls == [(["SPY", "AMZN"], True)]


def test_gives_up_on_a_ticker_after_three_requests(yahoo):
    fake = yahoo(lost={"AMZN"}, times=99)
    out = P.fetch_yfinance(["SPY", "AMZN"], "2000-01-01")
    assert len(fake.calls) == 3
    assert set(out["ticker"]) == {"SPY"}


@pytest.mark.parametrize(("blank", "rebuilt"), [(P.MAX_GAP, True), (P.MAX_GAP + 1, False)])
def test_only_short_gaps_are_rebuilt(synth_prices, blank, rebuilt):
    days = sorted(synth_prices["date"].unique())
    last, gone = pd.Timestamp(days[-1]), days[-1 - blank : -1]
    holed = synth_prices[~((synth_prices["ticker"] == "AMZN") & synth_prices["date"].isin(gone))]
    asked = []

    def hourly(tickers, start, end):
        asked.append(start)
        return hourly_from_daily(synth_prices)(tickers, start, end)

    out = P.fill_missing(holed, CFG.tickers, last, hourly=hourly)
    assert bool(asked) == rebuilt
    assert (P.missing_sessions(out, CFG.tickers, last) == []) == rebuilt
