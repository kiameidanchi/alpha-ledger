"""The ledger must be append-only and tamper-evident."""

from __future__ import annotations

import shutil
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import pytest

from alpha_ledger.config import ROOT
from alpha_ledger.ledger import store
from alpha_ledger.ledger.daily import latest_closed_session, nth_session_after

COLS = ["as_of", "ticker", "pred"]


def test_append_and_verify(tmp_path):
    p = tmp_path / "l.csv"
    store.append(p, [{"as_of": "2024-07-01", "ticker": "AAPL", "pred": 0.51}], COLS)
    store.append(p, [{"as_of": "2024-07-02", "ticker": "AAPL", "pred": 0.49}], COLS)
    assert store.verify(p) == (True, "2 rows ok")


def test_editing_a_past_row_is_detected(tmp_path):
    p = tmp_path / "l.csv"
    store.append(
        p,
        [
            {"as_of": "2024-07-01", "ticker": "AAPL", "pred": 0.51},
            {"as_of": "2024-07-02", "ticker": "AAPL", "pred": 0.49},
        ],
        COLS,
    )
    text = p.read_text()
    p.write_text(text.replace("0.51", "0.61"))
    ok, msg = store.verify(p)
    assert not ok and "row 1" in msg


def test_deleting_a_row_is_detected(tmp_path):
    p = tmp_path / "l.csv"
    store.append(
        p, [{"as_of": f"2024-07-0{i}", "ticker": "A", "pred": 0.5} for i in (1, 2, 3)], COLS
    )
    lines = p.read_text().splitlines(keepends=True)
    p.write_text("".join(lines[:2] + lines[3:]))
    assert not store.verify(p)[0]


def test_prefix_rule():
    assert store.is_prefix("a\nb\n", "a\nb\nc\n")
    assert not store.is_prefix("a\nb\n", "a\nx\nc\n")


def _git(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True)


@pytest.mark.skipif(
    shutil.which("git") is None or not (ROOT / ".git").exists(), reason="needs the git history"
)
def test_committed_ledgers_only_ever_grew():
    """Walk every commit that touched a ledger CSV: each version must be a
    prefix of the next one. Rewriting a past row in any commit fails this."""
    for path in sorted((ROOT / "ledger").glob("*.csv")):
        rel = path.relative_to(ROOT).as_posix()
        commits = _git("log", "--format=%H", "--reverse", "--", rel).split()
        prev = ""
        for c in commits:
            try:
                cur = _git("show", f"{c}:{rel}")
            except subprocess.CalledProcessError:
                continue  # shallow clone or file absent at that commit
            assert store.is_prefix(prev, cur), f"{rel} was rewritten in {c[:8]}"
            prev = cur
        if path.exists():
            assert store.is_prefix(prev, path.read_text(encoding="utf-8")), (
                f"{rel} working copy rewrites committed rows"
            )
            assert store.verify(path)[0]


def test_session_logic():
    # Friday 2024-07-05 at 21:00 UTC (17:00 New York): the close has happened.
    assert latest_closed_session(datetime(2024, 7, 5, 21, 0, tzinfo=UTC)) == pd.Timestamp(
        "2024-07-05"
    )
    # Same day, 19:00 UTC (15:00 New York): market still open, use Wednesday.
    assert latest_closed_session(datetime(2024, 7, 5, 19, 0, tzinfo=UTC)) == pd.Timestamp(
        "2024-07-03"
    )
    # Half day 2024-07-03 closes 13:00 New York (17:00 UTC).
    assert latest_closed_session(datetime(2024, 7, 3, 17, 20, tzinfo=UTC)) == pd.Timestamp(
        "2024-07-03"
    )
    # Holiday: run on July 4 evening still points at July 3.
    assert latest_closed_session(datetime(2024, 7, 4, 22, 0, tzinfo=UTC)) == pd.Timestamp(
        "2024-07-03"
    )
    assert nth_session_after(pd.Timestamp("2024-07-03"), 1) == pd.Timestamp("2024-07-05")
    assert nth_session_after(pd.Timestamp("2024-07-03"), 5) == pd.Timestamp("2024-07-11")


def test_versions_file_entries_are_never_changed():
    path = ROOT / "ledger" / "model_versions.json"
    if not path.exists() or shutil.which("git") is None:
        pytest.skip("no versions file yet")
    import json

    now = {(m["task"], m["model"], m["version"]): m for m in json.loads(path.read_text())["models"]}
    rel = "ledger/model_versions.json"
    for c in _git("log", "--format=%H", "--", rel).split():
        try:
            old = json.loads(_git("show", f"{c}:{rel}"))
        except subprocess.CalledProcessError:
            continue
        for m in old["models"]:
            key = (m["task"], m["model"], m["version"])
            assert key in now and now[key] == m, f"version entry {key} was changed or removed"


@pytest.mark.slow
def test_daily_cycle_end_to_end(tmp_path, monkeypatch, synth_prices, synth_macro):
    """Predict for a day, then score it the next day, on synthetic data."""
    from alpha_ledger.config import load_config
    from alpha_ledger.ledger import daily
    from alpha_ledger.ledger.live import fit_bundle, save_bundle
    from alpha_ledger.models.baselines import HistoricalUpRate
    from alpha_ledger.models.ml import Logistic
    from alpha_ledger.models.volatility import GarchVol
    from alpha_ledger.validation import backtest as B
    from alpha_ledger.validation.backtest import prepare_panel

    cfg = load_config()
    root = tmp_path
    monkeypatch.setattr(type(cfg), "path", lambda self, rel: root / rel)
    cv = {"k": 2, "purge": 5, "embargo": 5}

    def small_models(cfg, feats):
        lin = [f for f in feats if f not in ("dow", "month")]
        return {
            "direction": [HistoricalUpRate(), Logistic("direction", lin, [{"C": 0.1}], cv, 0)],
            "var1": [GarchVol("garch", "var1", 1500, "t")],
        }

    monkeypatch.setattr(B, "default_models", small_models)
    dates = sorted(synth_prices["date"].unique())
    day1, day2 = pd.Timestamp(dates[-3]), pd.Timestamp(dates[-2])
    px1 = synth_prices[synth_prices["date"] <= day1]
    panel1 = prepare_panel(px1, synth_macro[synth_macro["avail_date"] <= day1], cfg)
    save_bundle(fit_bundle(panel1, cfg), root / "models/live")
    (root / "ledger").mkdir()
    (root / "ledger/model_versions.json").write_text(
        '{"models": [{"task": "direction", "model": "logistic_l2", "version": "1", '
        '"status": "live"}, {"task": "var1", "model": "garch11", "version": "1", '
        '"status": "live"}], "changelog": []}'
    )
    now1 = datetime.combine(day1.date(), datetime.min.time(), UTC) + pd.Timedelta(hours=22)
    n = daily.predict_and_append(panel1, cfg, day1, now1)
    assert n == 2 * 21
    rows = store.read(root / "ledger/predictions.csv")
    assert {r["as_of"] for r in rows} == {day1.strftime("%Y-%m-%d")}
    assert {r["target_date"] for r in rows} == {day2.strftime("%Y-%m-%d")}
    assert {(r["model"], r["version"]) for r in rows} == {("logistic_l2", "1"), ("garch11", "1")}
    # Running again the same evening adds nothing.
    assert daily.predict_and_append(panel1, cfg, day1, now1) == 0
    # Next evening: day 2's close is known, so day 1's predictions get scored.
    px2 = synth_prices[synth_prices["date"] <= day2]
    panel2 = prepare_panel(px2, synth_macro[synth_macro["avail_date"] <= day2], cfg)
    scored = daily.score_pending(panel2, cfg, now1 + pd.Timedelta(days=1))
    assert scored == 2 * 21
    s = pd.DataFrame(store.read(root / "ledger/scores.csv"))
    truth = panel2.set_index(["date", "ticker"]).loc[day1, "y_up"]
    got = s[s["task"] == "direction"].set_index("ticker")["actual"].astype(float)
    assert (got.sort_index() == truth.sort_index().reindex(got.sort_index().index)).all()
    assert store.verify(root / "ledger/scores.csv")[0]
    assert Path(root / "ledger/predictions.csv").exists()


def test_trades_live_status_waits_for_the_first_close():
    from alpha_ledger.report.trades_site import live_status

    preds = pd.DataFrame(
        {
            "as_of": pd.to_datetime(["2026-12-17", "2026-12-18", "2026-12-18"]),
            "source": ["backtest", "live", "live"],
        }
    )
    # Friday's live forecast is for Monday 21 Dec, which hasn't closed yet.
    before = live_status(preds, pd.Timestamp("2026-12-18"))
    assert before == {"live_days": 1, "live_scored_days": 0, "first_live": "2026-12-21"}
    # Once Monday's close is in the data, that forecast counts as scored.
    after = live_status(preds, pd.Timestamp("2026-12-21"))
    assert after["live_scored_days"] == 1
    assert after["first_live"] == "2026-12-21"
    none = live_status(preds[preds["source"] == "backtest"], pd.Timestamp("2026-12-21"))
    assert none == {"live_days": 0, "live_scored_days": 0, "first_live": None}


def test_trades_backtest_headline_reads_the_garch_comparison(tmp_path):
    import json

    from alpha_ledger.report.trades_site import backtest_headline

    assert backtest_headline(tmp_path / "missing.json") is None
    row = {
        "model": "ensemble",
        "reference": "garch11",
        "qlike_ratio": 0.7632,
        "dm_stat": -9.37,
        "start": "2013-04-08T00:00:00.000",
        "end": "2026-12-17T00:00:00.000",
    }
    p = tmp_path / "summary.json"
    p.write_text(json.dumps({"tasks": {"var1": [{"model": "garch11"}, row]}}))
    out = backtest_headline(p)
    assert out == {
        "var1": {"vs_garch": -0.2368, "dm_t": -9.37, "start": "2013-04-08", "end": "2026-12-17"}
    }
