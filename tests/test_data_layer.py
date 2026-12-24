import json
import subprocess

import numpy as np
import pandas as pd
import pytest

from alpha_ledger.calendar import sessions
from alpha_ledger.config import load_config
from alpha_ledger.data import macro, prices, store
from alpha_ledger.data.invented import invented_prices
from alpha_ledger.data.yahoo_json import chart_result_to_frame, corporate_actions
from alpha_ledger.report.run_backtest import fingerprint


def test_fred_parse_skips_missing_dots():
    text = "observation_date,DGS10\n2024-07-03,4.36\n2024-07-04,.\n2024-07-05,4.28\n"
    df = macro.parse_fred_csv(text, "DGS10")
    assert list(df["value"]) == [4.36, 4.28]


def test_macro_value_not_visible_before_publication():
    obs = pd.DataFrame(
        {
            "obs_date": pd.to_datetime(["2024-07-01", "2024-07-02", "2024-07-03"]),
            "value": [1.0, 2.0, 3.0],
            "series": "X",
        }
    )
    pit = macro.add_availability(obs, lag_sessions=2)
    # 2024-07-03 + 2 sessions skips the July 4 holiday -> 2024-07-08.
    assert pit.loc[2, "avail_date"] == pd.Timestamp("2024-07-08")
    dates = pd.DatetimeIndex(
        pd.to_datetime(["2024-07-02", "2024-07-03", "2024-07-05", "2024-07-08"])
    )
    panel = macro.point_in_time_panel(pit, dates)
    assert np.isnan(panel.loc["2024-07-02", "X"])  # nothing published yet
    assert panel.loc["2024-07-03", "X"] == 1.0  # 07-01 value, 2 sessions later
    assert panel.loc["2024-07-05", "X"] == 2.0
    assert panel.loc["2024-07-08", "X"] == 3.0


def test_zero_lag_is_same_day():
    obs = pd.DataFrame({"obs_date": [pd.Timestamp("2024-07-02")], "value": [5.0], "series": "Y"})
    assert macro.add_availability(obs, 0).loc[0, "avail_date"] == pd.Timestamp("2024-07-02")


def _chart(ts, o, h, lo, c, adj, v):
    return {
        "meta": {"exchangeTimezoneName": "America/New_York"},
        "timestamp": ts,
        "indicators": {
            "quote": [{"open": o, "high": h, "low": lo, "close": c, "volume": v}],
            "adjclose": [{"adjclose": adj}],
        },
        "events": {"dividends": {"1720013400": {"amount": 0.5, "date": 1720013400}}},
    }


def test_yahoo_json_dates_are_exchange_local():
    # 2024-07-03 13:30 UTC = 09:30 New York
    r = _chart([1720013400], [10], [11], [9], [10.5], [10.2], [1000])
    df = chart_result_to_frame("AAA", r)
    assert df.loc[0, "date"] == pd.Timestamp("2024-07-03")
    assert df.loc[0, "adj_close"] == 10.2
    ca = corporate_actions({"AAA": r})
    assert ca.loc[0, "kind"] == "dividend" and ca.loc[0, "date"] == pd.Timestamp("2024-07-03")


def test_clean_prices_drops_impossible_rows():
    df = pd.DataFrame(
        {
            "date": pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"]),
            "ticker": "A",
            "open": [10, 10, 10],
            "high": [11, 9, 11],
            "low": [9, 9.5, 9],
            "close": [10, 10, -1],
            "adj_close": [10, 10, 10],
            "volume": [1, 1, 1],
            "source": "t",
        }
    )
    out = prices.clean_prices(df)
    assert list(out["date"]) == [pd.Timestamp("2024-01-02")]


def test_snapshot_hash_detects_tampering(tmp_path):
    src = tmp_path / "cache"
    px = pd.DataFrame({"date": pd.to_datetime(["2024-01-02"]), "ticker": ["A"], "close": [1.0]})
    store.write_table(px, "prices", src)
    store.write_table(
        pd.DataFrame({"obs_date": [pd.Timestamp("2024-01-02")], "value": [1.0]}), "macro", src
    )
    snap = store.make_snapshot(src, tmp_path / "snaps", label="2024-01-03")
    assert store.verify_snapshot(snap)
    assert json.loads((snap / "manifest.json").read_text())["files"]["prices.parquet"]["rows"] == 1
    px.assign(close=2.0).to_parquet(snap / "prices.parquet", index=False)
    assert not store.verify_snapshot(snap)


@pytest.mark.network
def test_live_fred_download():
    df = macro.fetch_fred("DGS10")
    assert len(df) > 10_000


def test_fred_multi_series_csv():
    text = (
        "observation_date,DGS10,DGS2\n2024-07-03,4.36,4.71\n2024-07-04,.,.\n2024-07-05,4.28,4.60\n"
    )
    df = pd.concat([macro.parse_fred_csv(text, s) for s in ["DGS10", "DGS2"]])
    assert len(df) == 4 and set(df["series"]) == {"DGS10", "DGS2"}


def test_treasury_csv_parse():
    from alpha_ledger.data.treasury import parse_year

    text = (
        'Date,"1 Mo","3 Mo","2 Yr","10 Yr","30 Yr"\n'
        "07/05/2024,5.49,5.46,4.60,4.28,4.47\n07/03/2024,5.48,5.47,4.71,4.36,4.55\n"
    )
    df = parse_year(text)
    v = df.set_index(["series", "obs_date"])["value"]
    assert v[("DGS10", pd.Timestamp("2024-07-03"))] == 4.36
    assert v[("DGS3MO", pd.Timestamp("2024-07-05"))] == 5.46
    assert set(df["series"]) == {"DGS10", "DGS2", "DGS3MO"}


def test_the_bundled_sample_is_invented():
    """The repository passes on none of Yahoo's prices: the sample is what the code makes up."""
    cfg = load_config()
    folder = cfg.path(cfg["data"]["sample_dir"])
    px = pd.read_parquet(folder / "prices.parquet")
    assert set(px["source"]) == {"invented"}
    made = invented_prices(cfg)
    pd.testing.assert_frame_equal(px, made, check_dtype=False)
    assert (px["high"] >= px[["open", "close"]].max(axis=1)).all()
    assert (px["low"] <= px[["open", "close"]].min(axis=1)).all() and (px["low"] > 0).all()
    assert (
        px.groupby("ticker")["date"].nunique().eq(len(sessions("2021-01-04", "2023-12-29"))).all()
    )
    tracked = subprocess.run(
        ["git", "ls-files", "*.parquet"], cwd=cfg.root, capture_output=True, text=True, check=True
    ).stdout.split()
    allowed = {"data/sample/prices.parquet", "data/sample/macro.parquet"}
    assert set(tracked) <= allowed | {"results/backtest/ensemble_predictions.parquet"}, tracked


def test_a_rerun_only_resumes_on_the_same_data_and_settings(synth_prices, synth_macro):
    cfg = load_config()
    same = fingerprint(synth_prices, synth_macro, cfg)
    assert fingerprint(synth_prices.copy(), synth_macro.copy(), cfg) == same
    revised = synth_prices.copy()
    revised.loc[len(revised) // 2, "close"] *= 1.0001  # one price the vendor corrected
    assert fingerprint(revised, synth_macro, cfg) != same
    assert fingerprint(synth_prices, synth_macro.iloc[:-1], cfg) != same
    assert fingerprint(synth_prices, synth_macro, cfg.using("validation", embargo_days=6)) != same
