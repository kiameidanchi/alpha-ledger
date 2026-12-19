import pandas as pd

from alpha_ledger import calendar as cal
from alpha_ledger.config import load_config


def test_config_has_21_tickers_with_sectors():
    cfg = load_config()
    assert len(cfg.tickers) == 21
    assert cfg.tickers[0] == "SPY"
    assert set(cfg.tickers) == set(cfg["universe"]["sectors"])


def test_calendar_skips_holidays():
    # 2024-07-04 (Thursday) was a holiday; 2024-07-03 was a half day.
    assert not cal.is_session("2024-07-04")
    assert cal.is_session("2024-07-03")
    assert cal.is_half_day("2024-07-03")
    assert not cal.is_half_day("2024-07-02")
    assert cal.next_session("2024-07-03") == pd.Timestamp("2024-07-05")
    assert cal.previous_session("2024-07-05") == pd.Timestamp("2024-07-03")


def test_weekend_rolls_forward():
    assert cal.next_session("2024-07-06") == pd.Timestamp("2024-07-08")
    s = cal.sessions("2024-12-23", "2024-12-27")
    assert pd.Timestamp("2024-12-25") not in s
    assert len(s) == 4
