"""NYSE trading calendar: sessions, holidays and half days."""

from __future__ import annotations

from functools import lru_cache

import exchange_calendars as xcals
import pandas as pd


@lru_cache(maxsize=2)
def get_calendar(name: str = "XNYS") -> xcals.ExchangeCalendar:
    return xcals.get_calendar(name)


def sessions(
    start: str | pd.Timestamp, end: str | pd.Timestamp, name: str = "XNYS"
) -> pd.DatetimeIndex:
    """Trading sessions between start and end inclusive, as tz-naive dates."""
    cal = get_calendar(name)
    start = max(pd.Timestamp(start), cal.first_session)
    end = min(pd.Timestamp(end), cal.last_session)
    return pd.DatetimeIndex(cal.sessions_in_range(start, end)).tz_localize(None)


def is_session(day: str | pd.Timestamp, name: str = "XNYS") -> bool:
    return bool(get_calendar(name).is_session(pd.Timestamp(day).normalize()))


def next_session(day: str | pd.Timestamp, name: str = "XNYS") -> pd.Timestamp:
    cal = get_calendar(name)
    d = pd.Timestamp(day).normalize()
    if cal.is_session(d):
        return pd.Timestamp(cal.next_session(d)).tz_localize(None)
    return pd.Timestamp(cal.date_to_session(d, direction="next")).tz_localize(None)


def previous_session(day: str | pd.Timestamp, name: str = "XNYS") -> pd.Timestamp:
    cal = get_calendar(name)
    d = pd.Timestamp(day).normalize()
    if cal.is_session(d):
        return pd.Timestamp(cal.previous_session(d)).tz_localize(None)
    return pd.Timestamp(cal.date_to_session(d, direction="previous")).tz_localize(None)


def session_close_utc(day: str | pd.Timestamp, name: str = "XNYS") -> pd.Timestamp:
    """Close time of a session in UTC (handles early closes)."""
    return pd.Timestamp(get_calendar(name).session_close(pd.Timestamp(day).normalize()))


def session_open_utc(day: str | pd.Timestamp, name: str = "XNYS") -> pd.Timestamp:
    return pd.Timestamp(get_calendar(name).session_open(pd.Timestamp(day).normalize()))


def is_half_day(day: str | pd.Timestamp, name: str = "XNYS") -> bool:
    close = session_close_utc(day, name).tz_convert("America/New_York")
    return close.hour < 16
