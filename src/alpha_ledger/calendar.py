"""NYSE trading calendar: sessions, holidays and half days."""

from __future__ import annotations

from datetime import UTC, datetime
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


def latest_closed_session(now_utc: datetime | None = None, buffer_min: int = 15) -> pd.Timestamp:
    """The latest session whose close has passed, with a buffer for the closing auction."""
    now = pd.Timestamp(now_utc or datetime.now(UTC))
    now = now.tz_localize("UTC") if now.tzinfo is None else now.tz_convert("UTC")
    day = now.tz_convert("America/New_York").normalize().tz_localize(None)
    if is_session(day) and now >= session_close_utc(day) + pd.Timedelta(minutes=buffer_min):
        return day
    return previous_session(day)


@lru_cache(maxsize=4096)
def session_path(day: pd.Timestamp, n: int) -> tuple[pd.Timestamp, ...]:
    """``day`` and the ``n`` sessions after it."""
    out = [pd.Timestamp(day)]
    for _ in range(n):
        out.append(next_session(out[-1]))
    return tuple(out)
