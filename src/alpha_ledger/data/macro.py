"""Point-in-time macro data from FRED's public CSV endpoint (no API key).

Every series is stored with two dates:

* ``obs_date``: the day the value describes.
* ``avail_date``: the first trading session at whose close the value could be
  known, i.e. ``obs_date`` shifted forward by the series' publication lag in
  NYSE sessions.

Features join on ``avail_date`` only, so a value can never appear before it was
published. Only series that are market observations and are not revised after
release are used (see config), so the first-published value is the value.
"""

from __future__ import annotations

import io

import numpy as np
import pandas as pd

from alpha_ledger.calendar import sessions
from alpha_ledger.data.http import get_text

FRED_CSV = "https://fred.stlouisfed.org/graph/fredgraph.csv"


def parse_fred_csv(text: str, series_id: str) -> pd.DataFrame:
    df = pd.read_csv(io.StringIO(text))
    date_col = "observation_date" if "observation_date" in df.columns else df.columns[0]
    out = pd.DataFrame(
        {
            "obs_date": pd.to_datetime(df[date_col]),
            # FRED uses "." for missing values (market holidays).
            "value": pd.to_numeric(df[series_id], errors="coerce"),
        }
    ).dropna()
    out["series"] = series_id
    return out


def fetch_fred(series_id: str, timeout: float = 30, retries: int = 3) -> pd.DataFrame:
    return fetch_fred_many([series_id], timeout, retries)


def fetch_fred_many(series_ids: list[str], timeout: float = 30, retries: int = 3) -> pd.DataFrame:
    """All series in one request. FRED refuses rapid repeated requests, so one
    combined download is both faster and politer than one call per series."""
    text = get_text(FRED_CSV, params={"id": ",".join(series_ids)}, timeout=timeout, retries=retries)
    return pd.concat([parse_fred_csv(text, sid) for sid in series_ids], ignore_index=True)


def add_availability(obs: pd.DataFrame, lag_sessions: int) -> pd.DataFrame:
    """Shift each observation to the session at which it becomes known."""
    if obs.empty:
        return obs.assign(avail_date=pd.NaT)
    sess = sessions(obs["obs_date"].min(), obs["obs_date"].max() + pd.Timedelta(days=30))
    # Position of the first session on or after the observation date.
    pos = np.searchsorted(sess.values, obs["obs_date"].values, side="left")
    pos = np.minimum(pos + lag_sessions, len(sess) - 1)
    out = obs.copy()
    out["avail_date"] = sess.values[pos]
    return out


def point_in_time_panel(macro: pd.DataFrame, dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Wide frame indexed by ``dates``: the latest value known at each date's close.

    ``macro`` has columns series, obs_date, value, avail_date.
    """
    out = pd.DataFrame(index=pd.DatetimeIndex(dates, name="date"))
    for sid, g in macro.groupby("series"):
        g = g.sort_values(["avail_date", "obs_date"]).drop_duplicates("avail_date", keep="last")
        s = pd.merge_asof(
            pd.DataFrame({"date": out.index.astype("datetime64[ns]")}),
            g[["avail_date", "value"]]
            .rename(columns={"avail_date": "date"})
            .astype({"date": "datetime64[ns]"}),
            on="date",
            direction="backward",
        )
        out[sid] = s["value"].to_numpy()
    return out
