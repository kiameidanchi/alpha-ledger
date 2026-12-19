"""US Treasury daily par yield curve, straight from the Treasury's CSV feed.

These are the same constant-maturity yields FRED republishes as DGS10, DGS2 and
DGS3MO (FRED's source is the Treasury). The Treasury feed is used first because
FRED's CSV endpoint refuses requests from GitHub's runners, which would break
the daily job. FRED stays as the fallback.
"""

from __future__ import annotations

import io

import pandas as pd

from alpha_ledger.data.http import get_text

URL = (
    "https://home.treasury.gov/resource-center/data-chart-center/interest-rates/"
    "daily-treasury-rates.csv/{year}/all"
)
COLUMNS = {"10 Yr": "DGS10", "2 Yr": "DGS2", "3 Mo": "DGS3MO"}


def parse_year(text: str) -> pd.DataFrame:
    df = pd.read_csv(io.StringIO(text))
    df["obs_date"] = pd.to_datetime(df["Date"], format="%m/%d/%Y")
    rows = []
    for col, sid in COLUMNS.items():
        if col in df:
            rows.append(
                pd.DataFrame(
                    {
                        "obs_date": df["obs_date"],
                        "value": pd.to_numeric(df[col], errors="coerce"),
                        "series": sid,
                    }
                ).dropna()
            )
    return pd.concat(rows, ignore_index=True)


def fetch_years(first: int, last: int, timeout: float = 30, retries: int = 3) -> pd.DataFrame:
    frames = []
    for y in range(first, last + 1):
        text = get_text(
            URL.format(year=y),
            params={
                "type": "daily_treasury_yield_curve",
                "field_tdr_date_value": str(y),
                "page": "",
                "_format": "csv",
            },
            timeout=timeout,
            retries=retries,
        )
        frames.append(parse_year(text))
    out = pd.concat(frames, ignore_index=True)
    return out.drop_duplicates(["series", "obs_date"]).sort_values(["series", "obs_date"])
