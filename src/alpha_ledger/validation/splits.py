"""Walk-forward and purged k-fold splits on trading dates.

Both work on the sorted array of unique dates; rows are mapped to folds by
their date so that every ticker on a given day lands in the same fold.

Purging removes training dates whose labels reach into the test period.
With a label horizon of h sessions, a training row dated d depends on prices
up to d+h, so any d within h sessions before a test block must go.

The embargo removes training dates just *after* a test block (only possible in
k-fold, where training data can follow the test fold). Serial correlation in
features means rows right after the test period carry information about it.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Fold:
    train_dates: pd.DatetimeIndex
    test_dates: pd.DatetimeIndex
    index: int


def walk_forward(
    dates: pd.DatetimeIndex,
    first_test: str | pd.Timestamp,
    step: int,
    purge: int,
    min_train: int,
    end: str | pd.Timestamp | None = None,
) -> Iterator[Fold]:
    """Expanding-window walk-forward with a purge gap before each test block."""
    dates = pd.DatetimeIndex(sorted(pd.unique(dates)))
    if end is not None:
        dates = dates[dates <= pd.Timestamp(end)]
    start = int(np.searchsorted(dates.values, np.datetime64(pd.Timestamp(first_test))))
    i = 0
    for s in range(start, len(dates), step):
        train_end = s - purge  # exclusive
        if train_end < min_train:
            continue
        yield Fold(dates[:train_end], dates[s : s + step], i)
        i += 1


def purged_kfold(dates: pd.DatetimeIndex, k: int, purge: int, embargo: int) -> Iterator[Fold]:
    """Contiguous k-fold on dates with purging before and embargo after each test fold."""
    dates = pd.DatetimeIndex(sorted(pd.unique(dates)))
    n = len(dates)
    bounds = np.linspace(0, n, k + 1).astype(int)
    for i in range(k):
        a, b = bounds[i], bounds[i + 1]
        keep = np.ones(n, dtype=bool)
        keep[max(0, a - purge) : min(n, b + embargo)] = False
        yield Fold(dates[keep], dates[a:b], i)


def rows_for(df: pd.DataFrame, dates: pd.DatetimeIndex) -> pd.DataFrame:
    return df[df["date"].isin(dates)]
