"""Leakage detectors.

``truncation_leaks`` is the main guard: rebuild features using only data up to
date T and compare with the features at T from the full history. A feature that
looks at anything after T changes when the future is cut off, so it is flagged.
This catches negative shifts, centred windows, full-sample normalisation,
look-ahead joins and back-filled macro data, whatever the code looks like.

``label_correlation_leaks`` is a cheap second check: no honest daily feature
should be strongly correlated with tomorrow's return.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd


def truncation_leaks(
    build: Callable[[pd.DataFrame, pd.DataFrame | None], pd.DataFrame],
    prices: pd.DataFrame,
    macro: pd.DataFrame | None,
    cut_dates: list[pd.Timestamp],
    columns: list[str] | None = None,
    atol: float = 1e-9,
) -> dict[str, list[pd.Timestamp]]:
    """Return {feature: [dates where it changed when the future was removed]}."""
    full = build(prices, macro).set_index(["date", "ticker"]).sort_index()
    cols = columns or [c for c in full.columns if full[c].dtype.kind in "fiub"]
    bad: dict[str, list[pd.Timestamp]] = {}
    for t in cut_dates:
        t = pd.Timestamp(t)
        px_cut = prices[prices["date"] <= t]
        mac_cut = None
        if macro is not None:
            # Data that was published by t. Observations whose release falls
            # after t simply did not exist yet.
            mac_cut = macro[macro["avail_date"] <= t]
        part = build(px_cut, mac_cut).set_index(["date", "ticker"]).sort_index()
        a = full.xs(t, level="date")[cols]
        b = part.xs(t, level="date")[cols].reindex(a.index)
        for c in cols:
            x, y = a[c].to_numpy(float), b[c].to_numpy(float)
            same = np.isclose(x, y, atol=atol, rtol=1e-7, equal_nan=True)
            if not same.all():
                bad.setdefault(c, []).append(t)
    return bad


def label_correlation_leaks(
    df: pd.DataFrame, columns: list[str], label: str = "y_ret", threshold: float = 0.3
) -> dict[str, float]:
    """Features whose pooled correlation with the next-day return exceeds threshold."""
    out = {}
    for c in columns:
        sub = df[[c, label]].dropna()
        if len(sub) < 100 or sub[c].std() == 0:
            continue
        r = float(np.corrcoef(sub[c], sub[label])[0, 1])
        if abs(r) > threshold:
            out[c] = r
    return out
