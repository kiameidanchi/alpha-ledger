"""Turn the feature panel into fixed-length windows for sequence models.

A window for (stock, date t) holds that stock's features for the ``seq_len``
sessions ending at t, so it only contains information known at t's close.
Normalisation statistics come from the training rows only.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

DEEP_FEATURES = [
    "r1",
    "gap",
    "intraday",
    "ret_5",
    "ret_21",
    "log_var_d",
    "log_har_w",
    "log_har_m",
    "vol_ratio_5_63",
    "volu_ratio_5",
    "beta_63",
    "mkt_ret_1",
    "mkt_ret_5",
    "xs_rank_ret_5",
    "xs_rank_vol_cc_21",
    "vix_level",
    "vix_chg_5",
    "credit_hyg_ief_5",
    "dxy_chg_5",
    "macro_term_10_2",
    "macro_DGS3MO",
]


def add_deep_columns(panel: pd.DataFrame) -> pd.DataFrame:
    out = panel.copy()
    for c in ["var_d", "har_w", "har_m"]:
        out[f"log_{c}"] = np.log(out[c].clip(lower=1e-10))
    out["y_logvar1"] = np.log(out["y_var1"].clip(lower=1e-10))
    return out


@dataclass
class Norm:
    mean: np.ndarray
    std: np.ndarray
    features: list[str]

    @classmethod
    def fit(cls, df: pd.DataFrame, features: list[str]) -> Norm:
        x = df[features].to_numpy(np.float64)
        mean = np.nanmean(x, axis=0)
        std = np.nanstd(x, axis=0)
        std[~np.isfinite(std) | (std < 1e-12)] = 1.0
        mean[~np.isfinite(mean)] = 0.0
        return cls(mean, std, features)

    def apply(self, df: pd.DataFrame) -> np.ndarray:
        x = (df[self.features].to_numpy(np.float64) - self.mean) / self.std
        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        return np.clip(x, -8, 8).astype(np.float32)

    def to_dict(self) -> dict:
        return {"mean": self.mean.tolist(), "std": self.std.tolist(), "features": self.features}

    @classmethod
    def from_dict(cls, d: dict) -> Norm:
        return cls(np.array(d["mean"]), np.array(d["std"]), list(d["features"]))


class Windows:
    """Per-stock sliding windows over the normalised panel, built once.

    ``index`` is a DataFrame with one row per (date, ticker) that has a full
    window, holding the position of that window in ``self.views[ticker]``.
    """

    def __init__(self, panel: pd.DataFrame, norm: Norm, seq_len: int):
        self.seq_len = seq_len
        self.views: dict[str, np.ndarray] = {}
        parts = []
        for t, g in panel.sort_values("date").groupby("ticker", sort=False):
            x = norm.apply(g)
            if len(x) < seq_len:
                continue
            # (n_windows, n_features, seq_len) view, no copy.
            self.views[t] = sliding_window_view(x, seq_len, axis=0)
            parts.append(
                pd.DataFrame(
                    {
                        "date": g["date"].to_numpy()[seq_len - 1 :],
                        "ticker": t,
                        "pos": np.arange(len(x) - seq_len + 1),
                        "row": g.index.to_numpy()[seq_len - 1 :],
                    }
                )
            )
        self.index = (
            pd.concat(parts, ignore_index=True)
            if parts
            else pd.DataFrame(columns=["date", "ticker", "pos", "row"])
        )

    def batch(self, sel: pd.DataFrame) -> np.ndarray:
        out = np.empty(
            (len(sel), self.seq_len, next(iter(self.views.values())).shape[1]), dtype=np.float32
        )
        for i, (t, p) in enumerate(zip(sel["ticker"], sel["pos"], strict=True)):
            out[i] = self.views[t][p].T  # (seq_len, n_features)
        return out
