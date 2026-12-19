"""Feature engineering. Every feature at date t uses data up to the close of t.

Rules that keep this true (and that tests/test_leakage.py checks):

* only backward-looking rolling windows and positive shifts;
* cross-sectional ranks are taken within a single date;
* macro values join on their publication date, not their observation date;
* nothing is normalised with full-sample statistics (scaling happens inside
  each model's training window).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from alpha_ledger.calendar import sessions
from alpha_ledger.config import Config, load_config
from alpha_ledger.data.macro import point_in_time_panel
from alpha_ledger.data.prices import adjusted_ohlc

LN2 = np.log(2.0)


def daily_variance_proxy(g: pd.DataFrame) -> pd.Series:
    """Squared overnight gap plus Garman-Klass intraday variance, per day.

    Uses adjusted prices so splits and dividends don't show up as fake jumps.
    """
    o, h, lo, c = g["adj_open"], g["adj_high"], g["adj_low"], g["adj_close"]
    overnight = np.log(o / c.shift(1))
    gk = 0.5 * np.log(h / lo) ** 2 - (2 * LN2 - 1) * np.log(c / o) ** 2
    v = overnight.fillna(0.0) ** 2 + gk.clip(lower=0.0)
    # A zero range day (rare, data glitch) would break log-variance models.
    return v.clip(lower=1e-8)


def _per_ticker(g: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    g = g.sort_values("date").copy()
    c = g["adj_close"]
    r1 = np.log(c / c.shift(1))
    out = pd.DataFrame(index=g.index)
    out["r1"] = r1
    for k in cfg["return_windows"]:
        out[f"ret_{k}"] = np.log(c / c.shift(k))
    v = daily_variance_proxy(g)
    out["var_d"] = v
    hl2 = np.log(g["adj_high"] / g["adj_low"]) ** 2
    gk = (0.5 * hl2 - (2 * LN2 - 1) * np.log(g["adj_close"] / g["adj_open"]) ** 2).clip(lower=0)
    for w in cfg["vol_windows"]:
        out[f"vol_cc_{w}"] = r1.rolling(w, min_periods=w).std()
        out[f"vol_park_{w}"] = np.sqrt(hl2.rolling(w, min_periods=w).mean() / (4 * LN2))
        out[f"vol_gk_{w}"] = np.sqrt(gk.rolling(w, min_periods=w).mean())
    d, wk, m = cfg["har_windows"]
    out["har_d"] = v.rolling(d, min_periods=d).mean()
    out["har_w"] = v.rolling(wk, min_periods=wk).mean()
    out["har_m"] = v.rolling(m, min_periods=m).mean()
    lam = cfg["ewma_lambda"]
    out["ewma_var"] = (r1**2).ewm(alpha=1 - lam, adjust=False, min_periods=21).mean()
    out["vol_ratio_5_63"] = out["vol_cc_5"] / out["vol_cc_63"]
    out["mom_21_vol"] = out["ret_21"] / (out["vol_cc_21"] * np.sqrt(21))
    out["mom_12_1"] = out["ret_252"] - out["ret_21"]
    out["dist_52w_high"] = np.log(c / c.rolling(252, min_periods=252).max())
    vol = g["volume"].replace(0, np.nan)
    for w in cfg["volume_windows"]:
        out[f"volu_ratio_{w}"] = np.log(vol / vol.rolling(w, min_periods=w).mean())
    out["dollar_vol_21"] = np.log((g["close"] * vol).rolling(21, min_periods=21).mean())
    out["gap"] = np.log(g["adj_open"] / c.shift(1))
    out["intraday"] = np.log(g["adj_close"] / g["adj_open"])
    return out


def _calendar_features(dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Calendar effects known in advance (the trading calendar is published)."""
    all_sess = sessions(dates.min(), dates.max() + pd.Timedelta(days=15))
    nxt = pd.Series(all_sess[1:].append(pd.DatetimeIndex([pd.NaT])), index=all_sess)
    nxt = nxt.reindex(dates)
    out = pd.DataFrame(index=dates)
    out["dow"] = dates.day_of_week
    out["month"] = dates.month
    out["next_gap_days"] = (nxt - dates.to_series()).dt.days.to_numpy()
    out["month_end"] = (nxt.dt.month.to_numpy() != dates.month).astype(float)
    out["pre_holiday"] = (out["next_gap_days"] > 3) | (
        (out["next_gap_days"] > 1) & (out["dow"] != 4)
    )
    out["pre_holiday"] = out["pre_holiday"].astype(float)
    return out


def build_features(
    prices: pd.DataFrame, macro: pd.DataFrame | None = None, cfg: Config | None = None
) -> pd.DataFrame:
    """Long panel (date, ticker) of features for the stock universe (incl. SPY)."""
    cfg = cfg or load_config()
    fcfg = cfg["features"]
    market = cfg["data"]["market_series"]
    lags = cfg["data"]["market_lag_days"]
    universe = cfg.tickers
    sectors = cfg["universe"]["sectors"]
    bench = cfg["universe"]["benchmark"]

    px = adjusted_ohlc(prices)
    stocks = px[px["ticker"].isin(universe)]
    feats = []
    for _t, g in stocks.groupby("ticker", sort=False):
        f = _per_ticker(g, fcfg)
        f["date"] = g["date"].to_numpy()
        f["ticker"] = g["ticker"].to_numpy()
        feats.append(f)
    df = pd.concat(feats, ignore_index=True)

    # Market context from the benchmark (SPY) row of the same date.
    spy = df[df["ticker"] == bench].set_index("date")
    ctx = pd.DataFrame(index=spy.index)
    ctx["mkt_ret_1"] = spy["r1"]
    ctx["mkt_ret_5"] = spy["ret_5"]
    ctx["mkt_ret_21"] = spy["ret_21"]
    ctx["mkt_vol_21"] = spy["vol_cc_21"]
    ctx["mkt_har_d"] = spy["har_d"]
    df = df.merge(ctx, left_on="date", right_index=True, how="left")
    df["rel_ret_21"] = df["ret_21"] - df["mkt_ret_21"]

    # Rolling 63-day beta to the market, computed per ticker.
    def _beta(g: pd.DataFrame) -> pd.Series:
        cov = g["r1"].rolling(63, min_periods=63).cov(g["mkt_ret_1"])
        var = g["mkt_ret_1"].rolling(63, min_periods=63).var()
        return cov / var

    df = df.sort_values(["ticker", "date"])
    df["beta_63"] = df.groupby("ticker", group_keys=False)[["r1", "mkt_ret_1"]].apply(_beta)

    # Sector context and cross-sectional ranks, within each date, stocks only.
    df["sector"] = df["ticker"].map(sectors)
    is_stock = df["ticker"] != bench
    for col in ["ret_5", "ret_21"]:
        sec_mean = df[is_stock].groupby(["date", "sector"])[col].transform("mean")
        df.loc[is_stock, f"sector_{col}"] = sec_mean
        df[f"ex_sector_{col}"] = df[col] - df[f"sector_{col}"]
    for col in ["ret_1", "ret_5", "ret_21", "ret_63", "vol_cc_21", "volu_ratio_5", "mom_21_vol"]:
        df.loc[is_stock, f"xs_rank_{col}"] = df[is_stock].groupby("date")[col].rank(pct=True)
    # SPY has no cross-sectional rank; neutral 0.5 keeps it in the pooled model.
    rank_cols = [c for c in df.columns if c.startswith("xs_rank_")]
    df.loc[~is_stock, rank_cols] = 0.5
    df.loc[~is_stock, ["sector_ret_5", "sector_ret_21"]] = df.loc[~is_stock, ["ret_5", "ret_21"]]
    df.loc[~is_stock, ["ex_sector_ret_5", "ex_sector_ret_21"]] = 0.0

    # Market series, each lagged by when it is actually known at our run time.
    dates = pd.DatetimeIndex(sorted(df["date"].unique()))
    mkt = pd.DataFrame(index=dates)
    series = {}
    for name, sym in market.items():
        s = px[px["ticker"] == sym].set_index("date")["adj_close"].reindex(dates).ffill()
        series[name] = s.shift(int(lags.get(name, 0)))
    if "VIX" in series:
        vix = series["VIX"]
        mkt["vix_level"] = np.log(vix)
        mkt["vix_chg_5"] = np.log(vix / vix.shift(5))
        # Implied minus realised daily vol: the variance risk premium.
        mkt["vix_minus_rv"] = vix / 100 / np.sqrt(252) - ctx["mkt_vol_21"].reindex(dates)
    if "DXY" in series:
        dxy = series["DXY"]
        mkt["dxy_chg_5"] = np.log(dxy / dxy.shift(5))
        mkt["dxy_chg_21"] = np.log(dxy / dxy.shift(21))
    if {"HYG", "LQD", "IEF"} <= set(series):
        for leg in ["HYG", "LQD"]:
            for w in [5, 21]:
                rel = np.log(series[leg] / series[leg].shift(w)) - np.log(
                    series["IEF"] / series["IEF"].shift(w)
                )
                mkt[f"credit_{leg.lower()}_ief_{w}"] = rel

    if macro is not None and len(macro):
        pit = point_in_time_panel(macro, dates)
        if {"DGS10", "DGS2"} <= set(pit.columns):
            pit["term_10_2"] = pit["DGS10"] - pit["DGS2"]
        for c in list(pit.columns):
            mkt[f"macro_{c}"] = pit[c]
            mkt[f"macro_{c}_chg_5"] = pit[c] - pit[c].shift(5)

    cal = _calendar_features(dates)
    df = df.merge(mkt, left_on="date", right_index=True, how="left")
    df = df.merge(cal, left_on="date", right_index=True, how="left")
    return df.sort_values(["date", "ticker"]).reset_index(drop=True)


ID_COLUMNS = ["date", "ticker", "sector", "label_end"]
# Columns that are inputs to labels or baselines but are also legitimate features.
RAW_COLUMNS = ["r1", "var_d"]


def feature_columns(df: pd.DataFrame) -> list[str]:
    label_like = {c for c in df.columns if c.startswith("y_")}
    return [
        c
        for c in df.columns
        if c not in ID_COLUMNS and c not in label_like and df[c].dtype.kind in "fiub"
    ]
