"""Walk-forward backtest engine.

Pass 1 runs every base model through the same expanding, purged walk-forward
schedule and stores its out-of-sample prediction for every (date, stock).
Pass 2 trains the stacked ensemble on those out-of-sample predictions only,
again walk-forward: the meta-model for a test block sees base predictions
dated before that block's purge gap and nothing else.
"""

from __future__ import annotations

import logging
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge

from alpha_ledger.config import Config, load_config
from alpha_ledger.features.build import build_features, feature_columns
from alpha_ledger.features.labels import add_labels
from alpha_ledger.models.base import TARGET, FitContext, Model, clip_prob, clip_var
from alpha_ledger.models.baselines import direction_baselines, vol_baselines
from alpha_ledger.models.ml import ml_models
from alpha_ledger.models.regime import RegimeHMM
from alpha_ledger.models.volatility import garch_feature, vol_models
from alpha_ledger.validation.splits import Fold, walk_forward

log = logging.getLogger(__name__)
TASKS = ("direction", "var1", "var5")


def prepare_panel(
    prices: pd.DataFrame, macro: pd.DataFrame, cfg: Config | None = None
) -> pd.DataFrame:
    cfg = cfg or load_config()
    panel = add_labels(build_features(prices, macro, cfg))
    return panel[panel["ticker"].isin(cfg.tickers)].reset_index(drop=True)


def model_features(panel: pd.DataFrame) -> list[str]:
    return [*feature_columns(panel), "garch_fc"]


def default_models(cfg: Config, features: list[str]) -> dict[str, list[Model]]:
    out: dict[str, list[Model]] = {"direction": direction_baselines()}
    out["direction"] += ml_models("direction", features, cfg)
    for task in ("var1", "var5"):
        out[task] = vol_baselines(task) + vol_models(task, cfg) + ml_models(task, features, cfg)
    return out


def folds_for(panel: pd.DataFrame, cfg: Config, end: str | None = None) -> list[Fold]:
    v = cfg["validation"]
    dates = pd.DatetimeIndex(sorted(panel["date"].unique()))
    return list(
        walk_forward(
            dates,
            v["first_test_date"],
            v["refit_every"],
            v["purge_days"],
            v["min_train_days"],
            end=end,
        )
    )


def run_base_models(
    panel: pd.DataFrame, models: dict[str, list[Model]], cfg: Config, folds: list[Fold]
) -> tuple[pd.DataFrame, pd.Series]:
    """Pass 1. Returns (predictions, filtered regime probability by date)."""
    gcfg = cfg["models"]["garch"]
    tune_every = int(cfg["validation"].get("tune_every", 1))
    records, regime_parts = [], []
    bench = cfg["universe"]["benchmark"]
    for fold in folds:
        t0 = time.time()
        ctx = FitContext(
            panel=panel,
            train_end=fold.train_dates[-1],
            test_end=fold.test_dates[-1],
            seed=cfg.seed,
            fold=fold.index,
            tune=fold.index % tune_every == 0,
        )
        rows = panel[panel["date"] <= ctx.test_end]
        train = rows[rows["date"].isin(fold.train_dates)].copy()
        test = rows[rows["date"].isin(fold.test_dates)].copy()
        both = pd.concat([train, test])
        gf = garch_feature(panel, both, ctx.train_end, gcfg["window"], gcfg["dist"])
        train["garch_fc"] = gf.loc[train.index]
        test["garch_fc"] = gf.loc[test.index]

        # Regime: fit on the benchmark's training history, filter forward.
        mkt_hist = panel[(panel["ticker"] == bench) & (panel["date"] <= ctx.test_end)]
        mkt_hist = mkt_hist.set_index("date")
        try:
            hmm = RegimeHMM(cfg["models"]["regime"]["n_states"], cfg.seed).fit(
                mkt_hist.loc[: ctx.train_end].iloc[-cfg["models"]["regime"]["window"] :]
            )
            prob = hmm.filtered_high_prob(mkt_hist)
            regime_parts.append(prob.reindex(fold.test_dates))
        except Exception as e:  # a failed HMM fit leaves the regime input missing
            log.warning("regime fit failed on fold %d: %s", fold.index, e)

        for task, ms in models.items():
            tr = train.dropna(subset=[TARGET[task]])
            for m in ms:
                m.fit(tr, ctx)
                pred = m.predict(test, ctx)
                records.append(
                    pd.DataFrame(
                        {
                            "date": test["date"].to_numpy(),
                            "ticker": test["ticker"].to_numpy(),
                            "model": m.name,
                            "version": m.version,
                            "task": task,
                            "family": m.family,
                            "pred": pred,
                            "fold": fold.index,
                        }
                    )
                )
        log.info(
            "fold %d (%s..%s) done in %.1fs",
            fold.index,
            fold.test_dates[0].date(),
            fold.test_dates[-1].date(),
            time.time() - t0,
        )
    preds = pd.concat(records, ignore_index=True)
    regime = pd.concat(regime_parts) if regime_parts else pd.Series(dtype=float)
    regime = regime[~regime.index.duplicated(keep="last")].sort_index()
    return preds, regime


def _wide(preds: pd.DataFrame, task: str, exclude: set[str]) -> pd.DataFrame:
    sub = preds[(preds["task"] == task) & ~preds["model"].isin(exclude)]
    return sub.pivot_table(index=["date", "ticker"], columns="model", values="pred")


def run_ensemble(
    preds: pd.DataFrame,
    regime: pd.Series,
    panel: pd.DataFrame,
    cfg: Config,
    folds: list[Fold],
    min_days: int = 252,
) -> pd.DataFrame:
    """Pass 2: stacked ensemble trained only on out-of-sample base predictions."""
    labels = panel.set_index(["date", "ticker"])[list(TARGET.values())]
    out = []
    # Constant predictors carry no information for a meta-model.
    skip = {"direction": {"always_up"}, "var1": set(), "var5": set()}
    for task in TASKS:
        W = _wide(preds, task, skip[task])
        if W.empty:
            continue
        W = W.join(labels[TARGET[task]], how="left")
        base_cols = [c for c in W.columns if c != TARGET[task]]
        if task == "direction":
            P = clip_prob(W[base_cols].to_numpy())
            X_all = pd.DataFrame(np.log(P / (1 - P)), index=W.index, columns=base_cols)
            reg = regime.reindex(W.index.get_level_values("date")).to_numpy()
            X_all["regime_high"] = np.nan_to_num(reg, nan=0.5)
            if "momentum" in X_all:
                X_all["regime_x_mom"] = X_all["regime_high"] * X_all["momentum"]
        else:
            X_all = pd.DataFrame(
                np.log(clip_var(W[base_cols].to_numpy())), index=W.index, columns=base_cols
            )
        y_all = W[TARGET[task]]
        dates = W.index.get_level_values("date")
        for fold in folds:
            hist = (dates <= fold.train_dates[-1]) & y_all.notna().to_numpy()
            if len(np.unique(dates[hist])) < min_days:
                continue
            test = dates.isin(fold.test_dates)
            if not test.any():
                continue
            Xh = X_all[hist].fillna(0.0)
            yh = y_all[hist].to_numpy()
            Xt = X_all[test].fillna(0.0)
            if task == "direction":
                meta = LogisticRegression(C=1.0, max_iter=500).fit(Xh, yh.astype(int))
                pred = clip_prob(meta.predict_proba(Xt)[:, 1])
            else:
                ly = np.log(clip_var(yh))
                meta = Ridge(alpha=1.0).fit(Xh, ly)
                smear = float(np.mean(np.exp(ly - meta.predict(Xh))))
                pred = clip_var(np.exp(meta.predict(Xt)) * smear)
            idx = X_all.index[test]
            out.append(
                pd.DataFrame(
                    {
                        "date": idx.get_level_values("date"),
                        "ticker": idx.get_level_values("ticker"),
                        "model": "ensemble",
                        "version": "1",
                        "task": task,
                        "family": "ensemble",
                        "pred": pred,
                        "fold": fold.index,
                    }
                )
            )
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def attach_labels(preds: pd.DataFrame, panel: pd.DataFrame) -> pd.DataFrame:
    lab = panel[["date", "ticker", *TARGET.values()]]
    out = preds.merge(lab, on=["date", "ticker"], how="left")
    out["y"] = np.select(
        [out["task"] == "direction", out["task"] == "var1", out["task"] == "var5"],
        [out["y_up"], out["y_var1"], out["y_var5"]],
    )
    return out.drop(columns=list(TARGET.values()))
