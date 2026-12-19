"""Walk-forward backtest engine.

Pass 1 runs every base model through the same expanding, purged walk-forward
schedule and stores its out-of-sample prediction for every (date, stock).
Pass 2 trains the stacked ensemble on those out-of-sample predictions only,
again walk-forward: the meta-model for a test block sees base predictions
dated before that block's purge gap and nothing else.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd

from alpha_ledger.config import Config, load_config
from alpha_ledger.features.build import build_features, feature_columns
from alpha_ledger.features.labels import add_labels
from alpha_ledger.models.base import TARGET, FitContext, Model
from alpha_ledger.models.baselines import direction_baselines, relative_baselines, vol_baselines
from alpha_ledger.models.ensemble import StackedEnsemble, meta_features
from alpha_ledger.models.ml import ml_models
from alpha_ledger.models.regime import RegimeHMM
from alpha_ledger.models.volatility import garch_feature, vol_models
from alpha_ledger.validation.splits import Fold, walk_forward

log = logging.getLogger(__name__)
TASKS = ("direction", "var1", "var5", "relative")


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
    # v2: which stocks beat the market tomorrow.
    out["relative"] = relative_baselines() + ml_models("relative", features, cfg)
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


def _save_fold(
    ckpt: Path,
    idx: int,
    preds: list[pd.DataFrame],
    regime: pd.Series | None,
    models: dict[str, list[Model]],
) -> None:
    ckpt.mkdir(parents=True, exist_ok=True)
    pd.concat(preds, ignore_index=True).to_parquet(ckpt / f"fold-{idx:03d}.parquet", index=False)
    if regime is not None:
        regime.rename("regime_high").to_frame().to_parquet(ckpt / f"regime-{idx:03d}.parquet")
    tuned = {
        f"{t}:{m.name}": m.best
        for t, ms in models.items()
        for m in ms
        if getattr(m, "best", None) is not None
    }
    (ckpt / f"tuned-{idx:03d}.json").write_text(json.dumps(tuned), encoding="utf-8")


def run_base_models(
    panel: pd.DataFrame,
    models: dict[str, list[Model]],
    cfg: Config,
    folds: list[Fold],
    checkpoint: Path | None = None,
) -> tuple[pd.DataFrame, pd.Series]:
    """Pass 1. Returns (predictions, filtered regime probability by date).

    With ``checkpoint``, each finished fold is saved (predictions, regime and
    the hyperparameters chosen so far), and a rerun resumes after the last
    saved fold with the same tuned settings, so an interrupted run gives the
    same result as an uninterrupted one."""
    gcfg = cfg["models"]["garch"]
    tune_every = int(cfg["validation"].get("tune_every", 1))
    records, regime_parts = [], []
    bench = cfg["universe"]["benchmark"]
    done = set()
    if checkpoint is not None and checkpoint.exists():
        for f in folds:
            fp = checkpoint / f"fold-{f.index:03d}.parquet"
            if fp.exists():
                records.append(pd.read_parquet(fp))
                rp = checkpoint / f"regime-{f.index:03d}.parquet"
                if rp.exists():
                    regime_parts.append(pd.read_parquet(rp)["regime_high"])
                done.add(f.index)
        if done:
            tuned = json.loads((checkpoint / f"tuned-{max(done):03d}.json").read_text())
            for t, ms in models.items():
                for m in ms:
                    if f"{t}:{m.name}" in tuned:
                        m.best = tuned[f"{t}:{m.name}"]
            log.info("resuming after fold %d", max(done))
    for fold in folds:
        if fold.index in done:
            continue
        t0 = time.time()
        fold_records = []
        fold_regime = None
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
            fold_regime = prob.reindex(fold.test_dates)
            regime_parts.append(fold_regime)
        except Exception as e:  # a failed HMM fit leaves the regime input missing
            log.warning("regime fit failed on fold %d: %s", fold.index, e)

        for task, ms in models.items():
            tr = train.dropna(subset=[TARGET[task]])
            # The relative task compares stocks with SPY, so SPY itself is skipped.
            te = test[test["ticker"] != bench] if task == "relative" else test
            for m in ms:
                m.fit(tr, ctx)
                pred = m.predict(te, ctx)
                fold_records.append(
                    pd.DataFrame(
                        {
                            "date": te["date"].to_numpy(),
                            "ticker": te["ticker"].to_numpy(),
                            "model": m.name,
                            "version": m.version,
                            "task": task,
                            "family": m.family,
                            "pred": pred,
                            "fold": fold.index,
                        }
                    )
                )
        records.extend(fold_records)
        if checkpoint is not None:
            _save_fold(checkpoint, fold.index, fold_records, fold_regime, models)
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


def wide_preds(preds: pd.DataFrame, task: str) -> pd.DataFrame:
    sub = preds[(preds["task"] == task) & (preds["model"] != "ensemble")]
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
    for task in TASKS:
        W = wide_preds(preds, task)
        if W.empty:
            continue
        X_all = meta_features(task, W, regime)
        y_all = labels[TARGET[task]].reindex(X_all.index)
        dates = X_all.index.get_level_values("date")
        for fold in folds:
            hist = (dates <= fold.train_dates[-1]) & y_all.notna().to_numpy()
            if len(np.unique(dates[hist])) < min_days:
                continue
            test = dates.isin(fold.test_dates)
            if not test.any():
                continue
            ens = StackedEnsemble(task).fit(X_all[hist], y_all[hist].to_numpy())
            idx = X_all.index[test]
            out.append(
                pd.DataFrame(
                    {
                        "date": idx.get_level_values("date"),
                        "ticker": idx.get_level_values("ticker"),
                        "model": ens.name,
                        "version": ens.version,
                        "task": task,
                        "family": ens.family,
                        "pred": ens.predict(X_all[test]),
                        "fold": fold.index,
                    }
                )
            )
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def attach_labels(preds: pd.DataFrame, panel: pd.DataFrame) -> pd.DataFrame:
    lab = panel[["date", "ticker", *TARGET.values()]]
    out = preds.merge(lab, on=["date", "ticker"], how="left")
    out["y"] = np.nan
    for task, col in TARGET.items():
        sel = out["task"] == task
        out.loc[sel, "y"] = out.loc[sel, col]
    return out.drop(columns=list(TARGET.values()))
