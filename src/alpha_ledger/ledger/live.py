"""Live model bundle: fit once (quarterly), predict every day.

A bundle is exactly what one walk-forward fold produces, fitted on all data
whose labels are complete, plus the stacked ensemble fitted on the backtest's
out-of-sample predictions. The daily job only loads a bundle and predicts, so
it stays fast and never trains on the day it is predicting.

Bundles are written to ``models/live/<fit_id>/`` and never modified; a refit
writes a new folder.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from alpha_ledger.config import Config
from alpha_ledger.models import volatility as V
from alpha_ledger.models.base import TARGET, FitContext
from alpha_ledger.models.ensemble import StackedEnsemble, meta_features
from alpha_ledger.models.regime import RegimeHMM
from alpha_ledger.validation import backtest as B

log = logging.getLogger(__name__)


def fit_ensembles(panel: pd.DataFrame, oos_preds: pd.DataFrame, oos_regime: pd.Series) -> dict:
    """Meta-models on the backtest's out-of-sample predictions (tiny; committed)."""
    labels = panel.set_index(["date", "ticker"])
    out = {}
    for task in B.TASKS:
        W = B.wide_preds(oos_preds, task)
        X = meta_features(task, W, oos_regime)
        y = labels[TARGET[task]].reindex(X.index)
        ok = y.notna().to_numpy()
        out[task] = StackedEnsemble(task).fit(X[ok], y[ok].to_numpy())
    return out


def fit_bundle(panel: pd.DataFrame, cfg: Config, ensembles: dict | None = None) -> dict:
    dates = pd.DatetimeIndex(sorted(panel["date"].unique()))
    labelled = panel.dropna(subset=["y_var5"])["date"]
    train_dates = dates[dates <= labelled.max()]
    train_end = train_dates[-1]
    ctx = FitContext(
        panel=panel, train_end=train_end, test_end=dates[-1], seed=cfg.seed, fold=-1, tune=True
    )
    train = panel[panel["date"].isin(train_dates)].copy()
    g = cfg["models"]["garch"]
    train["garch_fc"] = V.garch_feature(panel, train, train_end, g["window"], g["dist"])
    models = B.default_models(cfg, B.model_features(panel))
    for task, ms in models.items():
        tr = train.dropna(subset=[TARGET[task]])
        for m in ms:
            log.info("fitting %s/%s", task, m.name)
            m.fit(tr, ctx)
    bench = cfg["universe"]["benchmark"]
    spy = panel[(panel["ticker"] == bench) & (panel["date"] <= train_end)].set_index("date")
    hmm = RegimeHMM(cfg["models"]["regime"]["n_states"], cfg.seed).fit(
        spy.iloc[-cfg["models"]["regime"]["window"] :]
    )
    garch_params = {k: p for k, p in V._FIT_CACHE.items() if pd.Timestamp(k[2]) == train_end}
    return {
        "fit_id": train_end.strftime("%Y-%m-%d"),
        "train_end": train_end,
        "models": models,
        "ensembles": ensembles or {},
        "hmm": hmm,
        "garch_params": garch_params,
        "garch_cfg": g,
    }


def save_bundle(bundle: dict, root: Path) -> Path:
    """Write the bundle (git-ignored, shipped as a release asset) and its manifest
    (committed), which pins the bundle's sha256 so the daily job can check it."""
    from alpha_ledger.data.store import sha256

    d = root / bundle["fit_id"]
    d.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, d / "bundle.joblib", compress=3)
    meta = {
        "fit_id": bundle["fit_id"],
        "bundle_sha256": sha256(d / "bundle.joblib"),
        "release_tag": f"model-{bundle['fit_id']}",
        "models": {t: [m.describe() for m in ms] for t, ms in bundle["models"].items()},
        "ensemble_weights": {t: e.weights() for t, e in bundle["ensembles"].items()},
    }
    (d / "manifest.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    return d


def latest_manifest(root: Path) -> Path:
    folders = sorted(p for p in root.glob("*") if (p / "manifest.json").exists())
    if not folders:
        raise FileNotFoundError(f"no live model manifest under {root}")
    return folders[-1]


def load_latest_bundle(root: Path) -> dict:
    from alpha_ledger.data.store import sha256

    folder = latest_manifest(root)
    meta = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    path = folder / "bundle.joblib"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: download release {meta['release_tag']} first")
    if sha256(path) != meta["bundle_sha256"]:
        raise RuntimeError(f"{path} does not match the committed manifest hash")
    bundle = joblib.load(path)
    # Re-seed the GARCH cache so no parameters are re-estimated at predict time.
    V._FIT_CACHE.update(bundle["garch_params"])
    return bundle


def predict_day(bundle: dict, panel: pd.DataFrame, as_of: pd.Timestamp) -> pd.DataFrame:
    """Every model's prediction for the session after ``as_of``."""
    as_of = pd.Timestamp(as_of)
    hist = panel[panel["date"] <= as_of]
    test = hist[hist["date"] == as_of].copy()
    if test.empty:
        raise ValueError(f"no feature rows for {as_of.date()}")
    g = bundle["garch_cfg"]
    test["garch_fc"] = V.garch_feature(hist, test, bundle["train_end"], g["window"], g["dist"])
    ctx = FitContext(panel=hist, train_end=bundle["train_end"], test_end=as_of)
    rows = []
    bench = "SPY"
    for task, ms in bundle["models"].items():
        te = test[test["ticker"] != bench] if task == "relative" else test
        for m in ms:
            rows.append(
                pd.DataFrame(
                    {
                        "ticker": te["ticker"].to_numpy(),
                        "task": task,
                        "model": m.name,
                        "version": m.version,
                        "family": m.family,
                        "pred": m.predict(te, ctx),
                    }
                )
            )
    out = pd.concat(rows, ignore_index=True)
    bench = hist[hist["ticker"] == "SPY"].set_index("date")
    regime = bundle["hmm"].filtered_high_prob(bench)
    for task, ens in bundle["ensembles"].items():
        sub = out[out["task"] == task].assign(date=as_of)
        W = sub.pivot_table(index=["date", "ticker"], columns="model", values="pred")
        p = ens.predict(meta_features(task, W, regime))
        rows = pd.DataFrame(
            {
                "ticker": W.index.get_level_values("ticker"),
                "task": task,
                "model": ens.name,
                "version": ens.version,
                "family": ens.family,
                "pred": p,
            }
        )
        out = pd.concat([out, rows], ignore_index=True)
    out.insert(0, "as_of", as_of.strftime("%Y-%m-%d"))
    out["regime_high"] = float(regime.iloc[-1]) if len(regime) else np.nan
    return out
