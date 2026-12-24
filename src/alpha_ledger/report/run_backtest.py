"""Run the full backtest and write its results.

Outputs (committed):
    results/backtest/summary.json        every model's scores and gate verdict
    results/backtest/<task>.csv          the same tables as CSV
    results/backtest/by_year_<task>.csv  year-by-year scores
    results/registry.jsonl               appended, never rewritten
Outputs (git-ignored, large):
    artifacts/backtest/predictions.parquet
"""

from __future__ import annotations

import hashlib
import json
import logging
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from alpha_ledger.config import Config, load_config
from alpha_ledger.data.store import load_dataset
from alpha_ledger.validation import backtest as B
from alpha_ledger.validation import registry
from alpha_ledger.validation.evaluate import by_year, evaluate_task, passes_gate, ranking_metrics

log = logging.getLogger(__name__)


def _git_sha(root: Path) -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=root, text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def fingerprint(prices: pd.DataFrame, macro: pd.DataFrame, cfg: Config) -> str:
    """Changes with the data and the settings, so a rerun never resumes from folds of another run."""
    digest = hashlib.sha256(json.dumps(cfg.raw, sort_keys=True, default=str).encode())
    for table in (prices, macro):
        digest.update(pd.util.hash_pandas_object(table, index=False).to_numpy().tobytes())
    return digest.hexdigest()[:12]


def run(
    source: str = "auto",
    cfg: Config | None = None,
    end: str | None = None,
    max_folds: int | None = None,
    tasks: list[str] | None = None,
) -> dict:
    """With ``tasks``, only those tasks' models are run, and their predictions
    are combined with the stored predictions of the other tasks (used to add
    the v2 relative task without re-running everything)."""
    cfg = cfg or load_config()
    prices, macro, label = load_dataset(source, cfg)
    if label == "sample":
        cfg = cfg.using("validation", **cfg["validation"]["sample"])
    log.info("data: %s (%d price rows)", label, len(prices))
    panel = B.prepare_panel(prices, macro, cfg)
    feats = B.model_features(panel)
    all_models = B.default_models(cfg, feats)
    models = {t: ms for t, ms in all_models.items() if tasks is None or t in tasks}
    folds = B.folds_for(panel, cfg, end=end)
    if not folds:
        need = cfg["validation"]["min_train_days"]
        raise SystemExit(
            f"not enough history: {label} has {panel['date'].nunique()} days, needs {need} before the first test"
        )
    if max_folds:
        folds = folds[:max_folds]
    ckpt = cfg.path("artifacts/backtest/checkpoints") / "-".join(
        [label.replace(":", "-"), *sorted(tasks or []), fingerprint(prices, macro, cfg)]
    )
    preds, regime = B.run_base_models(panel, models, cfg, folds, checkpoint=ckpt)
    if tasks is not None:
        art0 = cfg.path("artifacts/backtest")
        old = pd.read_parquet(art0 / "predictions.parquet")
        old = old[(old["model"] != "ensemble") & ~old["task"].isin(tasks)].drop(columns="y")
        preds = pd.concat([old, preds], ignore_index=True)
        regime = pd.read_parquet(art0 / "regime.parquet")["regime_high"]
    ens = B.run_ensemble(
        preds, regime, panel, cfg, folds, min_days=int(cfg["validation"]["ensemble_min_days"])
    )
    allp = B.attach_labels(pd.concat([preds, ens], ignore_index=True), panel)

    art = cfg.path("artifacts/backtest")
    if not max_folds:
        allp.to_parquet(art / "predictions.parquet", index=False)
        regime.rename("regime_high").to_frame().to_parquet(art / "regime.parquet")

    # Smoke runs (a few folds) are plumbing checks, not experiments: they go to
    # artifacts/ only and are not recorded in the registry.
    out = cfg.path("results/backtest") if not max_folds else art / "smoke"
    out.mkdir(parents=True, exist_ok=True)
    gate = cfg["gate"]
    tables, summary = {}, {"tasks": {}}
    descriptions = {f"{t}:{m.name}": m.describe() for t, ms in all_models.items() for m in ms}
    for task in B.TASKS:
        tbl = evaluate_task(allp, task)
        tbl["passes_gate"] = [passes_gate(r, task, gate) for _, r in tbl.iterrows()]
        if task == "relative":
            tbl = tbl.join(ranking_metrics(allp, panel))
        tables[task] = tbl
        tbl.to_csv(out / f"{task}.csv", float_format="%.6g")
        by_year(allp, task).to_csv(out / f"by_year_{task}.csv", index=False, float_format="%.6g")
        summary["tasks"][task] = json.loads(
            tbl.reset_index().to_json(orient="records", date_format="iso")
        )
    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    summary.update(
        {
            "run_id": run_id,
            "data": label,
            "code": _git_sha(cfg.root),
            "n_folds": len(folds),
            "first_test": str(folds[0].test_dates[0].date()),
            "last_test": str(folds[-1].test_dates[-1].date()),
            "gate": gate,
        }
    )
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    if not max_folds:
        registry.append(
            cfg.path("results/registry.jsonl"),
            registry.make_entries(
                run_id,
                label,
                descriptions,
                {t: v for t, v in tables.items() if tasks is None or t in tasks},
            ),
        )
    return {**summary, "written_to": str(out.relative_to(cfg.root))}
