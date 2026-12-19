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
from alpha_ledger.validation.evaluate import by_year, evaluate_task, passes_gate

log = logging.getLogger(__name__)


def _git_sha(root: Path) -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=root, text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def run(
    source: str = "auto",
    cfg: Config | None = None,
    end: str | None = None,
    max_folds: int | None = None,
) -> dict:
    cfg = cfg or load_config()
    prices, macro, label = load_dataset(source, cfg)
    log.info("data: %s (%d price rows)", label, len(prices))
    panel = B.prepare_panel(prices, macro, cfg)
    feats = B.model_features(panel)
    models = B.default_models(cfg, feats)
    folds = B.folds_for(panel, cfg, end=end)
    if max_folds:
        folds = folds[:max_folds]
    ckpt = cfg.path("artifacts/backtest/checkpoints") / label.replace(":", "-")
    preds, regime = B.run_base_models(panel, models, cfg, folds, checkpoint=ckpt)
    ens = B.run_ensemble(
        preds, regime, panel, cfg, folds, min_days=int(cfg["validation"]["ensemble_min_days"])
    )
    allp = B.attach_labels(pd.concat([preds, ens], ignore_index=True), panel)

    art = cfg.path("artifacts/backtest")
    allp.to_parquet(art / "predictions.parquet", index=False)
    regime.rename("regime_high").to_frame().to_parquet(art / "regime.parquet")

    # Smoke runs (a few folds) are plumbing checks, not experiments: they go to
    # artifacts/ only and are not recorded in the registry.
    out = cfg.path("results/backtest") if not max_folds else art / "smoke"
    out.mkdir(parents=True, exist_ok=True)
    gate = cfg["gate"]
    tables, summary = {}, {"tasks": {}}
    descriptions = {f"{t}:{m.name}": m.describe() for t, ms in models.items() for m in ms}
    for task in B.TASKS:
        tbl = evaluate_task(allp, task)
        tbl["passes_gate"] = [passes_gate(r, task, gate) for _, r in tbl.iterrows()]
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
            registry.make_entries(run_id, label, descriptions, tables),
        )
    return summary
