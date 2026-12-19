"""Model version registry for the live ledger (ledger/model_versions.json).

Entries are only ever added. A model version that passes the backtest gate is
marked "live" from a given session; one that fails is recorded as "rejected"
with its scores, so the record of what did not work is kept too.
"""

from __future__ import annotations

import json
from pathlib import Path

NICE_TASK = {
    "direction": "direction",
    "var1": "next-day volatility",
    "var5": "5-day volatility",
    "relative": "beats the market",
}
KEEP_METRICS = [
    "accuracy",
    "logloss",
    "auc",
    "qlike",
    "rmse_vol",
    "logloss_ratio",
    "qlike_ratio",
    "dm_stat",
    "dm_p",
    "n_days",
    "reference",
]


def load(path: Path) -> dict:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"models": [], "changelog": []}


def promote(path: Path, summary: dict, since: str) -> list[dict]:
    """Add every (task, model, version) from a backtest summary that is not yet
    registered. Returns the new entries."""
    data = load(path)
    known = {(m["task"], m["model"], m["version"]) for m in data["models"]}
    new = []
    for task, rows in summary["tasks"].items():
        for r in rows:
            version = str(r.get("version", "1"))
            key = (task, r["model"], version)
            if key in known:
                continue
            entry = {
                "task": task,
                "model": r["model"],
                "version": version,
                "family": r["family"],
                "status": "live" if r["passes_gate"] else "rejected",
                "since": since,
                "backtest_run": summary["run_id"],
                "backtest_period": [summary["first_test"], summary["last_test"]],
                "backtest": {k: r.get(k) for k in KEEP_METRICS if k in r},
            }
            data["models"].append(entry)
            new.append(entry)
    if new:
        live = [e for e in new if e["status"] == "live" and e["family"] != "baseline"]
        rej = [e for e in new if e["status"] == "rejected"]
        parts = []
        if live:
            parts.append(
                "live: "
                + ", ".join(f"{e['model']} v{e['version']} ({NICE_TASK[e['task']]})" for e in live)
            )
        if rej:
            parts.append(
                "rejected by the gate: "
                + ", ".join(f"{e['model']} v{e['version']} ({NICE_TASK[e['task']]})" for e in rej)
            )
        data["changelog"].append({"date": since, "text": "; ".join(parts) or "baselines added"})
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return new
