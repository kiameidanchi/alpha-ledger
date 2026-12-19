"""Registry of every model configuration ever run.

``results/registry.jsonl`` is append-only and committed. Each backtest adds one
line per model with its full settings hash and its scores, whether it won or
lost. The number of distinct configurations is also what the deflated Sharpe
ratio uses as the count of trials.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd


def append(path: Path, entries: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8", newline="\n") as f:
        for e in entries:
            f.write(json.dumps(e, sort_keys=True, default=str) + "\n")


def load(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_json(path, lines=True)


def make_entries(
    run_id: str, data_label: str, descriptions: dict[str, dict], tables: dict[str, pd.DataFrame]
) -> list[dict]:
    now = datetime.now(UTC).isoformat(timespec="seconds")
    out = []
    for task, table in tables.items():
        for model, row in table.iterrows():
            desc = descriptions.get(f"{task}:{model}", {"name": model, "task": task})
            out.append(
                {
                    "run_id": run_id,
                    "recorded_utc": now,
                    "data": data_label,
                    "task": task,
                    "model": model,
                    "version": desc.get("version", "1"),
                    "config_hash": desc.get("config_hash"),
                    "settings": desc.get("settings"),
                    "metrics": {
                        k: (None if pd.isna(v) else v)
                        for k, v in row.items()
                        if k not in ("family", "reference", "start", "end")
                    },
                    "reference": row.get("reference"),
                    "period": [str(row.get("start"))[:10], str(row.get("end"))[:10]],
                }
            )
    return out
