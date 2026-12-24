"""Local cache and dated snapshots.

Layout (all git-ignored except the sample):

    data/cache/prices.parquet          latest downloaded prices
    data/cache/macro.parquet           latest FRED observations
    data/snapshots/<YYYY-MM-DD>/       frozen copy used by a backtest
        prices.parquet  macro.parquet  manifest.json
    data/sample/                       small committed sample with invented prices

A snapshot's manifest records the sha256 of every file, so a backtest result
can name exactly which data it saw.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from alpha_ledger.config import Config, load_config

TABLES = ("prices", "macro")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def cache_dir(cfg: Config | None = None) -> Path:
    cfg = cfg or load_config()
    d = cfg.path(cfg["data"]["cache_dir"])
    d.mkdir(parents=True, exist_ok=True)
    return d


def write_table(df: pd.DataFrame, name: str, directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}.parquet"
    df.to_parquet(path, index=False)
    return path


def read_table(name: str, directory: Path) -> pd.DataFrame:
    return pd.read_parquet(directory / f"{name}.parquet")


def make_snapshot(source_dir: Path, snapshot_root: Path, label: str | None = None) -> Path:
    """Freeze the cache into data/snapshots/<label> with a hash manifest."""
    label = label or datetime.now(UTC).strftime("%Y-%m-%d")
    dest = snapshot_root / label
    dest.mkdir(parents=True, exist_ok=True)
    manifest: dict = {"label": label, "created_utc": datetime.now(UTC).isoformat(), "files": {}}
    for name in TABLES:
        src = source_dir / f"{name}.parquet"
        if src.exists():
            shutil.copy2(src, dest / src.name)
            df = pd.read_parquet(src)
            manifest["files"][src.name] = {
                "sha256": sha256(dest / src.name),
                "rows": len(df),
                "max_date": str(df[df.columns[0]].max()) if len(df) else None,
            }
    (dest / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return dest


def verify_snapshot(path: Path) -> bool:
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    return all(sha256(path / f) == meta["sha256"] for f, meta in manifest["files"].items())


def latest_snapshot(snapshot_root: Path) -> Path | None:
    snaps = sorted(p for p in snapshot_root.glob("*") if (p / "manifest.json").exists())
    return snaps[-1] if snaps else None


def load_dataset(
    source: str = "auto", cfg: Config | None = None
) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """Return (prices, macro, label). ``source`` is 'sample', 'cache', a snapshot
    label, or 'auto' (latest snapshot, else cache, else sample)."""
    cfg = cfg or load_config()
    snap_root = cfg.path(cfg["data"]["snapshot_dir"])
    sample = cfg.path(cfg["data"]["sample_dir"])
    if source == "sample":
        d, label = sample, "sample"
    elif source == "cache":
        d, label = cache_dir(cfg), "cache"
    elif source == "auto":
        snap = latest_snapshot(snap_root)
        if snap is not None:
            d, label = snap, f"snapshot:{snap.name}"
        elif (cache_dir(cfg) / "prices.parquet").exists():
            d, label = cache_dir(cfg), "cache"
        else:
            d, label = sample, "sample"
    else:
        d, label = snap_root / source, f"snapshot:{source}"
    return read_table("prices", d), read_table("macro", d), label
