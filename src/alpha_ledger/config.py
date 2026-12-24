"""Load the single project config file."""

from __future__ import annotations

import os
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "config" / "config.yaml"


@dataclass(frozen=True)
class Config:
    raw: dict[str, Any]
    root: Path

    def __getitem__(self, key: str) -> Any:
        return self.raw[key]

    def path(self, rel: str) -> Path:
        """Resolve a repo-relative path from the config."""
        p = Path(rel)
        return p if p.is_absolute() else self.root / p

    def using(self, section: str, **changes: Any) -> Config:
        """A copy with some settings of one section changed."""
        return replace(self, raw={**self.raw, section: {**self.raw[section], **changes}})

    @property
    def tickers(self) -> list[str]:
        return list(self.raw["universe"]["tickers"])

    @property
    def seed(self) -> int:
        return int(self.raw["project"]["seed"])


@lru_cache(maxsize=4)
def load_config(path: str | None = None) -> Config:
    cfg_path = Path(path or os.environ.get("ALPHA_LEDGER_CONFIG", DEFAULT_CONFIG))
    with open(cfg_path, encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    return Config(raw=raw, root=ROOT)
