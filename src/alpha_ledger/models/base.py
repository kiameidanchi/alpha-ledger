"""Common model interface.

Every model, from "always up" to the stacked ensemble, implements the same
three calls, so the walk-forward engine treats them identically:

    fit(train, ctx)      train holds only rows dated before the purge gap
    predict(test, ctx)   returns P(up) for direction, or a variance forecast
    describe()           name, version and every setting, for the registry

Tasks:
    "direction"  target y_up, prediction is a probability in (0, 1)
    "var1"       target y_var1, prediction is next-day variance
    "var5"       target y_var5, prediction is mean daily variance over 5 days
    "relative"   target y_rel, P(stock's next-day return beats SPY's) (v2)
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

TARGET = {"direction": "y_up", "var1": "y_var1", "var5": "y_var5", "relative": "y_rel"}
HORIZON = {"direction": 1, "var1": 1, "var5": 5, "relative": 1}
# Tasks whose prediction is a probability (scored with log loss and accuracy).
PROB_TASKS = {"direction", "relative"}
EPS = 1e-6


@dataclass
class FitContext:
    """What a model may see besides its training rows.

    ``panel`` is the full feature panel. Models that need history (GARCH
    filtering) must only read rows dated on or before each prediction date;
    the engine passes ``as_of`` = last date of the current test block so a
    model can slice, and the truncation tests cover the feature side.
    """

    panel: pd.DataFrame
    train_end: pd.Timestamp
    test_end: pd.Timestamp
    seed: int = 0
    fold: int = 0
    tune: bool = True
    extras: dict[str, Any] = field(default_factory=dict)


class Model:
    name: str = "model"
    version: str = "1"
    task: str = "direction"
    family: str = "baseline"

    def settings(self) -> dict[str, Any]:
        return {}

    def fit(self, train: pd.DataFrame, ctx: FitContext) -> None:  # pragma: no cover
        raise NotImplementedError

    def predict(self, test: pd.DataFrame, ctx: FitContext) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError

    @property
    def target(self) -> str:
        return TARGET[self.task]

    def describe(self) -> dict[str, Any]:
        d = {
            "name": self.name,
            "version": self.version,
            "task": self.task,
            "family": self.family,
            "settings": self.settings(),
        }
        d["config_hash"] = hashlib.sha256(
            json.dumps(d, sort_keys=True, default=str).encode()
        ).hexdigest()[:12]
        return d

    @property
    def key(self) -> str:
        return f"{self.name}@{self.version}"


def clip_prob(p: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)


def clip_var(v: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(v, dtype=float), 1e-10, None)
