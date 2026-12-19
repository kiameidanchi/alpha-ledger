"""CPU inference for the exported sequence models (onnxruntime, no PyTorch)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from alpha_ledger.models.base import FitContext, Model, clip_prob, clip_var
from alpha_ledger.models.deep.data import Norm, Windows, add_deep_columns


class OnnxDeep(Model):
    family = "deep"

    def __init__(self, arch: str, task: str, folder: Path):
        self.name, self.task, self.folder = arch, task, Path(folder)
        meta = json.loads((self.folder / f"{arch}-v1.json").read_text(encoding="utf-8"))
        self.meta = meta
        self.version = str(meta["version"])
        self.norm = Norm.from_dict(meta["norm"])
        self._session = None

    def settings(self):
        return {"arch": self.name, "seq_len": self.meta["seq_len"], "onnx": f"{self.name}-v1.onnx"}

    @property
    def session(self):
        if self._session is None:
            import onnxruntime as ort

            self._session = ort.InferenceSession(
                str(self.folder / f"{self.name}-v1.onnx"), providers=["CPUExecutionProvider"]
            )
        return self._session

    def __getstate__(self):  # the onnxruntime session is rebuilt after unpickling
        d = dict(self.__dict__)
        d["_session"] = None
        return d

    def fit(self, train, ctx):
        """Trained offline on the GPU machine; nothing to fit here."""

    def predict(self, test: pd.DataFrame, ctx: FitContext) -> np.ndarray:
        hist = add_deep_columns(
            ctx.panel[
                (ctx.panel["date"] <= ctx.test_end)
                & ctx.panel["ticker"].isin(test["ticker"].unique())
            ]
        )
        win = Windows(hist, self.norm, int(self.meta["seq_len"]))
        sel = test[["date", "ticker"]].merge(win.index, on=["date", "ticker"], how="left")
        out = np.full(len(test), np.nan)
        ok = sel["pos"].notna().to_numpy()
        if ok.any():
            x = win.batch(sel[ok].astype({"pos": int}))
            logit, lv = self.session.run(None, {"x": x})
            if self.task == "direction":
                out[ok] = 1 / (1 + np.exp(-logit))
            else:
                out[ok] = np.exp(lv + self.meta["var_mu"]) * self.meta["smear"]
        if self.task == "direction":
            return clip_prob(np.where(np.isfinite(out), out, 0.5))
        return clip_var(np.where(np.isfinite(out), out, test["ewma_var"].to_numpy()))


def deep_models(folder: Path) -> dict[str, list[Model]]:
    """Live ONNX models found on disk (empty until the GPU training has run)."""
    out: dict[str, list[Model]] = {"direction": [], "var1": []}
    for arch in ["lstm", "tcn", "transformer"]:
        if (folder / f"{arch}-v1.onnx").exists():
            out["direction"].append(OnnxDeep(arch, "direction", folder))
            out["var1"].append(OnnxDeep(arch, "var1", folder))
    return out
