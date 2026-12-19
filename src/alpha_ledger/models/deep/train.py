"""Train the sequence models, walk-forward, and export them for CPU inference.

One command does everything on the GPU machine:

    uv run alpha-ledger train-deep --device cuda

1. For each architecture, run the walk-forward schedule (refit yearly to keep
   GPU time reasonable) and store out-of-sample predictions in
   artifacts/deep/predictions.parquet, in the same format as the backtest.
2. Fit a final model on all labelled data and export it to ONNX
   (models/deep/<arch>-v1.onnx plus a small JSON with normalisation stats),
   so the daily job can run it on a CPU with onnxruntime and no PyTorch.

Early stopping uses the last 15% of each training window as validation, with
a purge gap, so the stopping epoch is never chosen with future data.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd

from alpha_ledger.config import Config
from alpha_ledger.models.deep.data import DEEP_FEATURES, Norm, Windows, add_deep_columns
from alpha_ledger.validation.splits import walk_forward

log = logging.getLogger(__name__)


def _torch():
    import torch

    return torch


def set_seed(seed: int) -> None:
    torch = _torch()
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_net(arch: str, n_features: int, p: dict):
    from alpha_ledger.models.deep.nets import ARCHS

    kw = {"hidden": p["hidden"], "layers": p["layers"], "dropout": p["dropout"]}
    if arch == "tcn":
        kw["layers"] = max(2, p["layers"] * 2)
    return ARCHS[arch](n_features, **kw)


def fit_one(
    arch: str,
    panel: pd.DataFrame,
    train_dates: pd.DatetimeIndex,
    p: dict,
    device: str,
    seed: int,
    purge: int = 5,
):
    """Fit one network on rows dated in ``train_dates``. Returns (net, norm, smear)."""
    torch = _torch()
    set_seed(seed)
    rng = np.random.default_rng(seed)
    feats = [f for f in DEEP_FEATURES if f in panel.columns]
    train_rows = panel[panel["date"].isin(train_dates)]
    norm = Norm.fit(train_rows, feats)
    win = Windows(panel[panel["date"] <= train_dates[-1]], norm, p["seq_len"])
    idx = win.index[win.index["date"].isin(train_dates)]
    lab = panel.loc[idx["row"], ["y_up", "y_logvar1"]].to_numpy(np.float32)
    ok = np.isfinite(lab).all(axis=1)
    idx, lab = idx[ok].reset_index(drop=True), lab[ok]
    dates = np.sort(idx["date"].unique())
    cut = int(len(dates) * 0.85)
    tr = idx["date"] <= dates[max(cut - purge - 1, 0)]
    va = idx["date"] > dates[cut - 1]
    net = make_net(arch, len(feats), p).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=p["lr"], weight_decay=1e-4)
    bce = torch.nn.BCEWithLogitsLoss()
    mse = torch.nn.MSELoss()
    y_dir = torch.tensor(lab[:, 0])
    y_var = torch.tensor(lab[:, 1])
    var_mu = float(y_var[tr.to_numpy()].mean())  # centre the variance target

    def run(mask: np.ndarray, train: bool) -> float:
        net.train(train)
        ids = np.flatnonzero(mask)
        if train:
            ids = rng.permutation(ids)
        total, n = 0.0, 0
        for s in range(0, len(ids), p["batch_size"]):
            b = ids[s : s + p["batch_size"]]
            x = torch.from_numpy(win.batch(idx.iloc[b])).to(device)
            yd, yv = y_dir[b].to(device), (y_var[b] - var_mu).to(device)
            with torch.set_grad_enabled(train):
                logit, lv = net(x)
                loss = bce(logit, yd) + 0.5 * mse(lv, yv)
                if train:
                    opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                    opt.step()
            total += float(loss) * len(b)
            n += len(b)
        return total / max(n, 1)

    best, best_state, bad = np.inf, None, 0
    for epoch in range(p["epochs"]):
        tl = run(tr.to_numpy(), True)
        vl = run(va.to_numpy(), False) if va.any() else tl
        log.info("%s epoch %d train %.4f val %.4f", arch, epoch, tl, vl)
        if vl < best - 1e-5:
            best, bad = vl, 0
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= p.get("patience", 5):
                break
    if best_state is not None:
        net.load_state_dict(best_state)
    net.eval()
    # Smearing factor for the variance head, from training rows.
    lv = predict_arrays(net, win, idx[tr.to_numpy()], device)[1] + var_mu
    resid = lab[tr.to_numpy(), 1] - lv
    smear = float(np.mean(np.exp(resid)))
    return net, norm, {"smear": smear, "var_mu": var_mu, "features": feats}


def predict_arrays(net, win: Windows, sel: pd.DataFrame, device: str, batch: int = 2048):
    torch = _torch()
    probs, lvs = [], []
    with torch.no_grad():
        for s in range(0, len(sel), batch):
            x = torch.from_numpy(win.batch(sel.iloc[s : s + batch])).to(device)
            logit, lv = net(x)
            probs.append(torch.sigmoid(logit).cpu().numpy())
            lvs.append(lv.cpu().numpy())
    if not probs:
        return np.array([]), np.array([])
    return np.concatenate(probs), np.concatenate(lvs)


def walk_forward_predict(
    arch: str,
    panel: pd.DataFrame,
    cfg: Config,
    p: dict,
    device: str,
    refit_every: int,
    max_folds: int | None = None,
) -> pd.DataFrame:
    v = cfg["validation"]
    dates = pd.DatetimeIndex(sorted(panel["date"].unique()))
    folds = list(
        walk_forward(dates, v["first_test_date"], refit_every, v["purge_days"], v["min_train_days"])
    )
    if max_folds:
        folds = folds[:max_folds]
    out = []
    for f in folds:
        t0 = time.time()
        net, norm, extra = fit_one(arch, panel, f.train_dates, p, device, cfg.seed + f.index)
        win = Windows(panel[panel["date"] <= f.test_dates[-1]], norm, p["seq_len"])
        sel = win.index[win.index["date"].isin(f.test_dates)].reset_index(drop=True)
        prob, lv = predict_arrays(net, win, sel, device)
        var = np.exp(lv + extra["var_mu"]) * extra["smear"]
        for task, pred in (("direction", prob), ("var1", var)):
            out.append(
                pd.DataFrame(
                    {
                        "date": sel["date"],
                        "ticker": sel["ticker"],
                        "model": arch,
                        "version": "1",
                        "task": task,
                        "family": "deep",
                        "pred": pred,
                        "fold": f.index,
                    }
                )
            )
        log.info("%s fold %d done in %.0fs", arch, f.index, time.time() - t0)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def export_onnx(net, arch: str, norm: Norm, extra: dict, p: dict, out_dir: Path) -> Path:
    torch = _torch()
    out_dir.mkdir(parents=True, exist_ok=True)
    net = net.to("cpu").eval()
    dummy = torch.zeros(1, p["seq_len"], len(norm.features))
    path = out_dir / f"{arch}-v1.onnx"
    torch.onnx.export(
        net,
        (dummy,),
        str(path),
        input_names=["x"],
        output_names=["logit", "logvar"],
        dynamic_axes={"x": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    meta = {"arch": arch, "version": "1", "seq_len": p["seq_len"], "norm": norm.to_dict(), **extra}
    (out_dir / f"{arch}-v1.json").write_text(json.dumps(meta), encoding="utf-8")
    return path


def train_all(
    panel: pd.DataFrame,
    cfg: Config,
    device: str = "cpu",
    tiny: bool = False,
    archs: tuple[str, ...] = ("lstm", "tcn", "transformer"),
    max_folds: int | None = None,
) -> dict:
    d = cfg["models"]["deep"]
    p = {**d, **(d["tiny"] if tiny else {})}
    panel = add_deep_columns(panel)
    refit = int(d.get("refit_every", 252))
    preds = []
    exported = {}
    for arch in archs:
        preds.append(walk_forward_predict(arch, panel, cfg, p, device, refit, max_folds))
        labelled = panel.dropna(subset=["y_var5"])["date"]
        dates = pd.DatetimeIndex(sorted(labelled.unique()))
        net, norm, extra = fit_one(arch, panel, dates, p, device, cfg.seed)
        exported[arch] = export_onnx(
            net, arch, norm, extra, p, cfg.path("artifacts/deep" if tiny else "models/deep")
        )
    allp = pd.concat(preds, ignore_index=True)
    art = cfg.path("artifacts/deep")
    art.mkdir(parents=True, exist_ok=True)
    allp.to_parquet(
        art / ("predictions-tiny.parquet" if tiny else "predictions.parquet"), index=False
    )
    return {"predictions": len(allp), "onnx": {k: str(v) for k, v in exported.items()}}
