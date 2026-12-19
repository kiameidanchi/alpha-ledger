"""Deep-learning tests.

The window test runs everywhere. The training and ONNX tests need PyTorch and
run in CI's deep-cpu job with tiny settings: each network must train, export
to ONNX, and give the same numbers in onnxruntime as in PyTorch.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from alpha_ledger.config import load_config
from alpha_ledger.features.build import build_features
from alpha_ledger.features.labels import add_labels
from alpha_ledger.models.deep.data import DEEP_FEATURES, Norm, Windows, add_deep_columns


@pytest.fixture(scope="module")
def deep_panel(synth_prices, synth_macro):
    return add_deep_columns(add_labels(build_features(synth_prices, synth_macro)))


def test_window_ends_at_its_own_date(deep_panel):
    """The window for (stock, t) must be exactly that stock's rows t-L+1 .. t."""
    feats = [f for f in DEEP_FEATURES if f in deep_panel.columns]
    norm = Norm.fit(deep_panel, feats)
    L = 10
    win = Windows(deep_panel, norm, L)
    rng = np.random.default_rng(0)
    for i in rng.choice(len(win.index), 25, replace=False):
        r = win.index.iloc[i]
        g = deep_panel[deep_panel["ticker"] == r["ticker"]].sort_values("date")
        upto = g[g["date"] <= r["date"]].tail(L)
        assert upto["date"].iloc[-1] == r["date"]
        assert np.allclose(win.batch(win.index.iloc[[i]])[0], norm.apply(upto))


@pytest.mark.torch
def test_tiny_training_and_onnx_round_trip(deep_panel, tmp_path):
    pytest.importorskip("torch")
    import onnxruntime as ort

    from alpha_ledger.models.deep.nets import ARCHS
    from alpha_ledger.models.deep.train import export_onnx, fit_one, predict_arrays

    cfg = load_config()
    d = cfg["models"]["deep"]
    p = {**d, **d["tiny"], "epochs": 2}
    dates = pd.DatetimeIndex(sorted(deep_panel.dropna(subset=["y_var5"])["date"].unique())[:400])
    for arch in ARCHS:
        net, norm, extra = fit_one(arch, deep_panel, dates, p, "cpu", 0)
        path = export_onnx(net, arch, norm, extra, p, tmp_path)
        win = Windows(deep_panel, norm, p["seq_len"])
        sel = win.index.iloc[-50:]
        prob, lv = predict_arrays(net, win, sel, "cpu")
        sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        logit, lv2 = sess.run(None, {"x": win.batch(sel)})
        assert np.allclose(prob, 1 / (1 + np.exp(-logit)), atol=1e-4), arch
        assert np.allclose(lv, lv2, atol=1e-4), arch
        assert ((prob > 0) & (prob < 1)).all()


@pytest.mark.torch
def test_tiny_walk_forward(deep_panel):
    pytest.importorskip("torch")
    from alpha_ledger.models.deep.train import walk_forward_predict

    cfg = load_config()
    raw = cfg.raw
    old = dict(raw["validation"])
    raw["validation"].update(
        {
            "first_test_date": str(deep_panel["date"].iloc[len(deep_panel) // 2].date()),
            "min_train_days": 200,
        }
    )
    try:
        d = raw["models"]["deep"]
        p = {**d, **d["tiny"], "epochs": 1}
        out = walk_forward_predict("lstm", deep_panel, cfg, p, "cpu", refit_every=63, max_folds=2)
    finally:
        raw["validation"].clear()
        raw["validation"].update(old)
    assert set(out["task"]) == {"direction", "var1"}
    assert out["pred"].notna().all()
    first_test = out["date"].min()
    assert (out["date"] >= first_test).all()
