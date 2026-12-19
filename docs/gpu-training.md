# Training the deep-learning models on a GPU

The LSTM, TCN and transformer are trained on a separate machine with an NVIDIA
GPU (an RTX 5080 with 16 GB VRAM and 32 GB RAM). Everything else in the project
runs on a normal laptop or on GitHub Actions. Trained networks are exported to
ONNX, so the daily job only runs inference on a CPU and never needs PyTorch.

## 1. One-off setup

You need Git and [uv](https://docs.astral.sh/uv/) on the GPU machine, plus a
recent NVIDIA driver.

```powershell
git clone https://github.com/kiameidanchi/alpha-ledger
cd alpha-ledger
uv sync --extra dev
```

The RTX 50 series (Blackwell, compute capability `sm_120`) needs a PyTorch
build made with CUDA 12.8 or newer. Every official release since PyTorch 2.7
has one. Install it from PyTorch's own index, not from PyPI:

```powershell
uv pip install torch onnx onnxscript --index-url https://download.pytorch.org/whl/cu128 --extra-index-url https://pypi.org/simple
```

Check that PyTorch can see the card and has kernels for it:

```powershell
uv run python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0), 'sm_120' in torch.cuda.get_arch_list())"
```

The last value must be `True`. If it prints `False`, the installed build is too
old for the card: run the install command again and check that the version
ends in `+cu128` (or a later CUDA version).

## 2. Data

Copy the frozen data snapshot into the repo so the networks see exactly the
data the rest of the backtest used:

```
data/snapshots/2026-12-19/prices.parquet
data/snapshots/2026-12-19/macro.parquet
data/snapshots/2026-12-19/manifest.json
```

They are inside `snapshot-2026-12-19.zip` (from the *Data snapshot* workflow's
artifact). `alpha-ledger` picks the newest snapshot automatically.

## 3. Train (one command)

```powershell
uv run alpha-ledger train-deep --device cuda
```

This runs, for each of the three architectures:

1. The same expanding, purged walk-forward schedule as the backtest, refitting
   once a year (`models.deep.refit_every` in `config/config.yaml`). Each fit
   uses early stopping on the last 15% of its own training window, with a
   purge gap, so no test data ever chooses an epoch.
2. A final fit on all labelled data, exported to
   `models/deep/<arch>-v1.onnx` with its normalisation statistics in
   `models/deep/<arch>-v1.json`.

Out-of-sample predictions go to `artifacts/deep/predictions.parquet`. A quick
check before the full run (two folds, tiny networks, a minute or two):

```powershell
uv run alpha-ledger train-deep --device cuda --tiny --max-folds 2
```

Expect the full run to take a few hours. If the GPU runs out of memory, lower
`models.deep.batch_size` in the config.

## 4. Bring the results back

Commit the exported models (they are small) and keep the predictions file:

```powershell
git add models/deep/*.onnx models/deep/*.json
git commit -m "Add trained sequence models v1"
git push
```

Copy `artifacts/deep/predictions.parquet` to the laptop. Back there, rerun
the backtest with the deep models included. That registers them through the
same gate as every other model: they go live only if they beat their baselines
out of sample.

## Reproducibility

Seeds are fixed (`project.seed`), but GPU kernels are not bit-for-bit
deterministic, so reruns can differ in the last decimals. The exported ONNX
files are what the live ledger uses, and their hashes are recorded.
