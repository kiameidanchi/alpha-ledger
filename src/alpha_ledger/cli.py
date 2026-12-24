"""Command line entry point: ``alpha-ledger <command>``."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path


def _cmd_download(args: argparse.Namespace) -> None:
    from alpha_ledger.data.download import download_all

    download_all(end=args.end)


def _cmd_snapshot(args: argparse.Namespace) -> None:
    from alpha_ledger.config import load_config
    from alpha_ledger.data import store

    cfg = load_config()
    path = store.make_snapshot(
        store.cache_dir(cfg), cfg.path(cfg["data"]["snapshot_dir"]), label=args.label
    )
    print(path)


def _cmd_sample(args: argparse.Namespace) -> None:
    from alpha_ledger.data.download import build_sample

    print(build_sample(Path(args.source)))


def _cmd_backtest(args: argparse.Namespace) -> None:
    from alpha_ledger.report.run_backtest import run

    tasks = args.tasks.split(",") if args.tasks else None
    s = run(source=args.data, end=args.end, max_folds=args.max_folds, tasks=tasks)
    print(f"backtest {s['run_id']}: {s['first_test']}..{s['last_test']}, {s['n_folds']} folds")
    for task, metric in (("direction", "logloss"), ("var1", "qlike"), ("var5", "qlike")):
        rows = sorted((r for r in s["tasks"].get(task, []) if r[metric]), key=lambda r: r[metric])
        if rows:
            best = ", ".join(f"{r['model']} {r[metric]:.3f}" for r in rows[:4])
            print(f"  {task:<9} {metric} (lower is better): {best}")
    print(f"every score: {s['written_to']}")


def _cmd_stress(args: argparse.Namespace) -> None:
    import json

    from alpha_ledger.validation.stress import run

    print(json.dumps(run(source=args.data), indent=2))


def _cmd_outputs(args: argparse.Namespace) -> None:
    import pandas as pd

    from alpha_ledger.config import load_config
    from alpha_ledger.data.store import load_dataset
    from alpha_ledger.report import backtest_outputs

    cfg = load_config()
    prices, _, _ = load_dataset(args.data, cfg)
    preds = pd.read_parquet(cfg.path("artifacts/backtest/predictions.parquet"))
    backtest_outputs.write(preds, prices, cfg)


def _load(args, cfg):
    if args.data == "download":
        from alpha_ledger.data.download import download_all

        return download_all(cfg)
    from alpha_ledger.data.store import load_dataset

    prices, macro, _ = load_dataset(args.data, cfg)
    return prices, macro


def _cmd_fit_ensemble(args: argparse.Namespace) -> None:
    import joblib
    import pandas as pd

    from alpha_ledger.config import load_config
    from alpha_ledger.ledger.live import fit_ensembles
    from alpha_ledger.validation.backtest import prepare_panel

    cfg = load_config()
    panel = prepare_panel(*_load(args, cfg), cfg)
    art = cfg.path("artifacts/backtest")
    oos = pd.read_parquet(art / "predictions.parquet")
    reg = pd.read_parquet(art / "regime.parquet")["regime_high"]
    ens = fit_ensembles(panel, oos, reg)
    out = cfg.path("models/ensemble/ensemble-v1.joblib")
    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(ens, out, compress=3)
    print(out, {t: e.weights() for t, e in ens.items()})


def _cmd_refit(args: argparse.Namespace) -> None:
    import joblib

    from alpha_ledger.config import load_config
    from alpha_ledger.ledger.live import fit_bundle, save_bundle
    from alpha_ledger.validation.backtest import prepare_panel

    cfg = load_config()
    panel = prepare_panel(*_load(args, cfg), cfg)
    ens = joblib.load(cfg.path("models/ensemble/ensemble-v1.joblib"))
    print(save_bundle(fit_bundle(panel, cfg, ens), cfg.path("models/live")))


def _cmd_promote(args: argparse.Namespace) -> None:
    import json

    from alpha_ledger.config import load_config
    from alpha_ledger.ledger.versions import promote

    cfg = load_config()
    summary = json.loads(cfg.path("results/backtest/summary.json").read_text(encoding="utf-8"))
    for e in promote(cfg.path(cfg["ledger"]["versions_file"]), summary, args.since):
        print(f"{e['status']:>8}  {e['task']:<9} {e['model']} v{e['version']}")


def _cmd_daily(args: argparse.Namespace) -> None:
    from alpha_ledger.ledger.daily import MissingDataError, run_daily

    try:
        out = run_daily(
            source=args.data, skip_news=args.skip_news, publish_outputs=not args.no_publish
        )
    except MissingDataError as e:
        print(e)
        raise SystemExit(75) from None  # "temporary failure": the workflow tries again later
    print(out)


def _cmd_news(args: argparse.Namespace) -> None:
    from datetime import UTC, datetime

    from alpha_ledger.config import load_config
    from alpha_ledger.ledger.daily import collect_news, latest_closed_session

    now = datetime.now(UTC)
    print(collect_news(load_config(), latest_closed_session(now), now), "news rows")


def _cmd_publish(args: argparse.Namespace) -> None:
    from alpha_ledger.data.store import load_dataset
    from alpha_ledger.report.live_report import publish

    prices, _, _ = load_dataset(args.data)
    publish(prices=prices)


def _cmd_verify(args: argparse.Namespace) -> None:
    from alpha_ledger.config import load_config
    from alpha_ledger.ledger import store

    cfg = load_config()
    bad = False
    for f in sorted(cfg.path(cfg["ledger"]["dir"]).glob("*.csv")):
        ok, msg = store.verify(f)
        print(f"{'ok ' if ok else 'BAD'} {f.name}: {msg}")
        bad |= not ok
    if bad:
        raise SystemExit(1)


def _cmd_forecast_due(args: argparse.Namespace) -> None:
    from datetime import UTC, datetime

    from alpha_ledger.config import load_config
    from alpha_ledger.ledger.daily import forecast_due

    due = forecast_due(load_config(), datetime.now(UTC))
    print("the next session still needs a forecast" if due else "nothing to do")
    if not due:
        raise SystemExit(1)


def _cmd_train_deep(args: argparse.Namespace) -> None:
    from alpha_ledger.config import load_config
    from alpha_ledger.models.deep.train import train_all
    from alpha_ledger.validation.backtest import prepare_panel

    cfg = load_config()
    panel = prepare_panel(*_load(args, cfg), cfg)
    archs = tuple(args.arch.split(",")) if args.arch != "all" else ("lstm", "tcn", "transformer")
    print(
        train_all(
            panel, cfg, device=args.device, tiny=args.tiny, archs=archs, max_folds=args.max_folds
        )
    )


def _cmd_trades_build(args: argparse.Namespace) -> None:
    import pandas as pd

    from alpha_ledger.config import load_config
    from alpha_ledger.report.trades_site import build

    cfg = load_config()
    prices, _ = _load(args, cfg)
    bt = cfg.path("results/backtest/ensemble_predictions.parquet")
    preds = pd.read_parquet(bt) if bt.exists() else None
    print(build(prices, cfg, preds))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="alpha-ledger")
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("version", help="print the package version")

    p = sub.add_parser("download", help="download prices and macro data into the cache")
    p.add_argument("--end", default=None, help="last date (exclusive), default today")
    p.set_defaults(func=_cmd_download)

    p = sub.add_parser("snapshot", help="freeze the cache into a dated snapshot")
    p.add_argument("--label", default=None, help="snapshot name, default today's UTC date")
    p.set_defaults(func=_cmd_snapshot)

    p = sub.add_parser("sample", help="rebuild the small offline test sample")
    p.add_argument("--source", required=True, help="snapshot or cache folder to cut from")
    p.set_defaults(func=_cmd_sample)

    p = sub.add_parser("backtest", help="run the full walk-forward backtest")
    p.add_argument("--data", default="auto", help="'auto', 'sample', 'cache' or a snapshot label")
    p.add_argument("--end", default=None, help="last test date")
    p.add_argument("--max-folds", type=int, default=None, help="stop early (smoke tests)")
    p.add_argument("--tasks", default=None, help="only run these tasks, e.g. 'relative'")
    p.set_defaults(func=_cmd_backtest)

    p = sub.add_parser("stress", help="a tougher rival, trading costs and how long to wait")
    p.add_argument("--data", default="auto")
    p.set_defaults(func=_cmd_stress)

    p = sub.add_parser("outputs", help="portfolio, charts and dashboard history from a backtest")
    p.add_argument("--data", default="auto")
    p.set_defaults(func=_cmd_outputs)

    p = sub.add_parser("fit-ensemble", help="fit the ensemble on backtest predictions")
    p.add_argument("--data", default="auto")
    p.set_defaults(func=_cmd_fit_ensemble)

    p = sub.add_parser("refit", help="fit the live model bundle on all labelled data")
    p.add_argument("--data", default="auto", help="'download', 'auto' or a snapshot label")
    p.set_defaults(func=_cmd_refit)

    p = sub.add_parser("promote", help="register new model versions using the backtest gate")
    p.add_argument("--since", required=True, help="first live session (YYYY-MM-DD)")
    p.set_defaults(func=_cmd_promote)

    p = sub.add_parser("daily", help="score, predict, publish (the scheduled job)")
    p.add_argument("--data", default="download")
    p.add_argument("--skip-news", action="store_true")
    p.add_argument("--no-publish", action="store_true", help="skip README and dashboard updates")
    p.set_defaults(func=_cmd_daily)

    p = sub.add_parser("news", help="collect today's headline sentiment (live only)")
    p.set_defaults(func=_cmd_news)

    p = sub.add_parser("publish", help="rebuild README scoreboard, charts and dashboard data")
    p.add_argument("--data", default="auto")
    p.set_defaults(func=_cmd_publish)

    p = sub.add_parser("train-deep", help="train LSTM, TCN and transformer (GPU machine)")
    p.add_argument("--device", default="cuda", help="cuda or cpu")
    p.add_argument("--arch", default="all", help="all, or a comma list of lstm,tcn,transformer")
    p.add_argument("--tiny", action="store_true", help="tiny settings for a quick CPU check")
    p.add_argument("--max-folds", type=int, default=None)
    p.add_argument("--data", default="auto")
    p.set_defaults(func=_cmd_train_deep)

    p = sub.add_parser("trades-build", help="build the kiameidanchi.com/trades site")
    p.add_argument("--data", default="cache", help="'cache', 'download', 'auto' or a snapshot")
    p.set_defaults(func=_cmd_trades_build)

    p = sub.add_parser("forecast-due", help="exit 0 if the next session still has no forecast")
    p.set_defaults(func=_cmd_forecast_due)

    p = sub.add_parser("verify-ledger", help="check every ledger file's hash chain")
    p.set_defaults(func=_cmd_verify)

    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    if args.command == "version":
        from alpha_ledger import __version__

        print(__version__)
        return 0
    args.func(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
