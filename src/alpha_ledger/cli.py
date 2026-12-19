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

    s = run(source=args.data, end=args.end, max_folds=args.max_folds)
    print(f"backtest {s['run_id']}: {s['first_test']}..{s['last_test']}, {s['n_folds']} folds")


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
    p.set_defaults(func=_cmd_backtest)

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
