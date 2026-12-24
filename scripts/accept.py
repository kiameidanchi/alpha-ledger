"""Decide what the saving jobs may commit. Standard library only.

The jobs that download prices and run third-party packages can't write to the
repository. They hand their files to a second, small job, which runs this script
before it commits:

    python3 scripts/accept.py ledger NEW    only added rows, with an unbroken hash chain
    python3 scripts/accept.py report NEW    only charts, dashboard data and the generated parts of the README
    python3 scripts/accept.py models NEW    only the description of a new model bundle

NEW is a folder laid out like the repository. One file that isn't allowed stops everything.
"""

from __future__ import annotations

import json
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from alpha_ledger.ledger import store  # noqa: E402  (needs nothing but the standard library)

FORECASTS = "predictions|shadow_predictions|scores|shadow_scores|regime"
ALLOWED = {
    "ledger": rf"ledger/({FORECASTS})\.csv",
    "report": r"README\.md|ledger/news_sentiment\.csv|results/figures/[\w-]+\.png|site/(data|trades-data)/([\w.-]+/)*[\w.-]+\.json",
    "models": r"models/live/[\w.-]+/manifest\.json",
}
MAX_BYTES = 20_000_000
GENERATED = re.compile(r"(<!-- (\w[\w-]*):START -->).*?(<!-- \2:END -->)", re.S)


class NotAllowedError(Exception):
    pass


def check(kind: str, name: str, new: Path, old: Path) -> None:
    if not re.fullmatch(ALLOWED[kind], name) or ".." in name.split("/"):
        raise NotAllowedError("this job doesn't write that file")
    if new.is_symlink() or old.is_symlink():
        raise NotAllowedError("a link, not a file")
    if new.stat().st_size > MAX_BYTES:
        raise NotAllowedError(f"larger than {MAX_BYTES:,} bytes")
    if name.endswith(".csv"):
        before = old.read_text(encoding="utf-8") if old.exists() else ""
        if not store.is_prefix(before, new.read_text(encoding="utf-8")):
            raise NotAllowedError("a past row was changed or removed")
        ok, why = store.verify(new)
        if not ok:
            raise NotAllowedError(why)
    elif name.endswith(".json"):
        json.loads(new.read_text(encoding="utf-8"))
    elif name.endswith(".png"):
        if new.read_bytes()[:8] != b"\x89PNG\r\n\x1a\n":
            raise NotAllowedError("not a PNG picture")
    elif name == "README.md":
        fixed = [GENERATED.sub(r"\1\3", p.read_text(encoding="utf-8")) for p in (old, new)]
        if fixed[0] != fixed[1]:
            raise NotAllowedError("text outside the generated parts was changed")


def accept(kind: str, source: Path, root: Path = ROOT) -> list[str]:
    files = {p.relative_to(source).as_posix(): p for p in source.rglob("*") if not p.is_dir()}
    if not files:
        raise NotAllowedError(f"nothing to save in {source}")
    for name, new in files.items():  # every file is checked before the first one is copied
        try:
            check(kind, name, new, root / name)
        except (NotAllowedError, ValueError) as e:
            raise NotAllowedError(f"{name}: {e}") from None
    changed = [
        n
        for n, p in files.items()
        if not (root / n).exists() or (root / n).read_bytes() != p.read_bytes()
    ]
    for name in changed:
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(files[name], root / name)
    return sorted(changed)


if __name__ == "__main__":
    try:
        done = accept(sys.argv[1], Path(sys.argv[2]).resolve())
    except NotAllowedError as problem:
        sys.exit(f"Not saved. {problem}")
    print("\n".join(done) or "nothing new")
