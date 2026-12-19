"""Append-only, hash-chained CSV ledgers.

Every row carries ``prev_hash`` (the previous row's hash) and ``row_hash``
(sha256 of prev_hash plus the row's content). Editing or deleting any past row
breaks every hash after it, so ``verify`` catches tampering even without git.
Git adds the second guarantee: the commit that adds a prediction is timestamped
before the market opens, and tests/test_ledger.py checks that every committed
version of a ledger file is a prefix of the next one.
"""

from __future__ import annotations

import csv
import hashlib
import io
from pathlib import Path

GENESIS = "0" * 64


def _canonical(row: dict, columns: list[str]) -> str:
    buf = io.StringIO()
    csv.writer(buf, lineterminator="\n").writerow([row.get(c, "") for c in columns])
    return buf.getvalue()


def row_hash(prev: str, row: dict, columns: list[str]) -> str:
    return hashlib.sha256((prev + _canonical(row, columns)).encode("utf-8")).hexdigest()


def read(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def last_hash(path: Path) -> str:
    rows = read(path)
    return rows[-1]["row_hash"] if rows else GENESIS


def append(path: Path, rows: list[dict], columns: list[str]) -> int:
    """Append rows (dicts with ``columns``); hashes are added here."""
    if not rows:
        return 0
    path.parent.mkdir(parents=True, exist_ok=True)
    full = [*columns, "prev_hash", "row_hash"]
    new_file = not path.exists() or path.stat().st_size == 0
    if not new_file:
        with open(path, encoding="utf-8", newline="") as f:
            header = next(csv.reader(f))
        if header != full:
            raise ValueError(f"{path} has columns {header}, expected {full}")
    prev = last_hash(path)
    with open(path, "a", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        if new_file:
            w.writerow(full)
        for r in rows:
            clean = {c: _fmt(r.get(c, "")) for c in columns}
            h = row_hash(prev, clean, columns)
            w.writerow([clean[c] for c in columns] + [prev, h])
            prev = h
    return len(rows)


def _fmt(v) -> str:
    if isinstance(v, float):
        return f"{v:.10g}"
    return "" if v is None else str(v)


def verify(path: Path) -> tuple[bool, str]:
    rows = read(path)
    if not rows:
        return True, "empty"
    columns = [c for c in rows[0] if c not in ("prev_hash", "row_hash")]
    prev = GENESIS
    for i, r in enumerate(rows):
        if r["prev_hash"] != prev:
            return False, f"row {i + 1}: prev_hash does not match the row before"
        if row_hash(prev, r, columns) != r["row_hash"]:
            return False, f"row {i + 1}: content does not match its hash"
        prev = r["row_hash"]
    return True, f"{len(rows)} rows ok"


def is_prefix(old_text: str, new_text: str) -> bool:
    """True if the new file only adds lines to the end of the old one."""
    return new_text.startswith(old_text)
