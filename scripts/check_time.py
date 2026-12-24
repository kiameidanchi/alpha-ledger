"""Check when a forecast was made without trusting this repository's own dates.

    python3 scripts/check_time.py 2026-12-24    the forecast made after that day's close
    python3 scripts/check_time.py               every forecast with a stamp

Each night the forecast files are stamped through Sigstore, a public log that
nobody can edit afterwards, and the stamp is kept in ledger/proofs. This script
rebuilds the files as they were that night (rows are only ever added), compares
their fingerprints with the stamped ones, and puts the outside time next to the
opening bell. With GitHub's command line tool (gh) it also checks the signature.
"""

from __future__ import annotations

import base64
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
REPO = "kiameidanchi/alpha-ledger"


def as_it_was(path: Path, day: str) -> bytes:
    """The file as it stood when the forecast made after ``day`` was saved."""
    lines = path.read_bytes().splitlines(keepends=True)
    of_day = [i for i, line in enumerate(lines) if line.split(b",", 2)[1:2] == [day.encode()]]
    if not of_day:
        raise ValueError(f"{path.name} has no forecast made after {day}")
    return b"".join(lines[: of_day[-1] + 1])


def check(day: str, root: Path = ROOT, signature: bool = True) -> str:
    proof = root / "ledger" / "proofs" / f"{day}.json"
    bundle = json.loads(proof.read_text(encoding="utf-8"))
    statement = json.loads(base64.b64decode(bundle["dsseEnvelope"]["payload"]))
    stamped = {s["name"]: s["digest"]["sha256"] for s in statement["subject"]}
    if "ledger/predictions.csv" not in stamped:
        raise ValueError("the stamp isn't about the forecasts")
    files = {name: as_it_was(root / name, day) for name in stamped}
    for name, content in files.items():
        if hashlib.sha256(content).hexdigest() != stamped[name]:
            raise ValueError(f"{name} is not the file that was stamped")
    seconds = min(int(e["integratedTime"]) for e in bundle["verificationMaterial"]["tlogEntries"])
    made = datetime.fromtimestamp(seconds, UTC)
    target = files["ledger/predictions.csv"].splitlines()[-1].split(b",")[2].decode()
    bell = datetime.fromisoformat(f"{target}T09:30").replace(tzinfo=ZoneInfo("America/New_York"))
    if made >= bell:
        raise ValueError(f"stamped {made:%Y-%m-%d %H:%M} UTC, after the market had opened")
    if signature:
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "predictions.csv"
            file.write_bytes(files["ledger/predictions.csv"])
            workflow = f"{REPO}/.github/workflows/daily.yml"
            subprocess.run(
                [
                    *["gh", "attestation", "verify", "--bundle"],
                    proof,
                    "--repo",
                    REPO,
                    "--signer-workflow",
                    workflow,
                    file,
                ],
                check=True,
                stdout=subprocess.DEVNULL,
            )
    hours = (bell - made).total_seconds() / 3600
    seal = "signature checked" if signature else "signature not checked, that needs gh"
    return (
        f"{target}: stamped {made:%Y-%m-%d %H:%M} UTC, {hours:.1f} hours before the open ({seal})"
    )


def main() -> int:
    days = sys.argv[1:] or sorted(p.stem for p in (ROOT / "ledger" / "proofs").glob("*.json"))
    failed = 0
    for day in days:
        try:
            print("ok ", check(day, signature=shutil.which("gh") is not None))
        except (ValueError, OSError, subprocess.CalledProcessError) as e:
            failed += 1
            print("BAD", day, e)
    print(f"{len(days) - failed} of {len(days)} stamps are good")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
