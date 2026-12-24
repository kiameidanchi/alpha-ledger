"""The outside time stamp has to notice a changed row, a wrong file and a late forecast."""

from __future__ import annotations

import base64
import hashlib
import json
import sys
from datetime import UTC, datetime

import pytest

from alpha_ledger.config import ROOT

sys.path.insert(0, str(ROOT / "scripts"))
from check_time import check

HEAD = "made_at_utc,as_of,target_date,ticker\n"
OLD = "x,2026-12-22,2026-12-23,SPY\n"
NEW = "x,2026-12-23,2026-12-24,SPY\nx,2026-12-23,2026-12-24,AAPL\n"
LATER = "x,2026-12-24,2026-12-28,SPY\n"


def stamp(root, stamped: str, when: str, name: str = "ledger/predictions.csv"):
    (root / "ledger/proofs").mkdir(parents=True)
    subject = [{"name": name, "digest": {"sha256": hashlib.sha256(stamped.encode()).hexdigest()}}]
    seconds = int(datetime.fromisoformat(when).replace(tzinfo=UTC).timestamp())
    payload = base64.b64encode(json.dumps({"subject": subject}).encode()).decode()
    bundle = {
        "dsseEnvelope": {"payload": payload},
        "verificationMaterial": {"tlogEntries": [{"integratedTime": str(seconds)}]},
    }
    (root / "ledger/proofs/2026-12-23.json").write_text(json.dumps(bundle))
    return root


def test_a_good_stamp_survives_later_rows(tmp_path):
    root = stamp(tmp_path, HEAD + OLD + NEW, "2026-12-23T23:30")
    (root / "ledger/predictions.csv").write_text(HEAD + OLD + NEW + LATER)
    assert "2026-12-24: stamped 2026-12-23 23:30 UTC, 15.0 hours before the open" in check(
        "2026-12-23", root, signature=False
    )


@pytest.mark.parametrize(
    "now",
    [HEAD + OLD.replace("SPY", "TSLA") + NEW, HEAD + NEW, HEAD + OLD + NEW.replace("AAPL", "MSFT")],
)
def test_any_change_to_the_past_is_noticed(tmp_path, now):
    root = stamp(tmp_path, HEAD + OLD + NEW, "2026-12-23T23:30")
    (root / "ledger/predictions.csv").write_text(now)
    with pytest.raises(ValueError, match="not the file that was stamped"):
        check("2026-12-23", root, signature=False)


@pytest.mark.parametrize(
    ("when", "late"), [("2026-12-24T14:29", False), ("2026-12-24T14:30", True)]
)
def test_a_stamp_after_the_bell_is_refused(tmp_path, when, late):
    root = stamp(tmp_path, HEAD + OLD + NEW, when)
    (root / "ledger/predictions.csv").write_text(HEAD + OLD + NEW)
    if late:
        with pytest.raises(ValueError, match="after the market had opened"):
            check("2026-12-23", root, signature=False)
    else:
        assert "0.0 hours before" in check("2026-12-23", root, signature=False)


def test_a_stamp_on_something_else_is_refused(tmp_path):
    root = stamp(tmp_path, "MIT", "2026-12-23T23:30", name="LICENSE")
    (root / "ledger/predictions.csv").write_text(HEAD + OLD + NEW)
    with pytest.raises(ValueError, match="isn't about the forecasts"):
        check("2026-12-23", root, signature=False)
