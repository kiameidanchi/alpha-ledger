"""What the jobs with write access will and won't commit (scripts/accept.py)."""

from __future__ import annotations

import subprocess
import sys

import pytest

from alpha_ledger.config import ROOT
from alpha_ledger.ledger import store

sys.path.insert(0, str(ROOT / "scripts"))
from accept import NotAllowedError, accept

PNG = b"\x89PNG\r\n\x1a\n" + b"0" * 20
README = "Kia's words\n<!-- SCOREBOARD:START -->\nold\n<!-- SCOREBOARD:END -->\nmore words\n"


@pytest.fixture
def repo(tmp_path):
    """A repository with two ledger rows, and an empty folder for a job's files."""
    root, new = tmp_path / "repo", tmp_path / "new"
    store.append(root / "ledger/predictions.csv", [{"a": 1}, {"a": 2}], ["a"])
    (root / "README.md").write_text(README)
    (new / "ledger").mkdir(parents=True)
    (new / "ledger/predictions.csv").write_text((root / "ledger/predictions.csv").read_text())
    return root, new


def put(folder, name, content):
    (folder / name).parent.mkdir(parents=True, exist_ok=True)
    (folder / name).write_bytes(content if isinstance(content, bytes) else content.encode())


def test_new_rows_are_saved(repo):
    root, new = repo
    store.append(new / "ledger/predictions.csv", [{"a": 3}], ["a"])
    assert accept("ledger", new, root) == ["ledger/predictions.csv"]
    assert [r["a"] for r in store.read(root / "ledger/predictions.csv")] == ["1", "2", "3"]


@pytest.mark.parametrize("trick", ["change", "remove", "rebuild", "break the chain"])
def test_past_rows_cannot_be_touched(repo, trick):
    root, new = repo
    f = new / "ledger/predictions.csv"
    before = (root / "ledger/predictions.csv").read_text()
    if trick == "change":
        f.write_text(before.replace("\n1,", "\n9,"))
    elif trick == "remove":
        f.write_text("\n".join(before.splitlines()[:-1]) + "\n")
    elif trick == "rebuild":  # a new file whose own hashes are all correct
        f.unlink()
        store.append(f, [{"a": 9}, {"a": 2}, {"a": 3}], ["a"])
    else:
        f.write_text(before + "3,wrong,wrong\n")
    with pytest.raises(NotAllowedError, match=r"predictions\.csv"):
        accept("ledger", new, root)
    assert (root / "ledger/predictions.csv").read_text() == before


@pytest.mark.parametrize(
    "name",
    [
        ".github/workflows/daily.yml",
        "src/alpha_ledger/cli.py",
        "ledger/model_versions.json",
        "trades/worker.js",
        "site/index.html",
        "scripts/accept.py",
        "models/live/x/manifest.json",
    ],
)
@pytest.mark.parametrize("kind", ["ledger", "report"])
def test_code_and_settings_are_refused_and_nothing_else_is_saved(repo, kind, name):
    root, new = repo
    store.append(new / "ledger/predictions.csv", [{"a": 3}], ["a"])
    put(new, name, "{}")
    with pytest.raises(NotAllowedError):
        accept(kind, new, root)
    assert len(store.read(root / "ledger/predictions.csv")) == 2
    assert not (root / name).exists()


def test_the_report_changes_only_generated_things(repo):
    root, new = repo
    (new / "ledger/predictions.csv").unlink()
    put(new, "README.md", README.replace("old", "new"))
    put(new, "site/data/live/stocks/BRK-B.json", '{"a": 1}')
    put(new, "site/trades-data/record.json", "{}")
    put(new, "site/trades-data/recent/BRK-B.json", "{}")
    put(new, "results/figures/vol-by-version-dark.png", PNG)
    assert accept("report", new, root) == [
        "README.md",
        "results/figures/vol-by-version-dark.png",
        "site/data/live/stocks/BRK-B.json",
        "site/trades-data/recent/BRK-B.json",
        "site/trades-data/record.json",
    ]
    assert "new" in (root / "README.md").read_text()


@pytest.mark.parametrize(
    ("name", "content"),
    [
        ("README.md", README.replace("Kia's words", "Buy my coin")),
        ("README.md", README + "<!-- X:START -->\nBuy my coin\n<!-- X:END -->\n"),
        ("site/data/a.json", "<script>"),
        ("results/figures/a.png", "<svg onload=alert(1)>"),
        ("results/figures/a.svg", "<svg/>"),
        ("ledger/predictions.csv", "a,prev_hash,row_hash\n"),
    ],
)
def test_the_report_cannot_slip_anything_else_in(repo, name, content):
    root, new = repo
    (new / "ledger/predictions.csv").unlink()
    put(new, name, content)
    with pytest.raises(NotAllowedError):
        accept("report", new, root)


def test_a_link_to_another_file_is_refused(repo):
    root, new = repo
    (new / "ledger/scores.csv").symlink_to("/etc/hostname")
    with pytest.raises(NotAllowedError, match="link"):
        accept("ledger", new, root)


def test_it_runs_without_any_installed_package():
    done = subprocess.run(
        [sys.executable, "-S", "-I", str(ROOT / "scripts/accept.py"), "ledger", str(ROOT)],
        capture_output=True,
        text=True,
    )
    assert (
        "Not saved" in done.stderr
    )  # the whole repository is of course refused, but the script itself ran
