"""`scripts/check_vale.py` lints with the shared rules it downloads, and never without them.

A local repository stands in for the public one, so no test needs the network or `vale`.

Input class: a repository with two commits of the shared style, an address that holds no repository, and a repository
without the style. What kills it: using an older commit, dropping the own styles from the temporary folder, leaving
the folder behind, running Vale after a failed download, or a section of `.vale.ini` that lints without `HhText` or
names a style that no run provides.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest

from tests.conftest import check_vale

ROOT = Path(__file__).resolve().parents[1]


def _git(repo: Path, *args: str) -> str:
    identity = ["-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false"]
    return subprocess.run(["git", "-C", str(repo), *identity, *args], capture_output=True, text=True, check=True).stdout


def _commit(repo: Path, rel: str, text: str) -> str:
    target = repo / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "--no-verify", "-m", rel)
    return _git(repo, "rev-parse", "HEAD").strip()


@pytest.fixture
def public(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    repo = tmp_path / "public"
    repo.mkdir()
    _git(repo, "init", "-q")
    monkeypatch.setattr(check_vale, "SHARED_RULES_URL", repo.as_uri())
    return repo


def test_settings_hold_the_newest_shared_rules_and_the_own_styles(
    public: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _commit(public, "HhText/Probe.yml", "old\n")
    newest = _commit(public, "HhText/Probe.yml", "new\n")
    with check_vale.vale_settings() as config:
        text = config.read_text(encoding="utf-8")
        styles = Path(re.search(r"(?m)^StylesPath\s*=\s*(.+)$", text).group(1))
        assert (styles / "HhText" / "Probe.yml").read_text(encoding="utf-8") == "new\n"
        own = {p.relative_to(ROOT / ".vale" / "styles") for p in (ROOT / ".vale" / "styles").rglob("*") if p.is_file()}
        assert all((styles / rel).is_file() for rel in own)
    assert newest in capsys.readouterr().out
    assert not config.parent.exists()


@pytest.mark.parametrize(("published", "message"), [(None, "could not be downloaded"), ("README.md", "holds no rules")])
def test_the_check_fails_without_the_shared_rules(
    public: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    published: str | None,
    message: str,
) -> None:
    if published is None:
        monkeypatch.setattr(check_vale, "SHARED_RULES_URL", (tmp_path / "absent").as_uri())
    else:
        _commit(public, published, "no rules\n")
    # A Vale that does not exist: starting it would raise instead of returning the status.
    monkeypatch.setattr(check_vale.shutil, "which", lambda _: str(tmp_path / "no-vale"))
    assert check_vale.main() == 1
    assert message in capsys.readouterr().err


def test_every_section_lints_with_the_shared_style_and_names_no_missing_style() -> None:
    text = (ROOT / ".vale.ini").read_text(encoding="utf-8")
    sections = re.findall(r"(?m)^\[(.+)\]\n(?:(?!\[).*\n)*?BasedOnStyles\s*=\s*(.+)$", text)
    assert len(sections) == len(re.findall(r"(?m)^\[", text))
    for name, listed in sections:
        styles = [s.strip() for s in listed.split(",")]
        assert "HhText" in styles, name
        assert [s for s in styles if s != "HhText" and not (ROOT / ".vale" / "styles" / s).is_dir()] == [], name
