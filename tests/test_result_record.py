"""The result-record plugin writes one honest record per session and reads VOID for a subject it was not asked about.

Each case runs a child pytest session over a throwaway git repository, because the record's subject is the checkout
the session ran in: the repository under test is the child's, never this one.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest_plugins = ["pytester"]

_REPO = Path(__file__).resolve().parents[1]
_GIT_ENV = {
    "GIT_AUTHOR_NAME": "t",
    "GIT_AUTHOR_EMAIL": "author-address",
    "GIT_COMMITTER_NAME": "t",
    "GIT_COMMITTER_EMAIL": "committer-address",
}
_CONFTEST = """
from tests import _result_record


def pytest_addoption(parser):
    _result_record.add_options(parser)


def pytest_configure(config):
    _result_record.register(config)
"""
_TESTS = """
import pytest


def test_passes():
    pass


@pytest.mark.slow
def test_slow_one():
    pass


def test_fails():
    assert False
"""


def _git(path: Path, *args: str) -> str:
    done = subprocess.run(
        ["git", *args], cwd=path, capture_output=True, text=True, check=True, env={**os.environ, **_GIT_ENV}
    )
    return done.stdout.strip()


def _commit(path: Path, message: str) -> str:
    _git(path, "add", "-A")
    _git(path, "commit", "-q", "--allow-empty", "-m", message)
    return _git(path, "rev-parse", "HEAD")


def _child(pytester, *, git: bool = True) -> str | None:
    """Lay down the child's tests and conftest; return the first commit's sha when `git` is true."""
    pytester.makeconftest(_CONFTEST)
    pytester.makepyfile(test_child=_TESTS)
    pytester.makeini("[pytest]\nmarkers =\n    slow: slow\n")
    if not git:
        return None
    _git(pytester.path, "init", "-q")
    return _commit(pytester.path, "first")


def _run(pytester, monkeypatch, *args: str):
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([str(_REPO), os.environ.get("PYTHONPATH", "")]))
    for name in ("HHEMT_RESULT_RECORD", "HHEMT_REQUESTED_SUBJECT"):
        monkeypatch.delenv(name, raising=False)
    result = pytester.runpytest_subprocess("-p", "no:cacheprovider", "--result-record=result_record.json", *args)
    return result, json.loads((pytester.path / "result_record.json").read_text(encoding="utf-8"))


def test_record_carries_every_section_and_the_exclusion_set_is_the_universe_minus_the_selection(pytester, monkeypatch):
    head = _child(pytester)
    result, record = _run(pytester, monkeypatch, "-m", "not slow")

    assert result.ret == 1  # test_fails
    assert {"invocation", "environment", "exclusion_set", "subject", "harness_findings", "verdict"} <= set(record)
    assert record["invocation"]["markexpr"] == "not slow"
    assert record["invocation"]["args"][-5:] == [
        "-p",
        "no:cacheprovider",
        "--result-record=result_record.json",
        "-m",
        "not slow",
    ]
    assert record["environment"]["pytest"] == pytest.__version__
    assert record["subject"]["head_sha"] == head and record["subject"]["dirty"] is False

    exclusion = record["exclusion_set"]
    assert exclusion["excluded"] == ["test_child.py::test_slow_one"]
    assert set(exclusion["selected"]) == {"test_child.py::test_passes", "test_child.py::test_fails"}
    assert exclusion["universe_count"] == len(exclusion["selected"]) + len(exclusion["excluded"])
    assert record["outcomes"] == {"test_child.py::test_fails": "failed", "test_child.py::test_passes": "passed"}


def test_a_failing_test_is_not_a_harness_finding(pytester, monkeypatch):
    _child(pytester)
    result, record = _run(pytester, monkeypatch)

    assert result.ret == 1
    assert record["verdict"] == "FAIL"
    assert record["harness_findings"] == []


def test_the_requested_subject_being_the_clean_head_is_not_void(pytester, monkeypatch):
    head = _child(pytester)
    _, record = _run(pytester, monkeypatch, "--requested-subject", head, "-k", "test_passes")

    assert record["subject"]["matches"] is True
    assert record["verdict"] == "PASS"


def test_a_requested_subject_that_is_not_head_reads_void_even_when_every_test_passed(pytester, monkeypatch):
    first = _child(pytester)
    (pytester.path / "extra.txt").write_text("later\n", encoding="utf-8")
    second = _commit(pytester.path, "second")
    assert first != second

    result, record = _run(pytester, monkeypatch, "--requested-subject", first, "-k", "test_passes")

    assert result.ret == 0
    assert record["subject"]["requested_sha"] == first and record["subject"]["head_sha"] == second
    assert record["verdict"] == "VOID"


def test_a_dirty_checkout_at_the_requested_commit_reads_void(pytester, monkeypatch):
    head = _child(pytester)
    (pytester.path / "test_child.py").write_text(_TESTS + "\n# edited after the commit\n", encoding="utf-8")

    _, record = _run(pytester, monkeypatch, "--requested-subject", head, "-k", "test_passes")

    assert record["subject"]["head_sha"] == head and record["subject"]["dirty"] is True
    assert record["verdict"] == "VOID"


def test_a_requested_subject_that_is_not_a_commit_reads_void_and_is_a_harness_finding(pytester, monkeypatch):
    _child(pytester)
    _, record = _run(pytester, monkeypatch, "--requested-subject", "no-such-ref", "-k", "test_passes")

    assert record["verdict"] == "VOID"
    assert any("no-such-ref" in finding for finding in record["harness_findings"])


def test_a_checkout_that_is_not_a_repository_is_a_harness_finding_and_not_a_test_outcome(pytester, monkeypatch):
    _child(pytester, git=False)
    result, record = _run(pytester, monkeypatch, "-k", "test_passes")

    assert result.ret == 0
    assert record["verdict"] == "PASS"
    assert record["subject"]["head_sha"] is None
    assert any("subject resolution failed" in finding for finding in record["harness_findings"])


def test_no_record_is_written_without_the_option(pytester, monkeypatch):
    _child(pytester)
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([str(_REPO), os.environ.get("PYTHONPATH", "")]))
    monkeypatch.delenv("HHEMT_RESULT_RECORD", raising=False)
    pytester.runpytest_subprocess("-p", "no:cacheprovider", "-k", "test_passes")

    assert not (pytester.path / "result_record.json").exists()
    assert not list(pytester.path.glob("*.tmp"))


def test_the_record_path_may_come_from_the_environment(pytester, monkeypatch):
    _child(pytester)
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([str(_REPO), os.environ.get("PYTHONPATH", "")]))
    monkeypatch.setenv("HHEMT_RESULT_RECORD", "from_env.json")
    pytester.runpytest_subprocess("-p", "no:cacheprovider", "-k", "test_passes")

    assert json.loads((pytester.path / "from_env.json").read_text(encoding="utf-8"))["schema"] == 1


def test_the_interpreter_running_this_test_is_the_one_recorded(pytester, monkeypatch):
    _child(pytester)
    _, record = _run(pytester, monkeypatch, "-k", "test_passes")

    assert record["environment"]["python"] == sys.version.split()[0]
