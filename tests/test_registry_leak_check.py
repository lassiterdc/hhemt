"""The adapter-registry leak check of ``tests/conftest.py``, driven through a child pytest session.

The check is a hook of the suite's own conftest, so it is exercised where it acts: a child session loads
``tests.conftest`` as a plugin and runs one planted file from a temporary root. No solver is compiled or started.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.contract("adapter-registry-leak")

REPO = Path(__file__).resolve().parents[1]

_LEAKS_ON_IMPORT = """
from tests.adapter_double import registered_double  # noqa: F401


def test_never_runs():
    pass
"""

# The suite's autouse two-pass fixture reads the test file's path relative to the repository, which a planted file
# outside it has none of, so the planted file replaces it.
_LEAKS_IN_A_BODY = """
import pytest


@pytest.fixture(autouse=True)
def _two_pass_fallback_on_for_listed_files():
    yield


def test_before():
    pass


def test_leaks():
    from tests.adapter_double import registered_double  # noqa: F401


def test_after():
    pass
"""


def _child_session(root: Path, source: str) -> subprocess.CompletedProcess[str]:
    (root / "pytest.ini").write_text("[pytest]\n")
    (root / "test_planted.py").write_text(source)
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(REPO / "src"), str(REPO)])}
    env.pop("HHEMT_TEST_ADAPTER_MODULES", None)
    command = [sys.executable, "-m", "pytest", "-p", "tests.conftest", "-p", "no:cacheprovider", "-rE"]
    command += ["--rootdir", str(root), "-c", str(root / "pytest.ini"), str(root / "test_planted.py")]
    return subprocess.run(command, cwd=REPO, env=env, capture_output=True, text=True, timeout=300, check=False)


def test_a_key_registered_on_import_stops_the_session_and_is_named(tmp_path):
    result = _child_session(tmp_path, _LEAKS_ON_IMPORT)

    assert result.returncode == pytest.ExitCode.USAGE_ERROR, result.stdout + result.stderr
    assert "['double']" in result.stderr, result.stderr
    assert "passed" not in result.stdout, result.stdout


def test_a_key_left_by_a_test_body_errors_that_test_and_no_later_one(tmp_path):
    result = _child_session(tmp_path, _LEAKS_IN_A_BODY)

    assert result.returncode == pytest.ExitCode.TESTS_FAILED, result.stdout + result.stderr
    assert "3 passed, 1 error" in result.stdout, result.stdout
    errors = [line for line in result.stdout.splitlines() if line.startswith("ERROR ")]
    assert len(errors) == 1 and "test_planted.py::test_leaks" in errors[0], result.stdout
    assert "left adapter key(s) ['double']" in result.stdout, result.stdout
