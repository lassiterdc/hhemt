"""An ordinary D-style pytest session refuses a compile launch without a venue token.

The child reads this checkout's sink and launch declarations, not a duplicate list. The plugin refuses
the launch a declared sink starts, not the sink call itself, so the plugin arm drives the compile-tool
launch helper `run_subprocess_with_tee` with a `cmake` command. A second arm calls
`compile_TRITON_SWMM`, whose product venue guard raises before any launch. Both arms put a tripwire
below `subprocess.Popen`, where the plugin's check sits, so a broken refusal still starts nothing.
The expected failure of the first arm must come from the plugin, not from the safety tripwire.
"""

import json
import tomllib
from pathlib import Path

import pytest

pytest_plugins = ["pytester"]
pytestmark = pytest.mark.contract("compile-sink-refusal")

_REPO = Path(__file__).resolve().parents[1]
_COMPILE_SINK = "hhemt.system:TRITONSWMM_system.compile_TRITON_SWMM"
_LAUNCH_SINK = "hhemt.subprocess_utils:run_subprocess_with_tee"
_FAST_SELECTION = "not slow and not compile_tier and not requires_snakemake_subprocess"

_CHILD_TESTS = """
import _posixsubprocess
import os
import subprocess
from pathlib import Path

import pytest

from hhemt.subprocess_utils import run_subprocess_with_tee
from hhemt.system import TRITONSWMM_system


@pytest.fixture(autouse=True)
def _tripwire(monkeypatch):
    def forbidden_launch(*args, **kwargs):
        Path("launch-attempted").touch()
        pytest.fail("process launch reached the safety tripwire")

    monkeypatch.setattr(_posixsubprocess, "fork_exec", forbidden_launch)
    monkeypatch.setattr(subprocess, "_fork_exec", forbidden_launch, raising=False)
    monkeypatch.setattr(os, "posix_spawn", forbidden_launch, raising=False)


@pytest.mark.contract("compile-sink-refusal")
def test_launch_attempt():
    run_subprocess_with_tee(["cmake", "-S", ".", "-B", "build"], Path("attempt.log"))


@pytest.mark.contract("compile-sink-refusal")
def test_compile_attempt():
    TRITONSWMM_system.compile_TRITON_SWMM(object(), backends=["cpu"], verbose=False)
"""


def test_d_style_session_refuses_a_compile_launch_without_a_token(pytester, monkeypatch):
    """The configured refusal fails a selected test at the launch and starts nothing."""
    admission = tomllib.loads((_REPO / "pyproject.toml").read_text(encoding="utf-8"))["tool"]["pytest-admission"]
    assert _COMPILE_SINK in admission["sinks"]
    assert _LAUNCH_SINK in admission["sinks"]
    assert "cmake" in admission["launch_executables"]
    monkeypatch.delenv(admission["relax"]["env"], raising=False)
    monkeypatch.delenv("PYTEST_ADDOPTS", raising=False)
    monkeypatch.setenv("PYTEST_DISABLE_PLUGIN_AUTOLOAD", "1")
    pytester.makepyprojecttoml(
        "[tool.pytest-admission]\n"
        f"sinks = {json.dumps(admission['sinks'])}\n"
        f"launch_executables = {json.dumps(admission['launch_executables'])}\n"
        f"launch_modules = {json.dumps(admission['launch_modules'])}\n"
        'registry = "contracts.toml"\n'
        'record = "admission_record.json"\n'
        "[tool.pytest-admission.relax]\n"
        f"env = {json.dumps(admission['relax']['env'])}\n"
        f"values = {json.dumps(admission['relax']['values'])}\n"
    )
    (pytester.path / "contracts.toml").write_text(
        (_REPO / "tests" / "contracts.toml").read_text(encoding="utf-8"), encoding="utf-8"
    )
    (pytester.path / "admission_record.json").write_text('{"unmarked_tests": 0}\n', encoding="utf-8")
    pytester.makepyfile(test_attempt=_CHILD_TESTS)
    result = pytester.runpytest_subprocess(
        "-p", "pytest_admission.plugin", "-p", "no:cacheprovider", "-m", _FAST_SELECTION, "-q"
    )
    output = result.stdout.str()
    assert result.ret == pytest.ExitCode.TESTS_FAILED
    result.assert_outcomes(failed=2)
    assert f"pytest-admission: refused launch cmake in sink {_LAUNCH_SINK}" in output
    assert "has not been declared a permitted build venue" in output
    assert "safety tripwire" not in output
    assert not (pytester.path / "launch-attempted").exists()
