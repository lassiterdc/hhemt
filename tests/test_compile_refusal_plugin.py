"""An ordinary D-style pytest session refuses compilation without a venue token.

The child reads this checkout's sink declarations, not a duplicate sink list. Both
process-launch APIs are tripwired before the attempted compile, so even a broken
refusal cannot start a compiler or a solver. The expected failure must come from
the plugin, not from the product venue guard or the safety tripwire.
"""

import json
import tomllib
from pathlib import Path

import pytest

pytest_plugins = ["pytester"]
pytestmark = pytest.mark.contract("compile-sink-refusal")

_REPO = Path(__file__).resolve().parents[1]
_SINK = "hhemt.system:TRITONSWMM_system.compile_TRITON_SWMM"
_FAST_SELECTION = "not slow and not compile_tier and not requires_snakemake_subprocess"


def test_d_style_session_refuses_compile_without_a_token(pytester, monkeypatch):
    """The actual configured refusal fails a selected test and launches nothing."""
    admission = tomllib.loads((_REPO / "pyproject.toml").read_text(encoding="utf-8"))["tool"]["pytest-admission"]
    assert _SINK in admission["sinks"]
    monkeypatch.delenv(admission["relax"]["env"], raising=False)
    monkeypatch.delenv("PYTEST_ADDOPTS", raising=False)
    monkeypatch.setenv("PYTEST_DISABLE_PLUGIN_AUTOLOAD", "1")
    pytester.makepyprojecttoml(
        "[tool.pytest-admission]\n"
        f"sinks = {json.dumps(admission['sinks'])}\n"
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
    pytester.makepyfile(
        test_attempt="""
import subprocess
from pathlib import Path

import pytest

from hhemt.system import TRITONSWMM_system


@pytest.mark.contract("compile-sink-refusal")
def test_compile_attempt(monkeypatch):
    def forbidden_launch(*args, **kwargs):
        Path("launch-attempted").touch()
        pytest.fail("process launch reached the safety tripwire")

    monkeypatch.setattr(subprocess, "Popen", forbidden_launch)
    monkeypatch.setattr(subprocess, "run", forbidden_launch)
    TRITONSWMM_system.compile_TRITON_SWMM(object(), backends=["cpu"], verbose=False)
"""
    )
    result = pytester.runpytest_subprocess(
        "-p", "pytest_admission.plugin", "-p", "no:cacheprovider", "-m", _FAST_SELECTION, "-q"
    )
    assert result.ret == pytest.ExitCode.TESTS_FAILED
    result.assert_outcomes(failed=1)
    assert f"pytest-admission: refused sink {_SINK}" in result.stdout.str()
    assert not (pytester.path / "launch-attempted").exists()
