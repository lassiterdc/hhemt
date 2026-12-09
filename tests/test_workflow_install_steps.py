"""AC-2.3: CI's Python graph comes from the lock, not a fresh resolution.

These tests inspect workflow data only; they never install, compile or run a solver.
The landing's real D and H runs are checked separately by RC-G.
"""

from __future__ import annotations

import copy
import re
import shlex
from pathlib import Path

import pytest
import yaml

pytestmark = pytest.mark.contract("ci-locked-install")

_REPO = Path(__file__).resolve().parents[1]
_D_WORKFLOWS = ("test.yml", "memory-budget.yml", "determinism-rerun.yml")
_INSTALL = re.compile(r"\b(?:pip(?:3)?\s+install|uv\s+sync)\b")


def _workflow(name: str) -> dict:
    return yaml.safe_load((_REPO / ".github" / "workflows" / name).read_text(encoding="utf-8"))


def _commands(step: dict) -> list[str]:
    return [
        line.strip() for line in step.get("run", "").splitlines() if line.strip() and not line.lstrip().startswith("#")
    ]


def _assert_locked_installs(job: dict, *, diagnostic: bool = False) -> int:
    steps = job.get("steps", [])
    count = 0
    for index, step in enumerate(steps):
        for command in _commands(step):
            if not _INSTALL.search(command):
                continue
            count += 1
            assert any(s.get("uses", "").startswith("astral-sh/setup-uv@") for s in steps[:index])
            assert not step.get("continue-on-error", False)
            if diagnostic and step.get("if") == "${{ inputs.constraints != '' }}":
                assert command == 'uv pip install -e ".[test,docs]" --constraint "$CONSTRAINTS"'
                assert _commands(step)[0] == "uv venv"
            else:
                assert shlex.split(command) == ["uv", "sync", "--locked", "--extra", "test", "--extra", "docs"]
                assert step.get("if") == ("${{ !inputs.constraints }}" if diagnostic else None)
    return count


@pytest.mark.parametrize("name", _D_WORKFLOWS)
def test_every_d_install_is_locked_except_the_guarded_diagnostic(name):
    """NEW CAPABILITY: a newly added job's unlocked install also fails this walk."""
    jobs = _workflow(name)["jobs"]
    assert sum(_assert_locked_installs(job, diagnostic=key == "diagnostic") for key, job in jobs.items()) > 0


def test_all_d_execution_jobs_have_a_locked_environment():
    """NEW CAPABILITY: deleting an install altogether is not lock compliance."""
    jobs = _workflow("test.yml")["jobs"]
    for key in ("shard", "build", "isolated-nodes", "admission"):
        assert _assert_locked_installs(jobs[key]) == 1, key
    assert _assert_locked_installs(jobs["diagnostic"], diagnostic=True) == 2
    assert _assert_locked_installs(_workflow("memory-budget.yml")["jobs"]["memory-budget"]) == 1
    assert _assert_locked_installs(_workflow("determinism-rerun.yml")["jobs"]["compare"]) == 1


def test_constraints_exception_is_only_reachable_with_diagnostic_inputs():
    """NEW CAPABILITY: constraints must never replace a push or PR gate install."""
    workflow = _workflow("test.yml")
    triggers = workflow.get("on", workflow.get(True))
    assert {"push", "pull_request"} <= triggers.keys()
    dispatch_inputs = triggers["workflow_dispatch"]["inputs"]
    assert dispatch_inputs["ref"]["required"] is True
    assert {"nodes", "constraints"}.isdisjoint(dispatch_inputs)
    for name in ("nodes", "constraints"):
        assert triggers["workflow_call"]["inputs"][name]["default"] == ""
    diagnostic = workflow["jobs"]["diagnostic"]
    assert diagnostic["if"] == "${{ inputs.nodes != '' }}"
    assert diagnostic["defaults"]["run"]["working-directory"] == "subject"
    assert diagnostic["env"]["CONSTRAINTS"] == "${{ inputs.constraints }}"


def test_d_timing_gate_has_actions_read_on_direct_and_reusable_runs():
    caller = _workflow("determinism-rerun.yml")
    contents_only = {"contents": "read"}
    timing_permissions = {"contents": "read", "actions": "read"}

    assert caller["permissions"] == contents_only
    assert caller["jobs"]["rerun"]["permissions"] == timing_permissions
    for sibling in ("prepare", "compare"):
        assert caller["jobs"][sibling].get("permissions", caller["permissions"]) == contents_only
    assert _workflow("test.yml")["jobs"]["build"]["permissions"] == timing_permissions


def test_d_uses_the_synced_environment_for_tests_and_launchers():
    """NEW CAPABILITY: syncing .venv but invoking a system pytest cannot pass."""
    jobs = _workflow("test.yml")["jobs"]
    for key in ("shard", "build"):
        commands = [command for step in jobs[key]["steps"] for command in _commands(step)]
        pytest_commands = [command for command in commands if re.search(r"\bpytest\s+tests\b", command)]
        assert pytest_commands
        assert all(command.startswith("uv run --no-sync pytest ") for command in pytest_commands)
    for workflow, key in (("test.yml", "isolated-nodes"), ("memory-budget.yml", "memory-budget")):
        commands = [command for step in _workflow(workflow)["jobs"][key]["steps"] for command in _commands(step)]
        launchers = [command for command in commands if "python scripts/ci/run_isolated_nodes.py" in command]
        assert launchers and all(command.startswith("uv run --no-sync python ") for command in launchers)
    admission = "\n".join(step.get("run", "") for step in jobs["admission"]["steps"])
    assert 'uv run --no-sync pytest-admission check --base "$ADMISSION_BASE"' in admission


def test_h_provisions_only_the_toolchain_and_syncs_the_active_environment():
    """NEW CAPABILITY: H cannot quietly restore the conda Python graph or --no-deps."""
    environment = yaml.safe_load((_REPO / "environment-toolchain.yaml").read_text(encoding="utf-8"))
    assert environment == {
        "name": "hhemt",
        "channels": ["conda-forge"],
        "dependencies": ["python=3.11", "cmake", "openmpi", "gxx_linux-64"],
    }
    job = _workflow("compile-tests.yml")["jobs"]["compile-synth-render-gate"]
    steps = job["steps"]
    provision = next(step for step in steps if step.get("uses", "").startswith("conda-incubator/setup-miniconda@"))
    assert provision["with"]["environment-file"] == "environment-toolchain.yaml"
    assert provision["with"]["activate-environment"] == environment["name"]
    installs = [(index, step) for index, step in enumerate(steps) if any(_INSTALL.search(c) for c in _commands(step))]
    assert len(installs) == 1
    index, install = installs[0]
    assert steps.index(provision) < index
    setup = next(step for step in steps[:index] if step.get("uses", "").startswith("astral-sh/setup-uv@"))
    commands = _commands(install)
    assert 'export UV_PROJECT_ENVIRONMENT="$CONDA_PREFIX"' in commands
    assert commands.index('export UV_PROJECT_ENVIRONMENT="$CONDA_PREFIX"') < commands.index(
        "uv sync --locked --extra test"
    )
    assert commands[-1] == "uv sync --locked --extra test"
    assert "--active" not in " ".join(commands)
    assert provision["if"] == setup["if"] == install["if"] == "steps.pass_record.outputs.cache-hit != 'true'"
    assert not install.get("continue-on-error", False)
    assert job["defaults"]["run"]["shell"] == "bash -el {0}"
    assert "--no-deps" not in "\n".join(step.get("run", "") for step in steps)


@pytest.mark.parametrize("mutation", ["unlocked", "pip", "no-setup", "conditional"])
def test_install_check_rejects_lock_bypasses(mutation):
    """NEW CAPABILITY: mutation controls prove the install oracle rejects bypasses."""
    job = copy.deepcopy(_workflow("test.yml")["jobs"]["shard"])
    install = next(step for step in job["steps"] if any(_INSTALL.search(c) for c in _commands(step)))
    if mutation == "unlocked":
        install["run"] = install["run"].replace(" --locked", "")
    elif mutation == "pip":
        install["run"] = 'pip install -e ".[test,docs]"'
    elif mutation == "conditional":
        install["if"] = "${{ inputs.constraints != '' }}"
    else:
        job["steps"] = [step for step in job["steps"] if not step.get("uses", "").startswith("astral-sh/setup-uv@")]
    with pytest.raises(AssertionError):
        _assert_locked_installs(job)
