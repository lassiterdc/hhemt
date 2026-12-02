"""Pin the diagnostic-only interface and the two checkout experiment boundary."""

from pathlib import Path

import pytest
import yaml

pytestmark = pytest.mark.contract("ci-rerun-harness")

ROOT = Path(__file__).resolve().parents[1]


def workflow(name):
    # BaseLoader preserves the YAML 1.2 Actions key `on` (SafeLoader treats it as True).
    return yaml.load((ROOT / ".github/workflows" / name).read_text(), Loader=yaml.BaseLoader)


def test_only_diagnostic_admits_named_nodes_and_fan_in_excludes_it():
    jobs = workflow("test.yml")["jobs"]
    assert "inputs.nodes != ''" in jobs["diagnostic"]["if"]
    for name, job in jobs.items():
        if name != "diagnostic":
            assert "!inputs.nodes" in job["if"], name
    assert set(jobs["build"]["needs"]) == set(jobs) - {"build", "diagnostic"}


def test_call_inputs_and_checkouts_preserve_the_subject():
    data = workflow("test.yml")
    assert set(data["on"]["workflow_call"]["inputs"]) == {"ref", "run_label", "nodes", "constraints", "alone"}
    diagnostic = data["jobs"]["diagnostic"]
    checkouts = [s["with"] for s in diagnostic["steps"] if s.get("uses", "").startswith("actions/checkout")]
    assert {c["path"] for c in checkouts} == {"harness", "subject"}
    assert "github.workflow_sha" in next(c for c in checkouts if c["path"] == "harness")["ref"]
    assert "inputs.ref" in next(c for c in checkouts if c["path"] == "subject")["ref"]
    assert diagnostic["defaults"]["run"]["working-directory"] == "subject"
    commands = "\n".join(s.get("run", "") for s in diagnostic["steps"])
    assert "../harness/scripts/ci/run_isolated_nodes.py" in commands
    assert '"-n", "auto"' in commands
    assert 'uv pip install -e ".[test,docs]" --constraint "$CONSTRAINTS"' in commands
    assert "check_constraints_fidelity.py" in commands
    assert "--no-sync" in commands
    assert '"-p", "record_effective_inputs"' in commands


def test_no_job_sets_pytest_plugins_and_every_pytest_command_names_the_plugin():
    jobs = workflow("test.yml")["jobs"]
    for name, job in jobs.items():
        assert "PYTEST_PLUGINS" not in job.get("env", {}), name
        for step in job["steps"]:
            assert "PYTEST_PLUGINS" not in step.get("env", {}), (name, step.get("name"))
    shard = "\n".join(s.get("run", "") for s in jobs["shard"]["steps"])
    assert "pytest tests -p record_effective_inputs" in shard
    isolated = "\n".join(s.get("run", "") for s in jobs["isolated-nodes"]["steps"])
    assert "run_isolated_nodes.py" in isolated
    assert jobs["isolated-nodes"]["env"]["HHEMT_EFFECTIVE_INPUTS"]
    assert jobs["isolated-nodes"]["env"]["HHEMT_COMPILE_VENUE"] == "toolchain"
    assert jobs["admission"]["env"]["PYTHONPATH"].endswith("/scripts/ci")


def test_dispatch_weekly_defaults_and_compare_even_on_failed_runs():
    data = workflow("determinism-rerun.yml")
    assert data["on"]["workflow_dispatch"]["inputs"]["runs"]["default"] == "10"
    assert data["on"]["schedule"]
    jobs = data["jobs"]
    assert jobs["rerun"]["uses"] == "./.github/workflows/test.yml"
    assert set(jobs["rerun"]["with"]) == {"ref", "run_label", "nodes", "constraints", "alone"}
    assert "always()" in jobs["compare"]["if"]
    assert jobs["rerun"]["strategy"]["fail-fast"] == "false"
    assert "needs.prepare.outputs.ref" in jobs["rerun"]["with"]["ref"]
    assert "--expected-runs" in jobs["compare"]["steps"][-1]["run"]
