"""The six-job selection: every gap has a fate, and the cluster list is the `cluster` job's alone (DR-8).

The problem: pytest-admission's selection admission was in stage 1 while five jobs were declared, so a test no job
selected was tolerated if the committed admission record listed it. Declaring a sixth job, `cluster`, with the cluster
list as its source moves it to stage 2, which refuses every gap. These tests hold the three things that make that safe:
each former gap has a recorded fate that names a job which really selects it, the committed record lists no gap, and a
cluster-list node is excluded from every job that runs tests in bulk, so the `cluster` job is the only job that selects
it and a Rivanna run of the list is the only run it gets.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
_PYPROJECT = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
_ADMISSION = _PYPROJECT["tool"]["pytest-admission"]
_JOB_NAMES = [job["name"] for job in _ADMISSION["jobs"]]
_FATES = tomllib.loads((REPO_ROOT / "tests" / "selection_gap_fates.toml").read_text(encoding="utf-8"))["gap"]
_CLUSTER_IDS = [
    row["id"]
    for row in tomllib.loads((REPO_ROOT / "tests" / "cluster_only_nodes.toml").read_text(encoding="utf-8"))["node"]
]


def test_six_jobs_are_declared_and_the_sixth_selects_the_cluster_list_by_list():
    assert len(_JOB_NAMES) == 6, _JOB_NAMES
    (cluster,) = [job for job in _ADMISSION["jobs"] if job["name"] == "cluster"]
    assert cluster["sources"] == [{"list": "tests/cluster_only_nodes.toml", "field": "node.id"}]
    assert any(row["path"] == "tests/cluster_only_nodes.toml" for row in _ADMISSION["hand_kept_lists"])


def test_every_fate_row_names_a_declared_job_or_a_removal_with_its_ground():
    assert _FATES, "no fate rows"
    nodes = [row["node"] for row in _FATES]
    assert len(nodes) == len(set(nodes)), "a node has two fates"
    for row in _FATES:
        assert set(row) == {"node", "fate", "ground"}, row
        assert row["fate"] in _JOB_NAMES or row["fate"] == "removed", row
        assert row["ground"].strip(), row


def test_the_committed_admission_record_lists_no_gap():
    record = json.loads((REPO_ROOT / _ADMISSION["record"]).read_text(encoding="utf-8"))
    assert record["gaps"] == []


def _pytest_run_lines(workflow: str, job: str) -> list[str]:
    """Each pytest or launcher command of a job, its continuation lines joined."""
    document = yaml.safe_load((REPO_ROOT / ".github" / "workflows" / workflow).read_text(encoding="utf-8"))
    commands = []
    for step in document["jobs"][job].get("steps", []):
        for command in step.get("run", "").replace("\\\n", " ").splitlines():
            if re.search(r"\bpytest tests\b|run_isolated_nodes\.py -- tests\b", command):
                commands.append(command)
    return commands


@pytest.mark.parametrize("job", ["shard", "isolated-nodes", "build"])
def test_each_bulk_invocation_of_the_default_job_excludes_the_cluster_marker_in_its_one_expression(job):
    commands = _pytest_run_lines("test.yml", job)
    assert commands, job
    for command in commands:
        expressions = re.findall(r'-m\s+"([^"]*)"', command)
        assert len(expressions) == 1, f"pytest keeps only the last -m, so one expression is required: {command}"
        assert "not cluster_only" in expressions[0], command


def test_a_cluster_list_node_and_its_parametrised_items_are_matched_and_a_lookalike_is_not():
    sys.path.insert(0, str(REPO_ROOT))
    try:
        from tests.conftest import _is_cluster_listed
    finally:
        sys.path.remove(str(REPO_ROOT))
    listed = frozenset({"tests/t.py::test_a", "tests/t.py::test_p"})
    assert _is_cluster_listed("tests/t.py::test_a", listed)
    assert _is_cluster_listed("tests/t.py::test_p[x-1]", listed)
    assert not _is_cluster_listed("tests/t.py::test_ab", listed)
    assert not _is_cluster_listed("tests/t.py::test_b[test_a]", listed)


def test_the_plugin_reports_a_selecting_job_for_every_node_and_the_fated_one_for_every_row():
    """AC-C2-1 and AC-C2-2 against the plugin's own `jobs` report, in the project's interpreter."""
    pytest.importorskip("pytest_admission.cli", reason="pytest-admission is not installed in this environment")
    environment = {key: value for key, value in os.environ.items() if key != "PYTEST_ADDOPTS"}
    environment["PYTHONPATH"] = os.pathsep.join(
        [str(REPO_ROOT / "scripts" / "ci"), *([environment["PYTHONPATH"]] if environment.get("PYTHONPATH") else [])]
    )
    result = subprocess.run(
        [sys.executable, "-m", "pytest_admission.cli", "jobs", "--root", str(REPO_ROOT)],
        cwd=REPO_ROOT,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    jobs = json.loads(result.stdout)
    assert not (gaps := sorted(node for node, selecting in jobs.items() if not selecting)), gaps
    assert not (wrong := [node for node in _CLUSTER_IDS if jobs[node] != ["cluster"]]), wrong
    for row in _FATES:
        if row["fate"] == "removed":
            assert row["node"] not in jobs, row
        else:
            assert row["fate"] in jobs[row["node"]], (row, jobs[row["node"]])
