"""The two-job selection: the local selection and `pytest tests` together select every collected node (DR-8).

`tests/jobs.yml` is the one source: job `local` holds the fast and isolated commands, and job `cluster` is
`pytest tests`. pyproject.toml maps both jobs to that file, so selection admission reads one file. These tests hold
that the two jobs are declared with those sources, the committed record lists no gap, both local commands exclude
the `cluster_only` marker in their one `-m` expression, the collection marker matches the cluster list's exact nodes,
and the plugin's jobs report selects every node and names the cluster list under `cluster`.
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

pytestmark = pytest.mark.contract("selection-job-coverage")

REPO_ROOT = Path(__file__).resolve().parent.parent
_PYPROJECT = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
_ADMISSION = _PYPROJECT["tool"]["pytest-admission"]
_JOB_NAMES = [job["name"] for job in _ADMISSION["jobs"]]
_CLUSTER_IDS = [
    row["id"]
    for row in tomllib.loads((REPO_ROOT / "tests" / "cluster_only_nodes.toml").read_text(encoding="utf-8"))["node"]
]


def test_two_jobs_are_declared_and_each_reads_its_job_of_the_jobs_file():
    assert _JOB_NAMES == ["local", "cluster"], _JOB_NAMES
    (local,) = [job for job in _ADMISSION["jobs"] if job["name"] == "local"]
    (cluster,) = [job for job in _ADMISSION["jobs"] if job["name"] == "cluster"]
    assert local["sources"] == [{"workflow": "tests/jobs.yml", "job": "local"}]
    assert cluster["sources"] == [{"workflow": "tests/jobs.yml", "job": "cluster"}]
    assert any(row["path"] == "tests/cluster_only_nodes.toml" for row in _ADMISSION["hand_kept_lists"])


def test_the_committed_admission_record_lists_no_gap():
    record = json.loads((REPO_ROOT / _ADMISSION["record"]).read_text(encoding="utf-8"))
    assert record["gaps"] == []


def _job_run_lines(job: str) -> list[str]:
    """Each pytest or launcher command of the `local` job in tests/jobs.yml, its folded lines joined."""
    document = yaml.safe_load((REPO_ROOT / "tests" / "jobs.yml").read_text(encoding="utf-8"))
    commands = []
    for step in document["jobs"][job].get("steps", []):
        for command in step.get("run", "").replace("\\\n", " ").splitlines():
            if re.search(r"\bpytest tests\b|run_isolated_nodes\.py -- tests\b", command):
                commands.append(command)
    return commands


def test_each_bulk_invocation_of_the_local_job_excludes_the_cluster_marker_in_its_one_expression():
    commands = _job_run_lines("local")
    assert len(commands) == 2, commands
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


def test_the_plugin_reports_the_cluster_list_under_cluster_and_every_node_selected():
    """The plugin's own `jobs` report names every collected node, with the cluster list only under `cluster`."""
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
