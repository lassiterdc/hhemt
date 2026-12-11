"""Review probes for chunk 1c.2 (DR-8): the gap-node step, the solver-remainder fates, and the `cluster_only` marker."""

from __future__ import annotations

import re
import subprocess
import sys
import tomllib
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parent.parent
FATES = tomllib.loads((REPO / "tests" / "selection_gap_fates.toml").read_text(encoding="utf-8"))["gap"]
CLUSTER_IDS = {
    row["id"] for row in tomllib.loads((REPO / "tests" / "cluster_only_nodes.toml").read_text(encoding="utf-8"))["node"]
}


def _step_node_ids(workflow: str, job: str, step_name_prefix: str) -> list[str]:
    document = yaml.safe_load((REPO / ".github" / "workflows" / workflow).read_text(encoding="utf-8"))
    (step,) = [s for s in document["jobs"][job]["steps"] if s.get("name", "").startswith(step_name_prefix)]
    return re.findall(r"(tests/[^\s'\"]+::[^\s'\"]+)", step["run"].replace("\\\n", " "))


def _listed(node: str, ids: set[str]) -> bool:
    cuts = [i for i in range(len(node)) if node[i] == "[" or node.startswith("::", i)]
    return node in ids or any(node[:i] in ids for i in cuts)


def test_the_gap_node_step_names_exactly_the_rows_fated_to_the_default_job():
    named = _step_node_ids("test.yml", "isolated-nodes", "Run the gap nodes")
    fated = [row["node"] for row in FATES if row["fate"] == "D"]
    assert sorted(named) == sorted(fated)
    assert not CLUSTER_IDS.intersection(named)


def test_every_solver_remainder_row_is_reached_by_the_literal_list_or_its_parent_selector():
    named = set(_step_node_ids("solver-remainder.yml", "solver-remainder", "Run the literal solver remainder"))
    for row in (r for r in FATES if r["fate"] == "solver-remainder"):
        assert _listed(row["node"], named), row["node"]


def test_the_cluster_only_marker_selects_exactly_the_cluster_list_at_collection():
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "tests",
            "--collect-only",
            "-q",
            "-m",
            "cluster_only",
            "-p",
            "no:cacheprovider",
        ],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=False,
    )
    selected = {line for line in result.stdout.splitlines() if re.match(r"^tests/\S+::", line)}
    assert selected, result.stdout[-500:] + result.stderr[-500:]
    assert all(_listed(n, CLUSTER_IDS) for n in selected)
    assert CLUSTER_IDS <= {re.split(r"\[", n)[0] for n in selected} | selected


def test_a_fate_ground_that_names_a_job_of_test_yml_names_one_that_exists():
    jobs = yaml.safe_load((REPO / ".github" / "workflows" / "test.yml").read_text(encoding="utf-8"))["jobs"]
    for row in FATES:
        for name in re.findall(r"the `([\w-]+)` job of test\.yml", row["ground"]):
            assert name in jobs, f"{row['node']}: ground names job `{name}`; test.yml has {sorted(jobs)}"
