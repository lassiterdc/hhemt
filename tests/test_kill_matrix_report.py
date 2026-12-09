"""The committed kill-matrix report (tests/kill_matrix_report.json) is well formed and the corpus agrees with it.

The report is produced on Rivanna scratch by pytest-admission's kill-matrix runner over mutmut mutation operators, so
these tests only read it. They do not rerun the matrix. The report's own ``scope`` field states what it covers.
"""

from __future__ import annotations

import copy
import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
REPORT = Path(__file__).with_name("kill_matrix_report.json")
DR14_NAMES = {
    "test_the_member_count_test_fails_on_a_verification_that_holds_more_than_one_span",
    "test_the_span_growth_bound_of_the_linear_work_test_fails_on_a_verification_holding_two_spans",
}
TEST_OF_TESTS_FILE = "tests/test_review_1j3_memory_budget_review.py"


def validate(report: dict) -> None:
    """Raise ValueError naming the first missing or malformed part of ``report``."""
    if report.get("schema") != 1:
        raise ValueError("schema must be 1")
    nodes = report.get("nodes")
    if not isinstance(nodes, list) or not nodes or not all(isinstance(n, str) and "::" in n for n in nodes):
        raise ValueError("nodes must be a non-empty list of node ids")
    gate = report.get("type_gate") or {}
    if not {"mutants", "refused", "refusal_share"} <= gate.keys() or not 0 <= gate["refusal_share"] <= 1:
        raise ValueError("type_gate must carry mutants, refused and a refusal_share in [0, 1]")
    if gate["refused"] > gate["mutants"]:
        raise ValueError("type_gate refuses more mutants than exist")
    differential = (report.get("od_17") or {}).get("differential")
    if not isinstance(differential, list) or not differential:
        raise ValueError("od_17.differential is missing or empty")
    for row in differential:
        for key in ("cases_removable_keeping_function", "other_tests_removable_keeping_function_whole"):
            part = row.get(key) or {}
            if not {"nodes", "size", "seconds"} <= part.keys() or part["size"] != len(part["nodes"]):
                raise ValueError(f"od_17 row {row.get('function')}: {key} needs nodes, size and seconds that agree")
    blind = (report.get("od_12") or {}).get("instrument_blind")
    if not isinstance(blind, list) or not set(blind) <= set(nodes):
        raise ValueError("od_12.instrument_blind must list measured nodes")
    kill_sets = (report.get("od_21") or {}).get("kill_sets")
    if not isinstance(kill_sets, dict) or not kill_sets or not set(kill_sets) <= set(nodes):
        raise ValueError("od_21.kill_sets must map measured memory-bound nodes to mutant lists")
    removed = (report.get("dr_14") or {}).get("removed")
    if not isinstance(removed, list):
        raise ValueError("dr_14.removed must be a list")


@pytest.fixture(scope="module")
def report() -> dict:
    return json.loads(REPORT.read_text(encoding="utf-8"))


def _collect(files: list[str]) -> set[str]:
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider", "-o", "addopts=", *files],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-2000:]
    return {line.strip() for line in proc.stdout.splitlines() if "::" in line}


def test_the_committed_report_validates(report):
    validate(report)


@pytest.mark.parametrize("damage", ["missing", "empty", "sizes_disagree"])
def test_a_report_without_a_usable_od17_differential_is_rejected(report, damage):
    """The OD-17 differential is the report's input to the parametrization decision: without it the test is red."""
    broken = copy.deepcopy(report)
    if damage == "missing":
        del broken["od_17"]["differential"]
    elif damage == "empty":
        broken["od_17"]["differential"] = []
    else:
        broken["od_17"]["differential"][0]["cases_removable_keeping_function"]["size"] += 1
    with pytest.raises(ValueError, match="od_17"):
        validate(broken)


def test_every_instrument_blind_node_still_collects(report):
    """OD-12 deletes nothing: each node whose call phase recorded no source line is still in the collection."""
    blind = report["od_12"]["instrument_blind"]
    if not blind:
        assert report["nodes"], "an empty instrument-blind list over an empty node list measures nothing"
        return
    collected = _collect(sorted({node.split("::", 1)[0] for node in blind}))
    missing = sorted(set(blind) - collected)
    assert not missing, missing


def test_the_only_nodes_gone_since_the_measurement_are_the_two_dr14_tests(report):
    """DR-14: every measured node still collects except the cases of the two named tests of tests, and those only
    when the report removed them."""
    files = sorted({node.split("::", 1)[0] for node in report["nodes"]})
    collected = _collect(files)
    gone = {node for node in report["nodes"] if node not in collected}
    removed = set(report["dr_14"]["removed"])
    assert gone == removed, (sorted(gone - removed), sorted(removed - gone))
    assert all(node.startswith(TEST_OF_TESTS_FILE + "::") for node in gone)
    assert {node.split("::", 1)[1].split("[", 1)[0] for node in gone} <= DR14_NAMES
