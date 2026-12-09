"""Reviewer check for chunk 4b.1 (C10, DR-13, DR-14): tests/kill_matrix_report.json is internally consistent.

Reads only tests/kill_matrix_report.json (repo root = the working directory when it holds the file, else this file's
grandparent; KILL_MATRIX_REPORT overrides with an absolute path). Runs no solver, no matrix, no collection. Every
assertion derives from the report, so a legitimate re-measurement does not turn it red; each invariant is also shown
to turn red when the report is damaged.
"""

from __future__ import annotations

import copy
import json
import os
import re
from pathlib import Path

import pytest

TEST_OF_TESTS_FILE = "tests/test_review_1j3_memory_budget_review.py"
MEMORY_FILES = (
    TEST_OF_TESTS_FILE,
    "tests/test_consolidation_linear_work_review.py",
    "tests/test_experiment_consolidation_memory_review.py",
)


def _report_path() -> Path:
    override = os.environ.get("KILL_MATRIX_REPORT")
    if override:
        return Path(override)
    here = Path.cwd() / "tests" / "kill_matrix_report.json"
    return here if here.exists() else Path(__file__).resolve().parents[1] / "tests" / "kill_matrix_report.json"


def check(report: dict) -> None:
    """Raise AssertionError naming the first inconsistency in ``report``."""
    nodes = report["nodes"]
    node_set = set(nodes)
    assert len(node_set) == len(nodes), "nodes are not unique"
    held = set(report["held_nodes"])
    assert held <= node_set, "held_nodes outside nodes"
    assert report["reached_nodes"] == len(node_set), "reached_nodes disagrees with nodes"

    # scope honesty: the sample is stated and its mutant count is the sum of the parts
    mutants = report["mutants"]
    per_file = mutants["per_file"]
    hand = per_file["hand"]
    kept = {f: v["kept"] for f, v in per_file.items() if f != "hand"}
    assert mutants["total"] == sum(kept.values()) + len(hand), "per_file does not sum to mutants.total"
    assert mutants["total"] == report["type_gate"]["mutants"], "type_gate counts another mutant set"
    assert "not the whole corpus" in report["scope"] and "unmeasured" in report["scope"], "scope does not say sample"

    gate = report["type_gate"]
    assert 0 <= gate["refused"] <= gate["mutants"], "type_gate refused out of range"
    assert gate["refusal_share"] == round(gate["refused"] / gate["mutants"], 4), "refusal_share is not refused/mutants"

    # pair counts: keys are validity/outcome, and invalid or incomplete pairs never kill
    pairs = mutants["pair_counts"]
    assert set(pairs) <= {"observed/kill", "observed/no kill", "invalid/no kill", "incomplete/no kill"}, set(pairs)
    assert all(isinstance(v, int) and v >= 0 for v in pairs.values())
    unobserved = pairs.get("invalid/no kill", 0) + pairs.get("incomplete/no kill", 0)
    assert bool(held) == bool(unobserved), "held_nodes and invalid/incomplete pairs disagree about existence"
    assert len(held) <= unobserved, "more held nodes than invalid or incomplete pairs"

    # OD-21 kill sets: memory-bound tests only, mutants named by the sample, observed kills bounded by pair_counts
    kill_sets = report["od_21"]["kill_sets"]
    assert kill_sets and set(kill_sets) <= node_set
    assert {n for n in nodes if n.split("::", 1)[0] in MEMORY_FILES} == set(kill_sets), (
        "kill_sets is not the memory set"
    )
    total_kills = 0
    for node, killed in kill_sets.items():
        for mutant in killed:
            total_kills += 1
            if mutant.startswith("hand:"):
                assert mutant in hand, (node, mutant)
            else:
                match = re.fullmatch(r"(src/.+\.py)#(\d+)", mutant)
                assert match and match.group(1) in kept and int(match.group(2)) < kept[match.group(1)], (node, mutant)
    assert total_kills <= pairs.get("observed/kill", 0), "kill sets hold more kills than observed/kill pairs"

    # DR-14: removable is the conjunction the runner states, removal needs it, and a held case blocks it
    dr14 = report["dr_14"]
    removed = dr14["removed"]
    assert set(removed) <= node_set and not set(removed) & held, "removed a node outside nodes or held"
    names = set()
    for function, row in dr14["tests"].items():
        names.add(function)
        cases = row["cases"]
        assert cases and set(cases) <= node_set
        assert all(c.startswith(f"{TEST_OF_TESTS_FILE}::{function}") for c in cases)
        assert row["no_invalid_or_incomplete_pair"] == (not any(c in held for c in cases)), function
        covered = all(
            row["killed_by_outside_tests"][m] and not set(row["killed_by_outside_tests"][m]) & set(cases)
            for m in row["hand_mutants"]
        )
        assert row["all_hand_mutants_killed_outside"] == covered, function
        for m in row["hand_mutants"]:
            assert m in hand
            for killer in row["killed_by_outside_tests"][m]:
                assert killer in node_set and m in kill_sets.get(killer, [m]), (function, m, killer)
        assert row["removable"] == (row["all_hand_mutants_killed_outside"] and row["no_invalid_or_incomplete_pair"])
        gone = [r for r in removed if r.startswith(f"{TEST_OF_TESTS_FILE}::{function}")]
        assert bool(gone) == row["removable"], f"{function}: removed disagrees with removable"
        assert (function in dr14["removed_functions"]) == row["removable"]
    assert all(r.split("::", 1)[1].split("[", 1)[0] in names for r in removed), "removed outside the DR-14 names"

    # OD-17: sizes agree, sets name measured nodes of the function, held nodes are never removable
    for row in report["od_17"]["differential"]:
        function = row["function"]
        own = [n for n in nodes if n.split("[", 1)[0] == function]
        assert row["cases"] == len(own) >= 2, function
        part = row["cases_removable_keeping_function"]
        rest = row["other_tests_removable_keeping_function_whole"]
        for name, summary in (("cases", part), ("others", rest)):
            assert summary["size"] == len(summary["nodes"]) == len(set(summary["nodes"])), (function, name)
            assert set(summary["nodes"]) <= node_set and not set(summary["nodes"]) & held, (function, name)
            assert summary["seconds"] >= 0
        assert set(part["nodes"]) <= set(own), function
        assert not set(rest["nodes"]) & set(own), function


@pytest.fixture(scope="module")
def report() -> dict:
    return json.loads(_report_path().read_text(encoding="utf-8"))


def test_the_committed_report_is_internally_consistent(report):
    check(report)


def test_the_report_states_a_sample_of_its_own_corpus(report):
    """The sample is smaller than the corpus it reaches, and the report says every other test is unmeasured."""
    assert report["mutants"]["total"] < report["reached_nodes"]
    assert "unmeasured" in report["scope"]


def test_no_dr14_removal_without_a_clean_observed_measurement(report):
    """Holds are supported: a removal needs no held case, and each held DR-14 case rests on a non-observed pair."""
    pairs = report["mutants"]["pair_counts"]
    held = set(report["held_nodes"])
    for function, row in report["dr_14"]["tests"].items():
        if any(c in held for c in row["cases"]):
            assert not row["removable"], function
            assert pairs.get("invalid/no kill", 0) + pairs.get("incomplete/no kill", 0) > 0, function
    if report["dr_14"]["removed"] == []:
        assert not any(r["removable"] for r in report["dr_14"]["tests"].values())


@pytest.mark.parametrize(
    "damage",
    [
        "total_off_by_one",
        "refusal_share",
        "held_outside_nodes",
        "removal_of_held_case",
        "removable_flag_without_cover",
        "kill_exceeds_pairs",
        "kill_index_out_of_range",
        "od17_removes_held",
        "removed_unrelated_node",
    ],
)
def test_each_invariant_turns_red_on_a_damaged_report(report, damage):
    broken = copy.deepcopy(report)
    first = next(iter(broken["dr_14"]["tests"].values()))
    if damage == "total_off_by_one":
        broken["mutants"]["total"] += 1
    elif damage == "refusal_share":
        broken["type_gate"]["refusal_share"] = 0.5
    elif damage == "held_outside_nodes":
        broken["held_nodes"].append("tests/none.py::ghost")
    elif damage == "removal_of_held_case":
        broken["dr_14"]["removed"] = [first["cases"][0]]
    elif damage == "removable_flag_without_cover":
        first["removable"] = not first["removable"]
    elif damage == "kill_exceeds_pairs":
        broken["mutants"]["pair_counts"]["observed/kill"] = 0
    elif damage == "kill_index_out_of_range":
        node = next(n for n, k in broken["od_21"]["kill_sets"].items() if any(m.startswith("src/") for m in k))
        broken["od_21"]["kill_sets"][node] = ["src/hhemt/processing_analysis.py#999"]
    elif damage == "od17_removes_held":
        row = broken["od_17"]["differential"][0]["other_tests_removable_keeping_function_whole"]
        row["nodes"].append(broken["held_nodes"][0])
        row["size"] += 1
    else:
        broken["dr_14"]["removed"] = [broken["nodes"][0]]
    with pytest.raises(AssertionError):
        check(broken)
