"""The committed kill-matrix report (tests/kill_matrix_report.json) is well formed and the corpus agrees with it.

The report is produced on Rivanna scratch by pytest-admission's kill-matrix runner over mutmut mutation operators, so
these tests only read it. They do not rerun the matrix. The report's own ``scope`` field states what it covers.
"""

from __future__ import annotations

import copy
import importlib.util
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.contract("survivor-rule-record")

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


# ---- the survivor rule's run over the simulation list (RC-B) ------------------------------------------------------

#: The ungradable reasons of the survivor rule's own record. Deliberately not the salvage record's set
#: (tests/test_salvage_comparison_record.py::UNGRADABLE_REASONS), which stays as it is.
SURVIVOR_UNGRADABLE_REASONS = {"instrument_blind", "no_reaching_mutant", "no_kill_observed", "not_measured"}
NOT_MEASURED_GROUNDS = {"gpu_needs_a100", "red_at_baseline_and_base", "order_dependent_alone"}
_TREE = re.compile(r"[0-9a-f]{40}")
_SCOPE_STATEMENTS = ("same group", "1.0", "parametrized", "instrument-blind", "ascending node id", "never removed")


def _recomputed_removable(group_nodes: list[str], kills: dict[str, list[str]]) -> list[str]:
    """The nodes the survivor rule removes in one group: plain, with a kill, every kill covered by the kills of the
    group's other nodes still standing; evaluated one at a time in ascending node id order, each removal recomputed."""
    alive = {node: set(kills[node]) for node in group_nodes}
    removed = []
    for node in sorted(node for node in group_nodes if "[" not in node):
        if not kills[node]:
            continue
        others = set().union(*(alive[m] for m in alive if m != node)) if len(alive) > 1 else set()
        if alive[node] <= others:
            removed.append(node)
            del alive[node]
    return removed


def validate_survivor_rule(section: dict, admission_record: dict, list_text: str) -> None:
    """Raise ValueError naming the first malformed or inconsistent part of the ``survivor_rule`` section."""
    if not isinstance(section, dict) or section.get("schema") != 1:
        raise ValueError("survivor_rule: schema must be 1")
    if section.get("status") not in {"draft", "measured"}:
        raise ValueError("survivor_rule: status must be draft or measured")
    if not isinstance(section.get("measured_tree"), str) or not _TREE.fullmatch(section["measured_tree"]):
        raise ValueError("survivor_rule: measured_tree must be a 40-hex commit")
    if section.get("cap_per_file") != 10:
        raise ValueError("survivor_rule: cap_per_file must be 10")
    for key in ("reading", "type_gate", "scope"):
        if not isinstance(section.get(key), str) or not section[key].strip():
            raise ValueError(f"survivor_rule: {key} must be a non-empty text")
    missing = [phrase for phrase in _SCOPE_STATEMENTS if phrase not in section["scope"]]
    if missing:
        raise ValueError(f"survivor_rule: scope does not state {missing}")
    listed = [line for line in list_text.split("\n") if line.strip()]
    if len(set(listed)) != len(listed):
        raise ValueError("survivor_rule: the list holds a node twice")
    verdicts = section.get("verdicts")
    if not isinstance(verdicts, dict) or set(verdicts) != set(listed):
        raise ValueError("survivor_rule: every list node must carry exactly one verdict, and no other node may")
    if not section.get("list_length") == admission_record.get("simulation_listed") == len(verdicts) == len(listed):
        raise ValueError("survivor_rule: list_length must equal simulation_listed, the verdict count and the list")
    for node, verdict in verdicts.items():
        if verdict in {"removable", "keep"}:
            continue
        head, _, reason = str(verdict).partition(":")
        if head != "ungradable" or reason not in SURVIVOR_UNGRADABLE_REASONS:
            raise ValueError(f"survivor_rule: {node} has a verdict outside the allowed set: {verdict!r}")
    not_measured = {node for node, verdict in verdicts.items() if verdict == "ungradable:not_measured"}
    grounds = section.get("not_measured_reason")
    if not isinstance(grounds, dict) or set(grounds) != not_measured:
        raise ValueError("survivor_rule: not_measured_reason must name exactly the not_measured nodes")
    if not set(grounds.values()) <= NOT_MEASURED_GROUNDS:
        raise ValueError("survivor_rule: not_measured_reason holds a ground outside the allowed set")
    node_group, kills, groups = section.get("node_group"), section.get("kills"), section.get("groups")
    if not isinstance(node_group, dict) or not isinstance(kills, dict) or not isinstance(groups, dict):
        raise ValueError("survivor_rule: node_group, kills and groups must be mappings")
    removable = section.get("removable")
    if not isinstance(removable, list):
        raise ValueError("survivor_rule: removable must list exactly the removable verdicts")
    # A removable node may have left the list (the DR-8 close): it has no verdict, but the rule is still evaluated over
    # the full kill sets, so its group and kills stay recorded.
    left_the_list = set(removable) - set(listed)
    if set(node_group) != (set(listed) - not_measured) | left_the_list or set(kills) != set(node_group):
        raise ValueError("survivor_rule: node_group and kills must cover exactly the measured nodes")
    for key, group in groups.items():
        if not {"label", "nodes", "mutants", "pairs_measured", "pair_validity"} <= set(group):
            raise ValueError(f"survivor_rule: group {key} is missing a field")
        if section["status"] == "measured" and (
            group["pairs_measured"] < 1 or group["mutants"] < 1 or not group["pair_validity"]
        ):
            raise ValueError(f"survivor_rule: group {key} is measured but holds no pair data")
        if group["nodes"] != sum(1 for g in node_group.values() if g == key):
            raise ValueError(f"survivor_rule: group {key} nodes disagrees with node_group")
    if set(node_group.values()) - set(groups):
        raise ValueError("survivor_rule: a node names a group that is not described")
    for node, ids in kills.items():
        if not isinstance(ids, list) or any(not str(i).startswith(f"g{node_group[node]}:") for i in ids):
            raise ValueError(f"survivor_rule: {node} lists a mutant of another group")
        verdict = verdicts.get(node, "removable")
        if verdict in {"removable", "keep"} and not ids:
            raise ValueError(f"survivor_rule: {node} is graded but kills no mutant")
        if verdict.startswith("ungradable") and ids:
            raise ValueError(f"survivor_rule: {node} is ungradable but kills a mutant")
    if set(removable) - left_the_list != {n for n, v in verdicts.items() if v == "removable"}:
        raise ValueError("survivor_rule: removable must list exactly the removable verdicts")
    detail = section.get("removable_detail")
    if not isinstance(detail, dict) or set(detail) != set(removable):
        raise ValueError("survivor_rule: removable_detail must name exactly the removable nodes")
    for node, entry in detail.items():
        count = entry.get("incomplete_pairs") if isinstance(entry, dict) else None
        if not isinstance(count, int) or isinstance(count, bool) or count < 0:
            raise ValueError(f"survivor_rule: {node} must carry a non-negative incomplete_pairs count")
        gone = entry.get("removed_from_repository")
        if not isinstance(gone, bool):
            raise ValueError(f"survivor_rule: {node} must carry removed_from_repository true or false")
        # A deleted node is off the list; a kept node is on it and names the dependant that blocks its deletion.
        if gone and node in set(listed):
            raise ValueError(f"survivor_rule: {node} is recorded as removed from the repository but is on the list")
        if not gone and (node not in set(listed) or not str(entry.get("kept_reason", "")).strip()):
            raise ValueError(
                f"survivor_rule: {node} is kept in the repository, so it must be on the list with a kept_reason"
            )
    if any("[" in node for node in removable):
        raise ValueError("survivor_rule: a parametrized case is never removable")
    for key in groups:
        members = [n for n, g in node_group.items() if g == key]
        recomputed = _recomputed_removable(members, kills)
        declared = sorted(n for n in removable if node_group[n] == key)
        if recomputed != declared:
            raise ValueError(
                f"survivor_rule: group {key} removable disagrees with the rule over its kill sets: "
                f"declared {declared}, rule gives {recomputed}"
            )


def _build_script():
    path = REPO / "scripts" / "ci" / "kill_matrix" / "build_survivor_record.py"
    spec = importlib.util.spec_from_file_location("build_survivor_record", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _synthetic_rcb() -> dict:
    return {
        "groups": {
            "1": {
                "nodes": 5,
                "mutants": 4,
                "pairs_measured": 20,
                "pair_validity": {"observed/kill": 6, "observed/no kill": 14},
                "kills": {
                    "tests/t.py::test_a": ["g1:m1", "g1:m2"],
                    "tests/t.py::test_b": ["g1:m1", "g1:m2", "g1:m3"],
                    "tests/t.py::test_c[x]": ["g1:m1"],
                    "tests/t.py::test_d": [],
                    "tests/t.py::test_e": ["g1:m4"],
                },
                "removable": ["tests/t.py::test_a"],
                "incomplete_pairs": {"tests/t.py::test_a": 3},
                "keep": ["tests/t.py::test_b", "tests/t.py::test_c[x]", "tests/t.py::test_e"],
                "ungradable": {"tests/t.py::test_d": "no_reaching_mutant"},
            }
        }
    }


def _synthetic():
    """A small well-formed survivor record over a synthetic list: group 1 has a removable node, a keeper, a
    parametrized case that kills, and an ungradable node; one node is not measured."""
    nodes = [
        "tests/t.py::test_a",
        "tests/t.py::test_b",
        "tests/t.py::test_c[x]",
        "tests/t.py::test_d",
        "tests/t.py::test_e",
        "tests/t.py::test_f",
    ]
    rcb = _synthetic_rcb()
    build = _build_script()
    build.NOT_MEASURED = {"tests/t.py::test_f": "gpu_needs_a100"}
    build.KEPT_REASON = {"tests/t.py::test_a": "tests/t.py::test_x calls it"}
    section = build.build_section(rcb, "\n".join(nodes) + "\n", final=True)
    return section, {"simulation_listed": 6}, "\n".join(nodes) + "\n"


def test_the_committed_survivor_record_validates():
    report = json.loads(REPORT.read_text(encoding="utf-8"))
    admission = json.loads((Path(__file__).with_name("admission_record.json")).read_text(encoding="utf-8"))
    list_text = Path(__file__).with_name("simulation_list.txt").read_text(encoding="utf-8")
    validate_survivor_rule(report["survivor_rule"], admission, list_text)


def test_the_committed_survivor_record_is_final():
    """The final-build check: skipped only while the committed record is a draft built from partial data."""
    report = json.loads(REPORT.read_text(encoding="utf-8"))
    if report["survivor_rule"]["status"] == "draft":
        # The run's landing gate runs this file with HHEMT_SURVIVOR_FINAL=1, so a draft cannot close the run.
        if os.environ.get("HHEMT_SURVIVOR_FINAL") == "1":
            pytest.fail("the survivor record is still a draft")
        pytest.skip("the survivor record is a draft built from partial data; the final build sets status measured")
    assert report["survivor_rule"]["status"] == "measured"
    assert not any(v == "ungradable:not_measured" for v in report["survivor_rule"]["verdicts"].values()) or (
        len(report["survivor_rule"]["not_measured_reason"]) == 8
    ), "a measured record names the eight unmeasured nodes"


def test_the_synthetic_record_validates_and_the_rule_removes_only_the_covered_node():
    section, admission, list_text = _synthetic()
    validate_survivor_rule(section, admission, list_text)
    assert section["removable"] == ["tests/t.py::test_a"]
    assert section["verdicts"]["tests/t.py::test_c[x]"] == "keep"
    assert section["verdicts"]["tests/t.py::test_f"] == "ungradable:not_measured"


def test_a_removed_node_stays_recorded_in_the_kill_sets_and_leaves_the_verdicts():
    """After the DR-8 close the removable node is off the list: it keeps its kills and group, has no verdict."""
    section, admission, list_text = _synthetic()
    build = _build_script()
    build.NOT_MEASURED = {"tests/t.py::test_f": "gpu_needs_a100"}
    build.KEPT_REASON = {}
    shorter = "".join(line for line in list_text.splitlines(keepends=True) if "test_a" not in line)
    rcb_removed = build.build_section(_synthetic_rcb(), shorter, final=True)
    validate_survivor_rule(rcb_removed, {"simulation_listed": 5}, shorter)
    assert "tests/t.py::test_a" not in rcb_removed["verdicts"]
    assert rcb_removed["removable_detail"] == {
        "tests/t.py::test_a": {"incomplete_pairs": 3, "removed_from_repository": True}
    }
    assert rcb_removed["kills"]["tests/t.py::test_a"] == ["g1:m1", "g1:m2"]


def test_the_build_is_deterministic_and_marks_the_status():
    section, _, list_text = _synthetic()
    build = _build_script()
    rcb = {
        "groups": {
            "1": {
                "nodes": 0,
                "mutants": 0,
                "pairs_measured": 0,
                "pair_validity": {},
                "kills": {},
                "incomplete_pairs": {},
                "removable": [],
                "keep": [],
                "ungradable": {},
            }
        }
    }
    build.NOT_MEASURED = {}
    draft = build.build_section(rcb, "", final=False)
    final = build.build_section(rcb, "", final=True)
    assert (draft["status"], final["status"]) == ("draft", "measured")
    assert json.dumps(draft, sort_keys=True) == json.dumps(build.build_section(rcb, "", final=False), sort_keys=True)
    assert section["status"] == "measured"


def _damage(how: str, section: dict, admission: dict, list_text: str):
    section, admission = copy.deepcopy(section), copy.deepcopy(admission)
    if how == "verdict_dropped":
        del section["verdicts"]["tests/t.py::test_e"]
    elif how == "extra_verdict":
        section["verdicts"]["tests/t.py::test_zzz"] = "keep"
    elif how == "list_length":
        section["list_length"] = 7
    elif how == "admission_count":
        admission["simulation_listed"] = 7
    elif how == "parametrized_removable":
        section["verdicts"]["tests/t.py::test_c[x]"] = "removable"
        section["removable"].append("tests/t.py::test_c[x]")
        section["removable_detail"]["tests/t.py::test_c[x]"] = {
            "incomplete_pairs": 0,
            "removed_from_repository": False,
            "kept_reason": "tests/t.py::test_x calls it",
        }
    elif how == "removable_without_kill":
        section["verdicts"]["tests/t.py::test_d"] = "removable"
        section["removable"].append("tests/t.py::test_d")
        section["removable_detail"]["tests/t.py::test_d"] = {
            "incomplete_pairs": 0,
            "removed_from_repository": False,
            "kept_reason": "tests/t.py::test_x calls it",
        }
    elif how == "uncovered_removal":
        section["verdicts"]["tests/t.py::test_e"] = "removable"
        section["removable"].append("tests/t.py::test_e")
        section["removable_detail"]["tests/t.py::test_e"] = {
            "incomplete_pairs": 0,
            "removed_from_repository": False,
            "kept_reason": "tests/t.py::test_x calls it",
        }
    elif how == "keeper_that_the_rule_removes":
        section["verdicts"]["tests/t.py::test_a"] = "keep"
        section["removable"] = []
        section["removable_detail"] = {}
    elif how == "other_group_kill":
        section["kills"]["tests/t.py::test_a"] = ["g2:m1"]
    elif how == "reason_outside_set":
        section["verdicts"]["tests/t.py::test_d"] = "ungradable:flaky"
    elif how == "not_measured_without_ground":
        section["not_measured_reason"] = {}
    elif how == "ground_outside_set":
        section["not_measured_reason"]["tests/t.py::test_f"] = "tired"
    elif how == "status":
        section["status"] = "final"
    elif how == "scope_silent":
        section["scope"] = "measured"
    elif how == "measured_group_without_pairs":
        section["groups"]["1"]["pairs_measured"] = 0
    elif how == "detail_missing":
        section["removable_detail"] = {}
    elif how == "incomplete_count":
        section["removable_detail"]["tests/t.py::test_a"]["incomplete_pairs"] = -1
    elif how == "removed_node_without_kill_sets":
        section["removable"].append("tests/t.py::test_gone")
        section["removable_detail"]["tests/t.py::test_gone"] = {"incomplete_pairs": 0, "removed_from_repository": True}
    elif how == "removed_flag_missing":
        del section["removable_detail"]["tests/t.py::test_a"]["removed_from_repository"]
    elif how == "removed_but_listed":
        section["removable_detail"]["tests/t.py::test_a"]["removed_from_repository"] = True
    elif how == "kept_without_reason":
        del section["removable_detail"]["tests/t.py::test_a"]["kept_reason"]
    elif how == "tree":
        section["measured_tree"] = "abc"
    elif how == "ungradable_with_kills":
        section["kills"]["tests/t.py::test_d"] = ["g1:m1"]
    return section, admission, list_text


@pytest.mark.parametrize(
    ("how", "message"),
    [
        ("verdict_dropped", "exactly one verdict"),
        ("extra_verdict", "exactly one verdict"),
        ("list_length", "list_length"),
        ("admission_count", "list_length"),
        ("parametrized_removable", "never removable"),
        ("removable_without_kill", "kills no mutant"),
        ("uncovered_removal", "disagrees with the rule"),
        ("keeper_that_the_rule_removes", "disagrees with the rule"),
        ("other_group_kill", "another group"),
        ("reason_outside_set", "outside the allowed set"),
        ("not_measured_without_ground", "not_measured_reason"),
        ("ground_outside_set", "outside the allowed set"),
        ("status", "status"),
        ("scope_silent", "scope"),
        ("tree", "measured_tree"),
        ("detail_missing", "removable_detail"),
        ("removed_flag_missing", "removed_from_repository true or false"),
        ("removed_but_listed", "but is on the list"),
        ("kept_without_reason", "kept_reason"),
        ("incomplete_count", "incomplete_pairs"),
        ("removed_node_without_kill_sets", "node_group and kills"),
        ("measured_group_without_pairs", "holds no pair data"),
        ("ungradable_with_kills", "ungradable but kills"),
    ],
)
def test_each_survivor_check_fails_on_a_damaged_record(how, message):
    section, admission, list_text = _synthetic()
    with pytest.raises(ValueError, match=message):
        validate_survivor_rule(*_damage(how, section, admission, list_text))


def test_the_salvage_validator_keeps_its_own_ungradable_set():
    """The survivor record's reasons are its own: not_measured is not a salvage reason."""
    from tests import test_salvage_comparison_record as salvage

    assert salvage.UNGRADABLE_REASONS == {"instrument_blind", "no_reaching_mutant"}
    assert "not_measured" in SURVIVOR_UNGRADABLE_REASONS
