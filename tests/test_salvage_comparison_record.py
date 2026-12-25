"""The salvage-comparison record in tests/kill_matrix_report.json states its rule and cannot license a deletion early.

ADR-5 rebuilds the corpus by contract group and keeps an existing test only when it kills a mutant the rebuilt group's
tests do not (ADR-2's kill-set containment). The record's ``salvage`` section holds, per group, the kill sets that
comparison read and the verdict each existing test received. These tests read the committed record and never run the
kill matrix: the matrix runs on Rivanna scratch through pytest-admission's ``kill-matrix`` command, and a group whose
status is ``unmeasured`` carries no verdict and so licenses no deletion.

Each check's must-fire control is a damaged copy of a well-formed measured record built from this repository's own
rebuilt files, so a ``validate`` that stops looking turns a test red.
"""

from __future__ import annotations

import ast
import copy
import json
import re
import tomllib
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
REPORT = Path(__file__).with_name("kill_matrix_report.json")
REGISTRY = Path(__file__).with_name("contracts.toml")
CONTRACT = "salvage-comparison-record"
KILL_MATRIX_FLAGS = (
    "--root",
    "--package",
    "--mutants",
    "--seconds",
    "--cache",
    "--output",
    "--scratch",
    "--type-check",
)
UNGRADABLE_REASONS = {"instrument_blind", "no_reaching_mutant"}
# Two tests that stay in the corpus, standing in for existing tests a comparison keeps.
LIVE_NODES = (
    "tests/test_kill_matrix_report.py::test_the_committed_report_validates",
    "tests/test_kill_matrix_report.py::test_every_instrument_blind_node_still_collects",
)
# A test the measured copy treats as deleted after its comparison ran.
DELETED_NODE = "tests/test_gone_one.py::test_contained"

pytestmark = pytest.mark.contract(CONTRACT)


def _tree(relative: str) -> ast.Module:
    return ast.parse((REPO / relative).read_text(encoding="utf-8"))


def _test_functions(relative: str) -> list[str]:
    return sorted(
        node.name
        for node in ast.walk(_tree(relative))
        if isinstance(node, ast.FunctionDef) and node.name.startswith("test_")
    )


def _contract_names(relative: str) -> set[str]:
    """Names this file passes to ``pytest.mark.contract(...)``, wherever the marker is written."""
    names = set()
    for node in ast.walk(_tree(relative)):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "contract"
            and len(node.args) == 1
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
        ):
            names.add(node.args[0].value)
    return names


def _contract_tests(relative: str, contract: str) -> set[str]:
    """Test functions of ``relative`` that carry ``contract``: all of them under a module-level ``pytestmark``."""
    tree = _tree(relative)
    if any(
        isinstance(node, ast.Assign)
        and any(getattr(target, "id", "") == "pytestmark" for target in node.targets)
        and contract in ast.unparse(node)
        for node in tree.body
    ):
        return set(_test_functions(relative))
    marked = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and any(
            isinstance(deco, ast.Call)
            and isinstance(deco.func, ast.Attribute)
            and deco.func.attr == "contract"
            and deco.args
            and getattr(deco.args[0], "value", None) == contract
            for deco in node.decorator_list
        ):
            marked.add(node.name)
    return marked


def _collects(node_id: str) -> bool:
    """Whether the node's file still defines its function (a static read: no collection, no run)."""
    relative, _, rest = node_id.partition("::")
    if not (REPO / relative).is_file():
        return False
    return rest.split("[", 1)[0].rsplit("::", 1)[-1] in _test_functions(relative)


def _registry() -> set[str]:
    return set(tomllib.loads(REGISTRY.read_text(encoding="utf-8"))["contracts"])


def _validate_harness(harness: dict) -> None:
    argv = harness.get("argv")
    if not isinstance(argv, list) or argv[:2] != ["pytest-admission", "kill-matrix"]:
        raise ValueError("harness.argv must start with pytest-admission kill-matrix")
    missing = [flag for flag in KILL_MATRIX_FLAGS if argv.count(flag) != 1]
    if missing:
        raise ValueError(f"harness.argv must carry each of {missing} exactly once")
    if argv[argv.index("--package") + 1] != "hhemt":
        raise ValueError("harness.argv --package must be hhemt")
    if harness.get("venue") != "rivanna-scratch":
        raise ValueError("harness.venue must be rivanna-scratch: the matrix never runs on the local workstation")


def _validate_measured(group: dict, name: str) -> None:
    for key in ("measured_commit", "existing_nodes", "rebuilt_nodes", "kill_sets", "removable", "keep", "ungradable"):
        if group.get(key) is None:
            raise ValueError(f"group {name}: a measured group needs {key}")
    if not re.fullmatch(r"[0-9a-f]{40}", group["measured_commit"]):
        raise ValueError(f"group {name}: measured_commit must be a 40-character commit")
    existing, rebuilt = group["existing_nodes"], group["rebuilt_nodes"]
    if not rebuilt or len(set(existing)) != len(existing) or set(existing) & set(rebuilt):
        raise ValueError(f"group {name}: existing and rebuilt nodes must be distinct lists of distinct nodes")
    missing = [node for node in rebuilt if not _collects(node)]
    if missing:
        raise ValueError(f"group {name}: rebuilt nodes that no longer collect: {missing}")
    # The rebuilt side is the group's contract tests: a node outside rebuilt_files, or one that does not carry the
    # contract, cannot widen the union that licenses a deletion.
    foreign = [
        node
        for node in rebuilt
        if node.partition("::")[0] not in group["rebuilt_files"]
        or node.partition("::")[2].split("[", 1)[0] not in _contract_tests(node.partition("::")[0], name)
    ]
    if foreign:
        raise ValueError(f"group {name}: rebuilt nodes outside the group's contract tests: {foreign}")
    kill_sets = group["kill_sets"]
    if set(kill_sets) != set(existing) | set(rebuilt):
        raise ValueError(f"group {name}: kill_sets must hold exactly the existing and rebuilt nodes")
    removable, keep, ungradable = group["removable"], group["keep"], group["ungradable"]
    if not isinstance(ungradable, dict):
        raise ValueError(f"group {name}: ungradable must map each node to a reason")
    verdicts = [*removable, *keep, *ungradable]
    if len(set(verdicts)) != len(verdicts) or set(verdicts) != set(existing):
        raise ValueError(f"group {name}: every existing node needs exactly one verdict")
    union = set().union(*(kill_sets[node] for node in rebuilt))
    for node in removable:
        if not kill_sets[node] or not set(kill_sets[node]) <= union:
            raise ValueError(f"group {name}: removable {node} kills a mutant the rebuilt group misses, or none")
    for node in keep:
        if set(kill_sets[node]) <= union:
            raise ValueError(f"group {name}: kept {node} kills nothing the rebuilt group misses")
    for node, reason in ungradable.items():
        if reason not in UNGRADABLE_REASONS or kill_sets[node]:
            raise ValueError(f"group {name}: ungradable {node} needs a named reason and no recorded kill")
    # No deletion before the comparison: a listed node that no longer collects must carry a removable verdict.
    gone = [node for node in existing if not _collects(node) and node not in removable]
    if gone:
        raise ValueError(f"group {name}: existing nodes deleted without a removable verdict: {gone}")


def validate(salvage: dict, registry: set[str]) -> None:
    """Raise ValueError naming the first part of ``salvage`` that is malformed or licenses an early deletion."""
    if salvage.get("schema") != 1:
        raise ValueError("salvage.schema must be 1")
    _validate_harness(salvage.get("harness") or {})
    groups = salvage.get("groups")
    if not isinstance(groups, list) or not groups:
        raise ValueError("salvage.groups must be a non-empty list")
    contracts = [group.get("contract") for group in groups]
    if len(set(contracts)) != len(contracts):
        raise ValueError("salvage.groups must name each contract once")
    if [group.get("order") for group in groups] != list(range(1, len(groups) + 1)):
        raise ValueError("salvage.groups order must run 1..n in list order")
    if [group.get("initial") for group in groups] != [True] + [False] * (len(groups) - 1):
        raise ValueError("exactly the first group is the initial rebuilt contract group")
    for group in groups:
        name = group["contract"]
        if name not in registry:
            raise ValueError(f"group {name}: contract is not in tests/contracts.toml")
        files = group.get("rebuilt_files")
        if not files or not all((REPO / f).is_file() and name in _contract_names(f) for f in files):
            raise ValueError(f"group {name}: rebuilt_files must exist and each carry the contract marker")
        if group.get("status") == "unmeasured":
            results = (
                "measured_commit",
                "existing_nodes",
                "rebuilt_nodes",
                "kill_sets",
                "removable",
                "keep",
                "ungradable",
            )
            if any(group.get(key) for key in results):
                raise ValueError(f"group {name}: an unmeasured group carries no comparison result")
        elif group.get("status") == "measured":
            _validate_measured(group, name)
        else:
            raise ValueError(f"group {name}: status must be unmeasured or measured")


@pytest.fixture(scope="module")
def salvage() -> dict:
    return json.loads(REPORT.read_text(encoding="utf-8"))["salvage"]


def _measured(salvage: dict) -> dict:
    """A well-formed measured copy of the committed record: the first group compared against synthetic kill sets."""
    record = copy.deepcopy(salvage)
    group = record["groups"][0]
    rebuilt = [f"{f}::{fn}" for f in group["rebuilt_files"] for fn in sorted(_contract_tests(f, group["contract"]))]
    assert rebuilt, "the initial group's rebuilt files define no test"
    contained, distinct, blind = DELETED_NODE, *LIVE_NODES
    group.update(
        status="measured",
        measured_commit="0" * 40,
        rebuilt_nodes=rebuilt,
        existing_nodes=[contained, distinct, blind],
        kill_sets={
            **{node: ["m1", "m2"] for node in rebuilt},
            contained: ["m1"],
            distinct: ["m1", "m9"],
            blind: [],
        },
        removable=[contained],
        keep=[distinct],
        ungradable={blind: "instrument_blind"},
    )
    return record


def test_the_committed_record_validates(salvage):
    validate(salvage, _registry())


def test_the_contract_this_file_carries_is_registered():
    assert CONTRACT in _registry()


def test_a_well_formed_measured_record_validates(salvage):
    validate(_measured(salvage), _registry())


def test_a_listed_node_that_still_collects_needs_no_removable_verdict(salvage):
    """The deletion guard reads the file: a kept node whose function is still defined is not a deletion."""
    assert all(_collects(node) for node in LIVE_NODES)
    assert not _collects(DELETED_NODE)
    validate(_measured(salvage), _registry())


@pytest.mark.parametrize(
    ("damage", "message"),
    [
        ("removable_kills_a_mutant_the_rebuilt_group_misses", "removable"),
        ("kept_test_is_contained", "kills nothing the rebuilt group misses"),
        ("two_verdicts", "exactly one verdict"),
        ("missing_kill_set", "kill_sets must hold exactly"),
        ("deleted_without_a_removable_verdict", "deleted without a removable verdict"),
        ("ungradable_with_a_kill", "ungradable"),
        ("unmeasured_with_a_result", "unmeasured group carries no comparison result"),
        ("unregistered_contract", "not in tests/contracts.toml"),
        ("rebuilt_file_without_the_marker", "rebuilt_files"),
        ("harness_without_a_flag", "exactly once"),
        ("harness_on_the_local_workstation", "rivanna-scratch"),
        ("second_initial_group", "initial rebuilt contract group"),
    ],
)
def test_a_record_that_could_license_an_early_deletion_is_rejected(salvage, damage, message):
    record = _measured(salvage)
    group = record["groups"][0]
    contained, distinct, blind = group["existing_nodes"]
    if damage == "removable_kills_a_mutant_the_rebuilt_group_misses":
        group["kill_sets"][contained] = ["m1", "m9"]
    elif damage == "kept_test_is_contained":
        group["kill_sets"][distinct] = ["m1"]
    elif damage == "two_verdicts":
        group["keep"].append(contained)
    elif damage == "missing_kill_set":
        del group["kill_sets"][distinct]
    elif damage == "deleted_without_a_removable_verdict":
        group["removable"], group["keep"] = [], [contained, distinct]
        group["kill_sets"][contained] = ["m9"]
    elif damage == "ungradable_with_a_kill":
        group["kill_sets"][blind] = ["m1"]
    elif damage == "unmeasured_with_a_result":
        group["status"] = "unmeasured"
    elif damage == "unregistered_contract":
        group["contract"] = "not-a-registered-contract"
    elif damage == "rebuilt_file_without_the_marker":
        group["rebuilt_files"] = ["tests/test_kill_matrix_report.py"]
    elif damage == "harness_without_a_flag":
        record["harness"]["argv"].remove("--cache")
    elif damage == "harness_on_the_local_workstation":
        record["harness"]["venue"] = "local-workstation"
    else:
        record["groups"].append(
            {
                "order": 2,
                "initial": True,
                "contract": "cluster-only-membership",
                "status": "unmeasured",
                "rebuilt_files": ["tests/test_cluster_membership.py"],
            }
        )
    with pytest.raises(ValueError, match=message):
        validate(record, _registry())
