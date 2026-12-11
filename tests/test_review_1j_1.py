"""Reviewer probes for chunk 1j.1: can the salvage record license a deletion the comparison did not earn?

Each probe builds a damaged copy of a well-formed measured record with the builder's own ``validate`` and expects the
damage to be refused. A probe that fails names a way the record could license an early deletion.
"""

from __future__ import annotations

import ast
import importlib.util
import json
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("_salvage_under_review", HERE / "test_salvage_comparison_record.py")
sal = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sal)

OUTSIDE = "tests/test_kill_matrix_report.py::test_the_committed_report_validates"


@pytest.fixture(scope="module")
def committed() -> dict:
    return json.loads(sal.REPORT.read_text(encoding="utf-8"))["salvage"]


def test_a_node_outside_the_rebuilt_files_cannot_join_the_rebuilt_union(committed):
    """A foreign node listed as rebuilt widens the union and makes a test that kills a mutant look removable."""
    record = sal._measured(committed)
    group = record["groups"][0]
    # OUTSIDE leaves the existing side and joins the rebuilt side with a kill set covering m9.
    group["existing_nodes"].remove(OUTSIDE)
    group["keep"].remove(OUTSIDE)
    del group["kill_sets"][OUTSIDE]
    group["rebuilt_nodes"].append(OUTSIDE)
    group["kill_sets"][OUTSIDE] = ["m9"]
    # An existing test that kills m9 is now "contained" and listed removable.
    victim = "tests/test_gone_two.py::test_kills_m9"
    group["existing_nodes"].append(victim)
    group["kill_sets"][victim] = ["m9"]
    group["removable"].append(victim)
    with pytest.raises(ValueError):
        sal.validate(record, sal._registry())


def _marked_functions(relative: str, contract: str) -> set[str] | None:
    """Test functions carrying ``contract`` by decorator; None when a module-level ``pytestmark`` marks them all."""
    tree = sal._tree(relative)
    if any(
        isinstance(n, ast.Assign)
        and any(getattr(t, "id", "") == "pytestmark" for t in n.targets)
        and contract in ast.unparse(n)
        for n in tree.body
    ):
        return None
    marked = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name.startswith("test_"):
            for deco in node.decorator_list:
                if (
                    isinstance(deco, ast.Call)
                    and isinstance(deco.func, ast.Attribute)
                    and deco.func.attr == "contract"
                    and deco.args
                    and getattr(deco.args[0], "value", None) == contract
                ):
                    marked.add(node.name)
    return marked


def test_the_rebuilt_side_of_each_committed_group_is_only_its_contract_tests(committed):
    """The record reads the rebuilt side as every node of rebuilt_files; a file's unmarked tests are not the group."""
    outside_the_contract = {}
    for group in committed["groups"]:
        for relative in group["rebuilt_files"]:
            marked = _marked_functions(relative, group["contract"])
            if marked is None:
                continue
            extra = set(sal._test_functions(relative)) - marked
            if extra:
                outside_the_contract[relative] = sorted(extra)
    assert not outside_the_contract, f"rebuilt_files hold tests outside the group's contract: {outside_the_contract}"


def test_a_malformed_ungradable_section_is_refused_as_a_value_error(committed):
    record = sal._measured(committed)
    record["groups"][0]["ungradable"] = [sal.LIVE_NODES[1]]
    with pytest.raises(ValueError):
        sal.validate(record, sal._registry())
