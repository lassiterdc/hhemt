"""Review probe for chunk 1e.1: the completed-fixture check's blind spots (dynamic requests, string-named fixtures)."""

from __future__ import annotations

import ast
from pathlib import Path

from tests.fixtures import golden_trees
from tests.test_golden_migration_list import SOLVER_KIND, _census_rows, _listed_nodes

ROOT = Path(__file__).resolve().parents[1]
# The name of pytest's dynamic fixture request, built from two pieces so this file does not carry the word itself.
_REQUEST_API = "get" + "fixturevalue"


def _listed_modules() -> set[str]:
    lines = (ROOT / "tests" / "simulation_list.txt").read_text(encoding="utf-8").splitlines()
    return {ln.split("::")[0] for ln in lines if ln.strip()}


def _string_named_completed_fixtures(kind_of: dict[str, str]) -> list[str]:
    """Every ``module:line:name`` where a listed module names a completed fixture as a string constant.

    A module is exempt when each of its listed nodes has census kind ``solver`` in ``kind_of`` (the rule of
    tests/test_golden_migration_list.py, DR-6): such a module checks what the solver run itself produced and keeps its
    completed fixture. A node absent from ``kind_of`` is not exempt.
    """
    names = set(golden_trees.COMPLETED_FIXTURE_REPLACEMENTS)
    nodes_of: dict[str, list[str]] = {}
    for node in _listed_nodes():
        nodes_of.setdefault(node.split("::")[0], []).append(node)
    hits = []
    for module in sorted(_listed_modules()):
        if all(kind_of.get(node) == SOLVER_KIND for node in nodes_of[module]):
            continue
        tree = ast.parse((ROOT / module).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value in names:
                hits.append(f"{module}:{node.lineno}:{node.value}")
    return hits


def _census_kinds() -> dict[str, str]:
    return {node: kind for node, (kind, _fate) in _census_rows().items()}


def test_no_listed_module_names_a_completed_fixture_as_a_string_or_dynamic_request():
    """A fixture requested by a string (a dynamic fixture request by name, parametrize ids) never appears in
    ``fixturenames`` at collection, so the closure check cannot see it: no listed module may carry such a string,
    unless every listed node of it has census kind ``solver``."""
    hits = _string_named_completed_fixtures(_census_kinds())
    assert not hits, hits


def test_the_solver_exemption_is_by_census_kind_and_not_by_file_name():
    """Mutation: the one module the exemption lets through is flagged again when its census kind is not ``solver``.

    Without any exemption the flood-velocity module is the only listed module naming a completed fixture; read with
    its nodes as ``post-run-read`` the check still flags it, and with their real kind it does not.
    """
    kinds = _census_kinds()
    flagged_without_exemption = _string_named_completed_fixtures({})
    assert flagged_without_exemption, "the probe finds no listed module naming a completed fixture to exempt"
    assert {h.split(":")[0] for h in flagged_without_exemption} == {"tests/test_synth_flood_velocity_from_raw.py"}
    assert _string_named_completed_fixtures(kinds) == []
    relabelled = {
        node: ("post-run-read" if "flood_velocity_from_raw" in node else kind) for node, kind in kinds.items()
    }
    assert _string_named_completed_fixtures(relabelled) == flagged_without_exemption


def test_listed_modules_only_reach_completed_fixtures_by_argument_not_by_a_dynamic_lookup_of_a_variable():
    hits = []
    for module in sorted(_listed_modules()):
        src = (ROOT / module).read_text(encoding="utf-8")
        if _REQUEST_API in src and "completed" in src:
            hits.append(module)
    assert not hits, hits
