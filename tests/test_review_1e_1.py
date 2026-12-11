"""Review probe for chunk 1e.1: the completed-fixture check's blind spots (dynamic requests, string-named fixtures)."""

from __future__ import annotations

import ast
from pathlib import Path

from tests.fixtures import golden_trees

ROOT = Path(__file__).resolve().parents[1]


def _listed_modules() -> set[str]:
    lines = (ROOT / "tests" / "simulation_list.txt").read_text(encoding="utf-8").splitlines()
    return {ln.split("::")[0] for ln in lines if ln.strip()}


def test_no_listed_module_names_a_completed_fixture_as_a_string_or_dynamic_request():
    """A fixture requested by a string (``getfixturevalue``, parametrize ids) never appears in ``fixturenames`` at
    collection, so the closure check cannot see it: no listed module may carry such a string."""
    names = set(golden_trees.COMPLETED_FIXTURE_REPLACEMENTS)
    hits = []
    for module in sorted(_listed_modules()):
        tree = ast.parse((ROOT / module).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value in names:
                hits.append(f"{module}:{node.lineno}:{node.value}")
    assert not hits, hits


def test_listed_modules_only_reach_completed_fixtures_by_argument_not_getfixturevalue_of_a_variable():
    hits = []
    for module in sorted(_listed_modules()):
        src = (ROOT / module).read_text(encoding="utf-8")
        if "getfixturevalue" in src and "completed" in src:
            hits.append(module)
    assert not hits, hits
