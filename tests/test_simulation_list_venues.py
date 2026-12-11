"""The simulation list names each entry by node id alone; venues are derived, never declared (ADR-4, DR-10).

``tests/simulation_list.txt`` is a ``lines`` hand-kept list. A venue is the set of jobs the plugin's ``jobs``
command reports for an entry, so a line that carries anything beside the node id would be a second, hand-kept
copy of a derived fact that drifts from the workflow files. These checks read the list and the test sources
with ``ast`` alone: no collection, no solver, no fixture.
"""

import ast
import re
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parent.parent
_LIST = _ROOT / "tests" / "simulation_list.txt"
_NODE_ID = re.compile(r"^tests/[A-Za-z0-9_./-]+\.py(::[A-Za-z_][A-Za-z0-9_]*)+(\[[^\]\s]+\])?$")


def _entries() -> list[str]:
    """The list's lines split on LF only, as the plugin's `lines` reader does, so a CR stays in its entry."""
    lines = _LIST.read_bytes().decode("utf-8").split("\n")
    if lines[-1] == "":
        lines.pop()
    return lines


def _function_names(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return {n.name for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}


def test_every_line_is_one_exact_node_id_and_nothing_else():
    """A venue column, a trailing comment, a CR or a blank line is a declaration the plugin's `lines` reader would
    take as part of the id, so the entry would match no collected node. An empty list selects nothing at all."""
    entries = _entries()
    assert entries, "the simulation list is empty"
    bad = [line for line in entries if not _NODE_ID.match(line)]
    assert bad == []


def test_entries_are_unique_and_sorted():
    """A duplicate entry double-counts a test in the list's measured size; unsorted lines hide the duplicate."""
    entries = _entries()
    assert entries == sorted(set(entries))


@pytest.mark.parametrize("module", sorted({e.split("::", 1)[0] for e in _entries()}))
def test_every_entry_names_a_test_its_file_defines(module):
    """An entry whose function was renamed or removed selects nothing and silently shrinks the list."""
    path = _ROOT / module
    assert path.is_file(), f"{module} is on the simulation list and does not exist"
    defined = _function_names(path)
    missing = [
        e
        for e in _entries()
        if e.startswith(module + "::") and re.sub(r"\[.*\]$", "", e).split("::")[-1] not in defined
    ]
    assert missing == []
