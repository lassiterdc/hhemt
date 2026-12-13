"""Every test on tests/simulation_list.txt states, in its docstring, why it needs a solver.

The list is read as text and each listed test's source is read with ``ast``: nothing is collected or run. A parametrized
node is checked through its function, so one statement covers every case. A listed test whose function docstring lacks a
line beginning ``Simulation-bearing because: `` followed by a substantive reason, or whose reason is copied
verbatim onto
three or more tests, is named in the failure.
"""

from __future__ import annotations

import ast
import collections
import re
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parent.parent
_LIST = _REPO / "tests" / "simulation_list.txt"
_PREFIX = "Simulation-bearing because: "
_MIN_REASON_WORDS = 4
_MAX_VERBATIM_REPEATS = 2


def _listed_functions() -> dict[tuple[str, str], list[str]]:
    """Map (file, ``Class::function`` or ``function``) to the listed nodes it serves, parameter ids stripped."""
    functions: dict[tuple[str, str], list[str]] = collections.defaultdict(list)
    for raw in _LIST.read_text().splitlines():
        node = raw.strip()
        if not node:
            continue
        file_part, _, rest = node.partition("::")
        functions[(file_part, re.sub(r"\[.*\]$", "", rest))].append(node)
    return dict(functions)


def _function_docstring(source: str, qualified: str) -> str | None:
    """Return the docstring of ``qualified`` in ``source``, or None when the function is not defined there."""
    *classes, name = qualified.split("::")
    scope = ast.parse(source).body
    for class_name in classes:
        owners = [n for n in scope if isinstance(n, ast.ClassDef) and n.name == class_name]
        if not owners:
            return None
        scope = owners[0].body
    funcs = [n for n in scope if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == name]
    if not funcs:
        return None
    return ast.get_docstring(funcs[0]) or ""


def _statement(docstring: str) -> str | None:
    """Return the reason on the first docstring line that begins with the fixed prefix, else None."""
    for line in docstring.splitlines():
        if line.startswith(_PREFIX) and line[len(_PREFIX) :].strip():
            return line[len(_PREFIX) :].strip()
    return None


def _problem(source: str, qualified: str) -> str | None:
    """Describe why ``qualified`` carries no acceptable statement in ``source``; None when it does."""
    docstring = _function_docstring(source, qualified)
    if docstring is None:
        return "function not found in its module (stale list line?)"
    reason = _statement(docstring)
    if reason is None:
        return f"docstring lacks a line beginning {_PREFIX!r} followed by a reason"
    if len(reason.split()) < _MIN_REASON_WORDS:
        return f"reason {reason!r} is under {_MIN_REASON_WORDS} words, too thin to say what a double cannot show"
    return None


_FUNCTIONS = _listed_functions()


def test_the_list_is_read_and_is_not_empty():
    assert _FUNCTIONS, f"{_LIST} yielded no listed function; the statement check would pass vacuously"


@pytest.mark.parametrize(
    ("file_part", "qualified"),
    sorted(_FUNCTIONS),
    ids=[f"{f}::{q}" for f, q in sorted(_FUNCTIONS)],
)
def test_a_listed_test_states_why_it_needs_a_solver(file_part, qualified):
    """A listed node's function docstring carries the fixed statement line with a substantive reason."""
    problem = _problem((_REPO / file_part).read_text(), qualified)
    nodes = ", ".join(_FUNCTIONS[(file_part, qualified)])
    assert problem is None, f"{problem}: {nodes}"


def test_no_statement_is_copied_verbatim_across_many_tests():
    """A reason repeated word for word on three or more tests names no test's own dependence on a solver."""
    owners: dict[str, list[str]] = collections.defaultdict(list)
    for file_part, qualified in _FUNCTIONS:
        docstring = _function_docstring((_REPO / file_part).read_text(), qualified)
        reason = _statement(docstring or "")
        if reason is not None:
            owners[reason].append(f"{file_part}::{qualified}")
    repeated = _repeated(owners)
    assert not repeated, "statement repeated verbatim: " + "; ".join(f"{r!r} on {o}" for r, o in repeated.items())


def _repeated(owners: dict[str, list[str]]) -> dict[str, list[str]]:
    """Return the statements carried verbatim by more than ``_MAX_VERBATIM_REPEATS`` tests."""
    return {r: o for r, o in owners.items() if len(o) > _MAX_VERBATIM_REPEATS}


def test_the_repeat_check_flags_a_statement_copied_onto_three_tests_and_not_onto_two():
    owners = {"copied onto three tests": ["a", "b", "c"], "shared by a pair of tests": ["a", "b"]}
    assert set(_repeated(owners)) == {"copied onto three tests"}


_GOOD = '''
class TestHolder:
    def test_method(self):
        """Summary.

        Simulation-bearing because: the balance closes only on fluxes a real coupled solver wrote.
        """
'''


def test_the_checker_accepts_a_class_method_with_a_substantive_statement():
    assert _problem(_GOOD, "TestHolder::test_method") is None


@pytest.mark.parametrize(
    ("source", "qualified", "expected"),
    [
        ('def test_a():\n    """Summary only."""\n', "test_a", "lacks a line"),
        ("def test_a():\n    pass\n", "test_a", "lacks a line"),
        ('def test_a():\n    """Simulation-bearing because: """\n', "test_a", "lacks a line"),
        ('def test_a():\n    """Simulation-bearing because: needed."""\n', "test_a", "too thin"),
        (
            'def test_a():\n    """Summary. Simulation-bearing because: mid-line is not the line."""\n',
            "test_a",
            "lacks",
        ),
        ("def test_b():\n    pass\n", "test_a", "not found"),
        (_GOOD, "test_method", "not found"),
    ],
    ids=[
        "no-line",
        "no-docstring",
        "empty-reason",
        "thin-reason",
        "mid-line-prefix",
        "stale-name",
        "class-unqualified",
    ],
)
def test_the_checker_names_a_function_without_an_acceptable_statement(source, qualified, expected):
    problem = _problem(source, qualified)
    assert problem is not None and expected in problem, problem
