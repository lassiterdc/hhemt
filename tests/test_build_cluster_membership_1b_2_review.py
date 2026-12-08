"""Reviewer checks for chunk 1b.2: the landed cluster-only list C against what its tests really need.

Static only: reads tests/cluster_only_nodes.toml and the test sources, collects nothing and runs no solver.
"""

from __future__ import annotations

import ast
import tomllib
from pathlib import Path

_TESTS = Path(__file__).resolve().parent
_ROOT = _TESTS.parent
_RUN_PATTERNS = ("subprocess.run", "subprocess.Popen", "subprocess.check_output", "subprocess.check_call")


def _members() -> list[dict]:
    return tomllib.loads((_TESTS / "cluster_only_nodes.toml").read_text())["node"]


def _functions(tree: ast.AST) -> dict[str, ast.FunctionDef]:
    return {n.name: n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}


def _stubs_subprocess(fn: ast.AST) -> bool:
    """True when the function body itself calls monkeypatch.setattr on a subprocess launch callee."""
    for call in (n for n in ast.walk(fn) if isinstance(n, ast.Call)):
        f = call.func
        if not (isinstance(f, ast.Attribute) and f.attr == "setattr" and call.args):
            continue
        first = call.args[0]
        if isinstance(first, ast.Constant) and first.value in _RUN_PATTERNS:
            return True
        if (
            len(call.args) >= 2
            and isinstance(first, ast.Attribute)
            and first.attr == "subprocess"
            and isinstance(call.args[1], ast.Constant)
            and f"subprocess.{call.args[1].value}" in _RUN_PATTERNS
        ):
            return True
    return False


def _function_of(row: dict) -> ast.FunctionDef | None:
    path, _, name = row["id"].partition("::")
    return _functions(ast.parse((_ROOT / path).read_text())).get(name.split("::")[-1].split("[")[0])


def test_every_member_id_names_a_test_function_in_its_file():
    assert [r["id"] for r in _members() if _function_of(r) is None] == []


def test_members_are_unique():
    ids = [r["id"] for r in _members()]
    assert len(ids) == len(set(ids))


def test_the_stub_detector_flags_a_patched_launch_and_passes_an_unpatched_one():
    patched = ast.parse('def t(monkeypatch):\n    monkeypatch.setattr("subprocess.run", lambda *a: None)\n').body[0]
    plain = ast.parse("def t(monkeypatch):\n    monkeypatch.setattr(obj, 'x', 1)\n").body[0]
    assert _stubs_subprocess(patched)
    assert not _stubs_subprocess(plain)


def test_no_scheduler_member_replaces_its_own_launch_with_an_unconditional_stub():
    """DR-6 admits a stubbed exemption for a node that unconditionally patches the site's callee: such a node does
    not need the cluster, so it is no member. A scheduler member whose own body patches subprocess launch is a
    misclassified node that a hosted job would lose."""
    stubbed = [
        r["id"]
        for r in _members()
        if r["capability"] == "scheduler" and (fn := _function_of(r)) is not None and _stubs_subprocess(fn)
    ]
    assert not stubbed, f"{len(stubbed)} scheduler members unconditionally stub subprocess launch: {stubbed}"
