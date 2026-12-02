"""The reviewed launch-layer dispositions equal the static call-site listing.

List sites without importing product modules or launching work:
    python3 tests/test_admission_sink_table.py --list
"""

from __future__ import annotations

import ast
import collections
import sys
import tomllib
from pathlib import Path

import pytest
import yaml

pytestmark = pytest.mark.contract("admission-sink-table")

_ROOT = Path(__file__).resolve().parents[1]
_PROCESS_CALLS = {"run", "Popen", "call", "check_call", "check_output", "getoutput", "getstatusoutput"}
_NETWORK_MODULES = ("requests", "urllib.request", "httpx", "http.client", "aiohttp")
# Instance-bound SDK calls do not retain their import prefix. These are the client receivers used by this tree;
# receiver names alone never classify dictionary/log .get calls as network I/O.
_CLIENT_METHODS = {
    "session": {"get", "post", "put", "delete", "request", "write_file"},
    "hs": {"resource", "create", "sign_in"},
    "hs_auth": {"resource"},
    "resource": {"files", "file_download", "file_upload", "save", "set_sharing_status"},
    "self.transfer_client": {"submit_transfer", "get_task"},
    "client": {"oauth2_start_flow", "oauth2_get_authorize_url", "oauth2_exchange_code_for_tokens"},
}


def _dotted(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute) and (parent := _dotted(node.value)):
        return f"{parent}.{node.attr}"
    return None


def _launch_expression(node: ast.Call, imports: dict[str, str]) -> str | None:
    """The call's dotted expression when it is a launch-layer call, else None."""
    if not (expression := _dotted(node.func)):
        return None
    head, *tail = expression.split(".")
    resolved = ".".join((imports.get(head, head), *tail))
    module, _, name = resolved.rpartition(".")
    receiver, _, method = expression.rpartition(".")
    if (
        (module == "subprocess" and name in _PROCESS_CALLS)
        or (module == "os" and name.startswith("exec"))
        or any(resolved.startswith(prefix + ".") for prefix in _NETWORK_MODULES)
        or resolved.startswith("snakemake.")
        or method in _CLIENT_METHODS.get(receiver, set())
        or resolved in {"hsclient.HydroShare", "globus_sdk.NativeAppAuthClient", "globus_sdk.TransferClient"}
    ):
        return expression
    return None


def _scoped_calls(text: str) -> list[tuple[int, int, str, str]]:
    """Each launch-layer call as (line, column, expression, qualified function), in source order.

    The qualified function joins the enclosing classes and functions with dots; a call outside every
    definition belongs to ``<module>``.
    """
    tree = ast.parse(text)
    imports = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports[alias.asname or alias.name.split(".")[0]] = (
                    alias.name if alias.asname else alias.name.split(".")[0]
                )
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                imports[alias.asname or alias.name] = f"{node.module}.{alias.name}"
    found: list[tuple[int, int, str, str]] = []

    def visit(parent: ast.AST, scope: tuple[str, ...]) -> None:
        for child in ast.iter_child_nodes(parent):
            inner = scope
            if isinstance(child, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                inner = (*scope, child.name)
            elif isinstance(child, ast.Call) and (expression := _launch_expression(child, imports)):
                found.append((child.lineno, child.col_offset, expression, ".".join(scope) or "<module>"))
            visit(child, inner)

    visit(tree, ())
    return sorted(found)


def _calls(text: str) -> list[tuple[int, str]]:
    return [(line, expression) for line, _, expression, _ in _scoped_calls(text)]


def _file_sites(relative: str, text: str) -> list[str]:
    """``{path}::{qualified function}#{ordinal}``; the ordinal counts that function's calls in source order."""
    ordinals: collections.Counter[str] = collections.Counter()
    sites = []
    for _, _, _, scope in _scoped_calls(text):
        ordinals[scope] += 1
        sites.append(f"{relative}::{scope}#{ordinals[scope]}")
    return sites


def list_sites(root: Path = _ROOT) -> list[str]:
    return [
        site
        for path in sorted((root / "src/hhemt").rglob("*.py"))
        for site in _file_sites(path.relative_to(root).as_posix(), path.read_text(encoding="utf-8"))
    ]


def _check_table(table: str, listing: list[str], sinks: set[str]) -> None:
    """Assert that the table's rows equal the listing and that each row's disposition is declared."""
    rows = []
    documented_sinks = set()
    for line in table.splitlines():
        if not line.startswith("| `src/hhemt/"):
            continue
        site, disposition, reason = [cell.strip().strip("`") for cell in line.strip("|").split("|")]
        rows.append(site)
        assert reason, f"{site} needs a reason"
        if disposition != "non-launching":
            assert disposition in sinks, f"{site} names an undeclared sink: {disposition}"
            documented_sinks.add(disposition)
    assert rows, "the reviewed table must not be empty"
    assert collections.Counter(rows) == collections.Counter(listing)
    # Public compile entry points have no subprocess call of their own; the table's first three rows declare them.
    assert sinks - documented_sinks == {
        "hhemt.system:TRITONSWMM_system.compile_TRITON_SWMM",
        "hhemt.system:TRITONSWMM_system.compile_TRITON_only",
        "hhemt.system:TRITONSWMM_system.compile_SWMM",
    }


def _configured_sinks() -> set[str]:
    configured = tomllib.loads((_ROOT / "pyproject.toml").read_text(encoding="utf-8"))["tool"]["pytest-admission"]
    return set(configured["sinks"])


def test_sink_table_equals_the_listing():
    """Every source call has one reviewed row, and every row still names a source call."""
    table = (_ROOT / "tests/admission_sink_table.md").read_text(encoding="utf-8")
    _check_table(table, list_sites(), _configured_sinks())


def test_a_row_naming_a_line_number_fails_the_equality():
    """A row whose site cell is a ``path:line`` pair names no listed site, so the equality refuses the table."""
    table = (_ROOT / "tests/admission_sink_table.md").read_text(encoding="utf-8")
    listing = list_sites()
    row = next(line for line in table.splitlines() if line.startswith("| `src/hhemt/"))
    site = row.split("`")[1]
    path = site.partition("::")[0]
    mutated = table.replace(f"`{site}`", f"`{path}:12`", 1)
    assert mutated != table
    with pytest.raises(AssertionError):
        _check_table(mutated, listing, _configured_sinks())


def test_listing_resolves_import_aliases_and_ignores_non_calls():
    text = """import subprocess as sp
from os import execv as replace
from requests import get as fetch
from snakemake.api import SnakemakeApi
sp.run(['true'])
replace('/bin/true', ['true'])
fetch('https://example.invalid')
SnakemakeApi()
reference = sp.run
error = sp.CalledProcessError(1, [])
log.get()
"""
    assert _calls(text) == [(5, "sp.run"), (6, "replace"), (7, "fetch"), (8, "SnakemakeApi")]


def test_listing_includes_new_sites(tmp_path):
    source = tmp_path / "src/hhemt/example.py"
    source.parent.mkdir(parents=True)
    source.write_text("import subprocess\nsubprocess.run(['true'])\n", encoding="utf-8")
    before = list_sites(tmp_path)
    source.write_text("import subprocess\nsubprocess.run(['true'])\nsubprocess.Popen(['true'])\n", encoding="utf-8")
    assert list_sites(tmp_path) == [*before, "src/hhemt/example.py::<module>#2"]


def test_sites_are_named_by_qualified_function_and_ordinal_not_by_line():
    text = """import subprocess
subprocess.run(['a'])


class Owner:
    def method(self):
        subprocess.run(['b'])

        def inner():
            subprocess.run(['c'])

        subprocess.Popen(['d'])
"""
    assert _file_sites("src/hhemt/x.py", text) == [
        "src/hhemt/x.py::<module>#1",
        "src/hhemt/x.py::Owner.method#1",
        "src/hhemt/x.py::Owner.method.inner#1",
        "src/hhemt/x.py::Owner.method#2",
    ]
    assert _file_sites("src/hhemt/x.py", "\n\n\n" + text) == _file_sites("src/hhemt/x.py", text)


def test_simulation_admissions_are_sorted_exact_ids_from_the_declared_file():
    configuration = tomllib.loads((_ROOT / "pyproject.toml").read_text(encoding="utf-8"))["tool"]["pytest-admission"]
    assert "simulation_list" not in configuration, "inline patterns must not grandfather the corpus"
    assert configuration["simulation_lists"] == [{"path": "tests/simulation_list.txt", "format": "lines"}]
    entries = (_ROOT / "tests/simulation_list.txt").read_text(encoding="utf-8").splitlines()
    assert entries and entries == sorted(set(entries))
    assert all(".py::" in entry and "*" not in entry and "?" not in entry for entry in entries)


def test_process_concurrency_monitoring_is_enabled_but_deselected_outside_rivanna():
    node = "tests/test_synth_04_multisim_with_snakemake.py::test_snakemake_workflow_concurrency_and_process_monitoring"
    filename, _, name = node.partition("::")
    tree = ast.parse((_ROOT / filename).read_text(encoding="utf-8"))
    function = next(
        statement for statement in tree.body if isinstance(statement, ast.FunctionDef) and statement.name == name
    )
    decorators = [
        _dotted(decorator.func if isinstance(decorator, ast.Call) else decorator)
        for decorator in function.decorator_list
    ]
    assert "pytest.mark.skip" not in decorators
    assert "pytest.mark.skipif" not in decorators
    workflow = yaml.safe_load((_ROOT / ".github/workflows/compile-tests.yml").read_text(encoding="utf-8"))
    step = next(
        step
        for step in workflow["jobs"]["compile-synth-render-gate"]["steps"]
        if step.get("name") == "Compile-bearing synth render-gate tests (serial, toolchain-required)"
    )
    assert f"--deselect {node}" in step["run"]


if __name__ == "__main__":
    if sys.argv[1:] != ["--list"]:
        raise SystemExit("usage: python3 tests/test_admission_sink_table.py --list")
    print("\n".join(list_sites()))
