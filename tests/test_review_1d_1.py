"""Reviewer probes for chunk 1d.1: the coder's OI-2 claim and the strength of the node-id check."""

import ast
import importlib.util
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parent.parent
_LIST = (_ROOT / "tests" / "simulation_list.txt").read_text().splitlines()


def _load_subject():
    spec = importlib.util.spec_from_file_location("_subject", _ROOT / "tests" / "test_simulation_list_venues.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _fixture_graph():
    """Fixture name -> (argnames, uses_catalog) for conftest.py."""
    graph = {}
    path = _ROOT / "tests" / "conftest.py"
    text = path.read_text()
    for n in ast.walk(ast.parse(text)):
        if isinstance(n, ast.FunctionDef) and any("fixture" in ast.unparse(d) for d in n.decorator_list):
            src = ast.get_source_segment(text, n)
            graph[n.name] = ([a.arg for a in n.args.args], "cases." in src or "Local_TestCases" in src)
    return graph


def test_no_listed_entry_reaches_a_catalog_case_through_conftest_fixtures():
    graph = _fixture_graph()

    def reaches(name, seen=()):
        if name not in graph or name in seen:
            return False
        args, direct = graph[name]
        return direct or any(reaches(a, seen + (name,)) for a in args)

    hits = []
    for entry in _LIST:
        module, func = entry.split("::")[0], entry.split("::")[-1].split("[")[0]
        for n in ast.walk(ast.parse((_ROOT / module).read_text())):
            if isinstance(n, ast.FunctionDef) and n.name == func and any(reaches(a.arg) for a in n.args.args):
                hits.append(entry)
    assert hits == []


@pytest.mark.parametrize(
    "line",
    [
        "tests/test_x.py::test_a  # D",
        "tests/test_x.py::test_a\tD",
        "tests/test_x.py::test_a ",
        " tests/test_x.py::test_a",
        "",
        "tests/test_x.py",
        "test_x.py::test_a",
        "tests/test_x.py::test_a[a b]",
        "tests/test_x.py::test_a\r",
    ],
)
def test_node_id_regex_rejects_non_ids(line):
    assert _load_subject()._NODE_ID.match(line) is None


@pytest.mark.parametrize(
    "line",
    [
        "tests/test_x.py::test_a",
        "tests/test_x.py::TestC::test_a",
        "tests/test_x.py::test_a[html-zip]",
        "tests/sub/test_x.py::test_a[a/b-1.5]",
    ],
)
def test_node_id_regex_accepts_ids(line):
    assert _load_subject()._NODE_ID.match(line)


def test_subject_checks_turn_red_on_a_mutated_list(tmp_path, monkeypatch):
    mod = _load_subject()
    bad = tmp_path / "l.txt"
    bad.write_text("tests/b.py::test_b\ntests/a.py::test_a\ntests/a.py::test_a\n")
    monkeypatch.setattr(mod, "_LIST", bad)
    with pytest.raises(AssertionError):
        mod.test_entries_are_unique_and_sorted()
    bad.write_text("tests/a.py::test_a  # D\n")
    with pytest.raises(AssertionError):
        mod.test_every_line_is_one_exact_node_id_and_nothing_else()


def test_crlf_list_is_refused_by_the_subject(tmp_path, monkeypatch):
    """The plugin's lines reader takes a CR as part of the id; the subject must not hide it via splitlines."""
    mod = _load_subject()
    crlf = tmp_path / "l.txt"
    crlf.write_bytes(b"tests/a.py::test_a\r\n")
    monkeypatch.setattr(mod, "_LIST", crlf)
    with pytest.raises(AssertionError):
        mod.test_every_line_is_one_exact_node_id_and_nothing_else()


def test_empty_list_is_refused_by_the_subject(tmp_path, monkeypatch):
    """A list truncated to nothing must not pass vacuously."""
    mod = _load_subject()
    empty = tmp_path / "l.txt"
    empty.write_text("")
    monkeypatch.setattr(mod, "_LIST", empty)
    with pytest.raises(AssertionError):
        mod.test_every_line_is_one_exact_node_id_and_nothing_else()
