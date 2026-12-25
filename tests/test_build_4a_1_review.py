"""Reviewer instruments for chunk 4a.1 (DR-9's boundary walk, AC-1.3).

Each test asks whether the walk compared the right POPULATION: the modules it visited, the shapes
its matcher counts, and the real core measured by a second, independent reading of DR-9's site
definition. Local-workstation-safe: temporary modules and the real source tree, no solver.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from hhemt.adapters import registry
from tests import test_core_boundary as walk

EXCLUDED = {"adapters", "version_migration"}


def _names() -> frozenset[str]:
    return frozenset(registry.keys()) | frozenset(registry.PINNED_TREE_FAMILIES.values())


def test_the_walk_visits_every_core_module_and_no_excluded_one(monkeypatch):
    """The visited population is every module under src/hhemt outside the two packages, nothing more."""
    visited: list[Path] = []
    monkeypatch.setattr(walk, "_sites", lambda path: visited.append(path) or [])

    walk._boundary_sites(walk.SOURCE_ROOT)

    expected = {
        path for path in walk.SOURCE_ROOT.rglob("*.py") if path.relative_to(walk.SOURCE_ROOT).parts[0] not in EXCLUDED
    }
    assert len(expected) > 100, "the census population looks too small to be the real core"
    assert set(visited) == expected
    assert not [p for p in visited if p.relative_to(walk.SOURCE_ROOT).parts[0] in EXCLUDED]
    for package in ("config", "report_renderers", "bundle", "eda"):
        assert any(p.relative_to(walk.SOURCE_ROOT).parts[0] == package for p in visited), package


@pytest.mark.parametrize(
    "source",
    [
        'value = {"triton_only": 1, "swmm_only": 2}',
        'value = model == "swmm_only"',
        'value = model in ("tritonswmm", "x")',
        'value = frozenset({"triton", "swmm"})',
    ],
)
def test_family_and_container_variants_are_counted(tmp_path, source):
    module = tmp_path / "planted.py"
    module.write_text(source + "\n", encoding="utf-8")
    assert walk._boundary_sites(tmp_path), source


@pytest.mark.parametrize(
    "source",
    [
        'Family = Literal["tritonswmm", "swmm_only", "triton_only"]',
        'model_type: Literal["triton", "tritonswmm"]',
        'model_type: Literal["triton", "swmm"]',
    ],
)
def test_a_literal_holding_two_or_more_registered_names_is_a_site(tmp_path, source):
    """DR-9 counts a display of two or more keys or pinned families, and the Literal slice is that display.

    The walk counts a Literal only when it holds EVERY key, and skips every Literal slice from the
    display rule, so a Literal of two keys, or of the three pinned families, is counted by neither.
    """
    module = tmp_path / "planted.py"
    module.write_text(source + "\n", encoding="utf-8")
    assert walk._boundary_sites(tmp_path), f"the walk missed: {source}"


def _literal_sites_in_real_core() -> list[tuple[str, int]]:
    found = []
    names = _names()
    for path in sorted(walk.SOURCE_ROOT.rglob("*.py")):
        relative = path.relative_to(walk.SOURCE_ROOT)
        if relative.parts[0] in EXCLUDED:
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not (
                isinstance(node, ast.Subscript)
                and getattr(node.value, "id", getattr(node.value, "attr", None)) == "Literal"
            ):
                continue
            elements = node.slice.elts if isinstance(node.slice, ast.Tuple) else [node.slice]
            values = {e.value for e in elements if isinstance(e, ast.Constant)}
            if len(values & names) >= 2:
                found.append((relative.as_posix(), node.lineno))
    return found


def test_every_literal_of_two_or_more_names_in_the_real_core_is_reported_by_the_walk():
    """A second reading of the site definition over the real head: each such Literal must be a walk site."""
    reported = {
        (site.path.relative_to(walk.SOURCE_ROOT).as_posix(), site.line)
        for site in walk._boundary_sites(walk.SOURCE_ROOT)
    }
    missed = [site for site in _literal_sites_in_real_core() if site not in reported]
    assert missed == [], f"Literals of two or more registered names the walk does not report: {missed}"


@pytest.mark.parametrize("missing", ["zenodo-sandbox-token", "hydroshare-test-account"])
def test_missing_expiry_entry_fails_closed(missing):
    import datetime as dt
    import tomllib

    from scripts.ci import credential_preflight as cp

    with cp.EXPIRY_FILE.open("rb") as stream:
        expiry = tomllib.load(stream)
    for row in expiry["credentials"].values():
        row["expires"] = "2028-01-01"
    del expiry["credentials"][missing]
    findings = cp.check_expiry(expiry, dt.date(2027, 1, 1))
    assert any(f.fatal and missing in f.message for f in findings)
