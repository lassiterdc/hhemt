"""DR-9 / AC-1.3: zero solver-selection sites in core, with no allowlist.

Only adapters and the whole dated-layout migration package are outside the walk.
The matcher restates the earlier family census, but reports locations. Negative
controls use temporary modules and git-show base text, never a base checkout.
"""

from __future__ import annotations

import ast
import subprocess
from dataclasses import dataclass
from pathlib import Path

import pytest

from hhemt.adapters import registry

REPO_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = REPO_ROOT / "src" / "hhemt"
BASE_COMMIT = "76e0fe3f59b303d7c34811dbc3d292e7f81e81d9"
TOGGLES = frozenset({"toggle_triton_model", "toggle_tritonswmm_model", "toggle_swmm_model"})


@dataclass(frozen=True)
class Site:
    path: Path
    line: int
    kind: str


def _sites(path: Path) -> list[Site]:
    """The census's six site classes, with the registry supplying the key set."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    keys = frozenset(registry.keys())
    names = keys | frozenset(registry.PINNED_TREE_FAMILIES.values())

    def is_key(node: ast.AST) -> bool:
        return isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value in names

    def literal_subscript(node: ast.AST) -> bool:
        return isinstance(node, ast.Subscript) and (
            getattr(node.value, "id", getattr(node.value, "attr", None)) == "Literal"
        )

    skip: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Compare):
            skip.update(id(operand) for operand in [node.left, *node.comparators])
        elif literal_subscript(node):
            skip.add(id(node.slice))

    sites = []
    for node in ast.walk(tree):
        kind = None
        if isinstance(node, ast.Compare):
            operands = [node.left, *node.comparators]
            if any(is_key(op) for op in operands) or any(
                isinstance(op, (ast.Tuple, ast.List, ast.Set)) and any(is_key(e) for e in op.elts) for op in operands
            ):
                kind = "cmp"
        elif isinstance(node, ast.Dict):
            if sum(1 for key in node.keys if key is not None and is_key(key)) >= 2:
                kind = "dict"
        elif isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Load) and node.attr in TOGGLES:
            kind = "read"
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value in TOGGLES:
            kind = "str"
        elif literal_subscript(node):
            elements = node.slice.elts if isinstance(node.slice, ast.Tuple) else [node.slice]
            # Count the slice once as a Literal, including partial key/family sets.
            if len({e.value for e in elements if is_key(e)}) >= 2:
                kind = "lit"
        elif isinstance(node, (ast.List, ast.Tuple, ast.Set)) and id(node) not in skip:
            if len({e.value for e in node.elts if is_key(e)}) >= 2:
                kind = "coll"
        if kind is not None:
            sites.append(Site(path, node.lineno, kind))
    return sorted(sites, key=lambda site: (site.line, site.kind))


def _boundary_sites(source_root: Path) -> list[Site]:
    """Read every Python module except the two specified top-level packages."""
    return [
        site
        for path in sorted(source_root.rglob("*.py"))
        if path.relative_to(source_root).parts[0] not in {"adapters", "version_migration"}
        for site in _sites(path)
    ]


def _assert_boundary(source_root: Path) -> None:
    sites = _boundary_sites(source_root)
    assert not sites, "Solver-selection sites outside adapters/migrations:\n" + "\n".join(
        f"{site.path.relative_to(source_root)}:{site.line}: {site.kind}" for site in sites
    )


def test_core_has_no_solver_selection_sites():
    """Walk the full head population, including every surviving T7 module."""
    _assert_boundary(SOURCE_ROOT)


@pytest.mark.parametrize(
    ("source", "kind"),
    [
        ('value = model == "triton"', "cmp"),
        ('value = "swmm_only" != family', "cmp"),
        ('value = model in ["triton", "swmm"]', "cmp"),
        ('value = model not in ("triton", "swmm")', "cmp"),
        ('value = model in {"triton", "swmm"}', "cmp"),
        ('value = {"triton": 1, "swmm": 2}', "dict"),
        ('value = ["triton", "swmm"]', "coll"),
        ('value = ("triton_only", "swmm_only")', "coll"),
        ('value = {"triton_only", "swmm_only"}', "coll"),
        ('models = ["triton", "swmm"]\nvalue = model in models', "coll"),
        ('value: Literal["triton", "tritonswmm", "swmm"]', "lit"),
        ('value: typing.Literal["triton", "tritonswmm", "swmm"]', "lit"),
        ('value: Literal["triton", "tritonswmm"]', "lit"),
        ('value: Literal["triton_only", "swmm_only"]', "lit"),
        *[(f"value = config.{toggle}", "read") for toggle in sorted(TOGGLES)],
        *[(f"value = {toggle!r}", "str") for toggle in sorted(TOGGLES)],
    ],
)
def test_each_forbidden_shape_fails_the_walk(tmp_path, source, kind):
    module = tmp_path / "planted.py"
    module.write_text(source + "\n", encoding="utf-8")
    assert [site.kind for site in _boundary_sites(tmp_path)] == [kind]
    with pytest.raises(AssertionError, match=rf"planted.py:1: {kind}"):
        _assert_boundary(tmp_path)


def test_registry_supplies_the_key_set(tmp_path, monkeypatch):
    monkeypatch.setattr(registry, "keys", lambda: ("freshone", "freshtwo"))
    module = tmp_path / "new_keys.py"
    module.write_text(
        'a = model == "freshone"\nb = {"freshone": 1, "freshtwo": 2}\n'
        'c = ["freshone", "freshtwo"]\nd: Literal["freshone", "freshtwo"]\n',
        encoding="utf-8",
    )
    assert [site.kind for site in _boundary_sites(tmp_path)] == ["cmp", "dict", "coll", "lit"]


def test_only_the_two_whole_packages_are_excluded(tmp_path):
    for relative in (
        "adapters/planted.py",
        "adapters/nested/planted.py",
        "version_migration/context.py",
        "version_migration/versions/V0035.py",
    ):
        module = tmp_path / relative
        module.parent.mkdir(parents=True, exist_ok=True)
        module.write_text('value = "toggle_triton_model"\n', encoding="utf-8")
        assert _sites(module), "The excluded text would otherwise be a site"
    _assert_boundary(tmp_path)
    # A nested namesake is core, not an exemption for a third package.
    module = tmp_path / "other" / "adapters" / "planted.py"
    module.parent.mkdir(parents=True)
    module.write_text('value = "toggle_triton_model"\n', encoding="utf-8")
    assert [(site.path, site.line) for site in _boundary_sites(tmp_path)] == [(module, 1)]


def test_non_sites_are_not_counted(tmp_path):
    module = tmp_path / "neutral.py"
    module.write_text(
        '# model == "triton"\nvalue = "triton"\nsingle = ["triton"]\n'
        'repeated = ["triton", "triton"]\none_key = {"triton": 1}\n'
        'ordinary: Literal["serial", "openmp"]\nconfig.toggle_triton_model = False\n',
        encoding="utf-8",
    )
    _assert_boundary(tmp_path)


@pytest.mark.parametrize(("name", "line", "kind"), [("swmm_output_parser.py", 308, "cmp"), ("cli.py", 2598, "coll")])
def test_original_base_sites_fail_the_walk(tmp_path, name, line, kind):
    """Read the original base files; never check out or execute old source."""
    source = subprocess.run(
        ["git", "show", f"{BASE_COMMIT}:src/hhemt/{name}"],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    ).stdout
    module = tmp_path / name
    module.write_text(source, encoding="utf-8")
    assert Site(module, line, kind) in _boundary_sites(tmp_path)
    with pytest.raises(AssertionError, match=rf"{name}:{line}: {kind}"):
        _assert_boundary(tmp_path)
