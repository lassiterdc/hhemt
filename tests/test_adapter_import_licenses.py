"""DR-14: check direct adapter imports without loading adapters or optional packages.

Function-local dependencies count; TYPE_CHECKING bodies do not. This repository
guard checks package metadata, not transitive dependencies or solver executables.
"""

from __future__ import annotations

import ast
import re
import sys
from email.message import Message
from importlib import metadata
from pathlib import Path

import pytest

_ADAPTERS = Path(__file__).resolve().parents[1] / "src" / "hhemt" / "adapters"
_FORBIDDEN = re.compile(r"\bA?GPL-3\.0-only\b", re.IGNORECASE)
_V3_CLASSIFIER = re.compile(r"GNU (?:Affero )?General Public License v3\b", re.IGNORECASE)
_OR_LATER = re.compile(r"or[ -]later", re.IGNORECASE)


class _RuntimeImports(ast.NodeVisitor):
    """Collect absolute import roots, including nested functions and classes."""

    def __init__(self) -> None:
        self.names: set[str] = set()

    def visit_Import(self, node: ast.Import) -> None:
        self.names.update(alias.name.split(".")[0] for alias in node.names)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.level == 0 and node.module:
            self.names.add(node.module.split(".")[0])

    def visit_If(self, node: ast.If) -> None:
        type_checking = (isinstance(node.test, ast.Name) and node.test.id == "TYPE_CHECKING") or (
            isinstance(node.test, ast.Attribute) and node.test.attr == "TYPE_CHECKING"
        )
        if not type_checking:
            for statement in node.body:
                self.visit(statement)
        for statement in node.orelse:
            self.visit(statement)


def _license_problem(info: Message) -> str | None:
    """Ignore placeholder License values rather than treating them as a declaration."""
    expressions = info.get_all("License-Expression", [])
    licenses = [
        value for value in info.get_all("License", []) if value.strip().casefold() not in {"", "unknown", "none"}
    ]
    classifiers = [value for value in info.get_all("Classifier", []) if value.startswith("License ::")]
    fields = expressions + licenses + classifiers
    if not any(value.strip() for value in fields):
        return "no license metadata"
    for value in expressions + licenses:
        if _FORBIDDEN.search(value):
            return f"forbidden license: {value}"
    for value in classifiers:
        if _V3_CLASSIFIER.search(value) and not _OR_LATER.search("\n".join(fields)):
            return f"forbidden license classifier: {value}"
    return None


def _assert_adapter_import_licenses(adapters: Path) -> None:
    distributions = metadata.packages_distributions()
    failures: list[str] = []
    for path in sorted(adapters.rglob("*.py")):
        imports = _RuntimeImports()
        imports.visit(ast.parse(path.read_text(encoding="utf-8"), filename=str(path)))
        module = ".".join(("hhemt", "adapters", *path.relative_to(adapters).with_suffix("").parts))
        for name in sorted(imports.names - sys.stdlib_module_names - {"hhemt"}):
            owners = distributions.get(name, [])
            if not owners:
                failures.append(f"{module}: {name} (unresolved distribution): no license metadata")
            for distribution in owners:
                try:
                    problem = _license_problem(metadata.metadata(distribution))
                except metadata.PackageNotFoundError:
                    problem = "no license metadata (distribution not installed)"
                if problem:
                    failures.append(f"{module}: {distribution}: {problem}")
    assert not failures, "Adapter import license violations:\n" + "\n".join(failures)


def test_adapter_import_licenses() -> None:
    assert _ADAPTERS.is_dir(), f"Adapter source directory missing: {_ADAPTERS}"
    _assert_adapter_import_licenses(_ADAPTERS)


@pytest.mark.parametrize(
    "fields, forbidden",
    [
        ({"License-Expression": "GPL-3.0-only"}, True),
        ({"License-Expression": "AGPL-3.0-only"}, True),
        ({"License": "Package licensed under GPL-3.0-only."}, True),
        ({"License": "AGPL-3.0-only"}, True),
        ({"Classifier": "License :: OSI Approved :: GNU General Public License v3 (GPLv3)"}, True),
        ({"Classifier": "License :: OSI Approved :: GNU Affero General Public License v3"}, True),
        ({}, True),
        ({"License": "   "}, True),
        ({"Classifier": "Programming Language :: Python :: 3"}, True),
        ({"License-Expression": "MIT"}, False),
        ({"License": "BSD-3-Clause"}, False),
        ({"License-Expression": "GPL-3.0-or-later"}, False),
        ({"License-Expression": "AGPL-3.0-or-later"}, False),
        ({"Classifier": "License :: OSI Approved :: GNU General Public License v3 or later (GPLv3+)"}, False),
        (
            {
                "License-Expression": "AGPL-3.0-or-later",
                "Classifier": "License :: OSI Approved :: GNU Affero General Public License v3",
            },
            False,
        ),
    ],
)
def test_license_metadata_policy(fields: dict[str, str], forbidden: bool) -> None:
    info = Message()
    for key, value in fields.items():
        info[key] = value
    assert (_license_problem(info) is not None) == forbidden


@pytest.mark.parametrize("license_expression", ["GPL-3.0-only", "AGPL-3.0-only", None])
@pytest.mark.parametrize(
    "import_statement", ["import fake_adapter_dependency.submodule", "from fake_adapter_dependency import api"]
)
def test_temporary_adapter_reports_module_and_distribution(tmp_path, monkeypatch, license_expression, import_statement):
    adapter = tmp_path / "nested" / "example.py"
    adapter.parent.mkdir()
    adapter.write_text(f"def prepare():\n    {import_statement}\n", encoding="utf-8")
    info = Message()
    if license_expression is not None:
        info["License-Expression"] = license_expression
    monkeypatch.setattr(metadata, "packages_distributions", lambda: {"fake_adapter_dependency": ["fake-distribution"]})
    monkeypatch.setattr(metadata, "metadata", lambda name: info)
    with pytest.raises(AssertionError, match=r"hhemt\.adapters\.nested\.example: fake-distribution:"):
        _assert_adapter_import_licenses(tmp_path)


def test_import_traversal_includes_runtime_and_skips_type_checking() -> None:
    imports = _RuntimeImports()
    imports.visit(
        ast.parse(
            "import runtime.module as alias\n"
            "from external.submodule import api\n"
            "from .relative import local\n"
            "if TYPE_CHECKING:\n"
            "    import type_only\n"
            "else:\n"
            "    import runtime_else\n"
            "if typing.TYPE_CHECKING:\n"
            "    import other_type_only\n"
            "class Adapter:\n"
            "    async def prepare(self):\n"
            "        import function_local\n"
            "try:\n"
            "    import optional\n"
            "except ImportError:\n"
            "    import fallback\n"
        )
    )
    assert imports.names == {"runtime", "external", "runtime_else", "function_local", "optional", "fallback"}


def test_checks_every_distribution_for_a_shared_import_root(tmp_path, monkeypatch):
    (tmp_path / "example.py").write_text("import namespace_package\n", encoding="utf-8")
    permitted = Message()
    permitted["License-Expression"] = "MIT"
    forbidden = Message()
    forbidden["License-Expression"] = "GPL-3.0-only"
    monkeypatch.setattr(metadata, "packages_distributions", lambda: {"namespace_package": ["permitted", "forbidden"]})
    monkeypatch.setattr(metadata, "metadata", {"permitted": permitted, "forbidden": forbidden}.__getitem__)
    with pytest.raises(AssertionError, match="hhemt.adapters.example: forbidden:"):
        _assert_adapter_import_licenses(tmp_path)


def test_stdlib_internal_and_type_only_imports_need_no_distribution(tmp_path, monkeypatch):
    (tmp_path / "example.py").write_text(
        "import ast\nimport hhemt.adapters.base\nfrom .base import Adapter\n"
        "if TYPE_CHECKING:\n    import unavailable\n"
        "if typing.TYPE_CHECKING:\n    from unavailable_too import API\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(metadata, "packages_distributions", dict)
    _assert_adapter_import_licenses(tmp_path)


@pytest.mark.parametrize("value", ["UNKNOWN", "None"])
def test_placeholder_license_counts_as_no_metadata(value):
    info = Message()
    info["License"] = value
    assert _license_problem(info) == "no license metadata"
