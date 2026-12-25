"""Cluster-only membership: the readers, the verdicts, the summary writer and the entry points.

The problem: the hosted and local workstation test jobs need one reviewed list of the tests that need a scheduler, a
GPU, more than one node or module-provided MPI, and a cluster test that is absent from such a list skips instead of
failing, so an omission is silent. This module computes, from one collecting child's report
(``tests/test_build_request_census.py``), whether that list is complete: it accounts the population of collected
tests (DR-1), finds every gate site and every path the walk cannot follow (DR-3, DR-5), checks the evidence
table that classifies them (DR-4), checks each exemption (DR-6), reads the list itself (DR-7), writes the verdict
summary in its one canonical form (DR-9) and drafts the first candidate from a discovery report (DR-14).

What it decides, in order:

1. POPULATION. The child's collection is accepted as the population only when nothing could have shrunk it: no
   skipped or failed collector, no deselection, no generated item missing from the final list, no duplicate id, no
   tracked test file or test definition with no item, no joint case of the declared parametrize domain missing, no
   generated argument with no declared group, no declared count that differs from the source, and no foreign
   ``tryfirst`` wrapper on the generation hooks. Any of these makes the population UNPROVEN, never a smaller one.
2. SITES. Every discovered gate site has one row of ``tests/cluster_membership_evidence.toml``: a cluster class, or a
   non-cluster ground with a witness this module checks against the tree. A row whose site is gone or whose quote no
   longer occurs there is stale.
3. HOLES. A call the walk cannot resolve, a value call, a computed ``getfixturevalue`` and a call into a module with no
   ``[[external]]`` row is a hole; a hole is resolved by a checked row or it is unproven.
4. MEMBERSHIP. A node outside C that reaches a cluster-class site is a missing member unless an ``[[exemption]]`` row
   shows, by a checked witness, that this node does not take the gated path. A node in C must reach the site its
   evidence names, with the class its capability names.

Certification needs zero violations and zero blocking unproven entries on a clean committed tree. An unproven entry
blocks only when a node outside C reaches it.

Not established: the walk is static. A path it cannot bound is reported as a hole, never assumed away; an attribute
call on an object whose type the walk cannot know resolves only by its called name, so a gate-bearing function reached
through such a call under a different name is invisible to it.

The module imports the standard library only, so ``python tests/_cluster_membership.py --projection-check`` runs in an
isolated environment that holds pytest-admission and no ``hhemt``.
"""

from __future__ import annotations

import argparse
import ast
import collections
import fnmatch
import functools
import hashlib
import importlib.metadata
import itertools
import json
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

CLUSTER_CLASSES = ("gpu", "scheduler", "multi-node", "module-mpi")
GROUNDS = (
    "optional-import",
    "env-flag",
    "venue-token",
    "data-absent",
    "platform",
    "unconditional",
    "guarded-launch",
)
HOLE_GROUND = "literal-domain"
CATALOGUE_PATH = "tests/cluster_only_nodes.toml"
EVIDENCE_PATH = "tests/cluster_membership_evidence.toml"
VERDICT_ARTIFACT = ".pytest_cache/cluster_membership.json"
SUMMARY_ARTIFACT = ".pytest_cache/cluster_membership_summary.json"
DISCOVERY_ARTIFACT = ".pytest_cache/cluster_discovery.json"

# The class a capability token suggests. Each is a refusal aid and a hint, never a ground.
_TOKEN_CLASS = {
    "sbatch": "scheduler",
    "srun": "scheduler",
    "salloc": "scheduler",
    "squeue": "scheduler",
    "sacct": "scheduler",
    "scancel": "scheduler",
    "mpirun": "module-mpi",
    "mpiexec": "module-mpi",
    "module": "module-mpi",
    "nvidia-smi": "gpu",
    "rocm-smi": "gpu",
    "nvcc": "gpu",
    "nvidia": "gpu",
    "cuda": "gpu",
}
_FRAMEWORK_MODULES = frozenset({"pytest", "_pytest"})
_VENUE_ENV = "HHEMT_COMPILE_VENUE"
_PLATFORM_READS = frozenset({"sys.platform", "os.name"})

_CATALOGUE_FIELDS = frozenset({"id", "capability", "evidence", "retention", "retention_quote"})
_EVIDENCE_TABLES = {
    "site": ({"file", "qualname", "callee", "ordinal", "class", "quote"}, {"module", "variable", "path", "fixture"}),
    "hole": ({"file", "qualname", "kind", "ordinal", "witness", "quote"}, set()),
    "exemption": ({"id", "site", "category", "quote"}, {"param", "value"}),
    "external": ({"module", "witness"}, set()),
    "unproven": ({"kind", "key", "reason", "nodes"}, set()),
}

# The kinds the verdict reports, with their units (tables file: verdict-outcomes).
KIND_UNIT = {
    "skipped collector": "collectors",
    "failed collector": "collectors",
    "deselected": "items",
    "silent removal": "items",
    "dropped tracked test file": "files",
    "dropped test definition": "definitions",
    "missing joint case": "cases",
    "joint domain not expressible as a product": "definitions",
    "undeclared generated argument": "arguments",
    "declared count differs from source": "arguments",
    "foreign tryfirst generation wrapper": "hook implementations",
    "duplicate id": "ids",
    "unclassified site": "sites",
    "stale row": "rows",
    "unproven site reached by a non-member": "sites",
    "unproven hole reached by a non-member": "calls",
    "unproven exemption": "rows",
    "ambiguous mark reason": "reasons",
    "external module with no row": "modules",
    "missing member": "nodes",
    "stale C row": "rows",
    "C row evidence not reached": "rows",
    "stale exemption": "rows",
    "exemption for a member": "rows",
    "class mismatch": "rows",
    "dirty or foreign tree": "runs",
    "[[unproven]] row whose node set differs": "rows",
    "stale [[unproven]] row": "rows",
    "[[unproven]] row for a population fault": "rows",
    "accounted remainder entry": "entries",
    "remainder node": "nodes",
}
POPULATION_KINDS = frozenset(
    {
        "skipped collector",
        "failed collector",
        "deselected",
        "silent removal",
        "dropped tracked test file",
        "dropped test definition",
        "missing joint case",
        "joint domain not expressible as a product",
        "undeclared generated argument",
        "declared count differs from source",
        "foreign tryfirst generation wrapper",
        "duplicate id",
    }
)
# Kinds that are a definite repair for the builder; every other blocking kind is an entry the verifier cannot resolve.
_VIOLATION_KINDS = frozenset(
    {
        "unclassified site",
        "stale row",
        "missing member",
        "stale C row",
        "C row evidence not reached",
        "stale exemption",
        "exemption for a member",
        "class mismatch",
        "dirty or foreign tree",
        "[[unproven]] row whose node set differs",
        "stale [[unproven]] row",
        "[[unproven]] row for a population fault",
    }
)
# The entry kinds an [[unproven]] row may name, as the row's ``kind`` field.
_ACCOUNTABLE_ROW_KINDS = frozenset({"site", "hole", "external", "mark reason"})


class CatalogueError(ValueError):
    """C is not a well-formed list."""


class EvidenceError(ValueError):
    """The evidence table is not well formed."""


# ---- readers ----------------------------------------------------------------------------------------------------


def read_catalogue(text: str, repo_root: Path | None = None) -> list[dict]:
    """Read C: an array of ``[[node]]`` tables, or the explicit empty line ``node = []``.

    Refuses a blank file, a missing ``node`` key, an unknown field, a duplicate id, a capability outside the four
    classes, an empty evidence field, a retention value other than ``provisional``, a retention or retention_quote
    without its partner, and (with ``repo_root``) a retention_quote that does not occur in the node's file. Whether an
    id is a collected node id is the verdict's question, not the reader's.
    """
    if not text.strip():
        raise CatalogueError("C is a blank file; an empty list is written as the line `node = []`")
    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        raise CatalogueError(f"C is not valid TOML: {exc}") from exc
    extra = sorted(set(data) - {"node"})
    if extra:
        raise CatalogueError(f"C has unknown top-level key(s) {extra}")
    if "node" not in data:
        raise CatalogueError("C has no `node` key; an empty list is written as the line `node = []`")
    rows = data["node"]
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        raise CatalogueError("`node` must be an array of tables")
    seen: set[str] = set()
    for row in rows:
        unknown = sorted(set(row) - _CATALOGUE_FIELDS)
        if unknown:
            raise CatalogueError(f"C row {row.get('id')!r} has unknown field(s) {unknown}")
        for field in ("id", "capability"):
            if not isinstance(row.get(field), str) or not row[field].strip():
                raise CatalogueError(f"C row {row.get('id')!r} has an empty or missing `{field}`")
        if row["id"] in seen:
            raise CatalogueError(f"C holds the id {row['id']!r} twice")
        seen.add(row["id"])
        if row["capability"] not in CLUSTER_CLASSES:
            raise CatalogueError(
                f"C row {row['id']!r}: capability {row['capability']!r} is not one of {CLUSTER_CLASSES}"
            )
        if not isinstance(row.get("evidence"), str) or not row["evidence"].strip():
            raise CatalogueError(f"C row {row['id']!r} has an empty or missing `evidence`")
        if ("retention" in row) != ("retention_quote" in row):
            raise CatalogueError(f"C row {row['id']!r}: `retention` and `retention_quote` come together")
        if "retention" in row:
            if row["retention"] != "provisional":
                raise CatalogueError(f'C row {row["id"]!r}: retention must be "provisional", not {row["retention"]!r}')
            quote = row["retention_quote"]
            if not isinstance(quote, str) or not quote.strip():
                raise CatalogueError(f"C row {row['id']!r}: retention_quote is empty")
            if repo_root is not None:
                path = Path(repo_root) / row["id"].split("::")[0]
                if not path.is_file() or quote not in path.read_text(encoding="utf-8"):
                    raise CatalogueError(f"C row {row['id']!r}: retention_quote does not occur in {path.name}")
    return rows


def read_evidence(text: str) -> dict[str, list[dict]]:
    """Read the evidence table: ``[[site]]``, ``[[hole]]``, ``[[exemption]]``, ``[[external]]`` rows (may be empty)."""
    data = tomllib.loads(text) if text.strip() else {}
    unknown = sorted(set(data) - set(_EVIDENCE_TABLES))
    if unknown:
        raise EvidenceError(f"the evidence table has unknown table(s) {unknown}")
    tables: dict[str, list[dict]] = {}
    for name, (required, optional) in _EVIDENCE_TABLES.items():
        rows = data.get(name, [])
        for row in rows:
            missing = sorted(required - set(row))
            extra = sorted(set(row) - required - optional)
            if missing or extra:
                raise EvidenceError(f"a [[{name}]] row {row} has missing {missing} and unknown {extra} field(s)")
        tables[name] = rows
    return tables


def _toml_value(value: object) -> str:
    """A TOML basic string or integer for one value, or a multi-line array of strings for a list."""
    if isinstance(value, list):
        return "[\n" + "".join(f"  {json.dumps(str(v))},\n" for v in value) + "]"
    if isinstance(value, int) and not isinstance(value, bool):
        return str(value)
    return json.dumps(str(value))


def render_evidence(tables: dict[str, list[dict]]) -> str:
    """The evidence table as TOML text, rows in the given order."""
    lines: list[str] = []
    for name in _EVIDENCE_TABLES:
        for row in tables.get(name, []):
            lines.append(f"[[{name}]]")
            lines.extend(f"{key} = {_toml_value(value)}" for key, value in row.items())
            lines.append("")
    return "\n".join(lines)


def render_catalogue(rows: list[dict]) -> str:
    """C as TOML text: the explicit empty line for no rows, else one ``[[node]]`` table per row."""
    if not rows:
        return "node = []\n"
    lines: list[str] = []
    for row in rows:
        lines.append("[[node]]")
        lines.extend(f"{key} = {_toml_value(value)}" for key, value in row.items())
        lines.append("")
    return "\n".join(lines)


# ---- the repository: tracked files, norecursedirs, the lock ------------------------------------------------------


def _tracked(root: Path) -> list[str]:
    """Every tracked path of the repository at ``root``, posix and relative; every file when it is not a repository."""
    proc = subprocess.run(["git", "ls-files", "-z"], cwd=root, capture_output=True, text=True, check=False)
    if proc.returncode == 0:
        return sorted(p for p in proc.stdout.split("\0") if p)
    return sorted(p.relative_to(root).as_posix() for p in Path(root).rglob("*") if p.is_file())


_DEFAULT_NORECURSE = (".*", "*.egg", "build", "CVS", "_darcs", "{arch}", "dist", "node_modules", "venv")


def _norecursedirs(root: Path) -> tuple[str, ...]:
    """The ``norecursedirs`` patterns pytest uses at ``root``: pyproject, pytest.ini, else its defaults."""
    pyproject = root / "pyproject.toml"
    if pyproject.is_file():
        options = tomllib.loads(pyproject.read_text(encoding="utf-8")).get("tool", {}).get("pytest", {})
        found = options.get("ini_options", {}).get("norecursedirs")
        if isinstance(found, list):
            return tuple(found)
    ini = root / "pytest.ini"
    if ini.is_file():
        match = re.search(r"^norecursedirs\s*=\s*(.+)$", ini.read_text(encoding="utf-8"), re.MULTILINE)
        if match:
            return tuple(match.group(1).split())
    return _DEFAULT_NORECURSE


def _normalize(name: str) -> str:
    """A distribution name as the lock spells it."""
    return re.sub(r"[-_.]+", "-", name).lower()


@functools.cache
def _providing_distributions(top: str) -> frozenset[str]:
    """The normalized distributions that provide a top-level name, from the installed metadata (read once)."""
    try:
        return frozenset(_normalize(d) for d in _distribution_map().get(top, []))
    except Exception:  # noqa: BLE001 -- an unreadable metadata store only narrows the witness
        return frozenset()


@functools.cache
def _distribution_map() -> dict[str, list[str]]:
    """``importlib.metadata.packages_distributions()``, which scans every installed distribution, read once."""
    return importlib.metadata.packages_distributions()


@functools.cache
def _locked_from(path: str, mtime_ns: int, size: int) -> frozenset[str]:
    """The distributions one ``uv.lock`` holds, keyed by its identity on disk so an edited lock is re-read."""
    packages = tomllib.loads(Path(path).read_text(encoding="utf-8")).get("package", [])
    return frozenset(_normalize(p["name"]) for p in packages if "name" in p)


def locked_distributions(root: Path) -> set[str]:
    """The distribution names ``uv.lock`` holds, normalized; empty when there is no lock."""
    lock = Path(root) / "uv.lock"
    if not lock.is_file():
        return set()
    stat = lock.stat()
    return set(_locked_from(str(lock), stat.st_mtime_ns, stat.st_size))


def module_is_locked(module: str, root: Path) -> bool:
    """True when the distribution that provides ``module``'s top-level name is locked in ``uv.lock``."""
    top = module.split(".")[0]
    names = {_normalize(top), _normalize(top.replace("_", "-"))}
    names |= _providing_distributions(top)
    return bool(names & locked_distributions(root))


# ---- the population (DR-1) ---------------------------------------------------------------------------------------


def _parametrize_literals(decorators: list[ast.expr]) -> list[tuple[tuple[str, ...], int]]:
    """The (argument names, row count) of every parametrize decorator whose values are a literal list or tuple."""
    found = []
    for decorator in decorators:
        if not isinstance(decorator, ast.Call):
            continue
        func = decorator.func
        if not (getattr(func, "attr", "") == "parametrize" or getattr(func, "id", "") == "parametrize"):
            continue
        args = list(decorator.args)
        names = args[0] if args else next((k.value for k in decorator.keywords if k.arg == "argnames"), None)
        values = args[1] if len(args) > 1 else next((k.value for k in decorator.keywords if k.arg == "argvalues"), None)
        if (
            isinstance(names, ast.Constant)
            and isinstance(names.value, str)
            and isinstance(values, (ast.List, ast.Tuple))
            and not any(isinstance(e, ast.Starred) for e in values.elts)
        ):
            found.append((tuple(n.strip() for n in names.value.split(",") if n.strip()), len(values.elts)))
    return found


def test_definitions(path: Path) -> dict[tuple[str | None, str], list[tuple[tuple[str, ...], int]]]:
    """The test definitions of one file, read from its syntax tree: ``(class or None, name)`` to its literal domains.

    A definition is a module-level function named ``test*`` or a method named ``test*`` of a module-level class named
    ``Test*``; a later definition of a name replaces an earlier one. Class decorators and a module-level ``pytestmark``
    parametrize apply to the methods and functions they cover.
    """
    tree = ast.parse(path.read_text(encoding="utf-8"))
    module_marks: list[ast.expr] = []
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", "") == "pytestmark" for t in node.targets):
            value = node.value
            module_marks.extend(value.elts if isinstance(value, (ast.List, ast.Tuple)) else [value])
    found: dict[tuple[str | None, str], list[tuple[tuple[str, ...], int]]] = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test"):
            found[(None, node.name)] = _parametrize_literals([*node.decorator_list, *module_marks])
        elif isinstance(node, ast.ClassDef) and node.name.startswith("Test"):
            for child in node.body:
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)) and child.name.startswith("test"):
                    found[(node.name, child.name)] = _parametrize_literals(
                        [*child.decorator_list, *node.decorator_list, *module_marks]
                    )
    return found


def _entry(kind: str, ident: str, detail: str = "", **extra) -> dict:
    """One verdict entry: its kind, the thing it is about, its unit and a one-line detail."""
    return {"kind": kind, "id": ident, "unit": KIND_UNIT[kind], "detail": detail, **extra}


def ids_digest(ids: list[str]) -> str:
    """The sha256 of the sorted ids joined by newlines with one final newline."""
    return hashlib.sha256(("\n".join(ids) + "\n").encode("utf-8")).hexdigest()


def population_verdict(report: dict, repo_root: Path, child_returncode: int = 0) -> dict:
    """Account the child's collection; every refusal is an unproven entry, never a smaller population.

    Returns ``{"entries": [...], "ids": [...], "count", "digest"}``; ``entries`` are the refusals of rules (a) to (j).
    """
    root = Path(repo_root)
    entries: list[dict] = []
    final_ids = [node["id"] for node in report["nodes"]]
    final = set(final_ids)

    reports = report.get("collect_reports", [])
    for rep in reports:
        kind = "skipped collector" if rep["outcome"] == "skipped" else "failed collector"
        entries.append(_entry(kind, rep["id"], rep.get("reason", "")))
    if child_returncode != 0 and not reports:
        entries.append(_entry("failed collector", f"collecting child exit {child_returncode}", "no collector report"))

    deselected = report.get("deselected_ids", [])
    for ident in deselected:
        entries.append(_entry("deselected", ident))
    if report.get("deselected", 0) and not deselected:
        entries.append(_entry("deselected", "<unnamed>", f"{report['deselected']} item(s)"))

    generated = report.get("generated", [])
    for ident in sorted({g["id"] for g in generated} - final - set(deselected)):
        entries.append(
            _entry(
                "silent removal", ident, "generated by pytest, absent from the final item list, not reported deselected"
            )
        )

    seen: set[str] = set()
    for ident in final_ids:
        if ident in seen:
            entries.append(_entry("duplicate id", ident))
        seen.add(ident)

    by_key: dict[str, list[dict]] = {}
    for item in generated:
        by_key.setdefault(item["key"], []).append(item)
    files_with_items = {ident.split("::")[0] for ident in final}
    tests_dir = (report.get("tests_dir") or "tests").rstrip("/")
    ignored = _norecursedirs(root)
    for rel in _tracked(root):
        parts = rel.split("/")
        if tests_dir not in (".", "") and not rel.startswith(tests_dir + "/"):
            continue
        name = parts[-1]
        if not (fnmatch.fnmatch(name, "test_*.py") or fnmatch.fnmatch(name, "*_test.py")):
            continue
        if any(fnmatch.fnmatch(part, pattern) for part in parts[:-1] for pattern in ignored):
            continue
        definitions = test_definitions(root / rel)
        if rel not in files_with_items:
            if definitions:
                detail = f"defines {len(definitions)} test definition(s), yields no item"
                entries.append(_entry("dropped tracked test file", rel, detail))
            continue
        for (cls, func), literals in sorted(definitions.items(), key=lambda kv: (kv[0][0] or "", kv[0][1])):
            key = f"{rel}::{cls}::{func}" if cls else f"{rel}::{func}"
            items = by_key.get(key, [])
            in_final = [i for i in items if i["id"] in final]
            if not in_final:
                entries.append(_entry("dropped test definition", key, "no item in the final list"))
            _check_domain(report, key, items, in_final, literals, entries)

    for wrapper in report.get("foreign_wrappers", []):
        entries.append(_entry("foreign tryfirst generation wrapper", f"{wrapper['hook']}:{wrapper['plugin']}"))

    ids = sorted(final)
    return {"entries": entries, "ids": ids, "count": len(ids), "digest": ids_digest(ids)}


def _check_domain(
    report: dict, key: str, items: list[dict], in_final: list[dict], literals: list, entries: list
) -> None:
    """Rules (g), (h) and (i) for one test definition: joint cases, undeclared arguments, declared counts."""
    domain = report.get("domains", {}).get(key)
    if domain is None:
        if items:
            entries.append(
                _entry("joint domain not expressible as a product", key, "no generation domain was snapshotted")
            )
        return
    if domain.get("error"):
        detail = f"the domain could not be read: {domain['error']}"
        entries.append(_entry("joint domain not expressible as a product", key, detail))
        return
    groups = domain["groups"]
    declared = {name for group in groups for name in group["names"]}
    for name in sorted({name for item in items for name in item["params"]} - declared):
        entries.append(
            _entry("undeclared generated argument", f"{key}:{name}", "added by a hook; it has no independent bound")
        )
    for names, count in literals:
        for group in groups:
            if group["kind"] == "mark" and tuple(group["names"]) == names and group["count"] != count:
                detail = f"snapshot {group['count']}, source {count}"
                entries.append(_entry("declared count differs from source", f"{key}:{','.join(names)}", detail))
    if any(group["count"] is None or not group["names"] for group in groups):
        entries.append(_entry("joint domain not expressible as a product", key, "a group has no countable values"))
        return
    # A group with no rows is an empty parameter set: pytest generates one skipped item, so it constrains nothing.
    active = [i for i, group in enumerate(groups) if group["count"] > 0]
    expected = collections.Counter(itertools.product(*[groups[i]["rows"] for i in active]))

    def cases(source: list[dict]) -> collections.Counter | None:
        found: collections.Counter = collections.Counter()
        for item in source:
            row = tuple(item["case"][i] for i in active)
            if None in row:
                return None
            found[row] += 1
        return found

    def label(case: tuple[str, ...]) -> str:
        return str(tuple(groups[i]["rows"].index(k) for i, k in zip(active, case, strict=True)))

    observed = cases(items)
    visible = cases(in_final) if in_final else observed
    if observed is None or visible is None:
        entries.append(
            _entry("joint domain not expressible as a product", key, "an item does not bind every declared name")
        )
        return
    extra = observed - expected
    if extra:
        entries.append(
            _entry(
                "joint domain not expressible as a product",
                key,
                f"{sum(extra.values())} generated case(s) outside the product",
            )
        )
    if groups:
        for case in sorted(expected - visible):
            entries.append(_entry("missing joint case", f"{key}{label(case)}", "of the declared parametrize product"))


# ---- the model: sites, reach, rows --------------------------------------------------------------------------------


def _row_key(row: dict) -> str:
    """The site key a ``[[site]]`` row names."""
    return f"{row['file']}::{row['qualname']}::{row['callee']}#{row['ordinal']}"


def _hole_key(row: dict) -> str:
    """The hole key a ``[[hole]]`` row names."""
    return f"{row['file']}::{row['qualname']}::{row['kind']}#{row['ordinal']}"


def _quote_at(quote: str, site: dict) -> bool:
    """True when ``quote`` occurs at ``site``: its source line, its call text or one of its guards."""
    return bool(quote) and (
        quote in site["quote"] or quote in site["text"] or any(quote in g["expr"] for g in site.get("guards", []))
    )


_GRAMMAR = (
    ast.Expression,
    ast.Compare,
    ast.BoolOp,
    ast.UnaryOp,
    ast.Not,
    ast.And,
    ast.Or,
    ast.Name,
    ast.Load,
    ast.Constant,
    ast.Tuple,
    ast.List,
    ast.Set,
    ast.Eq,
    ast.NotEq,
    ast.In,
    ast.NotIn,
)


def _evaluate_guard(expr: str, params: dict) -> bool | None:
    """Evaluate a guard over the parametrize arguments and literals only; None when it is outside that grammar."""
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError:
        return None
    for sub in ast.walk(tree):
        if not isinstance(sub, _GRAMMAR):
            return None
        if isinstance(sub, ast.UnaryOp) and not isinstance(sub.op, ast.Not):
            return None
        if isinstance(sub, ast.Name) and sub.id not in params:
            return None
    return bool(eval(compile(tree, "<guard>", "eval"), {"__builtins__": {}}, dict(params)))  # noqa: S307 -- grammar-checked


class _Model:
    """The report, the evidence and C joined: every lookup the verdict makes."""

    def __init__(self, report: dict, root: Path, evidence: dict, catalogue: list[dict], discovery: bool = False):
        """Index the sites, the rows and the exemptions; nothing is evaluated yet."""
        self.report = report
        self.root = Path(root)
        self.discovery = discovery
        self.functions: dict[str, dict] = report["functions"]
        self.nodes: dict[str, dict] = {n["id"]: n for n in report["nodes"]}
        self.catalogue = catalogue
        self.c_ids = {row["id"] for row in catalogue}
        self.evidence = evidence
        self.tokens = set(report.get("capability_tokens", [])) | {"nvidia", "cuda"}
        self.sites: dict[str, dict] = {}
        self.function_sites: dict[str, list[str]] = {}
        for fkey, facts in self.functions.items():
            for site in facts["sites"]:
                self.sites[site["key"]] = site
                self.function_sites.setdefault(fkey, []).append(site["key"])
        self.module_sites: dict[str, list[str]] = {}
        for rel, sites in report.get("modules", {}).items():
            for site in sites:
                self.sites[site["key"]] = site
                self.module_sites.setdefault(rel, []).append(site["key"])
        self.rows: dict[str, dict] = {}
        self.duplicate_rows: list[str] = []
        for row in evidence["site"]:
            key = _row_key(row)
            if key in self.rows:
                self.duplicate_rows.append(key)
            self.rows[key] = row
        self.stale_rows = {
            key
            for key, row in self.rows.items()
            if key not in self.sites or not _quote_at(row["quote"], self.sites[key])
        }
        self.hole_rows = {_hole_key(r): r for r in evidence["hole"]}
        self._closure: dict[str, frozenset[str]] = {}
        self._status: dict[str, tuple[str, str]] = {}
        self._env_index: dict[str, list[dict]] | None = None
        self._tracked_cache: list[str] | None = None
        self._cluster_functions: set[str] | None = None
        self._holes: dict[str, list[dict]] = {}

    # -- reach --------------------------------------------------------------------------------

    def closure(self, root: str) -> frozenset[str]:
        """Every recorded function reachable from ``root``, ``root`` included."""
        if root not in self._closure:
            seen = {root}
            queue = [root]
            while queue:
                for callee in self.functions.get(queue.pop(), {}).get("callees", []):
                    if callee not in seen and callee in self.functions:
                        seen.add(callee)
                        queue.append(callee)
            self._closure[root] = frozenset(seen)
        return self._closure[root]

    def reach(self, node: dict) -> frozenset[str]:
        """The functions one node's walk reaches."""
        out: set[str] = set()
        for root in node["gate"]["roots"]:
            if root in self.functions:
                out |= self.closure(root)
        return frozenset(out)

    def tracked(self) -> list[str]:
        """The tracked paths, listed once."""
        if self._tracked_cache is None:
            self._tracked_cache = _tracked(self.root)
        return self._tracked_cache

    # -- site status --------------------------------------------------------------------------

    def capability_evidence(self, site: dict) -> set[str]:
        """The capability tokens a site's launch, guards and probes name, matched as whole words."""
        guards = site.get("guards", [])
        text = " ".join(
            [
                *site.get("tokens", []),
                *(g["expr"] for g in guards),
                *(lit for g in guards for lit in g.get("literals", [])),
                *(lit for g in guards for probe in g.get("fs", []) for lit in probe["literals"]),
            ]
        )
        found = set()
        for token in self.tokens:
            if token == "module" and not site.get("tokens"):
                continue
            if token in ("nvidia", "cuda"):
                if token in text.lower():
                    found.add(token)
            elif re.search(rf"(?<![\w-]){re.escape(token)}(?![\w-])", text):
                found.add(token)
        return found

    def suggested_class(self, site: dict) -> str | None:
        """The class a site's capability evidence suggests, or None."""
        for token in sorted(self.capability_evidence(site)):
            if token in _TOKEN_CLASS:
                return _TOKEN_CLASS[token]
        return None

    def status(self, key: str) -> tuple[str, str]:
        """``(state, detail)`` of one site: cluster (detail: the class), clear, unproven or unclassified."""
        if key not in self._status:
            self._status[key] = self._status_of(key)
        return self._status[key]

    def _status_of(self, key: str) -> tuple[str, str]:
        """Resolve one site against its row."""
        row = self.rows.get(key)
        if row is None or key in self.stale_rows:
            return "unclassified", "no current row"
        label = row["class"]
        if label in CLUSTER_CLASSES:
            return "cluster", label
        if label not in GROUNDS:
            return "unproven", f"class {label!r} is neither a cluster class nor a ground"
        ok, detail = self.check_ground(self.sites[key], row, label)
        return ("clear", label) if ok else ("unproven", detail)

    def check_ground(self, site: dict, row: dict, ground: str) -> tuple[bool, str]:
        """Check one non-cluster ground's witness against the tree and the site."""
        found = self.capability_evidence(site)
        if found:
            return False, f"capability token(s) {sorted(found)} present at the site"
        guards = site.get("guards", [])
        if ground == "unconditional":
            ok = not guards and site.get("depth", 0) == 0
            return ok, "" if ok else "the outcome call has an enclosing condition"
        if ground == "platform":
            ok = bool(guards)
            for guard in guards:
                calls_ok = all(c == "platform.system" or c.startswith("sys.platform.") for c in guard["calls"])
                ok = ok and not guard["env"] and not guard["fs"] and set(guard["reads"]) <= _PLATFORM_READS and calls_ok
            return ok, "" if ok else "the guard reads more than sys.platform, platform.system() and os.name"
        if ground == "optional-import":
            module = site.get("import_module") or next(iter(site.get("handler_imports") or []), None)
            module = module or next((m for g in guards for m in g.get("find_spec", [])), None)
            if not module:
                return False, "no literal module is imported, probed or guarded at the site"
            if not module_is_locked(module, self.root):
                return False, f"the distribution of {module!r} is not locked in uv.lock"
            return True, ""
        if ground in ("env-flag", "venue-token"):
            names = sorted({n for g in guards for n in g["env"]})
            if ground == "venue-token":
                probes = any(c.endswith("venue_is_permitted") for g in guards for c in g["calls"])
                if not (probes or _VENUE_ENV in names):
                    return False, "the guard neither calls venue_is_permitted nor reads HHEMT_COMPILE_VENUE"
                return self.env_witness(_VENUE_ENV)
            variable = row.get("variable") or (names[0] if len(names) == 1 else None)
            if variable is None or variable not in names:
                return False, "no literal environment variable is read by the guard"
            return self.env_witness(variable)
        if ground == "data-absent":
            return self._data_absent(row, guards)
        if ground == "guarded-launch":
            ok = any(self.probes_present(g) for g in guards)
            return ok, "" if ok else "no enclosing guard is a capability probe whose negative branch holds no outcome"
        return False, f"unknown ground {ground!r}"

    def _data_absent(self, row: dict, guards: list[dict]) -> tuple[bool, str]:
        """The path probed is a tracked repository path, or is written by a fixture the row names."""
        probes = [p for g in guards for p in g["fs"]]
        if not probes:
            return False, "the guard holds no exists, is_file or is_dir probe"
        if any(lit.startswith(("/dev/", "/proc/")) for p in probes for lit in p["literals"]):
            return False, "a path under /dev/ or /proc/ has no witness"
        path = row.get("path")
        if not path:
            return False, "the row names no tracked path"
        wanted = path.rstrip("/")
        probed = [lit for probe in probes for lit in probe["literals"]]
        if not any(wanted == lit.removeprefix("./").rstrip("/") for lit in probed):
            return False, f"{path!r} is not the path the guard probes"
        if any(f == wanted or f.startswith(wanted + "/") for f in self.tracked()):
            return True, ""
        fixture = row.get("fixture")
        if fixture:
            for facts in self.functions.values():
                source = self.root / facts["file"]
                if (
                    facts["qualname"].split(".")[-1] == fixture
                    and source.is_file()
                    and wanted in source.read_text(encoding="utf-8")
                ):
                    return True, ""
        return False, f"{path!r} is not a tracked path and no named fixture writes it"

    @staticmethod
    def probes_present(guard: dict) -> bool:
        """True for a probe guard entered when the capability is present whose other branch exits nowhere."""
        probe = "shutil.which" in guard["calls"] and bool(set(guard["literals"]) & set(_TOKEN_CLASS))
        negated = guard["expr"].lstrip().startswith("not ")
        return probe and not guard.get("other_branch_exits", True) and negated == guard["orelse"]

    # -- environment witnesses ------------------------------------------------------------------

    def env_witness(self, variable: str) -> tuple[bool, str]:
        """Every tracked assignment is an unconditional literal and one sits in a test-running job or recipe."""
        if self._env_index is None:
            self._env_index = _scan_environment(self.root, self.tracked())
        records = self._env_index.get(variable, [])
        if not records:
            return False, f"no tracked assignment of {variable}"
        bad = [r for r in records if not (r["literal"] and r["unconditional"])]
        if bad:
            return False, f"{variable} has a derived or conditional assignment at {bad[0]['where']}"
        if not any(r["in_test_job"] for r in records):
            return False, f"no assignment of {variable} sits in a workflow job or recipe that runs tests"
        return True, ""

    # -- holes ----------------------------------------------------------------------------------

    def cluster_functions(self) -> set[str]:
        """The functions from which a cluster-class site (in discovery, any unwitnessed site) is reachable."""
        if self._cluster_functions is None:
            found = set()
            for fkey, keys in self.function_sites.items():
                for key in keys:
                    state = self.status(key)[0]
                    if state == "cluster" or (self.discovery and state != "clear"):
                        found.add(fkey)
            changed = True
            while changed:
                changed = False
                for fkey, facts in self.functions.items():
                    if fkey not in found and any(c in found for c in facts["callees"]):
                        found.add(fkey)
                        changed = True
            self._cluster_functions = found
        return self._cluster_functions

    def gate_names(self) -> set[str]:
        """The short names of the cluster-reaching functions."""
        return {key.split("::", 1)[1].split(".")[-1] for key in self.cluster_functions()}

    def external_ok(self, module: str) -> tuple[bool, str]:
        """True when the module has a row whose witness holds, or is the framework itself."""
        if module in _FRAMEWORK_MODULES:
            return True, ""
        row = next((r for r in self.evidence["external"] if r["module"] == module), None)
        if row is None:
            return False, "no [[external]] row"
        if row["witness"] == "stdlib":
            ok = module in sys.stdlib_module_names
            return ok, "" if ok else "not a standard library module"
        if row["witness"] == "locked":
            ok = module_is_locked(module, self.root)
            return ok, "" if ok else "its distribution is not locked in uv.lock"
        return False, f"unknown witness {row['witness']!r}"

    def line_text(self, rel: str, line: int) -> str:
        """One stripped source line of a tracked file."""
        path = self.root / rel
        if not path.is_file():
            return ""
        lines = path.read_text(encoding="utf-8").splitlines()
        return lines[line - 1].strip() if 0 < line <= len(lines) else ""

    def holes_of(self, fkey: str) -> list[dict]:
        """Every hole one function holds: unresolved by name, value calls and computed fixture fetches."""
        if fkey not in self._holes:
            facts = self.functions[fkey]
            prefix = f"{facts['file']}::{facts['qualname']}"
            names = self.gate_names()
            out = []
            for name, lines in sorted(facts["unresolved"].items()):
                if name in names:
                    for index, line in enumerate(sorted(lines), 1):
                        text = self.line_text(facts["file"], line)
                        out.append(
                            {
                                "key": f"{prefix}::unresolved-call::{name}#{index}",
                                "kind": "unresolved-call",
                                "text": text,
                                "domain": None,
                            }
                        )
            for index, call in enumerate(facts["value_calls"], 1):
                out.append(
                    {
                        "key": f"{prefix}::value-call#{index}",
                        "kind": "value-call",
                        "text": call["text"],
                        "domain": call.get("domain"),
                    }
                )
            computed = [ref for ref in facts["fixture_refs"] if ref["literal"] is None]
            for index, ref in enumerate(computed, 1):
                out.append(
                    {
                        "key": f"{prefix}::getfixturevalue#{index}",
                        "kind": "getfixturevalue",
                        "text": ref["text"],
                        "domain": ref["domain"],
                    }
                )
            self._holes[fkey] = out
        return self._holes[fkey]

    def hole_state(self, hole: dict) -> tuple[str, str]:
        """``("resolved" | "unproven" | "stale", detail)`` for one hole."""
        row = self.hole_rows.get(hole["key"])
        if row is None:
            return "unproven", "no [[hole]] row"
        if row["quote"] not in hole["text"]:
            return "stale", "the quote does not occur at the hole"
        if row["witness"] != HOLE_GROUND or hole["domain"] is None:
            return "unproven", "no literal domain binds the computed name or callable in this function"
        return "resolved", ""

    def active_holes(self, fkey: str, value_calls_active: bool) -> list[dict]:
        """A function's holes; value calls count only when the node's closure lets them change membership."""
        return [h for h in self.holes_of(fkey) if h["kind"] != "value-call" or value_calls_active]

    def value_call_active(self, reach: frozenset[str]) -> bool:
        """True when the closure references, as a value, a cluster-reaching function or an object with no row."""
        cluster = self.cluster_functions()
        for fkey in reach:
            refs = self.functions[fkey]["value_refs"]
            if any(f in cluster for f in refs["functions"]):
                return True
            if any(not self.external_ok(m)[0] for m in refs["outside"]):
                return True
        return False

    # -- what a node reaches ----------------------------------------------------------------------

    def reached_sites(self, node: dict, reach: frozenset[str]) -> tuple[set[str], list[dict]]:
        """The site keys a node reaches, and the collected marks whose construction sites are ambiguous."""
        keys: set[str] = set()
        ambiguous: list[dict] = []
        for fkey in reach:
            for key in self.function_sites.get(fkey, []):
                site = self.sites[key]
                if site["kind"] in ("outcome", "launch") or (site["kind"] == "mark" and site.get("runtime")):
                    keys.add(key)
        for key in self.module_sites.get(node["gate"]["file"] or "", []):
            if self.sites[key]["kind"] == "module":
                keys.add(key)
        for mark in node["gate"]["marks"]:
            callee = f"pytest.mark.{mark['name']}"
            candidates = [
                k
                for k, s in self.sites.items()
                if s["kind"] == "mark"
                and not s.get("runtime")
                and s["callee"] == callee
                and s["reason"] == mark["reason"]
            ]
            labels = {
                self.rows[k]["class"] if k in self.rows and k not in self.stale_rows else None for k in candidates
            }
            if not candidates:
                ambiguous.append({"reason": mark["reason"], "detail": "no construction site carries this reason"})
            elif len(labels) > 1:
                ambiguous.append({"reason": mark["reason"], "detail": "construction sites carry different classes"})
            else:
                keys.update(candidates)
        return keys, ambiguous

    # -- exemptions -----------------------------------------------------------------------------

    def exemption_state(self, row: dict) -> tuple[str, str]:
        """``("ok" | "stale" | "unproven" | "member", detail)`` for one exemption row."""
        node = self.nodes.get(row["id"])
        site = self.sites.get(row["site"])
        if node is None:
            return "stale", "the node is not collected"
        if site is None:
            return "stale", "the bound site no longer exists"
        if row["site"] not in self.reached_sites(node, self.reach(node))[0]:
            return "stale", "the node does not reach the bound site"
        if self.status(row["site"])[0] != "cluster":
            return "stale", "the bound site is not a cluster-class site"
        if row["id"] in self.c_ids:
            return "member", "the node is listed in C"
        category = row["category"]
        if category == "param-arm":
            return self._param_arm(row, node, site)
        if category == "stubbed":
            return self._stubbed(row, node, site)
        if category == "guarded":
            if not _quote_at(row["quote"], site):
                return "stale", "the quote does not occur at the bound site"
            if any(self.probes_present(g) for g in site["guards"]):
                return "ok", ""
            return "unproven", "no enclosing guard is a capability probe whose negative branch holds no outcome"
        return "unproven", f"unknown category {category!r}"

    def _param_arm(self, row: dict, node: dict, site: dict) -> tuple[str, str]:
        """A param-arm exemption: the site's guard, over the node's callspec value, sends the node away."""
        if not _quote_at(row["quote"], site):
            return "stale", "the quote does not occur at the bound site"
        param, value = row.get("param"), row.get("value")
        params = node["gate"]["params"]
        if param is None or param not in params or params[param] != value:
            return "unproven", f"the row's value {value!r} is not the node's callspec value of {param!r}"
        for guard in site["guards"]:
            result = _evaluate_guard(guard["expr"], {param: params[param]})
            if result is None:
                continue
            executes = (not result) if guard["orelse"] else result
            if not executes:
                return "ok", ""
        return "unproven", "no enclosing guard over the parametrize argument sends the node away from the site"

    def _stubbed(self, row: dict, node: dict, site: dict) -> tuple[str, str]:
        """A stubbed exemption: an unconditional patch in the node's function or fixtures replaces the site's callee."""
        owner = f"{site['file']}::{site['qualname']}"
        quote_seen = False
        for root in node["gate"]["roots"]:
            for patch in self.functions.get(root, {}).get("patches", []):
                if row["quote"] in patch["text"]:
                    quote_seen = True
                    # A module attribute patched through an alias of the module (``C.subprocess``, ``wf.subprocess``) is
                    # spelled ``<module path>.subprocess.run``: it replaces the same ``subprocess.run`` the site calls.
                    named = any(x == site["callee"] or x.endswith("." + site["callee"]) for x in patch["texts"])
                    if patch["unconditional"] and (named or owner in patch["targets"]):
                        return "ok", ""
        if not quote_seen:
            return "stale", "the quote does not occur at a patch in the node's own function or fixture closure"
        return "unproven", "no unconditional patch there replaces the site's callee or enclosing function"


# ---- environment assignments -------------------------------------------------------------------------------------


_SHELL_ASSIGN = re.compile(r"(?:^|[\s;&|(\"'])(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)=([^\s;&|)]*)")
_JUST_ASSIGN = re.compile(r"^(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*:=\s*(.+)$")
_RECIPE_HEAD = re.compile(r"^@?([A-Za-z_][\w-]*)[^:=]*:(?!=)")
_LITERAL_VALUE = re.compile(r"""^(?:"[^"$`\\]*"|'[^']*'|[^\s"'$`()\\]*)$""")


def _scan_environment(root: Path, tracked: list[str]) -> dict[str, list[dict]]:
    """Index every tracked assignment of an environment variable: workflow env entries, shell and recipe assignments,
    and Python ``os.environ`` writes and ``monkeypatch.setenv`` calls."""
    index: dict[str, list[dict]] = {}

    def add(name: str, where: str, literal: bool, unconditional: bool, in_test_job: bool) -> None:
        index.setdefault(name, []).append(
            {"where": where, "literal": literal, "unconditional": unconditional, "in_test_job": in_test_job}
        )

    justfile = root / "justfile"
    recipes_with_tests = (
        _justfile_recipes_running_tests(justfile.read_text(encoding="utf-8")) if justfile.is_file() else set()
    )
    for rel in tracked:
        path = root / rel
        if not path.is_file():
            continue
        if rel.startswith(".github/workflows/") and rel.endswith((".yml", ".yaml")):
            _scan_workflow(path, rel, recipes_with_tests, add)
        elif rel == "justfile":
            _scan_justfile(path.read_text(encoding="utf-8"), rel, add)
        elif rel.endswith(".py") and (rel.split("/")[0] in ("src", "tests", "scripts") or rel == "conftest.py"):
            _scan_python_env(path, rel, add)
        elif rel.startswith("scripts/"):
            _scan_shell(path.read_text(encoding="utf-8", errors="replace"), rel, False, add)
    return index


def _scan_shell(text: str, where: str, in_test_job: bool, add) -> None:
    """Shell assignments of one script or run block; a line inside if/case/loops or after && / || is conditional."""
    depth = 0
    for number, line in enumerate(text.splitlines(), 1):
        stripped = line.strip()
        if stripped.startswith("#"):
            continue
        if re.match(r"^(if|case|for|while|until)\b", stripped):
            depth += 1
        for match in _SHELL_ASSIGN.finditer(line):
            name, value = match.groups()
            if match.group(0)[:1] in "\"'":
                value = value.rstrip("\"'")
            before = line[: match.start()]
            conditional = depth > 0 or "&&" in before or "||" in before
            literal = bool(_LITERAL_VALUE.match(value)) and "$(" not in line[match.start() :]
            add(name, f"{where}:{number}", literal, not conditional, in_test_job)
        if re.match(r"^(fi|esac|done)\b", stripped):
            depth = max(depth - 1, 0)


def _justfile_recipes_running_tests(text: str) -> set[str]:
    """The names of the justfile recipes whose body runs pytest."""
    names: set[str] = set()
    current = None
    for line in text.splitlines():
        if line and not line[0].isspace() and not line.startswith("#"):
            head = _RECIPE_HEAD.match(line)
            current = head.group(1) if head else None
        elif current and "pytest" in line:
            names.add(current)
    return names


def _scan_justfile(text: str, rel: str, add) -> None:
    """Recipe assignments: ``NAME := value`` at top level and inline ``NAME=value cmd`` in recipe bodies."""
    recipe = None
    bodies: dict[str, list[str]] = {}
    for number, line in enumerate(text.splitlines(), 1):
        if line and not line[0].isspace() and not line.startswith("#"):
            top = _JUST_ASSIGN.match(line)
            if top:
                literal = bool(re.match(r"^\"[^\"{]*\"$|^'[^']*'$", top.group(2).strip()))
                add(top.group(1), f"{rel}:{number}", literal, True, False)
                recipe = None
                continue
            head = _RECIPE_HEAD.match(line)
            recipe = head.group(1) if head else None
            if recipe:
                bodies.setdefault(recipe, [])
        elif recipe:
            bodies[recipe].append(line)
    for name, lines in bodies.items():
        _scan_shell("\n".join(lines), f"{rel}#{name}", any("pytest" in line for line in lines), add)


def _scan_workflow(path: Path, rel: str, recipes_with_tests: set[str], add) -> None:
    """Workflow env entries at workflow, job and step level, and shell assignments in ``run`` blocks."""
    try:
        import yaml
    except ImportError:  # pragma: no cover -- the verdict runs in the test environment, which holds PyYAML
        return
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}

    def literal(value) -> bool:
        return isinstance(value, (str, int, float, bool)) and "${{" not in str(value) and "$(" not in str(value)

    jobs = {name: job for name, job in (data.get("jobs") or {}).items() if isinstance(job, dict)}

    def runs_tests(job: dict) -> bool:
        for step in job.get("steps", []) or []:
            run = str(step.get("run", ""))
            if re.search(r"\bpytest\b", run) or any(
                re.search(rf"\bjust\s+{re.escape(r)}\b", run) for r in recipes_with_tests
            ):
                return True
        return False

    any_test_job = any(runs_tests(job) for job in jobs.values())
    for name, value in (data.get("env") or {}).items():
        add(name, f"{rel}:env", literal(value), True, any_test_job)
    for job_name, job in jobs.items():
        in_tests = runs_tests(job)
        job_cond = "if" not in job
        for name, value in (job.get("env") or {}).items():
            add(name, f"{rel}:{job_name}", literal(value), job_cond, in_tests)
        for step in job.get("steps", []) or []:
            step_cond = job_cond and "if" not in step
            for name, value in (step.get("env") or {}).items():
                add(name, f"{rel}:{job_name}", literal(value), step_cond, in_tests)
            if step.get("run"):
                _scan_shell(str(step["run"]), f"{rel}:{job_name}", in_tests, add)


def _scan_python_env(path: Path, rel: str, add) -> None:
    """``os.environ[k] = v``, ``os.environ.setdefault``, ``os.putenv`` and ``monkeypatch.setenv`` of a literal name."""
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except (SyntaxError, UnicodeDecodeError):
        return
    parents = {child: parent for parent in ast.walk(tree) for child in ast.iter_child_nodes(parent)}

    def conditional(node: ast.AST) -> bool:
        while node in parents:
            node = parents[node]
            if isinstance(node, (ast.If, ast.Try, ast.For, ast.While, ast.IfExp, ast.ExceptHandler)):
                return True
        return False

    def is_environ(expr: ast.AST) -> bool:
        return getattr(expr, "attr", "") == "environ" or getattr(expr, "id", "") == "environ"

    for node in ast.walk(tree):
        name = value = None
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Subscript):
            target = node.targets[0]
            if is_environ(target.value) and isinstance(target.slice, ast.Constant):
                name, value = str(target.slice.value), node.value
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and len(node.args) >= 2:
            first = node.args[0]
            attr = node.func.attr
            if isinstance(first, ast.Constant) and isinstance(first.value, str):
                if attr in ("setenv", "putenv") or (attr == "setdefault" and is_environ(node.func.value)):
                    name, value = first.value, node.args[1]
        if name is not None:
            add(name, f"{rel}:{node.lineno}", isinstance(value, ast.Constant), not conditional(node), False)


# ---- the verdict --------------------------------------------------------------------------------------------------


def compute_verdict(
    report: dict,
    evidence: dict[str, list[dict]],
    catalogue: list[dict],
    repo_root: Path,
    child_returncode: int = 0,
    identity: dict | None = None,
    discovery: bool = False,
) -> dict:
    """The membership verdict of one collecting child's report.

    ``certified`` holds only with zero violations and zero blocking unproven entries; a verdict computed on a dirty
    tree or a tree other than the candidate counts for nothing (``identity["clean"]`` false is a violation).
    """
    root = Path(repo_root)
    model = _Model(report, root, evidence, catalogue, discovery=discovery)
    population = population_verdict(report, root, child_returncode)
    entries: list[dict] = list(population["entries"])
    note_counts: dict[str, int] = {}

    if identity is not None and not identity.get("clean", False):
        entries.append(
            _entry("dirty or foreign tree", identity.get("commit", "<unknown>"), "the worktree is not clean")
        )

    for key in model.duplicate_rows:
        entries.append(_entry("stale row", key, "duplicate site row"))
    for key in sorted(model.stale_rows):
        why = "its site is gone" if key not in model.sites else "its quote no longer occurs at the site"
        entries.append(_entry("stale row", key, why))

    neutral: set[tuple[str, str]] = set()
    for row in evidence["exemption"]:
        state, detail = model.exemption_state(row)
        label = f"{row['id']} @ {row['site']}"
        if state == "ok":
            neutral.add((row["id"], row["site"]))
        elif state == "stale":
            entries.append(_entry("stale exemption", label, detail))
        elif state == "member":
            entries.append(_entry("exemption for a member", label, detail))
        else:
            entries.append(_entry("unproven exemption", label, detail))

    members, exempt, clear = [], [], []
    site_nodes: dict[str, list[str]] = {}
    hole_nodes: dict[str, list[str]] = {}
    hole_info: dict[str, dict] = {}
    external_nodes: dict[str, set[str]] = {}
    ambiguous_nodes: dict[str, list[str]] = {}
    passed_over = 0
    names = model.gate_names()
    for node_id in sorted(model.nodes):
        node = model.nodes[node_id]
        reach = model.reach(node)
        reached, ambiguous = model.reached_sites(node, reach)
        in_c = node_id in model.c_ids
        for amb in ambiguous:
            ambiguous_nodes.setdefault(f"{amb['reason']}|{amb['detail']}", []).append(node_id)
        gated = []
        for key in sorted(reached):
            state, detail = model.status(key)
            if state == "cluster" and (node_id, key) not in neutral:
                gated.append(key)
                if not in_c:
                    entries.append(_entry("missing member", node_id, f"reaches {key} ({detail})", site=key))
            elif state in ("unproven", "unclassified"):
                site_nodes.setdefault(key, []).append(node_id)
        active = model.value_call_active(reach)
        for fkey in sorted(reach):
            facts = model.functions[fkey]
            passed_over += sum(len(lines) for name, lines in facts["unresolved"].items() if name not in names)
            for hole in model.active_holes(fkey, active):
                if model.hole_state(hole)[0] != "resolved":
                    hole_nodes.setdefault(hole["key"], []).append(node_id)
                    hole_info[hole["key"]] = hole
            for call in facts["outside_calls"]:
                if not model.external_ok(call["module"])[0]:
                    external_nodes.setdefault(call["module"], set()).add(node_id)
        if in_c:
            members.append(node_id)
        elif any(model.status(k)[0] == "cluster" for k in reached) and not gated:
            exempt.append(node_id)
        else:
            clear.append(node_id)

    unproven_rows: dict[tuple[str, str], list[dict]] = {}
    for row in evidence.get("unproven", []):
        unproven_rows.setdefault((row["kind"], row["key"]), []).append(row)
    reached_entries: set[tuple[str, str]] = set()
    accounted = 0
    remainder: set[str] = set()
    accountable: dict[tuple[str, str], dict] = {}

    def reached_by(kind: str, row_kind: str, ident: str, nodes: list[str], detail: str) -> None:
        """Decide one accountable entry from the exact set of nodes outside C that reach it (DR-11)."""
        nonlocal accounted
        outside = sorted({n for n in nodes if n not in model.c_ids})
        if not outside:
            note_counts["unproven entry reached only by members"] = (
                note_counts.get("unproven entry reached only by members", 0) + 1
            )
            return
        reached_entries.add((row_kind, ident))
        accountable[(row_kind, ident)] = {"reason": detail, "nodes": outside}
        rows = unproven_rows.get((row_kind, ident), [])
        if not rows:
            entries.append(_entry(kind, ident, detail, nodes=len(outside)))
        elif len(rows) == 1 and list(rows[0]["nodes"]) == outside:
            accounted += 1
            remainder.update(outside)
        else:
            named = sum(len(r["nodes"]) for r in rows)
            why = f"the row names {named} node(s) in {len(rows)} row(s); the verifier found {len(outside)}"
            entries.append(_entry("[[unproven]] row whose node set differs", f"{row_kind}:{ident}", why))

    for key, nodes in sorted(site_nodes.items()):
        state, detail = model.status(key)
        if state == "unclassified":
            reached_by("unclassified site", "site", key, nodes, model.sites[key]["quote"])
        else:
            reached_by("unproven site reached by a non-member", "site", key, nodes, detail)
    for key, nodes in sorted(hole_nodes.items()):
        reached_by("unproven hole reached by a non-member", "hole", key, nodes, model.hole_state(hole_info[key])[1])
    for module, nodes in sorted(external_nodes.items()):
        reached_by("external module with no row", "external", module, sorted(nodes), model.external_ok(module)[1])
    for text, nodes in sorted(ambiguous_nodes.items()):
        reason, detail = text.split("|", 1)
        reached_by("ambiguous mark reason", "mark reason", reason, nodes, detail)
    for row_kind, ident in sorted(unproven_rows):
        if row_kind not in _ACCOUNTABLE_ROW_KINDS:
            why = "only an entry of the four accountable kinds takes a row"
            entries.append(_entry("[[unproven]] row for a population fault", f"{row_kind}:{ident}", why))
        elif (row_kind, ident) not in reached_entries:
            why = "its entry is gone, resolved or reached by no non-member"
            entries.append(_entry("stale [[unproven]] row", f"{row_kind}:{ident}", why))

    outside_modules = {c["module"] for f in model.functions.values() for c in f["outside_calls"]}
    for row in evidence["external"]:
        if row["module"] not in outside_modules:
            entries.append(_entry("stale row", f"external:{row['module']}", "no walked call resolves into this module"))
    all_holes = {h["key"]: h for fkey in model.functions for h in model.holes_of(fkey)}
    for key in sorted(model.hole_rows):
        if key not in all_holes or model.hole_state(all_holes[key])[0] == "stale":
            entries.append(_entry("stale row", f"hole:{key}", "its hole is gone or its quote no longer occurs there"))

    for row in catalogue:
        node = model.nodes.get(row["id"])
        if node is None:
            entries.append(_entry("stale C row", row["id"], "not an exact collected node id"))
            continue
        reached, _ = model.reached_sites(node, model.reach(node))
        named = [
            k
            for k in sorted(reached)
            if re.search(re.escape(k) + r"(?!\d)", row["evidence"]) and model.status(k)[0] == "cluster"
        ]
        if not named:
            entries.append(
                _entry(
                    "C row evidence not reached", row["id"], "the node reaches no cluster-class site its evidence names"
                )
            )
        elif not any(model.status(k)[1] == row["capability"] for k in named):
            got = sorted({model.status(k)[1] for k in named})
            entries.append(_entry("class mismatch", row["id"], f"capability {row['capability']!r}, site class {got}"))

    violations = sorted((e for e in entries if e["kind"] in _VIOLATION_KINDS), key=lambda e: (e["kind"], e["id"]))
    unproven = sorted((e for e in entries if e["kind"] not in _VIOLATION_KINDS), key=lambda e: (e["kind"], e["id"]))
    outcome_counts: dict[str, int] = {}
    for entry in entries:
        outcome_counts[entry["kind"]] = outcome_counts.get(entry["kind"], 0) + 1
    if accounted:
        outcome_counts["accounted remainder entry"] = accounted
    if remainder:
        outcome_counts["remainder node"] = len(remainder)
    ids = population["ids"]
    return {
        "schema": 1,
        "certified": not violations and not unproven,
        "violations": violations,
        "unproven_blocking": unproven,
        "population": {"unit": "nodes", "count": population["count"], "digest": population["digest"], "ids": ids},
        "counts": {
            "sites": {"unit": "sites", "count": len(model.sites)},
            "member": {"unit": "nodes", "count": len(members)},
            "exempt": {"unit": "nodes", "count": len(exempt)},
            "clear": {"unit": "nodes", "count": len(set(clear) - remainder)},
            "remainder": {"unit": "nodes", "count": len(remainder)},
            "unresolved call passed over": {"unit": "calls", "count": passed_over},
            "unproven entry reached only by members": {
                "unit": "entries",
                "count": note_counts.get("unproven entry reached only by members", 0),
            },
            "accounted remainder entry": {"unit": "entries", "count": accounted},
            "outcomes": {k: {"unit": KIND_UNIT[k], "count": v} for k, v in sorted(outcome_counts.items())},
        },
        "members": members,
        "exempt": exempt,
        "remainder": sorted(remainder),
        "child_report_sha256": hashlib.sha256(json.dumps(report, sort_keys=True).encode("utf-8")).hexdigest(),
        "environment": identity or {},
        "_model": model,
        "_accountable": accountable,
    }


def verdict_artifact(verdict: dict, c_bytes: bytes = b"", evidence_bytes: bytes = b"") -> dict:
    """The verdict as the artifact the census item writes: the model dropped, the digests of C and the table added."""
    out = {k: v for k, v in verdict.items() if not k.startswith("_")}
    out["c_sha256"] = hashlib.sha256(c_bytes).hexdigest()
    out["evidence_sha256"] = hashlib.sha256(evidence_bytes).hexdigest()
    return out


def write_verdict(artifact: dict, path: Path) -> None:
    """Write the verdict artifact with sorted keys; the ids are already sorted."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(artifact, sort_keys=True, indent=1) + "\n", encoding="utf-8")


# ---- the verdict summary (DR-9) ----------------------------------------------------------------------------------


def verdict_summary(artifact: dict, accounting_commit: str, tree: str) -> dict:
    """The verdict artifact with the id list replaced by its count and digest, and no paths, times or durations."""
    return {
        "accounting_commit": accounting_commit,
        "tree": tree,
        "certified": bool(artifact["certified"]),
        "violations": [{"kind": e["kind"], "id": e["id"]} for e in artifact["violations"]],
        "unproven_blocking": [{"kind": e["kind"], "id": e["id"]} for e in artifact["unproven_blocking"]],
        "population": {k: artifact["population"][k] for k in ("unit", "count", "digest")},
        "c_sha256": artifact["c_sha256"],
        "evidence_sha256": artifact["evidence_sha256"],
    }


def canonical_summary_bytes(summary: dict) -> bytes:
    """The one canonical form: ``json.dumps(summary, sort_keys=True, indent=1)`` and one newline, in UTF-8."""
    return (json.dumps(summary, sort_keys=True, indent=1) + "\n").encode("utf-8")


def write_summary(summary: dict, path: Path) -> str:
    """Write the summary in its canonical form and return its sha256."""
    data = canonical_summary_bytes(summary)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def environment_identity(repo_root: Path, argv: list[str], removed: list[str]) -> dict:
    """The environment a verdict was computed in: the commit and tree, cleanliness, the lock and the installed set."""
    root = Path(repo_root)

    def git(*args: str) -> str:
        proc = subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, check=False)
        return proc.stdout.strip() if proc.returncode == 0 else ""

    freeze = None
    if shutil.which("uv"):
        freeze = subprocess.run(
            ["uv", "pip", "freeze", "--python", sys.executable], capture_output=True, text=True, check=False
        )
    if freeze is not None and freeze.returncode == 0:
        lines, source = sorted(freeze.stdout.splitlines()), "uv pip freeze"
    else:
        lines = sorted(f"{d.metadata['Name']}=={d.version}" for d in importlib.metadata.distributions())
        source = "importlib.metadata"
    lock = root / "uv.lock"
    return {
        "commit": git("rev-parse", "HEAD"),
        "tree": git("rev-parse", "HEAD^{tree}"),
        "clean": git("status", "--porcelain") == "",
        "uv_lock_sha256": hashlib.sha256(lock.read_bytes()).hexdigest() if lock.is_file() else "",
        "freeze_sha256": hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest(),
        "freeze_source": source,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "argv": list(argv),
        "removed_environment": sorted(removed),
    }


# ---- discovery and the first candidate (DR-14 steps 1 and 2) ----------------------------------------------------


def _derived_row(site: dict, ground: str) -> dict:
    """The row fields a verifier can derive from a site for one ground, for discovery's witness probe."""
    row: dict = {"class": ground}
    names = sorted({n for g in site.get("guards", []) for n in g["env"]})
    if len(names) == 1:
        row["variable"] = names[0]
    return row


def discovery_report(report: dict, repo_root: Path, child_returncode: int = 0) -> dict:
    """The H1 verdict run with empty evidence and no C: the input of the first candidate, never a certificate.

    Lists the population verdict, every discovered site with the grounds the verifier can witness for it, every hole
    and external module, every member candidate (a reached site that names a cluster capability and has no witnessed
    ground) and every unresolved entry (a reached site, hole or module with neither).
    """
    empty = {"site": [], "hole": [], "exemption": [], "external": []}
    verdict = compute_verdict(report, empty, [], repo_root, child_returncode, discovery=True)
    model: _Model = verdict["_model"]
    reaching: dict[str, list[str]] = {}
    reaches: dict[str, frozenset[str]] = {}
    for node_id, node in sorted(model.nodes.items()):
        reach = model.reach(node)
        reaches[node_id] = reach
        for key in model.reached_sites(node, reach)[0]:
            reaching.setdefault(key, []).append(node_id)
    sites, candidates, unresolved = [], {}, []
    for key in sorted(model.sites):
        site = model.sites[key]
        witnessed = [g for g in GROUNDS if model.check_ground(site, _derived_row(site, g), g)[0]]
        suggestion = model.suggested_class(site)
        sites.append(
            {
                "key": key,
                "kind": site["kind"],
                "quote": site["quote"],
                "witnessed": witnessed,
                "suggested_class": suggestion,
                "capability_evidence": sorted(model.capability_evidence(site)),
                "reached_by": len(reaching.get(key, [])),
            }
        )
        if not reaching.get(key) or witnessed:
            continue
        if suggestion:
            for node_id in reaching[key]:
                candidates[(node_id, key)] = {"id": node_id, "capability": suggestion, "evidence": key}
        else:
            unresolved.append({"kind": "site", "id": key, "detail": "no witnessed ground and no cluster evidence"})
    holes: dict[str, dict] = {}
    outside: set[str] = set()
    for node_id in sorted(model.nodes):
        reach = reaches[node_id]
        active = model.value_call_active(reach)
        for fkey in sorted(reach):
            for hole in model.active_holes(fkey, active):
                holes[hole["key"]] = hole
            outside |= {call["module"] for call in model.functions[fkey]["outside_calls"]}
    for hole in holes.values():
        if hole["domain"] is None:
            unresolved.append({"kind": "hole", "id": hole["key"], "detail": "no literal domain"})
    externals = []
    for module in sorted(outside - _FRAMEWORK_MODULES):
        witness = (
            "stdlib"
            if module in sys.stdlib_module_names
            else "locked"
            if module_is_locked(module, Path(repo_root))
            else None
        )
        externals.append({"module": module, "witness": witness})
        if witness is None:
            unresolved.append({"kind": "external", "id": module, "detail": "neither standard library nor locked"})
    return {
        "schema": 1,
        "population": {k: verdict["population"][k] for k in ("unit", "count", "digest")},
        "population_entries": [e for e in verdict["unproven_blocking"] if e["kind"] in POPULATION_KINDS],
        "sites": sites,
        "holes": [holes[k] for k in sorted(holes)],
        "externals": externals,
        "member_candidates": [candidates[k] for k in sorted(candidates)],
        "unresolved": unresolved,
    }


def with_unproven_rows(evidence_text: str, verdict: dict) -> str:
    """DR-14 step 2: the evidence table with one ``[[unproven]]`` row for each entry the verdict found unresolved.

    ``verdict`` is the verdict of the drafted tables: each accountable entry that a node outside C reaches gets a row
    naming its kind, its key, the reason the verifier gave and the exact sorted nodes outside C that reach it. An entry
    no witness or class resolves is written here; one the tables already resolve takes no row.
    """
    tables = read_evidence(evidence_text)
    tables["unproven"] = [
        {"kind": kind, "key": key, "reason": info["reason"], "nodes": info["nodes"]}
        for (kind, key), info in sorted(verdict["_accountable"].items())
    ]
    return render_evidence(tables)


def draft_tables(discovery: dict) -> tuple[str, str]:
    """DR-14 step 2: the evidence table and C written from a discovery report.

    A site row is written only where a witness or a cluster class is shown; an unresolved entry stays unwritten, so a
    candidate drafted from a report that names one is unproven. When the report names no member candidate and no
    unresolved entry, C is written as ``node = []``.
    """
    sites = []
    for entry in discovery["sites"]:
        label = entry["witnessed"][0] if entry["witnessed"] else entry["suggested_class"]
        if label is None:
            continue
        file, qualname, rest = entry["key"].split("::", 2)
        callee, ordinal = rest.rsplit("#", 1)
        row = {
            "file": file,
            "qualname": qualname,
            "callee": callee,
            "ordinal": int(ordinal),
            "class": label,
            "quote": entry["quote"],
        }
        sites.append(row)
    holes = []
    for hole in discovery["holes"]:
        if hole["domain"] is not None:
            file, qualname, rest = hole["key"].split("::", 2)
            kind, ordinal = rest.rsplit("#", 1)
            holes.append(
                {
                    "file": file,
                    "qualname": qualname,
                    "kind": kind,
                    "ordinal": int(ordinal),
                    "witness": HOLE_GROUND,
                    "quote": hole["text"],
                }
            )
    externals = [{"module": e["module"], "witness": e["witness"]} for e in discovery["externals"] if e["witness"]]
    nodes = [
        {"id": c["id"], "capability": c["capability"], "evidence": c["evidence"]}
        for c in discovery["member_candidates"]
    ]
    return (
        render_evidence({"site": sites, "hole": holes, "exemption": [], "external": externals}),
        render_catalogue(nodes),
    )


# ---- the projection check (DR-7) ---------------------------------------------------------------------------------


def plugin_projection(root: Path, relpath: str) -> tuple[str, ...]:
    """What pytest-admission projects from a hand-kept TOML list read through ``node.id``."""
    from pytest_admission.config import HandKeptList
    from pytest_admission.hand_kept import read_list

    return tuple(read_list(Path(root), HandKeptList(path=relpath, format="toml", field="node.id")))


_SYNTHETIC_C = """\
[[node]]
id = "tests/test_pair.py::test_pair[gpu-1]"
capability = "gpu"
evidence = "tests/test_pair.py::test_pair::pytest.skip#1"

[[node]]
id = "tests/test_pair.py::test_pair[gpu-2]"
capability = "gpu"
evidence = "tests/test_pair.py::test_pair::pytest.skip#1"
"""


def projection_check(root: Path, relpath: str) -> tuple[bool, str]:
    """Compare the plugin's projection of ``relpath`` with the reader's exact id array."""
    try:
        text = (Path(root) / relpath).read_text(encoding="utf-8")
        reader = tuple(row["id"] for row in read_catalogue(text))
    except (OSError, CatalogueError) as exc:
        return False, f"the reader refused {relpath}: {exc}"
    try:
        projected = plugin_projection(root, relpath)
    except Exception as exc:  # noqa: BLE001 -- a producer failure is the check's failure, named
        return False, f"the plugin failed on {relpath}: {type(exc).__name__}: {exc}"
    if projected != reader:
        return (
            False,
            f"the projection of {relpath} differs from the reader: plugin {len(projected)} id(s), reader {len(reader)}",
        )
    return True, f"{relpath}: projection equals the reader's {len(reader)} exact id(s)"


def synthetic_projection_checks(zero_row_control: bool) -> int:
    """The nonempty parametrized C and the explicit empty C project equal; the zero-row control exits nonzero."""
    with tempfile.TemporaryDirectory() as scratch:
        root = Path(scratch)
        (root / "tests").mkdir()
        cases = {"tests/nonempty.toml": _SYNTHETIC_C, "tests/empty.toml": "node = []\n"}
        for rel, text in cases.items():
            (root / rel).write_text(text, encoding="utf-8")
        results = [projection_check(root, rel) for rel in cases]
        for ok, message in results:
            print(("ok: " if ok else "FAILED: ") + message)
        if not all(ok for ok, _ in results):
            return 1
        if zero_row_control:
            reader = tuple(row["id"] for row in read_catalogue(_SYNTHETIC_C))
            (root / "tests/zero.toml").write_text("node = []\n", encoding="utf-8")
            projected = plugin_projection(root, "tests/zero.toml")
            if projected != reader:
                print(
                    f"FAILED: zero-row control: the projection holds {len(projected)} id(s), the reader {len(reader)}"
                )
                return 1
            print("control did not fail")
    return 0


# ---- entry points -------------------------------------------------------------------------------------------------


def discover_main(repo_root: Path) -> int:
    """DR-14 step 1: run the census child and the H1 verdict functions with empty evidence and an absent C."""
    sys.path.insert(0, str(repo_root))
    from tests.test_build_request_census import run_collecting_child

    with tempfile.TemporaryDirectory() as scratch:
        out = Path(scratch) / "census.json"
        proc = run_collecting_child(out)
        if not out.exists():
            print(
                f"the collecting child wrote no report (exit {proc.returncode}):\n{(proc.stdout + proc.stderr)[-3000:]}"
            )
            return 1
        report = json.loads(out.read_text(encoding="utf-8"))
    result = discovery_report(report, repo_root, proc.returncode)
    target = Path(repo_root) / DISCOVERY_ARTIFACT
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(result, sort_keys=True, indent=1) + "\n", encoding="utf-8")
    print(
        f"discovery report {target}: {result['population']['count']} node(s), {len(result['sites'])} site(s), "
        f"{len(result['holes'])} hole(s), {len(result['member_candidates'])} member candidate(s), "
        f"{len(result['unresolved'])} unresolved entr(ies)"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    """``--discover`` writes the discovery report; ``--projection-check`` compares the projection with the reader."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--discover", action="store_true", help="write .pytest_cache/cluster_discovery.json (DR-14 step 1)"
    )
    parser.add_argument(
        "--projection-check", action="store_true", help="compare pytest-admission's projection of C with the reader"
    )
    parser.add_argument(
        "--synthetic", action="store_true", help="check a synthetic nonempty parametrized C and the explicit empty C"
    )
    parser.add_argument(
        "--zero-row-control", action="store_true", help="with --synthetic: also run the control that must fail"
    )
    parser.add_argument("--repo-root", type=Path, default=ROOT)
    args = parser.parse_args(argv)
    if args.discover:
        return discover_main(args.repo_root)
    if args.projection_check:
        if args.synthetic:
            return synthetic_projection_checks(args.zero_row_control)
        ok, message = projection_check(args.repo_root, CATALOGUE_PATH)
        print(("ok: " if ok else "FAILED: ") + message)
        return 0 if ok else 1
    parser.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
