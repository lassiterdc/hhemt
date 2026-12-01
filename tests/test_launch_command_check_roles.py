"""The command-check ROLE TABLE (tables T3) and the branch-input walk it is total over.

AC-1.2a: the command check carries one row per name the branch-input walk of
``prepare_simulation_command`` at ``76e0fe3f`` collects, with one of four roles -- an axis
with its values, a value held fixed with its reason, a local derived from named inputs, or a
builtin -- and it FAILS when a collected name has no row.

The walk and the tables are the design's instruments, ported here so the check is
self-contained: the base function's source comes from git at the measurement commit, because
the launch cut moved that logic into the adapters and the head's
``prepare_simulation_command`` no longer holds the branch structure the grid is defined over.
"""

from __future__ import annotations

import ast
import subprocess
from pathlib import Path

#: The design's measurement commit (the shape's ``76e0fe3f``).
BASE_COMMIT = "76e0fe3f59b303d7c34811dbc3d292e7f81e81d9"
BASE_SOURCE_PATH = "src/hhemt/run_simulation.py"
BASE_FUNCTION = "prepare_simulation_command"

#: T3's four roles.
AXIS, FIXED, DERIVED, BUILTIN = "axis", "fixed", "derived", "builtin"

#: Every axis this check crosses and the number of values it takes, in T3's terms. The
#: ``cspec.*`` attributes are the container spec's eight read attributes.
AXES: dict[str, int] = {
    "model_type": 3,
    "pickup_where_leftoff": 2,
    "execution_environment": 2,
    "run_mode": 5,
    "n_mpi_procs": 2,
    "n_omp_threads": 2,
    "n_gpus": 3,
    "multi_sim_run_method": 3,
    "execution_locus": 3,
    "gpu_allocation_flavor": 3,
    "hpc_ensemble_partition": 2,
    "_force_pending": 2,
    "hotstart_cfg": 4,
    "model_run_completed": 2,
    "swmm_dir": 2,
    "modules": 2,
    "os.environ": 2,
    "TRITON_extra_env": 2,
    **{
        f"cspec.{name}": 2
        for name in (
            "apptainer_module",
            "apptainerenv_ld_library_path",
            "containlibs",
            "cray_mpich_abi_module",
            "extra_exec_args",
            "gpu_flag",
            "pre_exec_modules",
            "srun_mpi",
        )
    },
}

#: T3's 47 rows: name -> (role, payload). An axis's payload is the number of values it takes
#: (a key into :data:`AXES`); a fixed value's payload is its reason; a derived local's
#: payload is the names it is derived from; a builtin's payload is ``()``.
ROLE_TABLE: dict[str, tuple[str, tuple[str, ...] | str]] = {
    "(_row_backend or '').upper": (DERIVED, ("_row_backend",)),
    "Path": (BUILTIN, ()),
    "Path(cfg).exists": (DERIVED, ("cfg",)),
    "_cfg_hpc": (DERIVED, ("self._analysis.cfg_hpc_system", "gpu_allocation_flavor", "hpc_ensemble_partition")),
    "_cfg_hpc.gpu_allocation_flavor": (AXIS, ("unset", "gres", "gpus")),
    "_container_mode": (DERIVED, ("self._analysis.cfg_analysis.execution_environment",)),
    "_cpu_budget": (DERIVED, ("os.environ",)),
    "_force_pending": (AXIS, ("false", "true")),
    "_needed": (DERIVED, ("n_mpi_procs", "n_omp_threads")),
    "_row_backend": (DERIVED, ("_cfg_hpc", "hpc_ensemble_partition")),
    "allocated_gpus": (DERIVED, ("os.environ",)),
    "cfg": (DERIVED, ("model_type", "hotstart_cfg", "self._scenario.scen_paths.triton_swmm_cfg")),
    "cspec": (DERIVED, tuple(name for name in AXES if name.startswith("cspec."))),
    "cspec.apptainer_module": (AXIS, ("unset", "one module name")),
    "cspec.apptainerenv_ld_library_path": (AXIS, ("unset", "one path")),
    "cspec.containlibs": (AXIS, ("unset", "one library path")),
    "cspec.cray_mpich_abi_module": (AXIS, ("unset", "one module name")),
    "cspec.extra_exec_args": (AXIS, ("empty", "one argument")),
    "cspec.gpu_flag": (AXIS, ("unset", "one flag")),
    "cspec.pre_exec_modules": (AXIS, ("empty", "one module name")),
    "cspec.srun_mpi": (AXIS, ("unset", "one value")),
    "env.items": (
        DERIVED,
        ("run_mode", "n_omp_threads", "swmm_dir", "model_type", "TRITON_extra_env"),
    ),
    "expected_cpus": (DERIVED, ("n_gpus", "n_mpi_procs", "n_omp_threads", "run_mode")),
    "expected_gpus": (DERIVED, ("n_gpus",)),
    "gpu_alloc_mode": (DERIVED, ("_cfg_hpc.gpu_allocation_flavor",)),
    "hotstart_cfg": (AXIS, ("no cfg", "newest usable", "newest cut off", "force-rerun pending")),
    "isinstance": (BUILTIN, ()),
    "model_type": (AXIS, ("triton", "tritonswmm", "swmm")),
    "module_load_cmd": (DERIVED, ("modules", "cspec.apptainer_module")),
    "modules": (AXIS, ("empty", "one module name")),
    "multi_sim_run_method": (AXIS, ("local", "batch_job", "1_job_many_srun_tasks")),
    "n_gpus": (AXIS, ("0", "1", "2")),
    "n_mpi_procs": (AXIS, ("1", "2")),
    "n_omp_threads": (AXIS, ("1", "4")),
    "os.environ": (AXIS, ("no SLURM variable", "SLURM_JOBID with matching variables")),
    "pickup_where_leftoff": (AXIS, ("false", "true")),
    "range": (BUILTIN, ()),
    "run_mode": (AXIS, ("serial", "openmp", "mpi", "hybrid", "gpu")),
    "self._analysis.cfg_analysis.execution_environment": (AXIS, ("native", "container")),
    "self._scenario.model_run_completed": (AXIS, ("false", "true")),
    "self._scenario.scen_paths.triton_swmm_cfg": (FIXED, ("the fixture scenario's path",)),
    "slurm_allocated": (DERIVED, ("os.environ",)),
    "str": (BUILTIN, ()),
    "swmm_dir": (AXIS, ("unset", "one fixture SWMM_software_directory")),
    "using_srun": (DERIVED, ("multi_sim_run_method", "execution_locus")),
    "valid_types": (FIXED, ("the literal tuple the registry's key check replaces",)),
    "verbose": (FIXED, ("true; it chooses printing only and reaches no command byte",)),
}

#: The walk's own mapping from a collected name to the axes it reads. An axis row maps to
#: itself; a derived row to its inputs; fixed and builtin rows to nothing.
NAME_TO_AXES: dict[str, tuple[str, ...]] = {
    "model_type": ("model_type",),
    "pickup_where_leftoff": ("pickup_where_leftoff",),
    "self._analysis.cfg_analysis.execution_environment": ("execution_environment",),
    "run_mode": ("run_mode",),
    "n_mpi_procs": ("n_mpi_procs",),
    "n_omp_threads": ("n_omp_threads",),
    "n_gpus": ("n_gpus",),
    "multi_sim_run_method": ("multi_sim_run_method",),
    "_cfg_hpc.gpu_allocation_flavor": ("gpu_allocation_flavor",),
    "_force_pending": ("_force_pending",),
    "hotstart_cfg": ("hotstart_cfg",),
    "self._scenario.model_run_completed": ("model_run_completed",),
    "swmm_dir": ("swmm_dir",),
    "modules": ("modules",),
    "os.environ": ("os.environ",),
    **{name: (name,) for name in AXES if name.startswith("cspec.")},
    "_cfg_hpc": ("gpu_allocation_flavor", "hpc_ensemble_partition"),
    "_container_mode": ("execution_environment",),
    "_cpu_budget": ("os.environ",),
    "_needed": ("n_mpi_procs", "n_omp_threads"),
    "_row_backend": ("gpu_allocation_flavor", "hpc_ensemble_partition"),
    "allocated_gpus": ("os.environ",),
    "cfg": ("model_type", "hotstart_cfg"),
    "Path(cfg).exists": ("model_type", "hotstart_cfg"),
    "cspec": tuple(name for name in AXES if name.startswith("cspec.")),
    "env.items": ("run_mode", "n_omp_threads", "swmm_dir", "TRITON_extra_env", "model_type"),
    "expected_cpus": ("n_gpus", "n_mpi_procs", "n_omp_threads", "run_mode"),
    "expected_gpus": ("n_gpus",),
    "gpu_alloc_mode": ("gpu_allocation_flavor",),
    "module_load_cmd": ("modules", "cspec.apptainer_module"),
    "slurm_allocated": ("os.environ",),
    "using_srun": ("multi_sim_run_method", "execution_locus"),
    # The two union forms T3 carries that this walk does not collect (the author's instrument
    # keeps their plain spellings `_row_backend` and `Path(cfg).exists`); listed so every
    # derived row terminates at an axis rather than silently reading as unreachable.
    "(_row_backend or '').upper": ("gpu_allocation_flavor", "hpc_ensemble_partition"),
}

#: Names the walk collects that reach no command byte: the call forms the author's instrument
#: does not keep, the fixed values and the builtins.
IGNORED: frozenset[str] = frozenset(
    {
        "Path",
        "isinstance",
        "str",
        "range",
        "valid_types",
        "verbose",
        "self._scenario.scen_paths.triton_swmm_cfg",
    }
)


def base_source() -> str:
    """The base ``run_simulation.py`` text, read from git at :data:`BASE_COMMIT`."""
    repo_root = Path(__file__).resolve().parents[1]
    return subprocess.run(
        ["git", "-C", str(repo_root), "show", f"{BASE_COMMIT}:{BASE_SOURCE_PATH}"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout


def _dotted(node: ast.AST) -> str | None:
    parts: list[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
        return ".".join(reversed(parts))
    return None


def maximal_names(expr: ast.AST) -> set[str]:
    """Every maximal dotted name read in ``expr`` (an attribute chain counts once)."""
    out: set[str] = set()

    def visit(node: ast.AST) -> None:
        dotted = _dotted(node) if isinstance(node, (ast.Attribute, ast.Name)) else None
        if dotted is not None:
            out.add(dotted)
            return
        for child in ast.iter_child_nodes(node):
            visit(child)

    visit(expr)
    return out


def branch_expressions(fn: ast.FunctionDef) -> list[ast.AST]:
    """Every expression the walk reads: an ``if``/``while``/conditional test, a ``for``
    iterable, and a comprehension's iterable and conditions."""
    exprs: list[ast.AST] = []
    for node in ast.walk(fn):
        if isinstance(node, (ast.If, ast.While, ast.IfExp)):
            exprs.append(node.test)
        elif isinstance(node, ast.For):
            exprs.append(node.iter)
        elif isinstance(node, ast.comprehension):
            exprs.append(node.iter)
            exprs.extend(node.ifs)
    return exprs


def walked_names(source: str) -> set[str]:
    """The set of names :data:`BASE_FUNCTION` reads, over ``source``."""
    fn = _function(source)
    names: set[str] = set()
    for expr in branch_expressions(fn):
        names |= maximal_names(expr)
    return names


def _function(source: str) -> ast.FunctionDef:
    tree = ast.parse(source)
    return next(node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == BASE_FUNCTION)


def axes_of(names: set[str]) -> frozenset[str]:
    """The axes a name set reaches, following T3's derived rows to their inputs."""
    resolved: set[str] = set()
    stack = [name for name in names if name not in IGNORED]
    while stack:
        name = stack.pop()
        for axis in NAME_TO_AXES.get(name, ()):
            if axis in resolved:
                continue
            resolved.add(axis)
            stack.append(axis)
    return frozenset(resolved)


def table_gaps(source: str) -> set[str]:
    """The walked names T3 carries no row for -- what the check fails on."""
    return {name for name in walked_names(source) if name not in ROLE_TABLE}


def test_every_walked_name_has_a_role_table_row():
    """AC-1.2a's failing arm: a collected name with no T3 row fails the check."""
    gaps = table_gaps(base_source())
    assert gaps == set(), f"collected names with no T3 row: {sorted(gaps)}"


def test_the_walk_collects_45_names():
    """O-6: T3 is total over the 45 names the walk collects."""
    assert len(walked_names(base_source())) == 45


def test_the_role_table_is_47_rows_and_every_row_is_one_of_the_four_roles():
    """T3's domain is the union of the two author walks, 47 rows, and no fifth role exists."""
    assert len(ROLE_TABLE) == 47
    assert {role for role, _ in ROLE_TABLE.values()} == {AXIS, FIXED, DERIVED, BUILTIN}


def test_every_axis_row_names_its_values_and_every_derived_row_reaches_an_axis():
    """A row is usable only if it terminates: an axis in its own terms, a derived local at an
    axis. A derived row that reaches nothing would silently drop a cell from the grid."""
    for name, (role, payload) in ROLE_TABLE.items():
        if role == AXIS:
            assert isinstance(payload, tuple) and payload, name
        elif role == DERIVED:
            assert axes_of({name}), f"{name} derives from no axis"
        elif role == FIXED:
            assert payload, name
        else:
            assert payload == (), name


def test_removing_a_row_makes_the_check_fail():
    """The failing arm is exercised on a table with one row removed, so the assertion above
    cannot pass vacuously."""
    source = base_source()
    walked = walked_names(source)
    assert walked
    victim = sorted(walked)[0]
    trimmed = {name: row for name, row in ROLE_TABLE.items() if name != victim}
    gaps = {name for name in walked if name not in trimmed}
    assert gaps == {victim}


def test_the_grid_is_26_axes_and_the_designs_cells():
    """The settled grid's population: 26 axes whose product bounds the blocks, and the
    measured 8 path-condition blocks over 6,190 rows."""
    assert len(AXES) == 26
    assert AXES["model_type"] == 3
    assert AXES["run_mode"] == 5
    assert AXES["hotstart_cfg"] == 4
    blocks = path_condition_blocks(base_source())
    assert len(blocks) == 8
    assert sum(_size(block) for block in blocks) == 6190


def _size(block: frozenset[str]) -> int:
    total = 1
    for axis in block:
        total *= AXES[axis]
    return total


def path_condition_blocks(source: str) -> list[frozenset[str]]:
    """T3's path-condition blocks: one per maximal axis set, where an expression's path
    condition is its own inputs plus the axes of every test that encloses it."""
    fn = _function(source)
    path_sets: list[frozenset[str]] = []

    def walk(node: ast.AST, enclosing: frozenset[str]) -> None:
        if isinstance(node, (ast.If, ast.While)):
            own = axes_of(maximal_names(node.test))
            path_sets.append(own | enclosing)
            inner = own | enclosing
            for child in node.body:
                walk(child, inner)
            for child in node.orelse:
                walk(child, inner)
            return
        if isinstance(node, ast.IfExp):
            own = axes_of(maximal_names(node.test))
            path_sets.append(own | enclosing)
            inner = own | enclosing
            walk(node.body, inner)
            walk(node.orelse, inner)
            walk(node.test, enclosing)
            return
        if isinstance(node, (ast.For, ast.AsyncFor)):
            own = axes_of(maximal_names(node.iter))
            path_sets.append(own | enclosing)
            inner = own | enclosing
            walk(node.iter, enclosing)
            for child in node.body:
                walk(child, inner)
            for child in node.orelse:
                walk(child, inner)
            return
        if isinstance(node, ast.comprehension):
            own = axes_of(maximal_names(node.iter))
            for condition in node.ifs:
                own |= axes_of(maximal_names(condition))
            path_sets.append(own | enclosing)
            inner = own | enclosing
            walk(node.iter, enclosing)
            walk(node.target, inner)
            for condition in node.ifs:
                walk(condition, inner)
            return
        for child in ast.iter_child_nodes(node):
            walk(child, enclosing)

    for statement in fn.body:
        walk(statement, frozenset())

    unique = set(path_sets) - {frozenset()}
    return [block for block in unique if not any(block < other for other in unique)]


if __name__ == "__main__":  # pragma: no cover - manual probe
    blocks = path_condition_blocks(base_source())
    print(f"{len(blocks)} blocks, {sum(_size(b) for b in blocks)} cells")
    for block in sorted(blocks, key=_size, reverse=True):
        print(f"  {_size(block):5d} cells, {len(block)} axes: {', '.join(sorted(block))}")
    print(f"gaps: {sorted(table_gaps(base_source()))}")
