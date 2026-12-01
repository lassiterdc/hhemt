"""A standalone-SWMM system is gated on the SWMM build, never on a TRITON build.

Problem under test. Scenario preparation refuses to run when the build its system needs is not
compiled. ``_verify_native_build_or_skip_in_container`` chose which build to require from
``toggle_tritonswmm_model`` alone: with that toggle False it named the "triton_only" model and
required a TRITON-only CPU or GPU build. A system that runs standalone SWMM only
(``toggle_swmm_model`` True, both TRITON toggles False) compiles just the SWMM build, so every one
of its scenarios stopped with ``No triton_only CPU build is present`` (measured on Rivanna,
2026-11-19, bundle ``phase_b_cpu``). These tests pin the repaired choice on a stub system, so
nothing compiles, runs a solver or calls SLURM.

Chunk test (change 1118-swmmonly): guards the native-build gate of ``hhemt.scenario``. It proves
one change once; at the landing it is promoted into the scenario module's tests or deleted.
"""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest

from hhemt.exceptions import CompilationError, ConfigurationError

_SRC = Path(__file__).resolve().parents[1] / "src" / "hhemt"

#: The model combinations a system can request, as (triton, tritonswmm, swmm) toggles.
_SWMM_ONLY = (False, False, True)
_TRITON_ONLY = (True, False, False)
_COUPLED = (False, True, False)


def _selection(triton: bool, coupled: bool, swmm: bool) -> tuple[str, ...]:
    """The analysis's adapter list for a (triton, coupled, swmm) truth triple (ADR-4)."""
    return tuple(key for key, on in (("triton", triton), ("tritonswmm", coupled), ("swmm", swmm)) if on)


def _scenario(toggles, backend, *, swmm_ok=False, swmm_log="absent", triton_only_ok=False, coupled_ok=False):
    """A scenario whose system answers the build questions from the given facts.

    ``swmm_log`` is ``"absent"`` (no SWMM compilation log on disk, the build was never attempted)
    or a path to a log the test wrote (a build was attempted and did not succeed).
    """
    from hhemt.scenario import TRITONSWMM_scenario

    triton, tritonswmm, swmm = toggles
    swmm_build_dir = None if swmm_log == "absent" else Path(swmm_log).parent
    absent_log = Path("/nonexistent/compilation.log")
    system = SimpleNamespace(
        enabled_adapter_keys=_selection(triton, tritonswmm, swmm),
        system_config_yaml=Path("system.yaml"),
        compilation_swmm_successful=swmm_ok,
        compilation_triton_only_cpu_successful=triton_only_ok,
        compilation_triton_only_gpu_successful=triton_only_ok,
        compilation_cpu_successful=coupled_ok,
        compilation_gpu_successful=coupled_ok,
        sys_paths=SimpleNamespace(
            SWMM_build_dir=swmm_build_dir if swmm_build_dir is not None else Path("/nonexistent/swmm_build"),
            compilation_logfile_cpu=absent_log,
            compilation_logfile_gpu=absent_log,
        ),
    )
    if swmm_log == "absent":
        system.sys_paths.SWMM_build_dir = None
    scen = TRITONSWMM_scenario.__new__(TRITONSWMM_scenario)
    scen.backend = backend
    scen._system = system
    scen._analysis = SimpleNamespace(cfg_analysis=SimpleNamespace(execution_environment="native"))
    return scen


@pytest.mark.parametrize("backend", ["cpu", "gpu"])
def test_swmm_only_system_with_the_swmm_build_and_no_triton_build_passes(backend):
    """Property: a standalone-SWMM system with a compiled SWMM build is not refused on either backend.

    Class: REGRESSION. Red on the pre-change tree: it raised ``ConfigurationError`` (cpu) or
    ``CompilationError`` (gpu) naming ``triton_only``. Reachability: the input is the measured
    ``phase_b_cpu`` system (SWMM toggle only, SWMM build present, no TRITON build).
    Why required: the guard runs in ``prepare_scenario`` before any simulation. What kills it:
    selecting the TRITON-only build from ``toggle_tritonswmm_model`` alone. A second correct
    implementation: one that reads all three toggles through a single label helper.
    """
    scen = _scenario(_SWMM_ONLY, backend, swmm_ok=True)
    scen._verify_native_build_or_skip_in_container()


@pytest.mark.parametrize("backend", ["cpu", "gpu"])
def test_swmm_only_system_without_the_swmm_build_is_refused_naming_swmm_not_triton(backend, tmp_path):
    """Property: with no SWMM build the refusal names SWMM, and never a TRITON build.

    Class: NEW CAPABILITY; the plausible wrong implementation is the old guard, which raised for a
    missing TRITON-only build, so a green here with the SWMM build ABSENT would not separate it
    from the old one. The assertion therefore pins the model named in the error. Both arms of the
    refusal are covered: no log at all (ConfigurationError) and a log that records no success
    (CompilationError).
    """
    scen = _scenario(_SWMM_ONLY, backend, swmm_ok=False, swmm_log="absent")
    with pytest.raises(ConfigurationError) as never_built:
        scen._verify_native_build_or_skip_in_container()
    assert "SWMM software directory is not configured" in str(never_built.value)
    assert "SWMM_software_directory" in str(never_built.value)
    assert "None" not in str(never_built.value)
    assert "triton_only" not in str(never_built.value).lower()

    failed_log = tmp_path / "compilation.log"
    failed_log.write_text("CMake Error: no compiler\n")
    scen = _scenario(_SWMM_ONLY, backend, swmm_ok=False, swmm_log=str(failed_log))
    with pytest.raises(CompilationError) as failed:
        scen._verify_native_build_or_skip_in_container()
    assert failed.value.model_type == "swmm"
    assert failed.value.backend == "cpu"
    assert failed.value.logfile == failed_log


@pytest.mark.parametrize("backend", ["cpu", "gpu"])
def test_triton_only_system_still_demands_the_triton_only_build(backend):
    """Property: a TRITON-only system is gated on the TRITON-only build, and the SWMM build is irrelevant.

    Class: REGRESSION (green before and after; it holds the old behaviour). Kill: routing a
    TRITON-only system through the SWMM branch, which a compiled SWMM build would then satisfy.
    Second correct implementation: any gate that keys the TRITON-only build on ``toggle_triton_model``.
    """
    refused = _scenario(_TRITON_ONLY, backend, swmm_ok=True, triton_only_ok=False)
    with pytest.raises((CompilationError, ConfigurationError)) as err:
        refused._verify_native_build_or_skip_in_container()
    assert "triton_only" in str(err.value).lower()
    _scenario(_TRITON_ONLY, backend, swmm_ok=False, triton_only_ok=True)._verify_native_build_or_skip_in_container()


@pytest.mark.parametrize("backend", ["cpu", "gpu"])
def test_coupled_system_still_demands_the_coupled_build(backend):
    """Property: a coupled system is gated on the coupled build, whatever the other builds say.

    Class: REGRESSION (holds the old behaviour). Kill: a SWMM-only test written as "SWMM build
    present" without the model toggles, which would let a coupled system pass on a SWMM build.
    """
    refused = _scenario(_COUPLED, backend, swmm_ok=True, triton_only_ok=True, coupled_ok=False)
    with pytest.raises((CompilationError, ConfigurationError)) as err:
        refused._verify_native_build_or_skip_in_container()
    assert "tritonswmm" in str(err.value).lower()
    _scenario(_COUPLED, backend, coupled_ok=True)._verify_native_build_or_skip_in_container()


# --- The population: every function of src/hhemt that gates a TRITON build on the coupled toggle ----

#: The properties of the system that report whether a TRITON build exists (the SWMM build is not one).
#: The three retired per-model switches (layout 35). They may appear only in the migration package,
#: which describes past layouts, and nowhere in the core.
_RETIRED_SWITCHES = frozenset(
    {
        "toggle_triton_model",
        "toggle_tritonswmm_model",
        "toggle_swmm_model",
    }
)

#: The packages that may still name a retired switch: the migrations describe past layouts.
_EXEMPT_PACKAGES = ("version_migration",)


def _switch_sites(source: str) -> set[str]:
    """The retired switch names a module holds as an attribute or as a string constant."""
    tree = ast.parse(source)
    found = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)} & _RETIRED_SWITCHES
    found |= {n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)}
    return found & _RETIRED_SWITCHES


def test_no_core_module_names_a_retired_model_switch():
    """Property: the model selection is ONE analysis list, so no core module names a retired switch.

    Class: NEW CAPABILITY, the pin the census above became. Its population is every module of
    ``src/hhemt`` outside ``version_migration/`` (which describes past layouts); the must-fire
    control is the migration package, where the names MUST still appear -- if that control came back
    empty the walk would be measuring nothing and this test would pass whatever the code does.
    """
    src = Path(__file__).resolve().parent.parent / "src" / "hhemt"
    population: list[str] = []
    offenders: dict[str, set[str]] = {}
    for path in sorted(src.rglob("*.py")):
        relative = path.relative_to(src)
        if relative.parts[0] in _EXEMPT_PACKAGES:
            continue
        population.append(relative.as_posix())
        sites = _switch_sites(path.read_text())
        if sites:
            offenders[relative.as_posix()] = sites
    assert population, "the walk found no module to scan; a zero here would not be a measurement"
    assert offenders == {}, f"core modules still name a retired model switch: {offenders}"

    migration_names = set()
    for path in sorted((src / "version_migration").rglob("*.py")):
        migration_names |= _switch_sites(path.read_text())
    assert migration_names == _RETIRED_SWITCHES, (
        "the must-fire control failed: the migration package must still name all three retired "
        f"switches, or this walk has nothing to catch; it named {sorted(migration_names)}"
    )


# ---------------------------------------------------------------------------------------------
# The structural guard, rekeyed onto the adapter LISTING
# ---------------------------------------------------------------------------------------------
#
# The base's census asked: does every function that gates a TRITON build on the coupled model also
# decide on the SWMM model? The switches are gone (layout 35), the question is the same in the new
# vocabulary, and this is the pin on replaced structure: a function that gates a TRITON build on
# ``model_enabled(..., "tritonswmm")`` must also ask about ``model_enabled(..., "swmm")``, or it
# cannot tell a standalone-SWMM analysis from a TRITON-only one -- the defect the scenario-level
# tests above fix for ``scenario.py``. The census is structural, so a FOURTH read site added later
# is caught here without anyone remembering this file.

_TRITON_BUILD_PROPERTIES = frozenset(
    {
        "compilation_successful",
        "compilation_cpu_successful",
        "compilation_gpu_successful",
        "compilation_triton_only_successful",
        "compilation_triton_only_cpu_successful",
        "compilation_triton_only_gpu_successful",
    }
)


def _enablement_keys_asked(function: ast.AST) -> set[str]:
    """The key literals a function passes to ``model_enabled``/``adapter_listed``, anywhere in its body."""
    asked: set[str] = set()
    for node in ast.walk(function):
        if not isinstance(node, ast.Call):
            continue
        callee = node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", "")
        if callee in {"model_enabled", "adapter_listed"}:
            asked |= {a.value for a in node.args if isinstance(a, ast.Constant) and isinstance(a.value, str)}
    return asked


def _enablement_keys_decided(function: ast.AST) -> set[str]:
    """The same literals, restricted to DECISIONS: an if/while/ternary test or a boolean operation.

    A listing asked only to feed a log line, a return value or a list is a MENTION, not a decision,
    so it cannot tell one kind of analysis from another.
    """
    decided: set[str] = set()
    for node in ast.walk(function):
        if isinstance(node, (ast.If, ast.IfExp, ast.While)):
            root: ast.AST = node.test
        elif isinstance(node, ast.BoolOp):
            root = node
        else:
            continue
        for call in (n for n in ast.walk(root) if isinstance(n, ast.Call)):
            callee = call.func.attr if isinstance(call.func, ast.Attribute) else getattr(call.func, "id", "")
            if callee in {"model_enabled", "adapter_listed"}:
                decided |= {a.value for a in call.args if isinstance(a, ast.Constant) and isinstance(a.value, str)}
    return decided


def _gate_census(source: str, *, prefix: str = "") -> dict[str, dict[str, set[str]]]:
    """Map each function that reads a TRITON build property AND asks about ``tritonswmm``.

    The value holds the keys it ASKS about anywhere in its body (``asked``) and the keys it acts on in
    a test (``decided``), so a caller can tell a mention from a decision.
    """
    found: dict[str, dict[str, set[str]]] = {}

    def visit(node: ast.AST, qualifier: str) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.ClassDef):
                visit(child, f"{qualifier}{child.name}.")
            elif isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                attrs = {n.attr for n in ast.walk(child) if isinstance(n, ast.Attribute)}
                asked = _enablement_keys_asked(child)
                if attrs & _TRITON_BUILD_PROPERTIES and "tritonswmm" in asked:
                    found[f"{prefix}{qualifier}{child.name}"] = {
                        "asked": asked,
                        "decided": _enablement_keys_decided(child),
                    }
                visit(child, f"{qualifier}{child.name}.")

    visit(ast.parse(source), "")
    return found


def _project_gate_census() -> dict[str, dict[str, set[str]]]:
    """The census over every module of ``src/hhemt`` outside ``config/`` and ``version_migration/``.

    ``system.py`` is excluded because it DEFINES the build properties rather than gating on them;
    ``config/`` declares the selection; ``version_migration/`` describes past layouts.
    """
    population: dict[str, dict[str, set[str]]] = {}
    for path in sorted(_SRC.rglob("*.py")):
        relative = path.relative_to(_SRC)
        if path.name == "system.py" or relative.parts[0] in {"config", "version_migration"}:
            continue
        population.update(_gate_census(path.read_text(), prefix=f"{relative.as_posix()}::"))
    return population


def test_no_function_gates_a_triton_build_on_the_coupled_listing_alone():
    """Property: a function that gates a TRITON build on ``tritonswmm`` also DECIDES on ``swmm``.

    Class: NEW CAPABILITY, the base census carried to the listing. The base's defect was a guard
    that chose which TRITON build a scenario needs from the coupled model alone, so a standalone-SWMM
    analysis was asked for a TRITON build it never runs. The plausible wrong implementation is a
    one-site repair of ``scenario.py``: it turns the scenario tests above green and leaves another
    function choosing a TRITON build from the coupled listing. Why required: a fourth read site
    added later must be caught without anyone remembering this file.
    """
    population = _project_gate_census()
    assert population, "the census reached no function; a pass here would measure nothing"
    alone = sorted(site for site, sets in population.items() if "swmm" not in sets["decided"])
    assert alone == [], (
        "functions that gate a TRITON build on the coupled listing without DECIDING on the standalone "
        f"model's listing: {alone}"
    )


def test_the_gate_census_fires_on_the_defect_shape():
    """Must-fire control: the matcher reports the old guard's shape, so the empty list above is a measurement."""
    defect = (
        "class S:\n"
        "    def guard(self):\n"
        "        if model_enabled(self._system, 'tritonswmm'):\n"
        "            return self._system.compilation_cpu_successful\n"
        "        return self._system.compilation_triton_only_cpu_successful\n"
    )
    found = _gate_census(defect)
    assert list(found) == ["S.guard"], found
    assert "swmm" not in found["S.guard"]["decided"]


def test_a_mention_of_the_standalone_listing_is_not_a_decision_on_it():
    """A listing asked only to feed a log or a return value is a mention; only a test is a decision."""
    mention = (
        "class S:\n"
        "    def guard(self):\n"
        "        log(model_enabled(self._system, 'swmm'))\n"
        "        if model_enabled(self._system, 'tritonswmm'):\n"
        "            return self._system.compilation_cpu_successful\n"
    )
    decided = (
        "class S:\n"
        "    def guard(self):\n"
        "        if model_enabled(self._system, 'tritonswmm') and not model_enabled(self._system, 'swmm'):\n"
        "            return self._system.compilation_cpu_successful\n"
    )
    assert _gate_census(mention)["S.guard"]["asked"] >= {"tritonswmm", "swmm"}
    assert "swmm" not in _gate_census(mention)["S.guard"]["decided"]
    assert "swmm" in _gate_census(decided)["S.guard"]["decided"]
