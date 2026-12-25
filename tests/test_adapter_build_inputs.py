"""AC-2.2: a resumed scenario runs no preparation job, and DR-6's runner loop and provision acts.

What this file pins, and why each instrument is the one here:

* **AC-2.2 (resume runs no preparation job).** ``prepare_scenario`` returns on its first
  branch when the scenario's prep log says preparation completed, so neither the shared
  inputs nor any adapter's build-inputs act runs again. That is what keeps a prepared-at-the-
  head analysis from being prepared a second time (DR-6), and it is the one acceptance path
  the design names for this file.
* **The runner loop.** After the shared inputs, preparation calls the build-inputs act of
  every ENABLED adapter and no other, in registration order. The population is
  ``registry.ADAPTER_MODULES``, so a test double a session registered through
  ``HHEMT_TEST_ADAPTER_MODULES`` is not handed the core's scenario object.
* **The provision acts.** A provision act has two halves and the caller's intent picks one:
  it compiles and verifies when this invocation was asked to produce the build
  (``system.requested_builds``) and asserts the tier otherwise. Both halves are exercised
  against stand-in systems, so no compile and no solver is reached -- the AC tier is the
  local workstation checkout.

No test here reaches a solver or a compile: every system is a stand-in whose ``compile_*``
methods only record that they were called, and every scenario is either a bare
``TRITONSWMM_scenario`` instance (for the early return) or a stub carrying the two facts the
loop reads.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from hhemt import setup_workflow as sw
from hhemt.adapters import registry
from hhemt.scenario import TRITONSWMM_scenario

#: The in-tree key set, in registration order -- the population the runner loop iterates.
ADAPTER_KEYS = tuple(registry.ADAPTER_MODULES)

#: The adapters that run the TRITON-only binary, so share its one build and its one compile flag (DR-8).
TRITON_ONLY_BUILD_KEYS = ("triton", "tritonloose")

#: The compile flags the direct invocation accepts, and the adapter that declares each.
COMPILE_FLAGS = {
    "triton": "--compile-triton-only",
    "tritonswmm": "--compile-triton-swmm",
    "swmm": "--compile-swmm",
    "tritonloose": "--compile-triton-only",
    "hecras2d": "--build-hecras2d",
    "hecras2dloose": "--build-hecras2dloose",
    "hecras2dpipe": "--build-hecras2dpipe",
}

#: The keys whose provision is a compile the stand-in system below can record. The HEC-RAS keys build a terrain and a
#: preprocessed geometry in an image from a real DEM, so their provision gate is read in tests/test_hecras2d_adapter.py.
HECRAS_KEYS = ("hecras2d", "hecras2dloose", "hecras2dpipe")
STANDIN_COMPILE_KEYS = tuple(key for key in ADAPTER_KEYS if key not in HECRAS_KEYS)


def _log(prepared: bool):
    """The log fields ``prepare_scenario`` sets before it decides anything.

    Both creation fields are set on the path that reaches the loop, so a stub log that
    carried only the completion field would fail at the shared-input step -- which is a
    defect in the stub, not in the code under test.
    """
    unset = SimpleNamespace(set=lambda _value: None, get=lambda: None)
    return SimpleNamespace(
        scenario_creation_complete=SimpleNamespace(get=lambda: prepared),
        inp_hydraulics_model_created_successfully=unset,
        inp_full_model_created_successfully=unset,
        inp_hydro_model_created_successfully=unset,
    )


def _bare_scenario(prepared: bool) -> TRITONSWMM_scenario:
    """A scenario carrying only what the early-return branch touches.

    The branch reads ``self.log.scenario_creation_complete`` and ``self.event_iloc`` and
    nothing else, so ``__new__`` is the honest construction: running the real constructor
    would need a system, an analysis and a DEM, and it would mkdir a scenario directory the
    branch never uses.
    """
    scenario = TRITONSWMM_scenario.__new__(TRITONSWMM_scenario)
    scenario.event_iloc = 0
    # The resume check of a prepared scenario asks which adapters run, so the stand-in lists none.
    scenario._system = SimpleNamespace(enabled_adapter_keys=(), cfg_system=SimpleNamespace())
    scenario.log = _log(prepared)
    return scenario


def _switched_scenario(**switches) -> TRITONSWMM_scenario:
    """A scenario carrying the enablement the loop reads, and nothing else."""
    scenario = TRITONSWMM_scenario.__new__(TRITONSWMM_scenario)
    # The loop reads the model selection through the system (ADR-4), so the stand-in states the
    # list; the truth triple its callers pass is translated here.
    scenario._system = SimpleNamespace(
        enabled_adapter_keys=tuple(
            key
            for key, name in (
                ("triton", "triton"),
                ("tritonswmm", "tritonswmm"),
                ("swmm", "swmm"),
                ("tritonloose", "tritonloose"),
                ("hecras2d", "hecras2d"),
                ("hecras2dloose", "hecras2dloose"),
                ("hecras2dpipe", "hecras2dpipe"),
            )
            if switches.get(name, True)
        ),
        cfg_system=SimpleNamespace(),
    )
    return scenario


class _ProvisionSystem:
    """A stand-in system for the provision acts: it records compiles and reports a build state.

    ``produce`` decides whether a compile this stand-in "ran" leaves a successful build, and
    ``present`` is the state before anything runs. No real compile path is reachable from
    here -- ``compile_*`` appends to ``compiled`` and flips the success flags.
    """

    gpu_compilation_backend = None

    def __init__(self, *, on: str | None = None, present: bool = False, produce: bool = True) -> None:
        self.cfg_system = SimpleNamespace()
        # One arm named by the provision act's caller, or none.
        self.enabled_adapter_keys = (on,) if on else ()
        self._produce = produce
        self._on = on
        self.compiled: list[str] = []
        self.available_backends = ["cpu"] if present and on == "tritonswmm" else []
        self.compilation_successful = present and on == "tritonswmm"
        self.compilation_triton_only_cpu_successful = present and on in TRITON_ONLY_BUILD_KEYS
        self.compilation_triton_only_gpu_successful = present and on in TRITON_ONLY_BUILD_KEYS
        self.compilation_triton_only_successful = present and on in TRITON_ONLY_BUILD_KEYS
        self.compilation_swmm_successful = present and on == "swmm"
        self.requested_builds: frozenset[str] = frozenset()
        self.recompile_if_already_done = False

    def _leave(self, key: str) -> None:
        self.compiled.append(key)
        if not self._produce:
            return
        if key == "tritonswmm":
            self.available_backends = ["cpu"]
            self.compilation_successful = True
        elif key in TRITON_ONLY_BUILD_KEYS:
            self.compilation_triton_only_cpu_successful = True
            self.compilation_triton_only_successful = True
        else:
            self.compilation_swmm_successful = True

    def compile_TRITON_SWMM(self, **_kwargs) -> None:
        self._leave("tritonswmm")

    def compile_TRITON_only(self, **_kwargs) -> None:
        # triton and tritonloose share this one build (DR-8): the compile is the system's, and the stand-in
        # records the build-sharing adapter the caller enabled.
        self._leave(self._on if self._on in TRITON_ONLY_BUILD_KEYS else "triton")

    def compile_SWMM(self, **_kwargs) -> None:
        self._leave("swmm")


def _args(**flags) -> SimpleNamespace:
    """The invocation facts ``setup_workflow._provision`` reads."""
    namespace = SimpleNamespace(
        compile_triton_only=False,
        compile_triton_swmm=False,
        compile_swmm=False,
        build_hecras2d=False,
        build_hecras2dloose=False,
        build_hecras2dpipe=False,
        recompile_if_already_done=False,
        hpc_system_config=None,
    )
    for key, flag in COMPILE_FLAGS.items():
        # Adapters that share a build share a flag, so a later key must not clear the flag an earlier one set.
        dest = sw._flag_dest(flag)
        setattr(namespace, dest, getattr(namespace, dest) or flags.get(key, False))
    return namespace


# ---------------------------------------------------------------------------------------
# AC-2.2 -- a resumed scenario runs no preparation job
# ---------------------------------------------------------------------------------------


def test_a_prepared_scenario_runs_no_preparation_job(monkeypatch):
    """AC-2.2: the prep log's completion field short-circuits preparation, acts included.

    The loop is replaced rather than spied on so a call is an assertion failure and not a
    recorded number: the claim is that NOTHING runs, and an act that ran would have to build
    real inputs.
    """
    scenario = _bare_scenario(prepared=True)

    def _must_not_run(self) -> None:
        raise AssertionError("a prepared scenario reached the adapter build-inputs loop")

    monkeypatch.setattr(TRITONSWMM_scenario, "_write_adapter_inputs", _must_not_run)

    scenario.prepare_scenario()  # returns before any shared input is written

    assert scenario.log.scenario_creation_complete.get() is True


def test_an_unprepared_scenario_is_not_short_circuited(monkeypatch):
    """The must-not-run control: the SAME hook fires when the log says not prepared.

    Without this, ``test_a_prepared_scenario_runs_no_preparation_job`` passes against a tree
    whose early return never fires for any reason at all.
    """
    import hhemt.scenario as scenario_module

    scenario = _bare_scenario(prepared=False)
    reached: list[bool] = []

    def _record(self, *, after_runoff=True) -> None:
        reached.append(after_runoff)
        raise RuntimeError("stop here: the shared inputs are not this test's subject")

    monkeypatch.setattr(TRITONSWMM_scenario, "_write_adapter_inputs", _record)
    # Everything above the loop is stubbed: this test is about the branch that decides
    # whether the loop is reached, and each stubbed writer is another test's subject.
    monkeypatch.setattr(TRITONSWMM_scenario, "backend", "cpu", raising=False)
    monkeypatch.setattr(TRITONSWMM_scenario, "_verify_native_build_or_skip_in_container", lambda self: None)
    monkeypatch.setattr(TRITONSWMM_scenario, "_write_sim_weather_nc", lambda self: None)
    monkeypatch.setattr(scenario_module, "refuse_non_cms_flow_units", lambda _paths: None)
    builder = SimpleNamespace(
        write_swmm_rainfall_dat_files=lambda: None,
        write_swmm_waterlevel_dat_files=lambda: None,
        create_hydraulics_model=lambda *a, **k: None,
        create_external_boundary_condition_files=lambda *a, **k: None,
        write_hydrograph_files=lambda *a, **k: None,
    )
    monkeypatch.setattr(TRITONSWMM_scenario, "_runoff_modeler", builder, raising=False)
    monkeypatch.setattr(TRITONSWMM_scenario, "_input_generator", builder, raising=False)
    scenario.scen_paths = SimpleNamespace(
        swmm_hydraulics_inp="hydraulics.inp",
        extbc_loc="loc.extbc",
    )
    scenario._system = SimpleNamespace(
        enabled_adapter_keys=("triton",),
        cfg_system=SimpleNamespace(toggle_use_swmm_for_hydrology=False),
    )

    with pytest.raises(RuntimeError, match="stop here"):
        scenario.prepare_scenario()
    assert reached == [False], "the pre-runoff phase is the first loop reached"


# ---------------------------------------------------------------------------------------
# DR-6 -- the runner loop calls each enabled adapter's act, once, in registration order
# ---------------------------------------------------------------------------------------


def _spy_build_inputs(monkeypatch, called: list[str]) -> None:
    """Replace every in-tree adapter's build-inputs act with a recorder."""
    for key in ADAPTER_KEYS:

        def _record(self, scenario, _key=key) -> None:
            called.append(_key)

        monkeypatch.setattr(type(registry.get(key)), "build_inputs", _record)
        # The stand-in scenario cannot answer an input stamp, and the recorder writes no inputs to stamp.
        monkeypatch.setattr(type(registry.get(key)), "input_stamp", lambda self, scenario: None, raising=False)


def test_every_enabled_adapter_runs_its_act_once_in_registration_order(monkeypatch):
    called: list[str] = []
    _spy_build_inputs(monkeypatch, called)
    scenario = _switched_scenario()

    scenario._write_adapter_inputs(after_runoff=False)
    before = list(called)
    scenario._write_adapter_inputs(after_runoff=True)

    # Phase 1 is every adapter whose declared inputs need only the hydraulics model -- the
    # standalone SWMM act, whose unit refusal the base ran before the hydrology model. Phase 2
    # is the surface readers, in registration order. Together: each enabled act exactly once.
    assert before == ["swmm"], f"the pre-runoff phase ran {before}"
    assert called == before + ["triton", "tritonswmm", "tritonloose", "hecras2d", "hecras2dloose", "hecras2dpipe"], (
        f"both phases ran {called}"
    )
    assert sorted(called) == sorted(ADAPTER_KEYS), "an enabled adapter's act ran zero or twice"


def test_a_switched_off_adapter_is_not_called(monkeypatch):
    called: list[str] = []
    _spy_build_inputs(monkeypatch, called)

    _switched_scenario(
        triton=False, swmm=False, tritonloose=False, hecras2d=False, hecras2dloose=False, hecras2dpipe=False
    )._write_adapter_inputs()

    # The core runs a coupled adapter's act whenever a surface adapter runs (the TRITON-SWMM cfg rule); hecras2dpipe is
    # coupled and gates itself inside the act, which tests/test_adapter_conformance.py pins.
    assert called == ["tritonswmm", "hecras2dpipe"], "a switched-off adapter's act must not run"


def test_the_coupled_act_runs_for_any_surface_model_and_only_then(monkeypatch):
    """The base ran the coupled cfg generator for a TRITON-only system too (F5).

    Its own early return fired only when BOTH TRITON switches were off, so the rule is "a
    coupled adapter runs whenever a surface model runs". A standalone-SWMM-only system has no
    surface model, and the base wrote no coupled cfg there.
    """
    scenario = _switched_scenario(
        triton=True, tritonswmm=False, swmm=False, hecras2d=False, hecras2dloose=False, hecras2dpipe=False
    )
    assert scenario._adapter_runs("tritonswmm"), "a TRITON-only system must still write the coupled cfg"

    scenario = _switched_scenario(
        triton=False,
        tritonswmm=False,
        swmm=True,
        tritonloose=False,
        hecras2d=False,
        hecras2dloose=False,
        hecras2dpipe=False,
    )
    assert not scenario._adapter_runs("tritonswmm"), "a SWMM-only system has no coupled cfg in the base"
    assert scenario._adapter_runs("swmm")


def test_the_coupling_rewrite_runs_only_under_the_coupled_switch(monkeypatch):
    """F7: the base gated the inflow selection on the coupled switch, the cfg on any surface model.

    A TRITON-only system keeps ``TRITONSWMM.cfg`` (and its guards), but the hydraulics-model
    rewrite, ``_status/inflow_node_selection.json`` and the coupling-list refusal stay with the
    coupled model, so no selection record is written for a system that never couples.
    """
    rewrites: list[str] = []
    monkeypatch.setattr(TRITONSWMM_scenario, "_generate_TRITON_SWMM_cfg", lambda self: None)
    monkeypatch.setattr(
        TRITONSWMM_scenario,
        "_input_generator",
        SimpleNamespace(
            update_hydraulics_model_to_have_1_inflow_node_per_DEM_gridcell=lambda **_k: rewrites.append("rewrite")
        ),
        raising=False,
    )

    triton_only = _switched_scenario(
        triton=True, tritonswmm=False, swmm=False, hecras2d=False, hecras2dloose=False, hecras2dpipe=False
    )
    registry.get("tritonswmm").build_inputs(triton_only)
    assert rewrites == [], "a TRITON-only system must not rewrite its hydraulics model"

    coupled = _switched_scenario(
        triton=False, tritonswmm=True, swmm=False, hecras2d=False, hecras2dloose=False, hecras2dpipe=False
    )
    registry.get("tritonswmm").build_inputs(coupled)
    assert rewrites == ["rewrite"], "the coupled model's own switch must still select its inflow nodes"


def test_the_loop_does_not_reach_the_registered_fixtures(monkeypatch):
    """The population is the in-tree key set: a fixture registered later is not handed a core scenario."""
    called: list[str] = []
    _spy_build_inputs(monkeypatch, called)

    _switched_scenario()._write_adapter_inputs()

    assert set(called) <= set(registry.ADAPTER_MODULES)
    assert "double" not in called


# ---------------------------------------------------------------------------------------
# DR-6 -- the provision acts: compile when asked, assert otherwise
# ---------------------------------------------------------------------------------------


def test_each_adapter_declares_the_compile_flag_the_direct_invocation_uses():
    for key, flag in COMPILE_FLAGS.items():
        adapter_module = sw._adapter_module(registry.get(key))
        assert adapter_module.COMPILE_FLAG == flag
        assert sw._compile_flag(key) == flag
        # The published CLI string is unchanged, and it is the one the tier message names.
        assert flag in sw._compile_tier_message(key, refused=True)


@pytest.mark.parametrize("key", STANDIN_COMPILE_KEYS)
def test_provision_compiles_and_verifies_when_the_build_was_requested(key):
    system = _ProvisionSystem(on=key, present=False, produce=True)
    system.requested_builds = frozenset({key})

    registry.get(key).provision(system)

    assert system.compiled == [key], "a requested build must be produced through the adapter's own compile"


@pytest.mark.parametrize("key", STANDIN_COMPILE_KEYS)
def test_provision_refuses_a_requested_build_that_produced_nothing(key):
    system = _ProvisionSystem(on=key, present=False, produce=False)
    system.requested_builds = frozenset({key})

    with pytest.raises(ValueError):
        registry.get(key).provision(system)
    assert system.compiled == [key]


@pytest.mark.parametrize("key", STANDIN_COMPILE_KEYS)
def test_provision_builds_nothing_when_no_build_was_requested(key):
    """D84: a workflow-driven setup rule asserts the tier; it never races another node's build."""
    system = _ProvisionSystem(on=key, present=True)

    registry.get(key).provision(system)

    assert system.compiled == []


@pytest.mark.parametrize("key", STANDIN_COMPILE_KEYS)
def test_provision_refuses_an_absent_build_when_none_was_requested(key):
    system = _ProvisionSystem(on=key, present=False)

    with pytest.raises(ValueError):
        registry.get(key).provision(system)
    assert system.compiled == []


# ---------------------------------------------------------------------------------------
# DR-6 -- setup_workflow's loop: the enablement read and the skip notice
# ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("key", STANDIN_COMPILE_KEYS)
def test_the_setup_loop_provisions_every_enabled_adapter(key):
    system = _ProvisionSystem(on=key, present=True)

    assert sw._provision(system, _args()) == 0
    assert system.compiled == []


@pytest.mark.parametrize("key", ADAPTER_KEYS)
def test_the_setup_loop_skips_a_build_requested_for_a_disabled_adapter(key, caplog):
    import logging

    system = _ProvisionSystem(on=None, present=True)
    with caplog.at_level(logging.INFO, logger=sw.logger.name):
        assert sw._provision(system, _args(**{key: True})) == 0

    assert system.compiled == [], "a disabled adapter must never be compiled"
    # The skip sentence names the ANALYSIS's list since layout 35: the system switches it used to
    # name are gone, so the pin follows the message the shape moved.
    skip_lines = [
        record.getMessage() for record in caplog.records if "the analysis does not list the" in record.getMessage()
    ]
    # One flag requests every adapter that declares it (DR-8), so each sharer of the flag logs its own skip line.
    sharers = [sharer for sharer, flag in COMPILE_FLAGS.items() if flag == COMPILE_FLAGS[key]]
    assert len(skip_lines) == len(sharers), f"a skip reason was logged for an arm nobody requested: {skip_lines}"
    for sharer in sharers:
        skipped = f"Skipping the {registry.descriptor(sharer).label} build:"
        assert sum(skipped in line for line in skip_lines) == 1, (
            f"the skip reason does not name the requested arm {sharer}: {skip_lines}"
        )
    # The base logged the skip reason only for a REQUESTED build on a switched-off arm; an arm
    # nobody asked to build logs the "Not compiling" notice and no skip reason (F8).
    caplog.clear()
    with caplog.at_level(logging.INFO, logger=sw.logger.name):
        assert sw._provision(system, _args()) == 0
    messages = [record.getMessage() for record in caplog.records]
    assert not any("the analysis does not list the" in message for message in messages), messages
    assert sw._compile_tier_message(key, refused=False) in messages


def test_the_setup_loop_fails_closed_on_an_absent_build(caplog):
    import logging

    system = _ProvisionSystem(on="triton", present=False)
    with caplog.at_level(logging.ERROR, logger=sw.logger.name):
        assert sw._provision(system, _args()) == 1

    messages = [record.getMessage() for record in caplog.records]
    assert any(sw._compile_tier_message("triton_only", refused=True) in message for message in messages)


def test_the_tier_message_resolves_a_key_and_its_family_to_one_arm():
    """Both spellings name one arm, so the rendered remedy is byte-identical."""
    for key in ADAPTER_KEYS:
        family = registry.family_for(key)
        assert sw._compile_tier_message(key, refused=True) == sw._compile_tier_message(family, refused=True)
