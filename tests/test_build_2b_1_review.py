"""Reviewer instruments for chunk 2b.1 (DR-6's runner loop and the provision acts).

Each test pins one base behaviour the chunk's own test file does not, and that the chunk's
diff changes. Stand-ins only: no compile and no solver is reached.
"""

from __future__ import annotations

import logging
from types import SimpleNamespace

import pytest

from hhemt import setup_workflow as sw
from hhemt.exceptions import ProcessingError
from hhemt.scenario import TRITONSWMM_scenario
from tests.test_adapter_build_inputs import _args, _ProvisionSystem, _switched_scenario
from tests.test_scenario_boundary_guards import _scenario_for_preparation, _StopAfterTheChecks


def _prebuilt_free_scenario(**switches) -> TRITONSWMM_scenario:
    """A switched scenario whose analysis names no prebuilt model directory and whose paths hold no TRITON cfg.

    ``stage_prebuilt_surface`` reads the analysis's prebuilt entries and the scenario's ``scen_paths`` after the
    TRITON-only act writes its cfg; with neither present it copies nothing, which is the state these two tests
    leave to the other acts they spy on.
    """
    scenario = _switched_scenario(**switches)
    scenario._analysis = SimpleNamespace(cfg_analysis=SimpleNamespace())
    scenario.scen_paths = SimpleNamespace()
    return scenario


def test_standalone_swmm_unit_refusal_still_precedes_the_hydrology_run(tmp_path):
    """Base wrote the standalone model and refused a non-CMS unit BEFORE the hydrology model ran.

    The refusal moved into ``swmm.build_inputs``, which the loop calls after the hydrology run,
    so a wrong-unit standalone template now fails after the hydrology model spent its compute.
    """
    scen, calls = _scenario_for_preparation(tmp_path, "FLOW_UNITS CFS")
    scen._system.cfg_system.toggle_triton_model = False
    scen._system.cfg_system.toggle_tritonswmm_model = False

    with pytest.raises((ProcessingError, _StopAfterTheChecks)) as raised:
        scen.prepare_scenario()

    assert isinstance(raised.value, ProcessingError), "the wrong-unit standalone model was not refused at all"
    assert calls == [], f"the hydrology model ran before the unit refusal: {calls}"


def test_a_triton_only_system_still_runs_the_coupled_cfg_generator(monkeypatch):
    """Base called ``_generate_TRITON_SWMM_cfg`` for every system with a TRITON model on.

    The method's own docstring, the DEM-rim and manhole guards it applies and the
    forcing-window agreement check on ``TRITONSWMM.cfg`` all rest on that. The loop now calls it
    only for an enabled coupled adapter, so a TRITON-only system loses the cfg, its guards and
    the agreement check.
    """
    called: list[str] = []
    monkeypatch.setattr(TRITONSWMM_scenario, "_generate_TRITON_SWMM_cfg", lambda self: called.append("coupled cfg"))
    monkeypatch.setattr(TRITONSWMM_scenario, "_generate_TRITON_cfg", lambda self: called.append("triton cfg"))
    monkeypatch.setattr(
        TRITONSWMM_scenario,
        "_input_generator",
        SimpleNamespace(update_hydraulics_model_to_have_1_inflow_node_per_DEM_gridcell=lambda **_k: None),
        raising=False,
    )

    _prebuilt_free_scenario(
        triton=True,
        tritonswmm=False,
        swmm=False,
        tritonloose=False,
        hecras2d=False,
        hecras2dloose=False,
        hecras2dpipe=False,
    )._write_adapter_inputs()

    assert "coupled cfg" in called, f"a TRITON-only system no longer reaches the coupled cfg generator: {called}"


def test_a_failed_requested_compile_is_not_reported_as_an_absent_build(caplog):
    """Base returned 1 after a failed requested compile without the 'no build found' remedy.

    The refusal tells the reader to run the direct invocation they just ran with the flag.
    """
    system = _ProvisionSystem(on="triton", present=False, produce=False)

    with caplog.at_level(logging.ERROR, logger=sw.logger.name):
        assert sw._provision(system, _args(triton=True)) == 1

    messages = [record.getMessage() for record in caplog.records]
    assert not any("no successful build was found" in message for message in messages), messages


def test_the_not_compiling_notice_still_fires_on_a_native_run(caplog):
    """Base logged the one-line skip notice for every arm not being built, on every native run."""
    system = _ProvisionSystem(on="tritonswmm", present=True)

    with caplog.at_level(logging.INFO, logger=sw.logger.name):
        assert sw._provision(system, _args()) == 0

    messages = [record.getMessage() for record in caplog.records]
    assert sw._compile_tier_message("tritonswmm", refused=False) in messages, messages


def test_a_triton_only_system_neither_selects_nor_writes_a_coupling_list(monkeypatch):
    """Base gated the coupling-list rewrite on the coupled switch alone, though the cfg ran for TRITON-only.

    The coupled act now runs for a TRITON-only system (to keep the cfg), and it carries the
    rewrite with it; the rewrite also writes ``_status/inflow_node_selection.json``.
    """
    rewrites: list[str] = []
    monkeypatch.setattr(TRITONSWMM_scenario, "_generate_TRITON_SWMM_cfg", lambda self: None)
    monkeypatch.setattr(TRITONSWMM_scenario, "_generate_TRITON_cfg", lambda self: None)
    monkeypatch.setattr(
        TRITONSWMM_scenario,
        "_input_generator",
        SimpleNamespace(
            update_hydraulics_model_to_have_1_inflow_node_per_DEM_gridcell=lambda **_k: rewrites.append("rewrite")
        ),
        raising=False,
    )

    _prebuilt_free_scenario(
        triton=True,
        tritonswmm=False,
        swmm=False,
        tritonloose=False,
        hecras2d=False,
        hecras2dloose=False,
        hecras2dpipe=False,
    )._write_adapter_inputs()

    assert rewrites == [], "a system with the coupled model off had its hydraulics model rewritten"


def test_the_skip_reason_names_only_the_arm_that_was_requested_while_switched_off(caplog):
    """Base logged 'Skipping the X build' only when X's flag was passed and X was off.

    Arms that were never requested log the one-line notice and no skip reason; a requested
    arm that is off logs its skip reason and then the notice.
    """
    system = _ProvisionSystem(on=None, present=True)

    with caplog.at_level(logging.INFO, logger=sw.logger.name):
        assert sw._provision(system, _args(swmm=True)) == 0

    messages = [record.getMessage() for record in caplog.records]
    skips = [message for message in messages if message.startswith("Skipping the ")]
    assert len(skips) == 1 and "SWMM" in skips[0], skips
    assert sw._compile_tier_message("swmm", refused=False) in messages, messages
