"""Reviewer instruments for chunk 2b.2 (the runoff stage behind one source, and DR-8's preflight).

The coder's tests drive the stage on stand-in scenarios; these drive it through the real
``prepare_scenario`` order, because that is where AC-3.1's "runs SWMM hydrology once" and
TO-17's "drives a 2D run" are decided. Stand-ins only: no solver and no SWMM run is reached.
"""

from __future__ import annotations

from types import SimpleNamespace

import hhemt.scenario as scenario_module
from hhemt import runoff
from hhemt.adapters import registry
from hhemt.scenario import TRITONSWMM_scenario
from tests import runoff_double
from tests.test_scenario_boundary_guards import _scenario_for_preparation


def _prepared_to_the_end(tmp_path, monkeypatch, events: list[str]):
    """A scenario whose every collaborator records into ``events`` and whose preparation completes."""
    scen, _calls = _scenario_for_preparation(tmp_path, "FLOW_UNITS CMS")
    cfg = scen._system.cfg_system
    cfg.toggle_triton_model = True
    cfg.toggle_tritonswmm_model = True
    cfg.toggle_swmm_model = False
    scen._runoff_modeler = SimpleNamespace(
        write_swmm_rainfall_dat_files=lambda: None,
        write_swmm_waterlevel_dat_files=lambda: None,
        create_hydrology_model=lambda dest: (
            dest.write_text("[OPTIONS]\nFLOW_UNITS CMS\n"),
            events.append("hydro model"),
        ),
        run_swmm_hydro_model=lambda **_k: events.append("hydro run"),
        write_hydrograph_files=lambda: events.append("hydrographs"),
    )
    scen._input_generator = SimpleNamespace(
        create_hydraulics_model=lambda dest: dest.write_text("[OPTIONS]\nFLOW_UNITS CMS\n"),
        create_external_boundary_condition_files=lambda: events.append("external bc"),
    )
    scen._link_native_builds_into_sim = lambda: None
    scen.scen_paths.hyg_timeseries = tmp_path / "tseries.hyg"
    scen.scen_paths.hyg_locs = tmp_path / "loc.txt"
    monkeypatch.setattr(scenario_module, "_assert_scenario_forcing_window_agreement", lambda _s: None)
    for key in ("triton", "tritonswmm"):
        monkeypatch.setattr(
            type(registry.get(key)), "build_inputs", lambda self, scenario, _k=key: events.append(f"act {_k}")
        )
    return scen


def test_two_surface_adapters_share_one_hydrology_run_and_read_its_hydrographs(tmp_path, monkeypatch):
    """AC-3.1: with triton and tritonswmm enabled, SWMM hydrology runs once, ahead of both acts."""
    events: list[str] = []
    scen = _prepared_to_the_end(tmp_path, monkeypatch, events)

    scen.prepare_scenario()

    assert events.count("hydro run") == 1, events
    assert events == ["hydro model", "hydro run", "external bc", "hydrographs", "act triton", "act tritonswmm"], events


def test_the_double_drives_a_prepare_with_no_swmm_hydrology_and_hands_off_before_the_acts(tmp_path, monkeypatch):
    """TO-17 through ``prepare_scenario``: the double's steps replace the SWMM ones at the base's two sites."""
    events: list[str] = []
    scen = _prepared_to_the_end(tmp_path, monkeypatch, events)
    runoff_double.install(monkeypatch)
    seen_at_act: dict[str, bool] = {}
    monkeypatch.setattr(
        type(registry.get("triton")),
        "build_inputs",
        lambda self, scenario: (
            events.append("act triton"),
            seen_at_act.update(hyg=scenario.scen_paths.hyg_timeseries.exists()),
        ),
    )

    scen.prepare_scenario()

    assert "hydro model" not in events and "hydro run" not in events and "hydrographs" not in events, events
    assert events[:2] == ["external bc", "act triton"], events
    assert seen_at_act == {"hyg": True}, "an adapter act ran before the double's hydrographs existed"


def test_the_runoff_stage_names_no_solver():
    """The seam module is solver-neutral: no registered key appears as a literal in it."""
    import inspect

    source = inspect.getsource(runoff)
    for key in registry.ADAPTER_MODULES:
        assert f'"{key}"' not in source and f"'{key}'" not in source, f"runoff.py spells the key {key!r}"
    assert TRITONSWMM_scenario  # the scenario still owns the base's writer
