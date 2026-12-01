"""AC-3.1, the runoff half: one runoff-source interface, and a different source driving a run.

DR-6 says the runoff stage runs once per scenario behind ONE runoff-source interface whose one
implementation is today's SWMM hydrology role, and every adapter reads the hydrographs at the
neutral ``ScenarioPaths`` fields. TO-17 adds the falsifiable half: a runoff source that is not
SWMM hydrology, supplied as a test double through that interface, drives a 2D run, and no
adapter and no orchestration-core module is edited to accept it.

Both halves are exercised here against stand-in scenarios, so no solver and no SWMM run is
reached -- the AC-3.1 tier is the laptop checkout.
"""

from __future__ import annotations

from pathlib import Path
from types import MethodType, SimpleNamespace

import pytest

import hhemt.scenario as scenario_module
from hhemt import runoff
from hhemt.scenario import TRITONSWMM_scenario
from tests import runoff_double


def _stub_scenario(tmp_path: Path, *, hydrology: bool = True):
    """A scenario carrying exactly what the stage reads, with a recording runoff modeler."""
    calls: list[tuple] = []
    modeler = SimpleNamespace(
        create_hydrology_model=lambda destination: calls.append(("create_hydrology_model", Path(destination))),
        run_swmm_hydro_model=lambda **kwargs: calls.append(("run_swmm_hydro_model", kwargs)),
        write_hydrograph_files=lambda: calls.append(("write_hydrograph_files",)),
    )
    scenario = SimpleNamespace(
        _runoff_modeler=modeler,
        _system=SimpleNamespace(cfg_system=SimpleNamespace(toggle_use_swmm_for_hydrology=hydrology)),
        scen_paths=SimpleNamespace(
            swmm_hydro_inp=tmp_path / "swmm" / "hydro.inp",
            hyg_timeseries=tmp_path / "strmflow" / "tseries.hyg",
            hyg_locs=tmp_path / "strmflow" / "loc.txt",
        ),
        log=SimpleNamespace(
            inp_hydro_model_created_successfully=SimpleNamespace(set=lambda value: calls.append(("log", value)))
        ),
    )
    # The stub binds the REAL first step, so the stage is exercised end to end: that step's
    # flow-unit refusal is the base's, and the test replaces it at ``hhemt.scenario``'s name.
    scenario._write_runoff_model = MethodType(TRITONSWMM_scenario._write_runoff_model, scenario)
    return scenario, calls


def test_the_swmm_source_drives_the_base_steps_in_the_base_order(tmp_path, monkeypatch):
    """The one implementation writes the model, refuses its unit, runs it, then writes the hydrographs."""
    refused: list[list[Path]] = []
    monkeypatch.setattr(scenario_module, "refuse_us_flow_units", lambda paths: refused.append(list(paths)))
    scenario, calls = _stub_scenario(tmp_path)

    runoff.prepare_runoff(scenario, rerun_if_exists=True)
    runoff.write_runoff_hydrographs(scenario)

    assert calls == [
        ("create_hydrology_model", scenario.scen_paths.swmm_hydro_inp),
        ("run_swmm_hydro_model", {"rerun_if_exists": True, "verbose": False}),
        ("log", True),
        ("write_hydrograph_files",),
    ], f"the stage's steps or their order moved: {calls}"
    assert refused == [[scenario.scen_paths.swmm_hydro_inp]], "the runoff model's flow unit is no longer checked"


def test_a_different_runoff_source_drives_a_2d_run_through_the_one_interface(tmp_path, monkeypatch):
    """TO-17: the double is installed by replacing the factory; no adapter and no core module changes.

    The point of the assertion pair is the HAND-OFF: the double writes the neutral fields the
    adapters read, and the SWMM implementation's steps do not run at all -- so nothing in the
    pipeline can tell which source produced the hydrographs.
    """
    installed = runoff_double.install(monkeypatch)
    scenario, calls = _stub_scenario(tmp_path)
    sources: list[runoff_double.DoubleRunoffSource] = []

    def _factory(scen):
        source = installed(scen)
        sources.append(source)
        return source

    monkeypatch.setattr(runoff, "runoff_source_for", _factory)

    runoff.prepare_runoff(scenario, rerun_if_exists=False)
    runoff.write_runoff_hydrographs(scenario)

    assert calls == [], f"the SWMM hydrology implementation ran behind the double: {calls}"
    assert [source.calls for source in sources] == [
        ["write_model", "run(rerun_if_exists=False)"],
        ["write_hydrographs"],
    ], f"the double was not driven through the interface: {[source.calls for source in sources]}"
    assert Path(scenario.scen_paths.hyg_locs).read_text() == runoff_double.LOCATIONS_TEXT
    assert Path(scenario.scen_paths.hyg_timeseries).read_text() == runoff_double.HYDROGRAPH_TEXT
    assert Path(scenario.scen_paths.swmm_hydro_inp).exists(), "the double's model file did not land"


def test_no_runoff_source_runs_when_the_hydrology_switch_is_off(tmp_path):
    """The switch is read ONCE, in the factory, so both entry points are no-ops together."""
    scenario, calls = _stub_scenario(tmp_path, hydrology=False)

    assert runoff.runoff_source_for(scenario) is None
    runoff.prepare_runoff(scenario, rerun_if_exists=False)
    runoff.write_runoff_hydrographs(scenario)

    assert calls == [], f"a stage step ran with the hydrology switch off: {calls}"


@pytest.mark.parametrize("rerun", [False, True])
def test_the_stage_runs_its_source_once_per_call(tmp_path, monkeypatch, rerun):
    """One resolution and one run per entry point: the stage does not re-resolve mid-way."""
    refused: list[list[Path]] = []
    monkeypatch.setattr(scenario_module, "refuse_us_flow_units", lambda paths: refused.append(list(paths)))
    scenario, calls = _stub_scenario(tmp_path)

    runoff.prepare_runoff(scenario, rerun_if_exists=rerun)

    assert len([call for call in calls if call[0] == "run_swmm_hydro_model"]) == 1
    assert len(refused) == 1


def test_the_interface_is_the_documented_three_steps():
    """A source supplies write_model, run and write_hydrographs -- the contract a substitute implements."""
    for name in ("write_model", "run", "write_hydrographs"):
        assert hasattr(runoff.SWMMHydrologyRunoff, name), f"the one implementation no longer has {name}"
        assert hasattr(runoff.RunoffSource, name), f"the interface no longer declares {name}"
