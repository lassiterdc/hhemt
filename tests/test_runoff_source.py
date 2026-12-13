"""AC-3.1 (the runoff half) and AC-B-1: the runoff-source interface, a source per hydrograph consumer, and the
loose model's SWMM flooding source.

DR-6 says the runoff stage runs once per scenario behind ONE runoff-source interface and every adapter reads the
hydrographs at ``ScenarioPaths`` fields. TO-17 adds the falsifiable half: a runoff source that is not SWMM
hydrology, supplied as a test double through that interface, drives a 2D run, and no adapter and no
orchestration-core module is edited to accept it. DR-3 makes the seam return one source per consumer, and DR-4
adds ``SWMMFloodingRunoff``.

Everything here runs against stand-in scenarios and hand-written files, so no solver and no SWMM run is reached,
except the one test marked below, which executes SWMM and is skipped wherever the venue does not permit that.
"""

from __future__ import annotations

from pathlib import Path
from types import MethodType, SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import hhemt.scenario as scenario_module
from hhemt import runoff
from hhemt._compile_venue import swmm_execution_refused
from hhemt.exceptions import ProcessingError
from hhemt.scenario import TRITONSWMM_scenario
from tests import runoff_double

BASE_THREE = ("triton", "tritonswmm", "swmm")


def _field():
    """A stand-in log field that records what it was set to."""
    box = SimpleNamespace(value=None)
    box.set = lambda value: setattr(box, "value", value)
    box.get = lambda: box.value
    return box


def _stub_scenario(tmp_path: Path, *, hydrology: bool = True, enabled=BASE_THREE):
    """A scenario carrying exactly what the stage reads, with a recording runoff modeler."""
    calls: list[tuple] = []
    modeler = SimpleNamespace(
        create_hydrology_model=lambda destination: calls.append(("create_hydrology_model", Path(destination))),
        run_swmm_hydro_model=lambda **kwargs: calls.append(("run_swmm_hydro_model", kwargs)),
        write_hydrograph_files=lambda: calls.append(("write_hydrograph_files",)),
    )
    scenario = SimpleNamespace(
        _runoff_modeler=modeler,
        _system=SimpleNamespace(
            cfg_system=SimpleNamespace(toggle_use_swmm_for_hydrology=hydrology), enabled_adapter_keys=enabled
        ),
        _analysis=SimpleNamespace(cfg_analysis=SimpleNamespace(runoff_source="swmm_hydrographs")),
        scen_paths=SimpleNamespace(
            swmm_hydro_inp=tmp_path / "swmm" / "hydro.inp",
            hyg_timeseries=tmp_path / "strmflow" / "tseries.hyg",
            hyg_locs=tmp_path / "strmflow" / "loc.txt",
            swmm_loose_inp=tmp_path / "swmm_loose" / "loose.inp",
            swmm_loose_rpt_file=tmp_path / "swmm_loose" / "loose.rpt",
            swmm_loose_out_file=tmp_path / "swmm_loose" / "loose.out",
            hyg_loose_timeseries=tmp_path / "strmflow_loose" / "tseries.hyg",
            hyg_loose_locs=tmp_path / "strmflow_loose" / "loc.txt",
        ),
        log=SimpleNamespace(
            inp_hydro_model_created_successfully=SimpleNamespace(set=lambda value: calls.append(("log", value))),
            inp_loose_model_created_successfully=_field(),
            loose_swmm_sim_completed=_field(),
            loose_network_dry=_field(),
        ),
        sim_id_str="0-event_id.0",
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
    scenario, calls = _stub_scenario(tmp_path)
    sources: list[runoff_double.DoubleRunoffSource] = []

    def _factory(scen):
        source = runoff_double.DoubleRunoffSource(scen)
        sources.append(source)
        return (source,)

    monkeypatch.setattr(runoff, "runoff_sources_for", _factory)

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

    assert runoff.runoff_sources_for(scenario) == ()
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
    for implementation in (runoff.SWMMHydrologyRunoff, runoff.SWMMFloodingRunoff):
        for name in ("write_model", "run", "write_hydrographs"):
            assert hasattr(implementation, name), f"{implementation.__name__} no longer has {name}"
    for name in ("write_model", "run", "write_hydrographs"):
        assert hasattr(runoff.RunoffSource, name), f"the interface no longer declares {name}"


# --- DR-3: a source per hydrograph consumer ----------------------------------------------------------------------


def _kinds(scenario) -> list[type]:
    return [type(source) for source in runoff.runoff_sources_for(scenario)]


@pytest.mark.parametrize(
    ("enabled", "hydrology", "expected"),
    [
        (BASE_THREE, True, [runoff.SWMMHydrologyRunoff]),
        (("tritonloose",), True, [runoff.SWMMFloodingRunoff]),
        (("triton", "tritonloose"), True, [runoff.SWMMHydrologyRunoff, runoff.SWMMFloodingRunoff]),
        (
            ("triton", "tritonswmm", "swmm", "tritonloose"),
            True,
            [runoff.SWMMHydrologyRunoff, runoff.SWMMFloodingRunoff],
        ),
        (("tritonloose", "triton"), True, [runoff.SWMMHydrologyRunoff, runoff.SWMMFloodingRunoff]),
        (("tritonloose",), False, [runoff.SWMMFloodingRunoff]),
        (("triton", "tritonloose"), False, [runoff.SWMMFloodingRunoff]),
        (("triton",), False, []),
        (("swmm",), True, []),
    ],
)
def test_runoff_sources_for_names_one_source_per_distinct_consumer_in_registration_order(
    tmp_path, enabled, hydrology, expected
):
    """Each enabled surface adapter names its source by its descriptor's ``runoff_sources`` entry; each is held once.

    Only the hydrology source is gated by ``toggle_use_swmm_for_hydrology``; the standalone SWMM adapter accepts no
    surface products and so consumes no hydrograph.
    """
    scenario, _ = _stub_scenario(tmp_path, hydrology=hydrology, enabled=enabled)
    assert _kinds(scenario) == expected


def test_the_loose_adapters_name_the_flooding_source_and_no_other_adapter_names_one():
    from hhemt.adapters import registry

    names = {key: registry.descriptor(key).runoff_sources["swmm_hydrographs"] for key in registry.ADAPTER_MODULES}
    assert names == {
        "triton": "hydrology",
        "tritonswmm": "hydrology",
        "swmm": "hydrology",
        "tritonloose": "flooding",
        "hecras2d": "hydrology",
        "hecras2dloose": "flooding",
        "hecras2dpipe": "hydrology",
    }


def test_the_stage_runs_the_flooding_source_after_the_hydrology_source(tmp_path, monkeypatch):
    """Both sources write their model and run before either hydrograph is written, in registration order."""
    scenario, _ = _stub_scenario(tmp_path, enabled=("triton", "tritonloose"))
    order: list[str] = []

    class _Recorder:
        def __init__(self, name):
            self.name = name

        def write_model(self):
            order.append(f"{self.name}.write_model")

        def run(self, *, rerun_if_exists):
            order.append(f"{self.name}.run")

        def write_hydrographs(self):
            order.append(f"{self.name}.write_hydrographs")

    monkeypatch.setattr(
        runoff, "_SOURCES", {"hydrology": lambda s: _Recorder("hydrology"), "flooding": lambda s: _Recorder("flooding")}
    )

    runoff.prepare_runoff(scenario, rerun_if_exists=False)
    runoff.write_runoff_hydrographs(scenario)

    assert order == [
        "hydrology.write_model",
        "hydrology.run",
        "flooding.write_model",
        "flooding.run",
        "hydrology.write_hydrographs",
        "flooding.write_hydrographs",
    ]


# --- DR-4: the ponding override and the window refusal -----------------------------------------------------------

_DRIVER_HEAD = """[TITLE]
loose synthetic

[OPTIONS]
FLOW_UNITS           CMS
FLOW_ROUTING         DYNWAVE
START_DATE           01/01/2020
START_TIME           00:00:00
REPORT_START_DATE    01/01/2020
REPORT_START_TIME    00:00:00
END_DATE             01/01/2020
END_TIME             01:00:00
REPORT_STEP          00:00:10
"""


def _write_model_with(monkeypatch, tmp_path, driver_text):
    scenario, _ = _stub_scenario(tmp_path, enabled=("tritonloose",))

    def _fake(scen, role, destination):
        assert role == "full"
        Path(destination).parent.mkdir(parents=True, exist_ok=True)
        Path(destination).write_text(driver_text, encoding="utf-8", newline="")

    monkeypatch.setattr("hhemt.swmm_utils.write_swmm_role_model", _fake)
    source = runoff.SWMMFloodingRunoff(scenario)
    return scenario, source


def test_write_model_replaces_an_existing_allow_ponding_row_in_place(tmp_path, monkeypatch):
    text = _DRIVER_HEAD + "ALLOW_PONDING        YES   ; node ponding\n\n[JUNCTIONS]\n"
    scenario, source = _write_model_with(monkeypatch, tmp_path, text)

    source.write_model()

    written = Path(scenario.scen_paths.swmm_loose_inp).read_text()
    rows = [line for line in written.splitlines() if line.strip().startswith("ALLOW_PONDING")]
    assert rows == ["ALLOW_PONDING        NO   ; node ponding"], rows
    assert written.index("REPORT_STEP") < written.index("ALLOW_PONDING") < written.index("[JUNCTIONS]")
    assert scenario.log.inp_loose_model_created_successfully.get() is True


def test_write_model_inserts_allow_ponding_no_at_the_end_of_the_first_options_section(tmp_path, monkeypatch):
    text = _DRIVER_HEAD + "\n[JUNCTIONS]\n"
    scenario, source = _write_model_with(monkeypatch, tmp_path, text)

    source.write_model()

    written = Path(scenario.scen_paths.swmm_loose_inp).read_text()
    options = written.split("[OPTIONS]")[1].split("[JUNCTIONS]")[0]
    rows = [line for line in options.splitlines() if line.strip()]
    assert rows[-1].split() == ["ALLOW_PONDING", "NO"], rows
    assert sum(line.split()[0] == "ALLOW_PONDING" for line in rows) == 1


@pytest.mark.parametrize(
    "report_row",
    ["REPORT_START_DATE    01/01/2020", "REPORT_START_TIME    00:00:00"],
)
def test_write_model_refuses_a_report_start_that_differs_from_start(tmp_path, monkeypatch, report_row):
    changed = report_row.replace("01/01/2020", "01/02/2020").replace("00:00:00", "00:10:00")
    text = (_DRIVER_HEAD + "\n[JUNCTIONS]\n").replace(report_row, changed)
    scenario, source = _write_model_with(monkeypatch, tmp_path, text)

    with pytest.raises(ProcessingError, match="REPORT_START"):
        source.write_model()


def test_write_model_refuses_a_non_cms_flow_unit(tmp_path, monkeypatch):
    text = (_DRIVER_HEAD + "\n[JUNCTIONS]\n").replace("FLOW_UNITS           CMS", "FLOW_UNITS           LPS")
    _, source = _write_model_with(monkeypatch, tmp_path, text)

    with pytest.raises(ProcessingError, match="flow units"):
        source.write_model()


# --- DR-4: the closure check -------------------------------------------------------------------------------------


def _rpt(path: Path, flooding_million_litres: float) -> Path:
    """A report with the lines the system-results scan reads; the Flooding Loss is in 10^6 L as SWMM prints it."""
    path.write_text(
        "  Flow Units ............... CMS\n"
        "  **************************\n"
        "  Flow Routing Continuity\n"
        "  **************************\n"
        f"  Flooding Loss ............ {flooding_million_litres / 1000:11.3f} {flooding_million_litres:15.3f}\n"
        "  Continuity Error (%) ..... 0.001\n"
        "  Analysis ended on:  Wed Jan  1 01:00:00 2020\n"
    )
    return path


def _frame(volume_m3: float, *, steps: int = 61, hours: float = 1.0, columns: int = 2) -> pd.DataFrame:
    """A hydrograph table whose trapezoidal volume is ``volume_m3``, split evenly over ``columns`` cells."""
    t = np.linspace(0.0, hours, steps)
    q = np.full(steps, volume_m3 / columns / (hours * 3600.0))
    data = {"timestep": t}
    data.update({(float(i), 0.0): q for i in range(columns)})
    return pd.DataFrame(data)


def test_the_hydrograph_volume_is_the_trapezoid_over_the_timestep_column_times_3600():
    assert runoff.hydrograph_volume_m3(_frame(1234.5)) == pytest.approx(1234.5)
    assert runoff.hydrograph_volume_m3(pd.DataFrame({"timestep": [0.0, 1.0]})) == 0.0


def test_the_rpt_flooding_loss_is_read_in_cubic_meters(tmp_path):
    assert runoff.rpt_flooding_volume_m3(_rpt(tmp_path / "a.rpt", 0.250)) == pytest.approx(250.0)


def test_a_hydrograph_inside_the_tolerance_closes_and_is_not_dry(tmp_path):
    rpt = _rpt(tmp_path / "loose.rpt", 0.250)  # 250 m3
    assert runoff.check_flooding_closure(_frame(250.0 * (1 + runoff.FLOODING_CLOSURE_RTOL / 2)), rpt) is False


def test_a_perturbed_hydrograph_fails_the_closure_check_naming_the_volumes_and_the_tolerance(tmp_path):
    rpt = _rpt(tmp_path / "loose.rpt", 0.250)
    with pytest.raises(ProcessingError) as refused:
        runoff.check_flooding_closure(_frame(250.0 * (1 + 2 * runoff.FLOODING_CLOSURE_RTOL)), rpt)
    message = str(refused.value)
    assert "V_hyg" in message and "V_rpt" in message and "tolerance" in message


def test_the_absolute_floor_governs_a_small_volume(tmp_path):
    rpt = _rpt(tmp_path / "loose.rpt", 0.005)  # 5 m3: rtol * V_rpt is far below the 1 m3 floor
    assert runoff.check_flooding_closure(_frame(5.9), rpt) is False
    with pytest.raises(ProcessingError):
        runoff.check_flooding_closure(_frame(6.2), rpt)


def test_a_dry_event_is_recorded_and_writes_zero_source_columns(tmp_path):
    rpt = _rpt(tmp_path / "loose.rpt", 0.0)
    empty = pd.DataFrame({"timestep": np.linspace(0.0, 1.0, 5)})
    assert runoff.check_flooding_closure(empty, rpt) is True
    with pytest.raises(ProcessingError):
        runoff.check_flooding_closure(_frame(5.0), rpt)


def test_the_hydrograph_pair_is_written_in_the_tseries_and_locs_format(tmp_path):
    t = np.linspace(0.0, 1.0, 4)
    locs = pd.DataFrame(
        {"node_key": ["J1", "J2", "O1"], "dem_x_coord": [5.0, 5.0, 15.0], "dem_y_coord": [5.0, 5.0, 5.0]}
    )
    flooding = {"J1": np.array([0.0, 1.0, 1.0, 0.0]), "J2": np.array([0.0, 1.0, 1.0, 0.0])}

    frame = runoff.write_loose_hydrograph_files(
        flooding,
        locs,
        ["O1"],
        t,
        hyg_timeseries=tmp_path / "strmflow_loose" / "tseries.hyg",
        hyg_locs=tmp_path / "strmflow_loose" / "loc.txt",
        header="%Runoff for sim x",
    )

    assert (tmp_path / "strmflow_loose" / "loc.txt").read_text() == "%X-Location,Y-Location\n5.0,5.0\n"
    lines = (tmp_path / "strmflow_loose" / "tseries.hyg").read_text().splitlines()
    assert lines[:2] == ["%Runoff for sim x", "%Time(hr) Discharge (m3/s)"]
    assert len(lines) == 2 + len(t)
    assert frame.shape == (4, 2)
    # Two nodes of one DEM cell are summed into one column.
    assert frame.iloc[1, 1] == pytest.approx(2.0)


def test_a_dry_network_writes_a_pair_with_no_source_columns(tmp_path):
    t = np.linspace(0.0, 1.0, 4)
    locs = pd.DataFrame({"node_key": ["J1", "O1"], "dem_x_coord": [5.0, 15.0], "dem_y_coord": [5.0, 5.0]})

    frame = runoff.write_loose_hydrograph_files(
        {"J1": np.zeros(4)},
        locs,
        ["O1"],
        t,
        hyg_timeseries=tmp_path / "tseries.hyg",
        hyg_locs=tmp_path / "loc.txt",
        header="%Runoff for sim x",
    )

    assert list(frame.columns) == ["timestep"]
    assert (tmp_path / "loc.txt").read_text() == "%X-Location,Y-Location\n"
    assert len(pd.read_csv(tmp_path / "loc.txt")) == 0


# --- AC-B-1: the simulation-bearing check (runs where the venue permits SWMM) -------------------------------------

_SYNTHETIC = """[TITLE]
loose synthetic

[OPTIONS]
FLOW_UNITS           CMS
INFILTRATION         HORTON
FLOW_ROUTING         DYNWAVE
ALLOW_PONDING        NO
START_DATE           01/01/2020
START_TIME           00:00:00
REPORT_START_DATE    01/01/2020
REPORT_START_TIME    00:00:00
END_DATE             01/01/2020
END_TIME             01:00:00
WET_STEP             00:00:10
DRY_STEP             00:00:10
ROUTING_STEP         00:00:05
REPORT_STEP          00:00:10

[RAINGAGES]
RG1  INTENSITY 0:10 1.0 TIMESERIES TS1

[TIMESERIES]
TS1  01/01/2020 00:00 {rain}
TS1  01/01/2020 00:30 {rain}
TS1  01/01/2020 00:40 0

[SUBCATCHMENTS]
S1  RG1  J1  1  100  100  0.5  0

[SUBAREAS]
S1  0.01  0.1  0.05  0.05  25  OUTLET

[INFILTRATION]
S1  3.5  0.5  4  7  0

[JUNCTIONS]
J1  0   3  0  0  0
J2  -1  3  0  0  0

[OUTFALLS]
O1  -2  FREE  NO

[CONDUITS]
C1  J1  J2  400  0.013  0  0  0  0
C2  J2  O1  400  0.013  0  0  0  0

[XSECTIONS]
C1  CIRCULAR  0.15  0  0  0  1
C2  CIRCULAR  0.15  0  0  0  1

[REPORT]
INPUT         NO
CONTROLS      NO
SUBCATCHMENTS ALL
NODES         ALL
LINKS         ALL

[COORDINATES]
J1  5   5
J2  15  5
O1  25  5

[Polygons]
S1  0  0
S1  10  0
S1  10  10
S1  0  10
"""


def _synthetic_scenario(tmp_path: Path, rain: float):
    import rioxarray  # noqa: F401  (registers the .rio accessor)
    import xarray as xr

    scenario, _ = _stub_scenario(tmp_path, enabled=("tritonloose",))
    paths = scenario.scen_paths
    paths.swmm_loose_inp.parent.mkdir(parents=True)
    paths.swmm_loose_inp.write_text(_SYNTHETIC.format(rain=rain))
    dem = xr.DataArray(
        np.zeros((3, 3)), dims=("y", "x"), coords={"y": [25.0, 15.0, 5.0], "x": [5.0, 15.0, 25.0]}
    ).rio.write_crs("EPSG:32618")
    dem_path = tmp_path / "dem.tif"
    dem.rio.to_raster(dem_path)
    scenario._system.sys_paths = SimpleNamespace(dem_processed=dem_path)
    return scenario


def test_the_flooding_source_closes_on_the_report_and_a_dry_event_is_recorded(tmp_path):
    # Read at run time: the venue guard is true only inside a test phase, so a decorator would read it at collection.
    if swmm_execution_refused():
        pytest.skip("executes SWMM; the declared venue does not permit that")
    wet = _synthetic_scenario(tmp_path / "wet", rain=100.0)
    source = runoff.SWMMFloodingRunoff(wet)
    source.run(rerun_if_exists=True)
    assert runoff.rpt_flooding_volume_m3(wet.scen_paths.swmm_loose_rpt_file) > 1.0
    source.write_hydrographs()
    assert wet.log.loose_network_dry.get() is False
    assert len(pd.read_csv(wet.scen_paths.hyg_loose_locs)) >= 1

    dry = _synthetic_scenario(tmp_path / "dry", rain=0.0)
    runoff.SWMMFloodingRunoff(dry).run(rerun_if_exists=True)
    runoff.SWMMFloodingRunoff(dry).write_hydrographs()
    assert runoff.rpt_flooding_volume_m3(dry.scen_paths.swmm_loose_rpt_file) <= 1.0
    assert dry.log.loose_network_dry.get() is True
    assert len(pd.read_csv(dry.scen_paths.hyg_loose_locs)) == 0


def test_a_loose_out_without_node_results_is_refused_naming_the_report_section(tmp_path, monkeypatch):
    class _OutputWithoutNodes:
        units = {"flow": "CMS"}
        nodes: dict = {}

        def __init__(self, path):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    import pyswmm

    monkeypatch.setattr(pyswmm, "Output", _OutputWithoutNodes)
    locs = pd.DataFrame({"node_key": ["J1", "O1"], "dem_x_coord": [5.0, 25.0], "dem_y_coord": [5.0, 5.0]})

    with pytest.raises(ProcessingError, match=r"J1.*NODES ALL") as excinfo:
        runoff.read_flooding_by_node(tmp_path / "loose.out", locs, ["O1"])

    assert "O1" not in excinfo.value.reason.split("NODES ALL")[0]
