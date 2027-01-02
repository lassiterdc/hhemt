"""AC-F1-1 (chunk F1): the hecras2dpipe shared build, driven end to end against a stand-in preparation stage.

No solver, Wine or image runs. ``build_shared`` is called for real; only ``run_stage`` is replaced, by a stand-in that
plays HEC-RAS's preparation: it checks the pipe groups are already in the geometry HDF (DR-3's order), records a
successful shared step, and retypes nodes the way a given test needs (DR-4).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pandas as pd
import pytest
import xarray as xr

import hhemt.system  # noqa: F401
from hhemt import water_level_boundary as wlb
from hhemt.adapters import _hecras_family as family
from hhemt.adapters import _hecras_names as names
from hhemt.adapters import _hecras_project as hp
from hhemt.adapters import registry
from hhemt.adapters.hecras2dpipe import (
    NODE_TYPES_RECORD,
    check_outlet_blocks,
    read_back_node_connection,
    read_back_outlet_stage,
)
from hhemt.exceptions import ConfigurationError, ProcessingError

KEY = "hecras2dpipe"
GEOMETRY_HDF = f"{names.PROJECT_STEM}.g{names.GEOMETRY_NUMBER}.hdf"

CONDUIT_HEADER = "name,system_name,modeling_approach,mesh_cell_length,us_backflow_loss,ds_backflow_loss"
TOP_HEADER = (
    "node,name,top_inlet_elevation,weir_length,weir_coefficient,orifice_area,orifice_coefficient,surcharge_only"
)
SIDE_HEADER = "node,name,side_inlet_elevation,shape,rise,span,weir_coefficient,orifice_coefficient,surcharge_only"


def _network_files(
    tmp_path: Path,
    *,
    outfall: str | None = None,
    node: str = "O1",
    stale_template: bool = False,
    storage: bool = False,
    inlet: bool = False,
    runoff: bool = False,
    junction: str = "J1 12 3 0 0 0",
    top_inlet_row: str | None = None,
    side_inlet_row: str | None = None,
):
    """A J1 -> [S1] -> O1 SWMM file (node coordinates lie on the DEM below) and its supplementary CSVs."""
    outfall = outfall if outfall is not None else f"{node} 5 FREE NO"
    down = "S1" if storage else node
    lines = ["[OPTIONS]", "FLOW_UNITS CMS", "LINK_OFFSETS DEPTH", "[JUNCTIONS]", junction, "[OUTFALLS]", outfall]
    if runoff:
        lines += ["[SUBCATCHMENTS]", "SC1 RG1 J1 1 50 100 0.5 0"]
    if storage:
        lines += ["[STORAGE]", "S1 8 2 0 FUNCTIONAL 0 0 100"]
    lines += ["[CONDUITS]", f"C1 J1 {down} 100 0.013 0 0 0 0"]
    if storage:
        lines.append(f"C2 S1 {node} 100 0.013 0 0 0 0")
    lines += ["[XSECTIONS]", "C1 CIRCULAR 1 0 0 0 1"]
    if storage:
        lines.append("C2 CIRCULAR 1 0 0 0 1")
    lines += ["[COORDINATES]", "J1 0 0", f"{node} 200 0"]
    if storage:
        lines.append("S1 100 0")
    if stale_template:
        lines += ["[TIMESERIES]", "water_level 06/15/2001 03:00:00 0", "water_level 06/17/2001 04:34:00 0"]
    inp = tmp_path / "pipes.inp"
    inp.write_text("\n".join(lines) + "\n")
    conduits = ["C1,Base,Hydraulic,5,0.1,0.2"] + (["C2,Base,Hydraulic,5,0.1,0.2"] if storage else [])
    files = {
        "junction_node": "name,base_area\nJ1,4\n",
        "outfall_node": f"name,base_area\n{node},0\n",
        "normal_depth_outfall": "name,friction_slope\n" + (f"{node},0.001\n" if "FREE" in outfall else ""),
        "conduit": "\n".join([CONDUIT_HEADER, *conduits]) + "\n",
    }
    if inlet:
        files["top_inlet"] = f"{TOP_HEADER}\nJ1,T1,12.5,1,3,0.5,0.67,false\n"
    if top_inlet_row is not None:
        files["top_inlet"] = f"{TOP_HEADER}\n{top_inlet_row}\n"
    if side_inlet_row is not None:
        files["side_inlet"] = f"{SIDE_HEADER}\n{side_inlet_row}\n"
    csvs = {}
    for name, text in files.items():
        csvs[name] = tmp_path / f"{name}.csv"
        csvs[name].write_text(text)
    return inp, csvs


def _system(
    tmp_path: Path,
    inp: Path,
    csvs: dict[str, Path],
    min_areas: dict[str, float] | None = None,
    *,
    node_overrides: dict[str, list[float]] | None = None,
    dem_row: str | None = None,
    burial_limit: float | None = None,
    burial_exempt: list[str] | None = None,
):
    dem = tmp_path / "dem.asc"
    header = "ncols 30\nnrows 10\nxllcorner -50.0\nyllcorner -50.0\ncellsize 10.0\nNODATA_value -9999\n"
    row = dem_row if dem_row is not None else "20 " * 30
    dem.write_text(header + (row + "\n") * 10)

    def entry(sha):
        return SimpleNamespace(sha256=sha, engine_dir=None)

    cfg_system = SimpleNamespace(
        hecras_mesh=SimpleNamespace(mode="grid_matched"),
        system_directory=tmp_path / "sys",
        solver_images={KEY: {"prepare": entry("a" * 64), "solve": entry("b" * 64)}},
        crs=SimpleNamespace(horizontal_epsg=32617),
        toggle_use_constant_mannings=True,
        constant_mannings=0.03,
        SWMM_model=inp,
        supplementary_inputs={KEY: {"pipe_network": {name: str(path) for name, path in csvs.items()}}},
        hecras_pipe_node_min_area_m2=min_areas or {},
        hecras_pipe_node_location_override_m=node_overrides or {},
        hecras_pipe_top_inlet_burial_limit_m=burial_limit,
        hecras_pipe_top_inlet_burial_exempt_nodes=burial_exempt or [],
    )
    system = SimpleNamespace(
        cfg_system=cfg_system,
        sys_paths=SimpleNamespace(dem_processed=dem),
        requested_builds=frozenset({KEY}),
        recompile_if_already_done=False,
    )
    system._analysis = SimpleNamespace(
        cfg_analysis=SimpleNamespace(
            toggle_external_boundaries=False,
            external_boundary_gis=None,
            hecras_equation_set="swe_elm",
            hecras_pipe_equation_set="diffusion_wave",
        )
    )
    return system


def _hec_stage(retype: dict[str, str] | None = None):
    """A stand-in for HEC-RAS's preparation: it keeps the pipe groups as written but for the nodes ``retype`` names."""
    calls = []

    def run_stage(system, key, stage, *, image, executable, arguments, logfile, workdir):
        with h5py.File(Path(workdir) / GEOMETRY_HDF, "r+") as hdf:
            assert "Geometry/Pipe Nodes/Attributes" in hdf, "the pipe groups must be written before preparation"
            assert "Geometry/Pipe Conduits/Attributes" in hdf
            table = hdf["Geometry/Pipe Nodes/Attributes"]
            nodes = table[:]
            for row, name in enumerate(nodes["Name"]):
                new = (retype or {}).get(bytes(name).decode().strip())
                if new is not None:
                    nodes["Node Type"][row] = new.encode()
            table[...] = nodes
        (Path(workdir) / "shared_result.json").write_text(json.dumps({"steps": [{"step": "mesh", "ok": True}]}))
        calls.append(stage)
        return 0

    run_stage.calls = calls
    return run_stage


def _folder(system) -> Path:
    adapter = registry.get(KEY)
    mesh, grid = family._mesh_settings(system.cfg_system), family.prepared_grid(system)
    return family.shared_build_dir(system, mesh, grid, adapter.inflow_source(), adapter.shared_stamp_extra(system))


def _build(system, run_stage) -> Path:
    adapter = registry.get(KEY)
    mesh, grid = family._mesh_settings(system.cfg_system), family.prepared_grid(system)
    folder = _folder(system)
    family.build_shared(
        system, KEY, mesh, grid, folder, run_stage=run_stage, recompile=False, **adapter.shared_build_options(system)
    )
    return folder


def test_the_shared_build_writes_the_pipe_network_before_preparation_and_records_the_node_types(tmp_path):
    inp, csvs = _network_files(tmp_path)
    system = _system(tmp_path, inp, csvs)
    run_stage = _hec_stage()
    folder = _build(system, run_stage)
    assert run_stage.calls == ["prepare"]
    assert family.shared_build_complete(folder)
    assert json.loads((folder / NODE_TYPES_RECORD).read_text()) == {"J1": "Start", "O1": "External"}
    # Runoff enters at pipe nodes, so the shared geometry carries no 2D inflow line (ADR-24).
    assert json.loads((folder / "inflow_points.json").read_text()) == []
    with h5py.File(folder / GEOMETRY_HDF) as hdf:
        table = hdf["Geometry/Pipe Nodes/Attributes"][:]
    elevations = {
        bytes(n).decode().strip(): float(z) for n, z in zip(table["Name"], table["Terrain Elevation"], strict=True)
    }
    assert elevations == {"J1": pytest.approx(20.0), "O1": pytest.approx(20.0)}


@pytest.mark.parametrize(
    ("files", "retype", "named"),
    [
        # A FIXED outfall HEC-RAS typed Culvert Opening: the stage series would be dropped.
        ({"outfall": "O1 5 FIXED 3.0 NO"}, {"O1": "Culvert Opening"}, ("'O1'", "Culvert Opening")),
        # An inlet on a node HEC-RAS typed External.
        ({"inlet": True}, {"J1": "External"}, ("'J1'", "External")),
        # A translated pond HEC-RAS did not type a plain Junction.
        ({"storage": True}, {"S1": "Closed"}, ("'S1'", "Closed")),
        # A runoff-receiving node typed External cannot take a flow hydrograph.
        ({"runoff": True}, {"J1": "External"}, ("'J1'", "External")),
    ],
    ids=["culvert-opening-with-a-fixed-stage", "inlet-on-external", "pond-not-junction", "runoff-on-external"],
)
def test_a_node_type_refusal_names_the_node_and_leaves_the_shared_build_incomplete(tmp_path, files, retype, named):
    inp, csvs = _network_files(tmp_path, **files)
    system = _system(tmp_path, inp, csvs)
    folder = _folder(system)
    with pytest.raises(ConfigurationError) as refused:
        _build(system, _hec_stage(retype))
    for text in named:
        assert text in str(refused.value)
    assert not family.shared_build_complete(folder)
    assert (folder / "shared_build_refusal.txt").is_file()
    assert not (folder / NODE_TYPES_RECORD).exists()
    # No event prepares from a refused build: provision accepts only a complete build.
    system.requested_builds = frozenset()
    with pytest.raises(ValueError, match="--build-hecras2dpipe"):
        registry.get(KEY).provision(system)


def _pipe_node_areas(folder: Path) -> dict[str, float]:
    with h5py.File(folder / GEOMETRY_HDF) as hdf:
        table = hdf["Geometry/Pipe Nodes/Attributes"][:]
    return {bytes(n).decode().strip(): float(a) for n, a in zip(table["Name"], table["Base Area"], strict=True)}


def test_the_pipe_node_minimum_area_table_raises_the_named_nodes_in_the_written_geometry(tmp_path):
    inp, csvs = _network_files(tmp_path)
    folder = _build(_system(tmp_path, inp, csvs, {"J1": 10.0}), _hec_stage())
    assert _pipe_node_areas(folder) == {"J1": pytest.approx(10.0), "O1": pytest.approx(0.0)}


def test_a_minimum_area_below_the_translated_area_leaves_the_node_unchanged(tmp_path):
    inp, csvs = _network_files(tmp_path)
    folder = _build(_system(tmp_path, inp, csvs, {"J1": 1.0}), _hec_stage())
    assert _pipe_node_areas(folder)["J1"] == pytest.approx(4.0)


def test_a_minimum_area_for_an_unknown_node_is_refused_naming_it_and_builds_nothing(tmp_path):
    inp, csvs = _network_files(tmp_path)
    run_stage = _hec_stage()
    with pytest.raises(ConfigurationError, match="F143594X"):
        _build(_system(tmp_path, inp, csvs, {"F143594X": 10.0}), run_stage)
    assert run_stage.calls == []


def test_a_changed_minimum_area_table_is_a_new_shared_build(tmp_path):
    inp, csvs = _network_files(tmp_path)
    empty = _folder(_system(tmp_path, inp, csvs))
    ten = _folder(_system(tmp_path, inp, csvs, {"J1": 10.0}))
    twenty = _folder(_system(tmp_path, inp, csvs, {"J1": 20.0}))
    assert len({empty, ten, twenty}) == 3
    assert _folder(_system(tmp_path, inp, csvs, {"J1": 10.0})) == ten


def test_a_changed_network_input_is_a_new_shared_build_and_an_unchanged_one_is_not_rebuilt(tmp_path):
    inp, csvs = _network_files(tmp_path)
    system = _system(tmp_path, inp, csvs)
    first_stage = _hec_stage()
    first = _build(system, first_stage)
    assert _build(system, first_stage) == first and first_stage.calls == ["prepare"]
    csvs["junction_node"].write_text("name,base_area\nJ1,5\n")
    second_stage = _hec_stage()
    second = _build(system, second_stage)
    assert second != first and second_stage.calls == ["prepare"]
    inp.write_text(inp.read_text() + "\n")
    assert _folder(system) not in (first, second)


def test_an_untranslatable_network_is_refused_at_the_shared_build_naming_the_object(tmp_path):
    inp, csvs = _network_files(tmp_path)
    inp.write_text(inp.read_text().replace("[CONDUITS]", "[PUMPS]\nP1 J1 O1 PC1 ON 0 0\n[CONDUITS]"))
    system = _system(tmp_path, inp, csvs)
    run_stage = _hec_stage()
    with pytest.raises(ConfigurationError, match="P1"):
        _build(system, run_stage)
    assert run_stage.calls == []


# ---------------------------------------------------------------------------------------
# AC-F2-1: the analysis consolidation reads the pipe summaries through hecras2dpipe's own log (DR-7)
# ---------------------------------------------------------------------------------------

PIPE_PLAN_HDF = Path(__file__).parent / "fixtures" / "hecras" / "hecras_7_0_2_davis_pipe.p01.hdf"
NEEDS_PLAN = pytest.mark.skipif(not PIPE_PLAN_HDF.is_file(), reason="route none keeps no plan HDF fixture")
EVENT_ILOC = 3
SLUG = "year.2020"


def _consolidated(tmp_path: Path, monkeypatch):
    """The act run on the recorded plan HDF, and the analysis-side object that reads what it wrote.

    The scenario stand-in records every model key asked of ``get_log``, so a test can state which log the analysis read.
    The recorded plan HDF is pipe-only (it holds no 2D flow area), so the native-mesh half of the coupled act, which the
    pipe act calls through ``super().consolidate`` since chunk 1b.1 and which reads the system's prepared DEM, is
    stubbed here; it is tested on a plan HDF with a mesh in ``tests/test_hecras_mesh_consolidation.py``.
    """
    from hhemt.adapters import _hecras_family as family

    monkeypatch.setattr(family.HecrasAdapter, "consolidate", lambda self, scenario: None)
    import shutil

    import pandas as pd

    import hhemt.processing_analysis as pa
    from hhemt.adapters import hecras2dpipe
    from hhemt.log import TRITONSWMM_model_log

    root = tmp_path / "analysis"
    sim = root / "sims" / SLUG
    folder = sim / "out_hecras2dpipe"
    folder.mkdir(parents=True)
    shutil.copy(PIPE_PLAN_HDF, folder / "proj.p01.solved.hdf")
    declared = hecras2dpipe.scenario_paths(
        sim_folder=sim, processed_output_folder=sim / "processed", out_type="zarr", system=None, enabled=True
    )
    asked: list[str] = []
    logs: dict[str, TRITONSWMM_model_log] = {}

    def get_log(key):
        asked.append(key)
        if key not in logs:
            logs[key] = TRITONSWMM_model_log(
                event_iloc=EVENT_ILOC, event_idx={}, simulation_folder=sim, logfile=sim / f"log_{key}.json"
            )
        return logs[key]

    analysis = SimpleNamespace(
        cfg_analysis=SimpleNamespace(target_processed_output_type="zarr", model_dump=dict),
        _dict_of_all_sim_files=lambda event_iloc: {},
        _retrieve_weather_indexer_using_integer_index=lambda event_iloc: {"year": 2020},
        analysis_paths=SimpleNamespace(simulation_directory=root / "sims", analysis_dir=root),
        df_sims=pd.DataFrame(index=[EVENT_ILOC]),
    )
    scenario = SimpleNamespace(
        event_iloc=EVENT_ILOC,
        scen_paths=SimpleNamespace(sim_folder=sim, **declared.fields),
        get_log=get_log,
        latest_sim_date=lambda model_type, astype="dt": "",
        _analysis=analysis,
        _system=SimpleNamespace(cfg_system=SimpleNamespace(model_dump=dict)),
    )
    scenario.run = SimpleNamespace(_scenario=scenario)
    monkeypatch.setattr(pa, "TRITONSWMM_scenario", lambda event_iloc, _analysis: scenario)
    registry.get(KEY).consolidate(scenario)
    post = object.__new__(pa.TRITONSWMM_analysis_post_processing)
    post._analysis = analysis
    return post, scenario, asked, logs, sim


@NEEDS_PLAN
def test_the_analysis_reads_each_pipe_summary_through_the_adapters_own_log(tmp_path, monkeypatch):
    post, _scenario, asked, _logs, _sim = _consolidated(tmp_path, monkeypatch)
    asked.clear()
    node = post._event_summary_dataset("hecras2dpipe_swmm_node", EVENT_ILOC, drop_flag=False)
    link = post._event_summary_dataset("hecras2dpipe_swmm_link", EVENT_ILOC, drop_flag=False)
    assert "node_id" in node.dims and "link_id" in link.dims
    assert {"max_depth", "max_hgl"} <= set(node.data_vars) and "max_flow" in link.data_vars
    assert asked and set(asked) == {KEY}


@NEEDS_PLAN
def test_a_summary_whose_write_was_not_recorded_is_refused_as_incomplete(tmp_path, monkeypatch):
    """A store that exists without a successful record in the adapter's log may be a fill-filled partial."""
    post, scenario, _asked, logs, _sim = _consolidated(tmp_path, monkeypatch)
    path = scenario.scen_paths.output_hecras2dpipe_node_summary
    assert path.exists()
    del logs[KEY].processing_log.outputs[path.name]
    with pytest.raises(FileNotFoundError, match="incomplete"):
        post._event_summary_dataset("hecras2dpipe_swmm_node", EVENT_ILOC, drop_flag=False)
    # the link store keeps its own record, so the refusal is per store and not per scenario
    post._event_summary_dataset("hecras2dpipe_swmm_link", EVENT_ILOC, drop_flag=False)


@NEEDS_PLAN
def test_a_clearing_record_is_read_from_the_adapters_log_and_never_from_the_swmm_log(tmp_path, monkeypatch):
    """The existing clearing mechanism writes the record under the mode's owner; the act itself wrote none."""
    from hhemt.summary_paths import SUMMARY_CLEARING_FIELD, summary_clearing_record

    post, _scenario, _asked, logs, sim = _consolidated(tmp_path, monkeypatch)
    modes = ("hecras2dpipe_swmm_node", "hecras2dpipe_swmm_link")
    assert all(post._mode_model(mode) == KEY for mode in modes)
    assert all(post._summary_records(mode) == {} for mode in modes)
    stems = {
        post._MODE_STEM[mode]: {post._MODE_TO_TREE_PATH[mode]: ["max_flow" if "link" in mode else "max_depth"]}
        for mode in modes
    }
    post._log_field(logs[KEY], SUMMARY_CLEARING_FIELD).set({"state": "done", "stems": stems})
    assert summary_clearing_record(sim, KEY)["state"] == "done"
    assert summary_clearing_record(sim, "swmm") is None
    assert post._summary_records("hecras2dpipe_swmm_node") == {EVENT_ILOC: ["max_depth"]}
    assert post._summary_records("hecras2dpipe_swmm_link") == {EVENT_ILOC: ["max_flow"]}
    assert post._summary_records("swmm_only_node") == {}


# ---------------------------------------------------------------------------------------
# AC-K2-1: the event plan step carries the shared timeout
# ---------------------------------------------------------------------------------------


def test_the_event_prepare_parameters_carry_the_event_timeout_not_the_script_default(tmp_path):
    inp, csvs = _network_files(tmp_path, runoff=True)
    system = _system(tmp_path, inp, csvs)
    _build(system, _hec_stage())
    (tmp_path / "hyg.csv").write_text("0,0.0\n0.25,1.0\n0.5,2.0\n")
    (tmp_path / "locs.csv").write_text("5.0,-5.0\n")  # the centre of the DEM cell holding J1
    swmm = tmp_path / "event.inp"
    swmm.write_text("[OPTIONS]\nSTART_DATE 01/01/2020\nSTART_TIME 00:00:00\nEND_DATE 01/01/2020\nEND_TIME 00:30:00\n")
    cfg = system._analysis.cfg_analysis
    cfg.runoff_source, cfg.initial_condition = "swmm_hydrographs", None
    cfg.hydraulic_timestep_s, cfg.TRITON_reporting_timestep_s = 5, 300
    scenario = SimpleNamespace(
        _system=system,
        _analysis=system._analysis,
        scen_paths=SimpleNamespace(
            sim_folder=tmp_path / "sim", hyg_timeseries=tmp_path / "hyg.csv", hyg_locs=tmp_path / "locs.csv"
        ),
        _swmm_inp_for_sim_duration=lambda: swmm,
    )
    registry.get(KEY).build_inputs(scenario)
    params = json.loads((tmp_path / "sim" / "out_hecras2dpipe" / "hecras_prepare.json").read_text())
    assert params["stage"] == "event_prepare"
    assert params["ras_timeout_s"] == family.EVENT_PREPARE_TIMEOUT_S == 21600


# ---------------------------------------------------------------------------------------
# AC-K3-1: the pipe key's event record is the one source of its files, and its stamp is the model's input stamp
# ---------------------------------------------------------------------------------------


def _event_scenario(tmp_path: Path, **system_kwargs):
    """A scenario of a built hecras2dpipe shared build whose hydrograph pair and SWMM window exist."""
    inp, csvs = _network_files(tmp_path, runoff=True)
    system = _system(tmp_path, inp, csvs, **system_kwargs)
    _build(system, _hec_stage())
    (tmp_path / "hyg.csv").write_text("0,0.0\n0.25,1.0\n0.5,2.0\n")
    (tmp_path / "locs.csv").write_text("5.0,-5.0\n")
    swmm = tmp_path / "event.inp"
    swmm.write_text("[OPTIONS]\nSTART_DATE 01/01/2020\nSTART_TIME 00:00:00\nEND_DATE 01/01/2020\nEND_TIME 00:30:00\n")
    cfg = system._analysis.cfg_analysis
    cfg.runoff_source, cfg.initial_condition = "swmm_hydrographs", None
    cfg.hydraulic_timestep_s, cfg.TRITON_reporting_timestep_s = 5, 300
    return SimpleNamespace(
        _system=system,
        _analysis=system._analysis,
        scen_paths=SimpleNamespace(
            sim_folder=tmp_path / "sim", hyg_timeseries=tmp_path / "hyg.csv", hyg_locs=tmp_path / "locs.csv"
        ),
        _swmm_inp_for_sim_duration=lambda: swmm,
    )


def test_the_pipe_input_stamp_follows_the_pipe_node_hydrograph_and_the_output_interval(tmp_path):
    scenario = _event_scenario(tmp_path)
    adapter = registry.get(KEY)
    before = adapter.input_stamp(scenario)
    assert before is not None and before == adapter.input_stamp(scenario)
    scenario._analysis.cfg_analysis.TRITON_reporting_timestep_s = 600
    assert adapter.input_stamp(scenario) != before
    scenario._analysis.cfg_analysis.TRITON_reporting_timestep_s = 300
    assert adapter.input_stamp(scenario) == before
    (tmp_path / "hyg.csv").write_text("0,0.0\n0.25,5.0\n0.5,7.0\n")
    assert adapter.input_stamp(scenario) != before


def test_a_changed_minimum_area_table_changes_the_pipe_input_stamp_through_the_shared_build(tmp_path):
    scenario = _event_scenario(tmp_path)
    stamp = registry.get(KEY).input_stamp(scenario)
    (tmp_path / "other").mkdir()
    other = _event_scenario(tmp_path / "other", min_areas={"J1": 50.0})
    # Two systems that differ only in the table are two shared builds, so their events are two records.
    assert registry.get(KEY).event_inputs(other).shared_build != registry.get(KEY).event_inputs(scenario).shared_build
    assert registry.get(KEY).input_stamp(other) != stamp


@pytest.mark.contract("hecras-published-result")
def test_the_pipe_writer_writes_what_the_record_says_and_reads_no_other_input(tmp_path):
    scenario = _event_scenario(tmp_path)
    adapter = registry.get(KEY)
    record = adapter.event_inputs(scenario)
    # The inputs change after the record was taken: the files must still be the record's.
    scenario._analysis.cfg_analysis.TRITON_reporting_timestep_s = 900
    (tmp_path / "hyg.csv").write_text("0,0.0\n0.25,9.0\n0.5,9.0\n")
    adapter.write_event_inputs(scenario, record)
    out = tmp_path / "sim" / "out_hecras2dpipe"
    assert (out / f"{names.PROJECT_STEM}.u{names.PLAN_NUMBER}").read_text() == record.unsteady_text
    assert (out / f"{names.PROJECT_STEM}.p{names.PLAN_NUMBER}").read_text() == record.plan_text
    params = json.loads((out / "hecras_prepare.json").read_text())
    assert {k: v for k, v in params.items() if k not in {"project_dir", "result_path"}} == record.prepare_params
    assert record.compute_params is None or (out / "hecras_compute.json").exists()


# ---------------------------------------------------------------------------------------
# AC-K1-1: mapped outlets take their stage series from the water-level record (DR-2)
# ---------------------------------------------------------------------------------------


def _outlet_scenario(
    tmp_path: Path,
    monkeypatch,
    *,
    node: str = "E143250",
    outfall: str | None = None,
    stale_template: bool = False,
    mapping: dict[str, str] | None = None,
    record_outfalls: tuple[str, ...] = (),
    times: tuple[str, ...] | None = None,
    levels: tuple[float, ...] = (0.2, 0.5, 1.0),
):
    """A scenario whose built hecras2dpipe shared build has one outlet ``node`` and a 00:00-00:30 event window."""
    inp, csvs = _network_files(tmp_path, node=node, outfall=outfall, stale_template=stale_template, runoff=True)
    system = _system(tmp_path, inp, csvs)
    _build(system, _hec_stage())
    (tmp_path / "hyg.csv").write_text("0,0.0\n0.25,1.0\n0.5,2.0\n")
    (tmp_path / "locs.csv").write_text("5.0,-5.0\n")
    swmm = tmp_path / "event.inp"
    swmm.write_text("[OPTIONS]\nSTART_DATE 01/01/2020\nSTART_TIME 00:00:00\nEND_DATE 01/01/2020\nEND_TIME 00:30:00\n")
    cfg = system._analysis.cfg_analysis
    cfg.runoff_source, cfg.initial_condition = "swmm_hydrographs", None
    cfg.hydraulic_timestep_s, cfg.TRITON_reporting_timestep_s = 5, 300
    cfg.toggle_external_boundaries = True
    cfg.external_boundary_gis = tmp_path / "bc.gpkg"
    cfg.external_boundary_type_attribute = "type"
    cfg.external_boundary_value_attribute = None
    cfg.water_level_boundary_outfall_attribute = "outfalls"
    cfg.water_level_boundary_series_source = "weather_time_series"
    cfg.water_level_boundary_outfall_variables = mapping if mapping is not None else {node: "waterlevel_m"}
    cfg.water_level_boundary_variable_units = {"waterlevel_m": "m"}
    cfg.water_level_boundary_variable_datum_offsets = {"waterlevel_m": 0.0}
    times = times if times is not None else ("2020-01-01 00:00", "2020-01-01 00:15", "2020-01-01 00:30")
    ds = xr.Dataset(
        {"waterlevel_m": ("timestep", list(levels))},
        coords={"timestep": pd.to_datetime(list(times))},
    )
    records = ()
    if record_outfalls:
        records = (wlb.BoundaryRecord(0, "water_level", None, tuple(record_outfalls), ((0.0, 0.0), (1.0, 0.0))),)
    monkeypatch.setattr(wlb, "boundary_records_for", lambda *a, **k: (records, ()))
    return SimpleNamespace(
        _system=system,
        _analysis=system._analysis,
        scen_paths=SimpleNamespace(
            sim_folder=tmp_path / "sim", hyg_timeseries=tmp_path / "hyg.csv", hyg_locs=tmp_path / "locs.csv"
        ),
        _swmm_inp_for_sim_duration=lambda: swmm,
        ds_event_ts=ds,
    )


@pytest.mark.contract("hecras-outlet-stage")
def test_a_mapped_outlet_stage_is_built_from_its_record_beside_a_stale_template(tmp_path, monkeypatch):
    scenario = _outlet_scenario(
        tmp_path,
        monkeypatch,
        stale_template=True,
        outfall="E143250 -1.079 TIMESERIES water_level NO",
        mapping={"E143250": "waterlevel_m"},
        record_outfalls=("E143250",),
    )
    adapter = registry.get(KEY)
    record = adapter.event_inputs(scenario)
    # The 2001 template reads 0 m at every step; the written block holds the record's levels, not the template's.
    assert read_back_outlet_stage(record.unsteady_text, "E143250") == pytest.approx([0.2, 0.5, 1.0])
    adapter.write_event_inputs(scenario, record)
    path = tmp_path / "sim" / "out_hecras2dpipe" / f"{names.PROJECT_STEM}.u{names.PLAN_NUMBER}"
    assert check_outlet_blocks(path, {"E143250": [0.2, 0.5, 1.0]}) == {
        "E143250": {"verdict": "pass", "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    }


@pytest.mark.contract("hecras-outlet-stage")
def test_a_truncated_record_for_a_mapped_outlet_is_refused_naming_the_outlet(tmp_path, monkeypatch):
    scenario = _outlet_scenario(
        tmp_path,
        monkeypatch,
        stale_template=True,
        outfall="E143250 -1.079 TIMESERIES water_level NO",
        mapping={"E143250": "waterlevel_m"},
        record_outfalls=("E143250",),
        times=("2020-01-01 00:00", "2020-01-01 00:15"),
        levels=(0.2, 0.5),
    )
    with pytest.raises(ConfigurationError, match="E143250"):
        registry.get(KEY).event_inputs(scenario)


@pytest.mark.contract("hecras-outlet-stage")
def test_a_mapped_outlet_with_no_record_is_refused_naming_the_outlet(tmp_path, monkeypatch):
    scenario = _outlet_scenario(
        tmp_path,
        monkeypatch,
        stale_template=True,
        outfall="E143250 -1.079 TIMESERIES water_level NO",
        mapping={"E143250": "waterlevel_m"},
        record_outfalls=(),
    )
    with pytest.raises(ConfigurationError, match="E143250"):
        registry.get(KEY).event_inputs(scenario)


@pytest.mark.contract("hecras-outlet-stage")
def test_a_non_finite_record_for_a_mapped_outlet_is_refused_naming_the_outlet(tmp_path, monkeypatch):
    scenario = _outlet_scenario(
        tmp_path,
        monkeypatch,
        stale_template=True,
        outfall="E143250 -1.079 TIMESERIES water_level NO",
        mapping={"E143250": "waterlevel_m"},
        record_outfalls=("E143250",),
        levels=(0.2, float("nan"), 1.0),
    )
    with pytest.raises(ConfigurationError, match="E143250"):
        registry.get(KEY).event_inputs(scenario)


@pytest.mark.contract("hecras-outlet-stage")
def test_an_unmapped_static_outlet_is_written_as_before(tmp_path, monkeypatch):
    scenario = _outlet_scenario(
        tmp_path,
        monkeypatch,
        outfall="E143250 5 FIXED 2.5 NO",
        mapping={},
        record_outfalls=(),
    )
    record = registry.get(KEY).event_inputs(scenario)
    assert read_back_outlet_stage(record.unsteady_text, "E143250") == pytest.approx([2.5, 2.5, 2.5])


@pytest.mark.contract("hecras-outlet-stage")
def test_a_hand_edited_zero_stage_block_fails_check_outlet_blocks(tmp_path, monkeypatch):
    scenario = _outlet_scenario(
        tmp_path,
        monkeypatch,
        stale_template=True,
        outfall="E143250 -1.079 TIMESERIES water_level NO",
        mapping={"E143250": "waterlevel_m"},
        record_outfalls=("E143250",),
    )
    record = registry.get(KEY).event_inputs(scenario)
    path = tmp_path / "proj.u01"
    hp.write_text_file(path, record.unsteady_text)
    expected = {"E143250": [0.2, 0.5, 1.0]}
    assert check_outlet_blocks(path, expected)["E143250"]["verdict"] == "pass"
    lines = path.read_text(encoding="utf-8").splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith("Boundary Location=") and "[E143250]" in line)
    stage_at = next(i for i in range(start, len(lines)) if lines[i].startswith("Stage Hydrograph="))
    count = int(lines[stage_at].split("=")[1])
    zeros = hp._rows([0.0] * count, 8, 10)
    edited = [*lines[: stage_at + 1], *zeros, *lines[stage_at + 1 + len(zeros) :]]
    hp.write_text_file(path, "\n".join(edited) + "\n")
    assert check_outlet_blocks(path, expected) == {
        "E143250": {"verdict": "fail", "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    }


# ---------------------------------------------------------------------------------------
# AC-K8-1: a pipe-node location override moves that node's HEC-RAS geometry only (DR-4)
# ---------------------------------------------------------------------------------------


def _connected_hec_stage():
    """A preparation stand-in that also writes the node-surface connection tables HEC-RAS compiles (DR-4)."""
    base_stage = _hec_stage()

    def run_stage(system, key, stage, **kwargs):
        code = base_stage(system, key, stage, **kwargs)
        workdir = Path(kwargs["workdir"])
        grid = family.prepared_grid(system)
        with h5py.File(workdir / GEOMETRY_HDF, "r+") as hdf:
            nodes = hdf["Geometry/Pipe Nodes/Attributes"][:]
            points = hdf["Geometry/Pipe Nodes/Points"][:]
            names = [bytes(name).decode().strip() for name in nodes["Name"]]
            network_name = bytes(nodes["System Name"][0]).decode().strip()
            n_cells = grid.ncols * grid.nrows
            elevations = np.arange(n_cells, dtype="float32") + 0.5
            areas = hdf.require_group("Geometry/2D Flow Areas")
            area = areas.require_group("Perimeter 1")
            area.create_dataset("Cells Minimum Elevation", data=elevations)
            if "Attributes" not in areas:
                areas.create_dataset("Attributes", data=np.array([(b"Perimeter 1",)], dtype=[("Name", "S15")]))
            network = hdf["Geometry/Pipe Networks"].require_group(network_name)
            cells = []
            for x, y in points:
                row, col = grid.cell_of(float(x), float(y))
                cells.append(row * grid.ncols + col)
            # The measured stored schema: Node ID is the node's zero-based attribute row, and Node Indices equals
            # Node ID elementwise as a permutation of the rows (neither is the connectivity row's position).
            order = np.arange(len(names), dtype="i4")[::-1]
            connection = np.zeros(len(names), dtype=[("Node ID", "i4"), ("Sublayer ID", "i4")])
            connection["Node ID"] = order
            connection["Sublayer ID"] = np.asarray(cells, dtype="i4")[order]
            network.create_dataset("Node Surface Connectivity", data=connection)
            network.create_dataset("Node Indices", data=order)
        return code

    run_stage.calls = base_stage.calls
    return run_stage


def _written_nodes(folder: Path) -> dict[str, tuple[tuple[float, float], float]]:
    with h5py.File(folder / GEOMETRY_HDF) as hdf:
        table = hdf["Geometry/Pipe Nodes/Attributes"][:]
        points = hdf["Geometry/Pipe Nodes/Points"][:]
    return {
        bytes(name).decode().strip(): ((float(x), float(y)), float(z))
        for name, (x, y), z in zip(table["Name"], points, table["Terrain Elevation"], strict=True)
    }


@pytest.mark.contract("hecras-node-location-override")
def test_a_node_location_override_moves_only_its_node_point_terrain_and_connected_cell(tmp_path):
    dem_row = " ".join(str(col) for col in range(30))
    base_dir, over_dir = tmp_path / "base", tmp_path / "over"
    base_dir.mkdir()
    over_dir.mkdir()
    base_inp, base_csvs = _network_files(base_dir)
    over_inp, over_csvs = _network_files(over_dir)
    base_system = _system(base_dir, base_inp, base_csvs, dem_row=dem_row)
    over_system = _system(
        over_dir,
        over_inp,
        over_csvs,
        node_overrides={"J1": [125.0, 0.0]},
        dem_row=dem_row,
    )
    base_folder = _build(base_system, _connected_hec_stage())
    over_folder = _build(over_system, _connected_hec_stage())

    base_nodes = _written_nodes(base_folder)
    over_nodes = _written_nodes(over_folder)
    assert over_nodes["J1"][0] == pytest.approx((125.0, 0.0))
    assert over_nodes["J1"][1] == pytest.approx(17.0)
    assert over_nodes["O1"] == base_nodes["O1"]
    assert {name for name in base_nodes if base_nodes[name][0] != over_nodes[name][0]} == {"J1"}

    grid = family.prepared_grid(over_system)
    j1_row, j1_col = grid.cell_of(125.0, 0.0)
    expected_j1 = j1_row * grid.ncols + j1_col
    j1_cell, j1_min = read_back_node_connection(over_folder / GEOMETRY_HDF, "J1")
    assert j1_cell == expected_j1
    assert j1_min == pytest.approx(expected_j1 + 0.5)
    base_cells = {name: read_back_node_connection(base_folder / GEOMETRY_HDF, name)[0] for name in base_nodes}
    over_cells = {name: read_back_node_connection(over_folder / GEOMETRY_HDF, name)[0] for name in over_nodes}
    assert over_cells["J1"] != base_cells["J1"]
    assert {name for name in base_cells if base_cells[name] != over_cells[name]} == {"J1"}


def _connectivity_geometry(
    path: Path,
    *,
    names: list[bytes],
    node_ids: list[int],
    sublayers: list[int],
    node_indices: list[int] | None = None,
):
    """A minimal prepared geometry HDF with one pipe network's node-surface connection table."""
    with h5py.File(path, "w") as hdf:
        table = np.zeros(len(names), dtype=[("Name", "S12"), ("System Name", "S5")])
        table["Name"] = names
        table["System Name"] = b"Norfolk"
        hdf.create_dataset("Geometry/Pipe Nodes/Attributes", data=table)
        network = hdf.create_group("Geometry/Pipe Networks/Norfolk")
        connection = np.zeros(len(node_ids), dtype=[("Node ID", "i4"), ("Sublayer ID", "i4")])
        connection["Node ID"] = node_ids
        connection["Sublayer ID"] = sublayers
        network.create_dataset("Node Surface Connectivity", data=connection)
        if node_indices is not None:
            network.create_dataset("Node Indices", data=np.asarray(node_indices, dtype="i4"))
        area = hdf.create_group("Geometry/2D Flow Areas/Perimeter 1")
        area.create_dataset("Cells Minimum Elevation", data=np.arange(100, dtype="float32"))
        hdf["Geometry/2D Flow Areas"].create_dataset(
            "Attributes", data=np.array([(b"Perimeter 1",)], dtype=[("Name", "S16")])
        )


@pytest.mark.contract("hecras-node-location-override")
def test_read_back_node_connection_refuses_a_missing_record_instead_of_a_neighbours_cell(tmp_path):
    path = tmp_path / "g.hdf"
    _connectivity_geometry(
        path,
        names=[b"A", b"B", b"C"],
        node_ids=[0, 2],
        sublayers=[10, 40],
        node_indices=[0, 2],
    )
    assert read_back_node_connection(path, "A") == (10, 10.0)
    assert read_back_node_connection(path, "C") == (40, 40.0)
    with pytest.raises(ProcessingError, match="no surface connection"):
        read_back_node_connection(path, "B")


@pytest.mark.contract("hecras-node-location-override")
def test_read_back_node_connection_refuses_duplicate_records_for_one_node(tmp_path):
    path = tmp_path / "g.hdf"
    _connectivity_geometry(
        path,
        names=[b"A", b"B"],
        node_ids=[0, 1, 1],
        sublayers=[10, 20, 30],
        node_indices=[0, 1, 1],
    )
    assert read_back_node_connection(path, "A") == (10, 10.0)
    with pytest.raises(ProcessingError, match="2 Node Surface Connectivity records"):
        read_back_node_connection(path, "B")


@pytest.mark.contract("hecras-node-location-override")
def test_read_back_node_connection_matches_permuted_records_by_node_id_not_node_indices(tmp_path):
    path = tmp_path / "g.hdf"
    _connectivity_geometry(
        path,
        names=[b"A", b"B", b"C"],
        node_ids=[2, 0, 1],
        sublayers=[30, 10, 20],
        node_indices=[2, 0, 1],
    )
    assert read_back_node_connection(path, "A") == (10, 10.0)
    assert read_back_node_connection(path, "B") == (20, 20.0)
    assert read_back_node_connection(path, "C") == (30, 30.0)


@pytest.mark.contract("hecras-node-location-override")
def test_a_node_location_override_for_an_unknown_node_is_refused_naming_it_and_builds_nothing(tmp_path):
    inp, csvs = _network_files(tmp_path)
    run_stage = _connected_hec_stage()
    with pytest.raises(ConfigurationError, match="F143594X"):
        _build(_system(tmp_path, inp, csvs, node_overrides={"F143594X": [125.0, 0.0]}), run_stage)
    assert run_stage.calls == []


@pytest.mark.contract("hecras-node-location-override")
def test_two_node_location_override_tables_are_two_shared_builds(tmp_path):
    inp, csvs = _network_files(tmp_path)
    empty = _folder(_system(tmp_path, inp, csvs))
    first = _folder(_system(tmp_path, inp, csvs, node_overrides={"J1": [125.0, 0.0]}))
    second = _folder(_system(tmp_path, inp, csvs, node_overrides={"J1": [135.0, 0.0]}))
    assert len({empty, first, second}) == 3
    assert _folder(_system(tmp_path, inp, csvs, node_overrides={"J1": [125.0, 0.0]})) == first


@pytest.mark.contract("hecras-node-location-override")
def test_the_tritonswmm_inputs_are_byte_identical_with_and_without_the_override(tmp_path, monkeypatch):
    from tests.test_scenario_boundary_guards import _scenario_for_coupled_cfg

    sha = "a146fb6ed7c22790fb9a15ff854c446db4519ad2"
    scenario, cfg = _scenario_for_coupled_cfg(
        tmp_path,
        monkeypatch,
        rim_from_dem=False,
        environment="container",
        branch_key=sha,
        recorded_sha=sha,
    )

    def written_cfg(overrides: dict[str, list[float]]) -> bytes:
        # One directory for every generation: the cfg embeds absolute paths built from it, so only the
        # override may differ between the byte strings compared.
        scenario._system.cfg_system.hecras_pipe_node_location_override_m = overrides
        scenario._generate_TRITON_SWMM_cfg()
        return cfg.read_bytes()

    without = written_cfg({})
    with_override = written_cfg({"J1": [125.0, 0.0]})
    without_again = written_cfg({})
    assert without_again == without
    assert with_override == without


# ---------------------------------------------------------------------------------------
# A set top-inlet burial limit refuses a top inlet buried below its node's terrain (FIX-2)
# ---------------------------------------------------------------------------------------

#: An E1520532-shaped junction: invert 0.4 m and depth 2 m, so its rim is 2.4 m, draining to an outfall at 0 m.
_BURIAL_JUNCTION = "J1 0.4 2 0 0 0"
_BURIAL_OUTFALL = "O1 0 FREE NO"
#: Its top inlet at the rim, 2.4 m.
_BURIED_TOP_INLET = "J1,T1,2.4,1,3,0.5,0.67,false"


def _burial_dem_row(j1_terrain: float) -> str:
    """A DEM row of 20 m cells with ``j1_terrain`` under J1 (x 0, column 5) and a 2.5 m cell at x 125 (column 17)."""
    cells = [20.0] * 30
    cells[5] = j1_terrain
    cells[17] = 2.5
    return " ".join(str(cell) for cell in cells)


def _burial_system(
    tmp_path: Path,
    *,
    burial_limit: float | None,
    j1_terrain: float = 44.0,
    top_inlet_row: str | None = _BURIED_TOP_INLET,
    side_inlet_row: str | None = None,
    node_overrides: dict[str, list[float]] | None = None,
    burial_exempt: list[str] | None = None,
    storage: bool = False,
):
    inp, csvs = _network_files(
        tmp_path,
        outfall=_BURIAL_OUTFALL,
        junction=_BURIAL_JUNCTION,
        top_inlet_row=top_inlet_row,
        side_inlet_row=side_inlet_row,
        storage=storage,
    )
    return _system(
        tmp_path,
        inp,
        csvs,
        node_overrides=node_overrides,
        dem_row=_burial_dem_row(j1_terrain),
        burial_limit=burial_limit,
        burial_exempt=burial_exempt,
    )


@pytest.mark.contract("hecras-top-inlet-burial-limit")
def test_a_top_inlet_buried_beyond_the_limit_is_refused_naming_the_node_and_builds_nothing(tmp_path):
    system = _burial_system(tmp_path, burial_limit=1.0)
    run_stage = _hec_stage()
    with pytest.raises(ConfigurationError) as refused:
        _build(system, run_stage)
    text = str(refused.value)
    for named in ("'J1'", "terrain 44.000 m", "top inlet 2.400 m", "hecras_pipe_node_location_override_m", "top_inlet"):
        assert named in text
    assert run_stage.calls == []
    assert not family.shared_build_complete(_folder(system))


@pytest.mark.contract("hecras-top-inlet-burial-limit")
def test_a_buried_top_inlet_relocated_onto_its_surface_by_an_override_prepares(tmp_path):
    system = _burial_system(tmp_path, burial_limit=1.0, node_overrides={"J1": [125.0, 0.0]})
    folder = _build(system, _connected_hec_stage())
    assert family.shared_build_complete(folder)
    assert _written_nodes(folder)["J1"][1] == pytest.approx(2.5)
    grid = family.prepared_grid(system)
    row, col = grid.cell_of(125.0, 0.0)
    assert read_back_node_connection(folder / GEOMETRY_HDF, "J1")[0] == row * grid.ncols + col


@pytest.mark.contract("hecras-top-inlet-burial-limit")
def test_a_side_inlet_below_the_terrain_is_not_checked(tmp_path):
    system = _burial_system(
        tmp_path,
        burial_limit=1.0,
        j1_terrain=3.6,
        top_inlet_row=None,
        side_inlet_row="J1,S1,2.4,Box,0.5,1,3,0.67,false",
    )
    assert family.shared_build_complete(_build(system, _hec_stage()))


@pytest.mark.contract("hecras-top-inlet-burial-limit")
def test_a_node_with_no_inlet_is_not_checked(tmp_path):
    system = _burial_system(tmp_path, burial_limit=1.0, top_inlet_row=None)
    assert family.shared_build_complete(_build(system, _hec_stage()))


@pytest.mark.contract("hecras-top-inlet-burial-limit")
def test_an_unset_burial_limit_checks_no_node(tmp_path):
    system = _burial_system(tmp_path, burial_limit=None)
    assert family.shared_build_complete(_build(system, _hec_stage()))


@pytest.mark.contract("hecras-top-inlet-burial-limit")
def test_a_set_burial_limit_enters_the_shared_build_stamp_and_an_unset_one_does_not(tmp_path):
    inp, csvs = _network_files(tmp_path)
    unset = _folder(_system(tmp_path, inp, csvs))
    absent_system = _system(tmp_path, inp, csvs)
    del absent_system.cfg_system.hecras_pipe_top_inlet_burial_limit_m
    one = _folder(_system(tmp_path, inp, csvs, burial_limit=1.0))
    two = _folder(_system(tmp_path, inp, csvs, burial_limit=2.0))
    assert len({unset, one, two}) == 3
    assert _folder(absent_system) == unset
    assert _folder(_system(tmp_path, inp, csvs, burial_limit=1.0)) == one


# ---------------------------------------------------------------------------------------
# A per-node exemption list skips named nodes and keeps the check strict for the rest (G26)
# ---------------------------------------------------------------------------------------

#: J1's buried top inlet and a second one on the storage node S1 (x 100, a 20 m cell), both at 2.4 m.
_TWO_BURIED_TOP_INLETS = f"{_BURIED_TOP_INLET}\nS1,T2,2.4,1,3,0.5,0.67,false"


@pytest.mark.contract("hecras-top-inlet-burial-limit")
def test_an_exempt_node_is_skipped_while_an_unlisted_buried_node_is_still_refused(tmp_path):
    system = _burial_system(
        tmp_path, burial_limit=1.0, storage=True, top_inlet_row=_TWO_BURIED_TOP_INLETS, burial_exempt=["J1"]
    )
    run_stage = _hec_stage()
    with pytest.raises(ConfigurationError) as refused:
        _build(system, run_stage)
    text = str(refused.value)
    assert "1 pipe node(s)" in text and "'S1'" in text
    assert "'J1'" not in text
    assert run_stage.calls == []


@pytest.mark.contract("hecras-top-inlet-burial-limit")
def test_an_exempt_buried_node_prepares_and_is_reported_with_its_terrain_and_inlet(tmp_path, capsys):
    system = _burial_system(tmp_path, burial_limit=1.0, burial_exempt=["J1"])
    assert family.shared_build_complete(_build(system, _hec_stage()))
    out = capsys.readouterr().out
    assert "exempt node 'J1': terrain 44.000 m, top inlet 2.400 m" in out


@pytest.mark.contract("hecras-top-inlet-burial-limit")
def test_an_exemption_for_an_unknown_node_is_refused_naming_it_and_builds_nothing(tmp_path):
    system = _burial_system(tmp_path, burial_limit=1.0, burial_exempt=["J1", "J1X"])
    run_stage = _hec_stage()
    with pytest.raises(ConfigurationError, match="hecras_pipe_top_inlet_burial_exempt_nodes names 'J1X'"):
        _build(system, run_stage)
    assert run_stage.calls == []


@pytest.mark.contract("hecras-top-inlet-burial-limit")
def test_a_non_empty_exemption_list_enters_the_shared_build_stamp_and_an_empty_one_does_not(tmp_path):
    inp, csvs = _network_files(tmp_path)
    limit_only = _folder(_system(tmp_path, inp, csvs, burial_limit=1.0))
    empty = _folder(_system(tmp_path, inp, csvs, burial_limit=1.0, burial_exempt=[]))
    absent_system = _system(tmp_path, inp, csvs, burial_limit=1.0)
    del absent_system.cfg_system.hecras_pipe_top_inlet_burial_exempt_nodes
    listed = _folder(_system(tmp_path, inp, csvs, burial_limit=1.0, burial_exempt=["J1"]))
    assert empty == limit_only == _folder(absent_system)
    assert listed != limit_only
    assert _folder(_system(tmp_path, inp, csvs, burial_limit=1.0, burial_exempt=["J1"])) == listed
