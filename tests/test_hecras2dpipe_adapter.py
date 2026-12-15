"""AC-F1-1 (chunk F1): the hecras2dpipe shared build, driven end to end against a stand-in preparation stage.

No solver, Wine or image runs. ``build_shared`` is called for real; only ``run_stage`` is replaced, by a stand-in that
plays HEC-RAS's preparation: it checks the pipe groups are already in the geometry HDF (DR-3's order), records a
successful shared step, and retypes nodes the way a given test needs (DR-4).
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import h5py
import pytest

import hhemt.system  # noqa: F401
from hhemt.adapters import _hecras_family as family
from hhemt.adapters import registry
from hhemt.adapters.hecras2dpipe import NODE_TYPES_RECORD
from hhemt.exceptions import ConfigurationError

KEY = "hecras2dpipe"
GEOMETRY_HDF = f"{family.PROJECT_STEM}.g{family.GEOMETRY_NUMBER}.hdf"

CONDUIT_HEADER = "name,system_name,modeling_approach,mesh_cell_length,us_backflow_loss,ds_backflow_loss"
TOP_HEADER = (
    "node,name,top_inlet_elevation,weir_length,weir_coefficient,orifice_area,orifice_coefficient,surcharge_only"
)


def _network_files(
    tmp_path: Path, *, outfall: str = "O1 5 FREE NO", storage: bool = False, inlet: bool = False, runoff: bool = False
):
    """A J1 -> [S1] -> O1 SWMM file (node coordinates lie on the DEM below) and its supplementary CSVs."""
    down = "S1" if storage else "O1"
    lines = ["[OPTIONS]", "FLOW_UNITS CMS", "LINK_OFFSETS DEPTH", "[JUNCTIONS]", "J1 12 3 0 0 0", "[OUTFALLS]", outfall]
    if runoff:
        lines += ["[SUBCATCHMENTS]", "SC1 RG1 J1 1 50 100 0.5 0"]
    if storage:
        lines += ["[STORAGE]", "S1 8 2 0 FUNCTIONAL 0 0 100"]
    lines += ["[CONDUITS]", f"C1 J1 {down} 100 0.013 0 0 0 0"]
    if storage:
        lines.append("C2 S1 O1 100 0.013 0 0 0 0")
    lines += ["[XSECTIONS]", "C1 CIRCULAR 1 0 0 0 1"]
    if storage:
        lines.append("C2 CIRCULAR 1 0 0 0 1")
    lines += ["[COORDINATES]", "J1 0 0", "O1 200 0"]
    if storage:
        lines.append("S1 100 0")
    inp = tmp_path / "pipes.inp"
    inp.write_text("\n".join(lines) + "\n")
    conduits = ["C1,Base,Hydraulic,5,0.1,0.2"] + (["C2,Base,Hydraulic,5,0.1,0.2"] if storage else [])
    files = {
        "junction_node": "name,base_area\nJ1,4\n",
        "outfall_node": "name,base_area\nO1,0\n",
        "normal_depth_outfall": "name,friction_slope\n" + ("O1,0.001\n" if "FREE" in outfall else ""),
        "conduit": "\n".join([CONDUIT_HEADER, *conduits]) + "\n",
    }
    if inlet:
        files["top_inlet"] = f"{TOP_HEADER}\nJ1,T1,12.5,1,3,0.5,0.67,false\n"
    csvs = {}
    for name, text in files.items():
        csvs[name] = tmp_path / f"{name}.csv"
        csvs[name].write_text(text)
    return inp, csvs


def _system(tmp_path: Path, inp: Path, csvs: dict[str, Path], min_areas: dict[str, float] | None = None):
    dem = tmp_path / "dem.asc"
    header = "ncols 30\nnrows 10\nxllcorner -50.0\nyllcorner -50.0\ncellsize 10.0\nNODATA_value -9999\n"
    dem.write_text(header + ("20 " * 30 + "\n") * 10)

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
    )
    system = SimpleNamespace(
        cfg_system=cfg_system,
        sys_paths=SimpleNamespace(dem_processed=dem),
        requested_builds=frozenset({KEY}),
        recompile_if_already_done=False,
    )
    system._analysis = SimpleNamespace(
        cfg_analysis=SimpleNamespace(toggle_external_boundaries=False, external_boundary_gis=None)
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
    shutil.copy(PIPE_PLAN_HDF, folder / "proj.p01.tmp.hdf")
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


def test_the_pipe_writer_writes_what_the_record_says_and_reads_no_other_input(tmp_path):
    scenario = _event_scenario(tmp_path)
    adapter = registry.get(KEY)
    record = adapter.event_inputs(scenario)
    # The inputs change after the record was taken: the files must still be the record's.
    scenario._analysis.cfg_analysis.TRITON_reporting_timestep_s = 900
    (tmp_path / "hyg.csv").write_text("0,0.0\n0.25,9.0\n0.5,9.0\n")
    adapter.write_event_inputs(scenario, record)
    out = tmp_path / "sim" / "out_hecras2dpipe"
    assert (out / f"{family.PROJECT_STEM}.u{family.PLAN_NUMBER}").read_text() == record.unsteady_text
    assert (out / f"{family.PROJECT_STEM}.p{family.PLAN_NUMBER}").read_text() == record.plan_text
    params = json.loads((out / "hecras_prepare.json").read_text())
    assert {k: v for k, v in params.items() if k not in {"project_dir", "result_path"}} == record.prepare_params
    assert record.compute_params is None or (out / "hecras_compute.json").exists()
