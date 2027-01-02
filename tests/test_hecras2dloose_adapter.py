"""AC-C5-1 (chunk C5): the ``hecras2dloose`` adapter, HEC-RAS 2D fed by the loose stock-SWMM flooding source.

The developer's requirement: "support HECRAS-loose coupling to dump SWMM-only flooding onto HECRAS directly like we
have configured for TRITON-loose". Every check is a registry, descriptor, path-builder, geometry or input-writer check
against stand-ins; no solver, Wine or image runs.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import hhemt.system  # noqa: F401
from hhemt import setup_workflow
from hhemt.adapters import _hecras_family as family
from hhemt.adapters import _hecras_names as names
from hhemt.adapters import base, registry
from hhemt.exceptions import ConfigurationError
from hhemt.scenario import build_scenario_paths, return_df_of_nodes_grouped_by_DEM_gridcell

LOOSE, PLAIN = "hecras2dloose", "hecras2d"
FLOODING_FIELDS = (
    "swmm_loose_inp",
    "swmm_loose_rpt_file",
    "swmm_loose_out_file",
    "hyg_loose_timeseries",
    "hyg_loose_locs",
)


# --- registration and descriptor (DR-15) -------------------------------------------------------------------------


def test_the_loose_key_registers_after_every_existing_key_and_resolves():
    keys = list(registry.ADAPTER_MODULES)
    assert LOOSE in keys and keys.index(LOOSE) > keys.index("tritonloose") and keys.index(LOOSE) > keys.index(PLAIN)
    assert registry.get(LOOSE).declare().key == LOOSE


def test_the_loose_descriptor_is_the_plain_one_with_the_flooding_source_and_its_own_folder():
    loose, plain = registry.descriptor(LOOSE), registry.descriptor(PLAIN)
    assert loose.runoff_sources == {"swmm_hydrographs": "flooding"}
    assert plain.runoff_sources == {"swmm_hydrographs": "hydrology"}
    assert loose.output_dir == "out_hecras2dloose" != plain.output_dir
    # What the HEC-RAS measurement settled holds for both keys: nothing but the runoff source and the folder differs.
    for field in (
        "mesh_modes",
        "initial_water_sources",
        "reads_initial_discharge",
        "external_boundary_kinds",
        "gives_open_edge",
        "realizes_masked_cells",
        "footprint_treatments",
        "launch_capabilities",
        "applies_rainfall_losses",
    ):
        assert getattr(loose, field) == getattr(plain, field), field
    assert loose.accepts_input(base.ScenarioInput.SURFACE_PRODUCTS)
    assert not loose.is_coupled


def test_the_loose_license_declaration_adds_swmm_to_the_hecras_programs():
    loose = {p.program for p in registry.descriptor(LOOSE).license_declaration.programs}
    plain = {p.program for p in registry.descriptor(PLAIN).license_declaration.programs}
    assert plain < loose
    assert loose - plain == {"EPA SWMM"}


def test_the_loose_key_declares_the_provision_sink_and_its_own_compile_flag():
    assert registry.ADAPTER_SINKS[LOOSE] == ("hhemt.run_simulation:run_image_stage",)
    flag = setup_workflow._compile_flag(LOOSE)
    assert flag == "--build-hecras2dloose" != setup_workflow._compile_flag(PLAIN)
    args = SimpleNamespace(**{setup_workflow._flag_dest(flag): True})
    assert LOOSE in setup_workflow._requested_builds(args) and PLAIN not in setup_workflow._requested_builds(args)


# --- the flooding source's paths (DR-15) -------------------------------------------------------------------------


def _stub(*keys):
    return SimpleNamespace(enabled_adapter_keys=keys)


@pytest.mark.parametrize("keys", [(LOOSE,), ("tritonloose",), ("tritonloose", LOOSE), (PLAIN, LOOSE)])
def test_a_listed_loose_adapter_gets_the_flooding_paths_and_hecras_loose_alone_is_enough(keys):
    sim = Path("/s")
    paths, directories = build_scenario_paths(sim_folder=sim, out_type="zarr", system=_stub(*keys))
    assert Path(paths.hyg_loose_timeseries) == sim / "strmflow_loose" / "tseries.hyg"
    assert Path(paths.hyg_loose_locs) == sim / "strmflow_loose" / "loc.txt"
    assert Path(paths.swmm_loose_inp) == sim / "swmm_loose" / "loose.inp"
    assert directories.count(sim / "swmm_loose") == 1


def test_hecras_loose_gets_its_own_run_directory_and_no_other_models_directory():
    sim = Path("/s")
    _paths, directories = build_scenario_paths(sim_folder=sim, out_type="zarr", system=_stub(LOOSE))
    assert sim / "out_hecras2dloose" in directories
    assert sim / "out_hecras2d" not in directories and sim / "out_tritonloose" not in directories


def test_the_plain_key_alone_has_no_flooding_paths():
    paths, directories = build_scenario_paths(sim_folder=Path("/s"), out_type="zarr", system=_stub(PLAIN))
    assert all(getattr(paths, name) is None for name in FLOODING_FIELDS)
    assert Path("/s/swmm_loose") not in directories


def test_the_loose_adapters_share_one_flooding_source_run():
    from hhemt import runoff

    scenario = SimpleNamespace(
        _system=SimpleNamespace(
            cfg_system=SimpleNamespace(toggle_use_swmm_for_hydrology=True),
            enabled_adapter_keys=("tritonloose", LOOSE),
        ),
        _analysis=SimpleNamespace(cfg_analysis=SimpleNamespace(runoff_source="swmm_hydrographs")),
    )
    sources = runoff.runoff_sources_for(scenario)
    assert [type(s).__name__ for s in sources] == ["SWMMFloodingRunoff"]


# --- the shared geometry follows the key's own runoff source (DR-7) ----------------------------------------------


def _write_dem_asc(path: Path, ncols=10, nrows=10, cell=10.0) -> Path:
    header = f"ncols {ncols}\nnrows {nrows}\nxllcorner 0.0\nyllcorner 0.0\ncellsize {cell}\nNODATA_value -9999\n"
    path.write_text(header + "\n".join(" ".join(["1"] * ncols) for _ in range(nrows)) + "\n")
    return path


def _write_dem_tif(path: Path, ncols=10, nrows=10, cell=10.0) -> Path:
    import rioxarray  # noqa: F401
    import xarray as xr

    xs = np.arange(ncols) * cell + cell / 2
    ys = (np.arange(nrows) * cell + cell / 2)[::-1]
    da = xr.DataArray(np.zeros((nrows, ncols), dtype="float32"), coords={"y": ys, "x": xs}, dims=("y", "x"))
    da.rio.write_crs("EPSG:32618", inplace=True)
    da.rio.to_raster(path)
    return path


_FLOODING_INP = """
[OPTIONS]
FLOW_UNITS CMS

[JUNCTIONS]
J1 1 2 0 0 0
J2 1 2 0 0 0
J_TIE 1 2 0 0 0
J_FAR 1 2 0 0 0
J_WITH_OUTFALL 1 2 0 0 0

[OUTFALLS]
O1 1 FREE NO
O_ALONE 1 FREE NO
O_SHARED 1 FREE NO

[STORAGE]
S1 1 3 0 FUNCTIONAL 1 0 0

[DIVIDERS]
D1 1 CUTOFF 0 0 0 0 0

[COORDINATES]
J1 5 95
J2 7 93
J_TIE 10 90
J_FAR 500 -400
J_WITH_OUTFALL 55 55
O1 95 5
O_ALONE 85 5
O_SHARED 56 54
S1 35 65
D1 45 45
"""


def test_the_flooding_lines_sit_in_exactly_the_cells_the_flooding_source_groups_nodes_into(tmp_path):
    """One inflow line for every cell the flooding source can write a hydrograph column into, and no other.

    ``return_df_of_nodes_grouped_by_DEM_gridcell`` is the flooding source's own grouping; an outfall never floods.
    """
    inp = tmp_path / "m.inp"
    inp.write_text(_FLOODING_INP.strip() + "\n")
    dem = _write_dem_tif(tmp_path / "dem.tif")
    grid = family.hp.PreparedGrid(10, 10, 10.0, 0.0, 100.0)
    df, outfalls = return_df_of_nodes_grouped_by_DEM_gridcell(inp, dem)
    source_cells = {
        (x, y)
        for key, x, y in zip(df["node_key"], df["dem_x_coord"], df["dem_y_coord"], strict=True)
        if key not in outfalls
    }
    lines = set(family.flooding_inflow_nodes(inp, grid))
    assert lines == source_cells
    # an outfall that shares no cell with a node that can flood gets no line
    assert (85.0, 5.0) not in lines
    # an outfall sharing a cell with a junction does not remove the junction's line
    assert (55.0, 55.0) in lines


def test_the_flooding_geometry_and_the_hydrology_geometry_are_separate_shared_builds(tmp_path):
    system = SimpleNamespace(
        cfg_system=SimpleNamespace(
            system_directory=tmp_path / "sys", toggle_use_constant_mannings=True, constant_mannings=0.03
        ),
        sys_paths=SimpleNamespace(dem_processed=_write_dem_asc(tmp_path / "dem.asc")),
    )
    grid, mesh = family.prepared_grid(system), family.hp.MeshSettings("grid_matched")
    plain = registry.get(PLAIN)
    loose = registry.get(LOOSE)
    assert family.shared_build_dir(system, mesh, grid, plain.inflow_source()) != family.shared_build_dir(
        system, mesh, grid, loose.inflow_source()
    )
    assert plain.inflow_source() == "hydrology" and loose.inflow_source() == "flooding"


# --- provision and the event writer ---------------------------------------------------------------------------


def _system(tmp_path, requested=frozenset()):
    return SimpleNamespace(
        cfg_system=SimpleNamespace(
            hecras_mesh=SimpleNamespace(mode="grid_matched"),
            system_directory=tmp_path / "sys",
            solver_images={},
            toggle_use_constant_mannings=True,
            constant_mannings=0.03,
        ),
        sys_paths=SimpleNamespace(dem_processed=_write_dem_asc(tmp_path / "dem.asc", 4, 3)),
        requested_builds=requested,
        _analysis=SimpleNamespace(cfg_analysis=SimpleNamespace(hecras_equation_set="swe_elm")),
    )


def test_provision_without_the_loose_flag_names_the_loose_flag(tmp_path):
    with pytest.raises(ValueError, match="--build-hecras2dloose"):
        registry.get(LOOSE).provision(_system(tmp_path))


def _shared(system, source: str) -> Path:
    grid = family.prepared_grid(system)
    extra = registry.get(LOOSE if source == "flooding" else PLAIN).shared_stamp_extra(system)
    shared = family.shared_build_dir(system, family.hp.MeshSettings("grid_matched"), grid, source, extra)
    shared.mkdir(parents=True)
    (shared / "shared_result.json").write_text(json.dumps({"steps": [{"ok": True}]}))
    (shared / "proj.g01").write_text("geometry text")
    (shared / f"proj.g{names.GEOMETRY_NUMBER}.hdf").write_bytes(b"")
    (shared / "inflow_points.json").write_text(json.dumps([["n1", 15.0, 25.0], ["n2", 35.0, 5.0]]))
    return shared


def _scenario(tmp_path, *, locs_text: str, series_text: str):
    cfg_analysis = SimpleNamespace(
        runoff_source="swmm_hydrographs",
        initial_condition=None,
        hecras_equation_set="swe_elm",
        hydraulic_timestep_s=5,
        TRITON_reporting_timestep_s=300,
        toggle_external_boundaries=False,
        external_boundary_gis=None,
    )
    scenario = SimpleNamespace(
        _system=_system(tmp_path),
        _analysis=SimpleNamespace(cfg_analysis=cfg_analysis),
        scen_paths=SimpleNamespace(
            sim_folder=tmp_path / "sim",
            # the hydrology pair is absent on a loose-only scenario, as it is for tritonloose
            hyg_timeseries=None,
            hyg_locs=None,
            hyg_loose_timeseries=tmp_path / "loose_t.hyg",
            hyg_loose_locs=tmp_path / "loose_loc.txt",
        ),
    )
    (tmp_path / "loose_t.hyg").write_text(series_text)
    (tmp_path / "loose_loc.txt").write_text(locs_text)
    inp = tmp_path / "x.inp"
    inp.write_text("[OPTIONS]\nSTART_DATE 01/01/2020\nSTART_TIME 00:00:00\nEND_DATE 01/01/2020\nEND_TIME 00:30:00\n")
    scenario._swmm_inp_for_sim_duration = lambda: inp
    return scenario


def test_the_loose_writer_reads_the_loose_pair_and_writes_into_its_own_folder(tmp_path):
    scenario = _scenario(
        tmp_path,
        locs_text="%X-Location,Y-Location\n15.0,25.0\n",
        series_text="%h\n%Time(hr) Discharge (m3/s)\n0.0,0.0\n0.25,1.0\n0.5,2.0\n",
    )
    shared = _shared(scenario._system, "flooding")
    registry.get(LOOSE).build_inputs(scenario)
    out = tmp_path / "sim" / "out_hecras2dloose"
    assert (out / "proj.u01").read_text().count("Flow Hydrograph=") == 2
    assert (out / "proj.g01").read_text() == (shared / "proj.g01").read_text()
    assert not (tmp_path / "sim" / "out_hecras2d").exists()


def test_a_dry_loose_event_writes_zero_hydrographs_for_every_line(tmp_path):
    """A dry event's location file holds only its header line (DR-7: zeros where the event sends no water)."""
    scenario = _scenario(
        tmp_path,
        locs_text="%X-Location,Y-Location\n",
        series_text="%h\n%Time(hr) Discharge (m3/s)\n0.0\n0.25\n0.5\n",
    )
    _shared(scenario._system, "flooding")
    registry.get(LOOSE).build_inputs(scenario)
    unsteady = (tmp_path / "sim" / "out_hecras2dloose" / "proj.u01").read_text()
    assert unsteady.count("Flow Hydrograph=") == 2


def test_the_loose_writer_refuses_when_only_the_hydrology_build_exists(tmp_path):
    scenario = _scenario(tmp_path, locs_text="%h\n", series_text="%h\n%t\n0.0\n0.25\n")
    _shared(scenario._system, "hydrology")
    with pytest.raises(ValueError, match="--build-hecras2dloose"):
        registry.get(LOOSE).build_inputs(scenario)


def test_a_flooding_cell_without_a_shared_line_is_refused_not_dropped(tmp_path):
    scenario = _scenario(
        tmp_path,
        locs_text="%X-Location,Y-Location\n5.0,5.0\n",
        series_text="%h\n%Time(hr) Discharge (m3/s)\n0.0,0.0\n0.25,1.0\n0.5,2.0\n",
    )
    _shared(scenario._system, "flooding")
    with pytest.raises(ConfigurationError, match="inflow line"):
        registry.get(LOOSE).build_inputs(scenario)


def test_the_plain_writer_still_reads_the_hydrology_pair_and_its_own_folder(tmp_path):
    scenario = _scenario(tmp_path, locs_text="", series_text="")
    scenario.scen_paths.hyg_timeseries = tmp_path / "hyg.csv"
    scenario.scen_paths.hyg_locs = tmp_path / "locs.csv"
    (tmp_path / "hyg.csv").write_text("0,0.0\n0.25,1.0\n0.5,2.0\n")
    (tmp_path / "locs.csv").write_text("16.0,24.0\n")
    _shared(scenario._system, "hydrology")
    registry.get(PLAIN).build_inputs(scenario)
    assert (tmp_path / "sim" / "out_hecras2d" / "proj.u01").is_file()
    assert not (tmp_path / "sim" / "out_hecras2dloose").exists()


# --- launch, judge and consolidate follow the key's own folder ---------------------------------------------------


@pytest.mark.contract("hecras-launch-inputs-record")
def test_the_launch_chain_and_judge_of_the_loose_key_read_its_own_folder(tmp_path):
    def _entry(sha):
        return SimpleNamespace(sha256=sha, engine_dir=None, executable=None)

    images = {LOOSE: {"prepare": _entry("a" * 64), "solve": _entry("b" * 64)}}
    logfile = tmp_path / "model.log"
    run = SimpleNamespace(
        _scenario=SimpleNamespace(scen_paths=SimpleNamespace(sim_folder=tmp_path / "sim")),
        _analysis=SimpleNamespace(
            cfg_analysis=SimpleNamespace(n_omp_threads=1),
            _system=SimpleNamespace(cfg_system=SimpleNamespace(solver_images=images)),
        ),
        _analysis_level_model_logfile=lambda key: logfile,
    )
    adapter = registry.get(LOOSE)
    stages = adapter.compose_launch(run, pickup_where_leftoff=False)
    assert str(tmp_path / "sim" / "out_hecras2dloose") in stages[1].arguments[1]
    assert Path(adapter.output_dir(run)) == tmp_path / "sim" / "out_hecras2dloose"
    folder = tmp_path / "sim" / "out_hecras2dloose"
    folder.mkdir(parents=True)
    (folder / "prepare_result.json").write_text(json.dumps({"steps": [{"ok": True}]}))
    for name in ("proj.p01.tmp.hdf", "proj.b01", "proj.x01", "launch_inputs.sha256"):
        (folder / name).write_bytes(b"x")
    assert adapter.judge_completion(run, 0) is base.CompletionVerdict.COMPLETE
    # the plain key's folder is empty, so the plain judge must not be satisfied by the loose run
    run._analysis._system.cfg_system.solver_images = {PLAIN: images[LOOSE]}
    assert registry.get(PLAIN).judge_completion(run, 0) is base.CompletionVerdict.INCOMPLETE
