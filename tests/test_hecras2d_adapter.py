"""AC-C3-1 (chunk C3): the hecras2d adapter, its two-stage chain, its judge, its build gate and its refusals.

No solver, Wine or image runs: every check is a registry, descriptor, build-gate, launch-stage, judge or preflight
check against stand-ins. The refusals are the Rivanna measurement's findings for HEC-RAS 7.0.2
(``tests/fixtures/hecras/measurement_record.json``): the variable mesh failed, an initial-condition results file is
ignored, and rain on the grid failed (DR-12, DR-10, DR-11).
"""

from __future__ import annotations

import json
import sys
import tomllib
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

import hhemt.system  # noqa: F401
from hhemt import setup_workflow, validation, water_level_boundary
from hhemt.adapters import _hecras_family as family
from hhemt.adapters import _hecras_names as names
from hhemt.adapters import base, registry
from hhemt.adapters import hecras2d as hecras2d_module
from hhemt.exceptions import ConfigurationError
from hhemt.log import TRITONSWMM_model_log
from hhemt.scenario import TRITONSWMM_scenario
from hhemt.surface.locator import SurfaceProducts
from hhemt.surface.missing import validate_mask_support
from hhemt.validation import ValidationResult

ROOT = Path(__file__).resolve().parents[1]
RECORD = json.loads((ROOT / "tests" / "fixtures" / "hecras" / "measurement_record.json").read_text())["hecras_7_0_2"]
PREPARE_SHA, SOLVE_SHA = "a" * 64, "b" * 64


def _entry(sha, engine_dir=None):
    return SimpleNamespace(sha256=sha, engine_dir=engine_dir, executable=None if engine_dir is None else "RasUnsteady")


def _images(solve=None):
    return {"hecras2d": {"prepare": _entry(PREPARE_SHA), "solve": solve or _entry(SOLVE_SHA)}}


def _dem(path: Path) -> Path:
    header = "ncols 4\nnrows 3\nxllcorner 1000.0\nyllcorner 2000.0\ncellsize 10.0\nNODATA_value -9999\n"
    path.write_text(header + "1 1 1 1\n" * 3)
    return path


def _system(tmp_path, mode="grid_matched", images=None, requested=frozenset()):
    return SimpleNamespace(
        cfg_system=SimpleNamespace(
            hecras_mesh=SimpleNamespace(mode=mode, nominal_cell_size_m=20.0, breaklines=[], refinement_regions=[]),
            system_directory=tmp_path / "sys",
            solver_images=images or {},
            target_dem_resolution=10.0,
            toggle_use_constant_mannings=True,
            constant_mannings=0.035,
            hecras_mannings="refuse",
            dem_outside_watershed_height=None,
        ),
        sys_paths=SimpleNamespace(dem_processed=_dem(tmp_path / "dem.asc")),
        requested_builds=requested,
        _analysis=SimpleNamespace(cfg_analysis=SimpleNamespace(hecras_equation_set="swe_elm")),
    )


def _run(tmp_path, images=None, threads=2):
    logfile = tmp_path / "model.log"
    run = SimpleNamespace(
        _scenario=SimpleNamespace(scen_paths=SimpleNamespace(sim_folder=tmp_path / "sim")),
        _analysis=SimpleNamespace(
            cfg_analysis=SimpleNamespace(n_omp_threads=threads),
            _system=SimpleNamespace(cfg_system=SimpleNamespace(solver_images=images or _images())),
        ),
        _analysis_level_model_logfile=lambda key: logfile,
    )
    return run, logfile


# --- registration, descriptor (the measured outcome), sinks -----------------------------------------------------


def test_hecras2d_resolves_from_the_registry_with_its_licensed_programs():
    assert registry.ADAPTER_MODULES["hecras2d"] == "hhemt.adapters.hecras2d"
    assert registry.get("hecras2d").declare().key == "hecras2d"
    declared = registry.descriptor("hecras2d")
    assert tuple(declared.license_declaration.programs) == tuple(family.LICENSED_PROGRAMS.values())
    assert declared.output_dir == "out_hecras2d"
    paths = registry.scenario_paths(
        "hecras2d",
        sim_folder=Path("/s"),
        processed_output_folder=Path("/p"),
        out_type="zarr",
        system=None,
        enabled=True,
    )
    assert paths.directories == (Path("/s/out_hecras2d"),)


def test_the_descriptor_declares_exactly_what_the_measurement_found_working():
    declared = registry.descriptor("hecras2d")
    assert RECORD["steps"]["variable_mesh"]["status"] == "failed"
    assert declared.mesh_modes == frozenset({"grid_matched", "variable"})
    assert RECORD["steps"]["initial_condition_results_file"]["status"] == "failed"
    assert declared.initial_water_sources == frozenset({"seed_from_open_water"})
    assert declared.reads_initial_discharge is False
    assert RECORD["steps"]["rain_on_grid"]["status"] == "failed"
    assert set(declared.runoff_sources) == {"swmm_hydrographs"}
    assert declared.external_boundary_kinds == frozenset({"water_level", "normal_slope"})
    assert declared.gives_open_edge is False
    assert declared.realizes_masked_cells is False


def test_the_provision_helper_is_a_declared_sink_in_the_registry_and_pyproject():
    assert registry.ADAPTER_SINKS["hecras2d"] == ("hhemt.run_simulation:run_image_stage",)
    sinks = tomllib.loads((ROOT / "pyproject.toml").read_text())["tool"]["pytest-admission"]["sinks"]
    assert "hhemt.run_simulation:run_image_stage" in sinks


def test_the_compile_flag_is_the_modules_own_and_parses_once(monkeypatch, capsys):
    assert setup_workflow._compile_flag("hecras2d") == hecras2d_module.COMPILE_FLAG == "--build-hecras2d"
    args = SimpleNamespace(**{setup_workflow._flag_dest("--build-hecras2d"): True})
    assert "hecras2d" in setup_workflow._requested_builds(args)
    monkeypatch.setattr(sys, "argv", ["setup_workflow", "--help"])
    assert setup_workflow.main() == 2
    listed = [line for line in capsys.readouterr().out.splitlines() if line.split()[:1] == ["--build-hecras2d"]]
    assert len(listed) == 1


# --- provision (DR-5) ------------------------------------------------------------------------------------------


def test_provision_without_the_build_flag_refuses_and_names_it(tmp_path):
    with pytest.raises(ValueError, match="--build-hecras2d"):
        registry.get("hecras2d").provision(_system(tmp_path))


@pytest.mark.contract("hecras-published-result")
def test_provision_with_the_flag_runs_the_shared_build_once_and_accepts_its_record(tmp_path, monkeypatch):
    system = _system(tmp_path, requested=frozenset({"hecras2d"}), images=_images())
    calls = []

    def fake_build(system, key, mesh, grid, folder, *, run_stage, recompile):
        calls.append((key, mesh.mode, grid.cell_size_m, recompile))
        folder.mkdir(parents=True)
        (folder / "shared_result.json").write_text(json.dumps({"steps": [{"ok": True}]}))
        (folder / f"proj.g{names.GEOMETRY_NUMBER}.hdf").write_bytes(b"")

    monkeypatch.setattr(family, "build_shared", fake_build)
    registry.get("hecras2d").provision(system)
    assert calls == [("hecras2d", "grid_matched", 10.0, False)]
    system.requested_builds = frozenset()
    registry.get("hecras2d").provision(system)
    assert len(calls) == 1


@pytest.mark.contract("hecras-published-result")
def test_a_failed_shared_build_record_is_not_a_complete_build(tmp_path):
    folder = tmp_path / "b"
    folder.mkdir()
    (folder / f"proj.g{names.GEOMETRY_NUMBER}.hdf").write_bytes(b"")
    (folder / "shared_result.json").write_text(json.dumps({"steps": [{"ok": True}, {"ok": False}]}))
    assert family.shared_build_complete(folder) is False
    (folder / "shared_result.json").write_text(json.dumps({"steps": [{"ok": True}]}))
    assert family.shared_build_complete(folder) is True
    (folder / f"proj.g{names.GEOMETRY_NUMBER}.hdf").unlink()
    assert family.shared_build_complete(folder) is False


@pytest.mark.contract("hecras-published-result")
def test_a_variable_mesh_reaches_the_shared_build_as_hhemt_placed_points_not_a_mesher_refusal(tmp_path, monkeypatch):
    system = _system(tmp_path, mode="variable", requested=frozenset({"hecras2d"}), images=_images())
    calls = []

    def fake_build(system, key, mesh, grid, folder, *, run_stage, recompile):
        calls.append((mesh.mode, mesh.nominal_cell_size_m, folder))
        folder.mkdir(parents=True)
        (folder / "shared_result.json").write_text(json.dumps({"steps": [{"ok": True}]}))
        (folder / f"proj.g{names.GEOMETRY_NUMBER}.hdf").write_bytes(b"")

    monkeypatch.setattr(family, "build_shared", fake_build)
    registry.get("hecras2d").provision(system)
    (mode, nominal, folder), grid = calls[0], family.prepared_grid(system)
    assert (mode, nominal) == ("variable", 20.0)
    assert folder != family.shared_build_dir(system, family.hp.MeshSettings("grid_matched"), grid)
    system.cfg_system.hecras_mesh.nominal_cell_size_m = 10.0
    assert family.shared_build_dir(system, family._mesh_settings(system.cfg_system), grid) != folder


def test_an_unset_mesh_stanza_is_refused_by_provision(tmp_path):
    system = _system(tmp_path)
    system.cfg_system.hecras_mesh = None
    with pytest.raises(ConfigurationError, match="hecras_mesh"):
        registry.get("hecras2d").provision(system)


def test_the_shared_build_directory_moves_with_the_grid_and_the_mesh_mode(tmp_path):
    system = _system(tmp_path)
    grid = family.prepared_grid(system)
    first = family.shared_build_dir(system, family.hp.MeshSettings("grid_matched"), grid)
    assert first == family.shared_build_dir(system, family.hp.MeshSettings("grid_matched"), grid)
    assert first != family.shared_build_dir(
        system, family.hp.MeshSettings("grid_matched"), family.hp.PreparedGrid(5, 3, 10.0, 1000.0, 2030.0)
    )
    system.cfg_system.system_directory = tmp_path / "other"
    assert first != family.shared_build_dir(system, family.hp.MeshSettings("grid_matched"), grid)


# --- build_inputs gates (DR-5, DR-10, DR-11) ---------------------------------------------------------------------


def _scenario(tmp_path, *, runoff_source="swmm_hydrographs", initial_condition=None):
    cfg_analysis = SimpleNamespace(
        runoff_source=runoff_source, initial_condition=initial_condition, hecras_equation_set="swe_elm"
    )
    return SimpleNamespace(
        _system=_system(tmp_path),
        _analysis=SimpleNamespace(cfg_analysis=cfg_analysis),
        scen_paths=SimpleNamespace(sim_folder=tmp_path / "sim"),
    )


def test_build_inputs_without_a_shared_build_names_the_flag(tmp_path):
    with pytest.raises(ValueError, match="--build-hecras2d"):
        registry.get("hecras2d").build_inputs(_scenario(tmp_path))


@pytest.mark.contract("hecras-published-result")
@pytest.mark.parametrize(
    ("over", "field", "text"),
    [
        ({"runoff_source": "rain_on_grid"}, "analysis.runoff_source", "rain on the grid"),
        (
            {"initial_condition": SimpleNamespace(source="supplied_raster")},
            "analysis.initial_condition",
            "initial-water raster",
        ),
    ],
)
def test_build_inputs_refuses_a_measured_failing_branch_even_if_preflight_was_bypassed(tmp_path, over, field, text):
    scenario = _scenario(tmp_path, **over)
    system = scenario._system
    folder = family.shared_build_dir(
        system,
        family.hp.MeshSettings("grid_matched"),
        family.prepared_grid(system),
        extra=registry.get("hecras2d").shared_stamp_extra(system),
    )
    folder.mkdir(parents=True)
    (folder / "shared_result.json").write_text(json.dumps({"steps": [{"ok": True}]}))
    (folder / f"proj.g{names.GEOMETRY_NUMBER}.hdf").write_bytes(b"")
    with pytest.raises(ConfigurationError, match=text) as caught:
        registry.get("hecras2d").build_inputs(scenario)
    assert caught.value.field == field


# --- compose_launch: two named, image-wrapped stages ---------------------------------------------------------------


def test_compose_launch_returns_the_prepare_then_solve_chain_each_wrapped_with_its_image(tmp_path):
    run, _ = _run(tmp_path)
    adapter = registry.get("hecras2d")
    stages = adapter.compose_launch(run, pickup_where_leftoff=False)
    assert base.validate_stage_chain(stages) is stages
    assert [stage.name for stage in stages] == ["prepare", "solve"]
    assert [stage.image for stage in stages] == [PREPARE_SHA, SOLVE_SHA]
    assert adapter.stage_count(run) == len(stages)
    assert "wine" in stages[0].arguments[1] and "hecras_prepare.json" in stages[0].arguments[1]
    solve_script = stages[1].arguments[1]
    assert "RasUnsteady" in solve_script and "OMP_NUM_THREADS=2" in solve_script
    assert str(tmp_path / "sim" / "out_hecras2d") in solve_script


def test_a_solve_engine_entry_runs_on_the_host_from_its_own_directory(tmp_path):
    engine = _entry(SOLVE_SHA, engine_dir=tmp_path / "engine")
    run, _ = _run(tmp_path, images=_images(solve=engine))
    prepare, solve = registry.get("hecras2d").compose_launch(run, pickup_where_leftoff=False)
    assert (prepare.image, solve.image) == (PREPARE_SHA, None)
    assert f"{tmp_path / 'engine'}/RasUnsteady" in solve.arguments[1]


def test_a_missing_stage_entry_is_refused_naming_the_stage(tmp_path):
    run, _ = _run(tmp_path, images={"hecras2d": {"prepare": _entry(PREPARE_SHA)}})
    with pytest.raises(ConfigurationError, match="solve"):
        registry.get("hecras2d").compose_launch(run, pickup_where_leftoff=False)


def test_a_preparation_engine_entry_is_refused(tmp_path):
    images = {"hecras2d": {"prepare": _entry(PREPARE_SHA, engine_dir=tmp_path), "solve": _entry(SOLVE_SHA)}}
    run, _ = _run(tmp_path, images=images)
    with pytest.raises(ConfigurationError, match="Wine image"):
        registry.get("hecras2d").compose_launch(run, pickup_where_leftoff=False)


# --- judge_completion: each stage reads its own files ----------------------------------------------------------------


def _prepared(folder: Path, *, ok=True):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "prepare_result.json").write_text(json.dumps({"steps": [{"ok": True}, {"ok": ok}]}))
    for name in ("proj.p01.tmp.hdf", "proj.b01", "proj.x01", "launch_inputs.sha256"):
        (folder / name).write_bytes(b"x")


@pytest.mark.contract("hecras-published-result")
def test_the_preparation_stage_is_complete_only_on_a_recorded_ok_preparation_with_its_solver_inputs(tmp_path):
    run, _ = _run(tmp_path)
    folder = tmp_path / "sim" / "out_hecras2d"
    judge = registry.get("hecras2d").judge_completion
    assert judge(run, 0) is base.CompletionVerdict.INCOMPLETE
    _prepared(folder, ok=False)
    assert judge(run, 0) is base.CompletionVerdict.INCOMPLETE
    _prepared(folder, ok=True)
    assert judge(run, 0) is base.CompletionVerdict.COMPLETE
    (folder / "launch_inputs.sha256").unlink()
    assert judge(run, 0) is base.CompletionVerdict.INCOMPLETE
    _prepared(folder, ok=True)
    (folder / "proj.x01").unlink()
    assert judge(run, 0) is base.CompletionVerdict.INCOMPLETE
    (folder / "prepare_result.json").write_text("{not json")
    assert judge(run, 0) is base.CompletionVerdict.INCOMPLETE


@pytest.mark.contract("hecras-published-result")
def test_the_solve_stage_is_complete_only_on_the_published_result(tmp_path):
    run, logfile = _run(tmp_path)
    folder = tmp_path / "sim" / "out_hecras2d"
    _prepared(folder)
    judge = registry.get("hecras2d").judge_completion
    logfile.write_text("... Finished Unsteady Flow Simulation\n")
    assert judge(run, 1) is base.CompletionVerdict.INCOMPLETE  # a finish line alone publishes nothing
    (folder / "proj.p01.solved.hdf").write_bytes(b"x")
    logfile.write_text("aborted\n")
    assert judge(run, 1) is base.CompletionVerdict.COMPLETE


# --- preflight refusals (DR-4, DR-3, DR-8, DR-10, DR-11, DR-12, DR-14) ----


def _listed(monkeypatch):
    monkeypatch.setattr(
        validation, "_licensed_adapter_descriptors", lambda _cfg: iter([("hecras2d", registry.descriptor("hecras2d"))])
    )


def test_preflight_refuses_mask_while_hecras2d_is_listed():
    mask, keep = SimpleNamespace(method="mask"), SimpleNamespace(method="constant")
    descriptors = [registry.descriptor("hecras2d")]
    with pytest.raises(ConfigurationError, match="hecras2d"):
        validate_mask_support(
            SimpleNamespace(inside_source=keep, between_sources=mask, outside_sources=keep), descriptors
        )
    validate_mask_support(SimpleNamespace(inside_source=keep, between_sources=keep, outside_sources=keep), descriptors)


def test_preflight_refuses_an_unset_mesh_a_free_outflow_edge_and_an_open_edge(monkeypatch):
    _listed(monkeypatch)
    records = [
        water_level_boundary.BoundaryRecord(0, "water_level", None, ("O1",), ((0.0, 0.0), (1.0, 0.0))),
        water_level_boundary.BoundaryRecord(1, "free_outflow", None, (), ((0.0, 0.0), (0.0, 1.0))),
    ]
    monkeypatch.setattr(water_level_boundary, "boundary_records_for", lambda _a, _s: (tuple(records), ()))
    cfg_analysis = SimpleNamespace(
        adapter_keys=["hecras2d"], open_boundaries=1, open_boundaries_by_adapter={}, hecras_equation_set="swe_elm"
    )

    def run(mesh):
        result = ValidationResult()
        validation._validate_adapter_capabilities(SimpleNamespace(hecras_mesh=mesh), cfg_analysis, result)
        return {error.field for error in result.errors}

    both = {"analysis.external_boundary_type_attribute", "analysis.open_boundaries"}
    assert run(SimpleNamespace(mode="variable")) == both
    assert run(None) == both | {"system.hecras_mesh"}
    assert run(SimpleNamespace(mode="grid_matched")) == both


def test_preflight_refuses_a_supplied_initial_raster_and_a_discharge_raster_but_starts_from_open_water(
    monkeypatch, tmp_path
):
    _listed(monkeypatch)

    def run(**cfg):
        result = ValidationResult()
        validation._validate_initial_condition(SimpleNamespace(adapter_keys=["hecras2d"], **cfg), result)
        return [error.field for error in result.errors]

    assert run(initial_condition=SimpleNamespace(source="supplied_raster")) == ["analysis.initial_condition"]
    assert run(initial_condition=SimpleNamespace(source="seed_from_open_water")) == []
    assert run(initial_condition=None) == []
    assert run(initial_condition=None, TRITON_initial_qx_raster=tmp_path / "q.tif") == [
        "analysis.TRITON_initial_qx_raster"
    ]


def test_preflight_refuses_rain_on_the_grid(monkeypatch):
    _listed(monkeypatch)

    def run(source):
        result = ValidationResult()
        validation._validate_runoff_source(
            SimpleNamespace(), SimpleNamespace(adapter_keys=["hecras2d"], runoff_source=source), result
        )
        return [error.field for error in result.errors]

    assert run("rain_on_grid")[0] == "analysis.runoff_source"
    assert run("swmm_hydrographs") == []


# --- build_inputs: an event's folder from the shared build (DR-5, DR-7) ----


def _event_scenario(tmp_path):
    """A ``hecras2d`` scenario whose shared build is complete and whose hydrograph pair and SWMM window exist."""
    scenario = _scenario(tmp_path)
    system = scenario._system
    grid = family.prepared_grid(system)
    extra = registry.get("hecras2d").shared_stamp_extra(system)
    shared = family.shared_build_dir(system, family.hp.MeshSettings("grid_matched"), grid, extra=extra)
    shared.mkdir(parents=True)
    (shared / "shared_result.json").write_text(json.dumps({"steps": [{"ok": True}]}))
    (shared / "shared_build.log").write_text("log")
    (shared / "proj.g01").write_text("geometry text")
    (shared / f"proj.g{names.GEOMETRY_NUMBER}.hdf").write_bytes(b"")
    (shared / "inflow_points.json").write_text(json.dumps([["n1", 1015.0, 2025.0], ["n2", 1035.0, 2005.0]]))
    (tmp_path / "hyg.csv").write_text("0,0.0\n0.25,1.0\n0.5,2.0\n")
    (tmp_path / "locs.csv").write_text("1016.0,2024.0\n")
    inp = tmp_path / "x.inp"
    inp.write_text("[OPTIONS]\nSTART_DATE 01/01/2020\nSTART_TIME 00:00:00\nEND_DATE 01/01/2020\nEND_TIME 00:30:00\n")
    cfg = scenario._analysis.cfg_analysis
    cfg.hydraulic_timestep_s, cfg.TRITON_reporting_timestep_s = 5, 300
    cfg.toggle_external_boundaries, cfg.external_boundary_gis = False, None
    scenario.scen_paths.hyg_timeseries, scenario.scen_paths.hyg_locs = tmp_path / "hyg.csv", tmp_path / "locs.csv"
    scenario._swmm_inp_for_sim_duration = lambda: inp
    return scenario


def _add_loose_inputs(scenario, tmp_path):
    """The ``hecras2dloose`` shared build (its own flooding build) and loose hydrograph pair of ``scenario``."""
    system = scenario._system
    grid = family.prepared_grid(system)
    extra = registry.get("hecras2dloose").shared_stamp_extra(system)
    shared = family.shared_build_dir(system, family.hp.MeshSettings("grid_matched"), grid, "flooding", extra)
    shared.mkdir(parents=True)
    (shared / "shared_result.json").write_text(json.dumps({"steps": [{"ok": True}]}))
    (shared / "proj.g01").write_text("geometry text")
    (shared / f"proj.g{names.GEOMETRY_NUMBER}.hdf").write_bytes(b"")
    (shared / "inflow_points.json").write_text(json.dumps([["n1", 1015.0, 2025.0]]))
    (tmp_path / "loose_t.hyg").write_text("%h\n%Time(hr) Discharge (m3/s)\n0.0,0.0\n0.25,1.0\n0.5,2.0\n")
    (tmp_path / "loose_loc.txt").write_text("%X-Location,Y-Location\n1015.0,2025.0\n")
    scenario.scen_paths.hyg_loose_timeseries = tmp_path / "loose_t.hyg"
    scenario.scen_paths.hyg_loose_locs = tmp_path / "loose_loc.txt"


def test_build_inputs_copies_the_shared_build_and_writes_the_events_plan_hydrographs_and_parameters(tmp_path):
    scenario = _event_scenario(tmp_path)
    registry.get("hecras2d").build_inputs(scenario)
    out = tmp_path / "sim" / "out_hecras2d"
    names = {p.name for p in out.iterdir()}
    assert {"proj.g01", "proj.u01", "proj.p01", "hecras_prepare.py", "hecras_prepare.json", "script.sha256"} <= names
    assert not names & {"shared_result.json", "shared_build.log"}
    assert (out / "proj.g01").read_text() == "geometry text"
    unsteady = (out / "proj.u01").read_text()
    assert unsteady.count("Flow Hydrograph=") == 2  # a series for every shared inflow line, zeros where no water
    params = json.loads((out / "hecras_prepare.json").read_text())
    assert params["stage"] == "event_prepare" and params["ras_version"] == "7.0.2"
    assert params["ras_timeout_s"] == family.EVENT_PREPARE_TIMEOUT_S == 21600  # AC-K2-1, not the script's 600 s default
    assert (out / "script.sha256").read_text().strip() == family.hp.preparation_script_sha256()


def test_the_loose_event_prepare_parameters_carry_the_event_timeout(tmp_path):
    scenario = _event_scenario(tmp_path)
    _add_loose_inputs(scenario, tmp_path)
    registry.get("hecras2dloose").build_inputs(scenario)
    params = json.loads((tmp_path / "sim" / "out_hecras2dloose" / "hecras_prepare.json").read_text())
    assert params["stage"] == "event_prepare"
    assert params["ras_timeout_s"] == family.EVENT_PREPARE_TIMEOUT_S == 21600


# --- the shared-build stamp names the effective roughness (DR-1) ------------------------------------------------


def _write_raster(path: Path, array) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=array.shape[0],
        width=array.shape[1],
        count=1,
        dtype="float32",
        transform=from_origin(0, 10, 1, 1),
        nodata=-9999.0,
    ) as dst:
        dst.write(array.astype("float32"), 1)


def _raster_system(tmp_path, route, roughness):
    """A system on the raster route ``route`` whose prepared roughness raster holds ``roughness`` (every cell wet)."""
    system = _system(tmp_path)
    cfg = system.cfg_system
    cfg.toggle_use_constant_mannings, cfg.constant_mannings = False, None
    cfg.hecras_mannings, cfg.dem_outside_watershed_height = route, 100.0
    products = SurfaceProducts.for_system(cfg)
    _write_raster(products.roughness, np.array(roughness, dtype="f4"))
    _write_raster(products.dem, np.ones((len(roughness), len(roughness[0])), dtype="f4"))
    return system


def _shared_stamp(system) -> str:
    return family.shared_build_dir(system, family.hp.MeshSettings("grid_matched"), family.prepared_grid(system)).name


def test_the_route_changes_the_shared_build_stamp_though_both_rasters_give_the_same_n(tmp_path):
    mean = _shared_stamp(_raster_system(tmp_path, "raster_mean", [[0.02, 0.04]]))
    classed = _shared_stamp(_raster_system(tmp_path, "land_cover_raster", [[0.02, 0.04]]))
    assert mean != classed


def test_under_raster_mean_two_rasters_with_different_means_are_two_builds(tmp_path):
    low = _shared_stamp(_raster_system(tmp_path, "raster_mean", [[0.02, 0.04]]))
    high = _shared_stamp(_raster_system(tmp_path, "raster_mean", [[0.04, 0.06]]))
    assert low != high


def test_the_land_cover_route_stamps_the_raster_itself_and_raster_mean_only_its_mean(tmp_path):
    # Same mean (exact in float32), different cells: one n for raster_mean, a different layer of classes for
    # land_cover_raster.
    spread = [[0.25, 0.75]]
    flat = [[0.5, 0.5]]
    assert _shared_stamp(_raster_system(tmp_path, "raster_mean", spread)) == _shared_stamp(
        _raster_system(tmp_path, "raster_mean", flat)
    )
    assert _shared_stamp(_raster_system(tmp_path, "land_cover_raster", spread)) != _shared_stamp(
        _raster_system(tmp_path, "land_cover_raster", flat)
    )


# --- the event record is the one source of the input files, and its stamp is the model's input stamp (DR-2) ------


def _stamp(scenario, key="hecras2d"):
    return base.input_stamp_of(registry.get(key), scenario)


def test_an_adapter_without_an_input_stamp_has_none():
    assert base.input_stamp_of(object(), SimpleNamespace()) is None


def test_a_change_to_the_reporting_timestep_alone_changes_the_input_stamp(tmp_path):
    scenario = _event_scenario(tmp_path)
    before = _stamp(scenario)
    assert before == _stamp(scenario)
    scenario._analysis.cfg_analysis.TRITON_reporting_timestep_s = 600
    assert _stamp(scenario) != before


def test_the_files_the_writer_produces_are_a_function_of_the_event_record_alone(tmp_path):
    first = _event_scenario(tmp_path)
    adapter = registry.get("hecras2d")
    record = adapter.event_inputs(first)
    adapter.write_event_inputs(first, record)
    # A second scenario of the same system whose config and hydrograph now say something else: the writer must read
    # none of it, so the files it writes for the first scenario's record equal the first scenario's.
    second = SimpleNamespace(**vars(first))
    second.scen_paths = SimpleNamespace(**{**vars(first.scen_paths), "sim_folder": tmp_path / "sim_b"})
    second._analysis = SimpleNamespace(
        cfg_analysis=SimpleNamespace(**{**vars(first._analysis.cfg_analysis), "TRITON_reporting_timestep_s": 999})
    )
    (tmp_path / "hyg.csv").write_text("0,0.0\n0.25,9.0\n0.5,9.0\n")
    adapter.write_event_inputs(second, record)
    out_first, out_second = tmp_path / "sim" / "out_hecras2d", tmp_path / "sim_b" / "out_hecras2d"
    for name in ("proj.u01", "proj.p01", "proj.g01", "script.sha256"):
        assert (out_first / name).read_bytes() == (out_second / name).read_bytes(), name
    paths = {"project_dir", "result_path"}
    first_params = json.loads((out_first / "hecras_prepare.json").read_text())
    second_params = json.loads((out_second / "hecras_prepare.json").read_text())
    assert {k: v for k, v in first_params.items() if k not in paths} == {
        k: v for k, v in second_params.items() if k not in paths
    }


def _resume_scenario(tmp_path):
    """A scenario of two running HEC-RAS keys with real model logs, as ``prepare_scenario`` sees it on a resume."""
    scenario = _event_scenario(tmp_path)
    _add_loose_inputs(scenario, tmp_path)
    scenario.event_iloc, scenario.event_id = 0, "evt1"
    scenario._analysis.analysis_paths = SimpleNamespace(analysis_dir=tmp_path / "analysis")
    scenario._adapter_runs = lambda key: key in {"hecras2d", "hecras2dloose"}
    logs: dict[str, TRITONSWMM_model_log] = {}

    def get_log(key):
        if key not in logs:
            logs[key] = TRITONSWMM_model_log(logfile=tmp_path / f"log_{key}.json", simulation_folder=tmp_path)
        return logs[key]

    scenario.get_log = get_log
    scenario._reset_model_completion = lambda key, log: TRITONSWMM_scenario._reset_model_completion(scenario, key, log)
    return scenario, logs


def _solved(tmp_path, logs):
    """Mark both models solved, as a finished run leaves them: log records, workflow flags and sentinels."""
    status = tmp_path / "analysis" / "_status"
    (status / "_completed").mkdir(parents=True)
    for key in ("hecras2d", "hecras2dloose"):
        logs[key].simulation_completed.set(True)
        logs[key].consecutive_terminal_failures.set(2)
        (status / f"c_run_{key}_evt-evt1_complete.flag").touch()
        (status / f"d_process_{key}_evt-evt1_complete.flag").touch()
        (status / "_completed" / f"run_{key}_evt-evt1.json").touch()
    return status


def test_a_changed_hydrograph_re_prepares_that_adapter_alone_and_resets_its_completion_records(tmp_path, monkeypatch):
    scenario, logs = _resume_scenario(tmp_path)
    built: list[str] = []
    original = family.HecrasAdapter.write_event_inputs

    def spy(self, scn, record):
        built.append(self.KEY)
        original(self, scn, record)

    monkeypatch.setattr(family.HecrasAdapter, "write_event_inputs", spy)
    TRITONSWMM_scenario._write_adapter_inputs(scenario, after_runoff=True)
    assert built == ["hecras2d", "hecras2dloose"]
    assert {key: logs[key].inputs_stamp.get() for key in built} == {key: _stamp(scenario, key) for key in built}
    status = _solved(tmp_path, logs)
    unsteady = tmp_path / "sim" / "out_hecras2d" / "proj.u01"
    before = unsteady.read_text()

    built.clear()
    TRITONSWMM_scenario._reprepare_adapters_with_changed_inputs(scenario)
    assert built == []  # a matching stamp re-prepares nothing
    assert logs["hecras2d"].simulation_completed.get() is True

    (tmp_path / "hyg.csv").write_text("0,0.0\n0.25,5.0\n0.5,7.0\n")
    TRITONSWMM_scenario._reprepare_adapters_with_changed_inputs(scenario)
    assert built == ["hecras2d"]
    assert unsteady.read_text() != before
    assert logs["hecras2d"].inputs_stamp.get() == _stamp(scenario, "hecras2d")
    assert logs["hecras2d"].simulation_completed.get() is False
    assert logs["hecras2d"].consecutive_terminal_failures.get() == 0
    assert sorted(p.name for p in status.glob("*.flag")) == [
        "c_run_hecras2dloose_evt-evt1_complete.flag",
        "d_process_hecras2dloose_evt-evt1_complete.flag",
    ]
    assert sorted(p.name for p in (status / "_completed").iterdir()) == ["run_hecras2dloose_evt-evt1.json"]
    # The other model's records are as the finished run left them.
    assert logs["hecras2dloose"].simulation_completed.get() is True
    assert logs["hecras2dloose"].consecutive_terminal_failures.get() == 2


def test_a_scenario_prepared_before_the_stamp_existed_is_not_re_prepared(tmp_path, monkeypatch):
    scenario, logs = _resume_scenario(tmp_path)
    TRITONSWMM_scenario._write_adapter_inputs(scenario, after_runoff=True)
    for log in logs.values():
        log.inputs_stamp.clear()
    built: list[str] = []
    monkeypatch.setattr(family.HecrasAdapter, "write_event_inputs", lambda self, scn, record: built.append(self.KEY))
    (tmp_path / "hyg.csv").write_text("0,0.0\n0.25,5.0\n0.5,7.0\n")
    TRITONSWMM_scenario._reprepare_adapters_with_changed_inputs(scenario)
    assert built == []


# --- DR-9: the land-cover association, the per-cell n check and the preparation script's place in the build key ----


def test_the_shared_build_key_moves_with_one_byte_of_the_preparation_script(tmp_path, monkeypatch):
    system = _system(tmp_path)
    mesh, grid = family.hp.MeshSettings("grid_matched"), family.prepared_grid(system)
    script = family.hp.preparation_script_bytes()
    first = family.shared_build_dir(system, mesh, grid)
    assert first == family.shared_build_dir(system, mesh, grid)
    monkeypatch.setattr(family.hp, "preparation_script_bytes", lambda: script + b"#")
    assert family.shared_build_dir(system, mesh, grid) != first


def test_an_event_copy_of_a_land_cover_build_carries_the_check_parameters_and_other_builds_none(tmp_path):
    folder = tmp_path / "shared"
    (folder / "Land Classification").mkdir(parents=True)
    assert family.landcover_check_params(folder, "abc") == {}
    (folder / "land_cover_classes.json").write_text(json.dumps({"base_n": 0.035, "classes": []}))
    params = family.landcover_check_params(folder, "abc")
    assert params["landcover_base_n"] == 0.035 and params["shared_build"] == "abc"
    assert params["landcover_hdf"].endswith("Land Classification\\LandCover.hdf")
    assert params["landcover_raster"].endswith("Land Classification\\LandCover.tif")
    assert params["landcover_classes"].endswith("land_cover_classes.json")


@pytest.fixture
def prepare_script(monkeypatch):
    import importlib.machinery
    import importlib.util
    from types import ModuleType

    stub = ModuleType("ras_commander")
    stub.ras = SimpleNamespace(ras_exe_path="C:/HEC/Ras.exe")
    monkeypatch.setitem(sys.modules, "ras_commander", stub)
    source = Path(family.__file__).with_name("hecras_prepare.py.in")
    loader = importlib.machinery.SourceFileLoader("hecras_prepare_under_test_dr9", str(source))
    module = importlib.util.module_from_spec(importlib.util.spec_from_loader(loader.name, loader))
    loader.exec_module(module)
    return module


def _association_params(tmp_path):
    (tmp_path / "proj.prj").write_text("")
    with h5py.File(tmp_path / "proj.g01.hdf", "w") as hdf:
        hdf.create_group("Geometry")
    layer = tmp_path / "Land Classification"
    layer.mkdir()
    (layer / "LandCover.hdf").write_bytes(b"x")
    return {
        "project_dir": str(tmp_path),
        "geometry": "01",
        "landcover_hdf": str(layer / "LandCover.hdf"),
        "ras_version": "7.0.2",
    }


def test_the_association_writes_four_fixed_length_byte_strings_with_the_measured_values(prepare_script, tmp_path):
    import datetime
    import subprocess

    params = _association_params(tmp_path)
    calls = []
    real_run = subprocess.run
    subprocess.run = lambda *a, **k: calls.append(a) or real_run(*a, **k)
    try:
        detail = prepare_script._associate_landcover(params)
    finally:
        subprocess.run = real_run
    assert calls == []  # no SetGeometryAssociation or any other command
    stamp = datetime.datetime.fromtimestamp(Path(params["landcover_hdf"]).stat().st_mtime)
    stamp = stamp.strftime("%d%b%Y %H:%M:%S").upper()
    expected = {
        "Land Cover Filename": ".\\Land Classification\\LandCover.hdf",
        "Land Cover Layername": "LandCover",
        "Land Cover File Date": stamp,
        "Land Cover Date Last Modified": stamp,
    }
    assert detail["attributes"] == expected
    with h5py.File(tmp_path / "proj.g01.hdf", "r") as hdf:
        for name, value in expected.items():
            stored = hdf["Geometry"].attrs[name]
            assert stored.dtype.kind == "S" and stored.item().decode() == value


def test_a_variable_length_str_attribute_on_read_back_fails_the_step(prepare_script, tmp_path, monkeypatch):
    params = _association_params(tmp_path)
    real_set = h5py.AttributeManager.__setitem__

    def as_str(self, name, value):
        real_set(self, name, value.decode() if isinstance(value, bytes) else value)

    monkeypatch.setattr(h5py.AttributeManager, "__setitem__", as_str)
    with pytest.raises(RuntimeError, match="fixed-length byte string"):
        prepare_script._associate_landcover(params)


def test_a_read_back_that_differs_from_what_was_written_fails_the_step(prepare_script, tmp_path, monkeypatch):
    params = _association_params(tmp_path)
    real_set = h5py.AttributeManager.__setitem__

    def altered(self, name, value):
        real_set(self, name, np.bytes_(b"other") if name == "Land Cover Layername" else value)

    monkeypatch.setattr(h5py.AttributeManager, "__setitem__", altered)
    with pytest.raises(RuntimeError, match="Land Cover Layername"):
        prepare_script._associate_landcover(params)


def test_without_a_land_cover_layer_the_association_and_the_check_are_skipped(prepare_script, tmp_path):
    params = {"project_dir": str(tmp_path), "stage": "event_prepare"}
    assert "no land-cover layer" in prepare_script._associate_landcover(params)
    assert "no land-cover layer" in prepare_script._check_landcover_n(params)


_CELLS = [(x, y) for y in (15.0, 5.0) for x in (5.0, 15.0, 25.0, 35.0)]  # centres of a 4 x 2 raster of 10 m pixels
_CLASSES = np.array([[1, 1, 2, 2], [1, 1, 2, 2]], dtype="u1")
_CLASS_N, _BASE = {1: 0.02, 2: 0.05}, 0.035
_RIGHT = [0.02, 0.02, 0.05, 0.05] * 2


def _compare(prepare_script, found, classes=_CLASSES, class_n=_CLASS_N, base=_BASE, cells=_CELLS):
    return prepare_script.compare_landcover_n(
        np.asarray(cells, dtype="f8").reshape(-1, 2),
        found,
        classes,
        class_n,
        base,
        x_min=0.0,
        y_max=20.0,
        cell_size=10.0,
    )


def test_every_cell_carrying_its_pixels_class_n_passes(prepare_script):
    result = _compare(prepare_script, _RIGHT)
    assert result["passed"], result
    assert (result["cells_total"], result["cells_checked"], result["mismatches"]) == (8, 8, 0)
    assert (result["classes_seen"], result["classes_in_layer"], result["cells_discriminating"]) == (2, 2, 8)


def test_two_classes_swapped_in_space_fail_though_the_set_of_distinct_values_is_the_same(prepare_script):
    result = _compare(prepare_script, [0.05, 0.05, 0.02, 0.02] * 2)
    assert not result["passed"] and result["mismatches"] == 8
    assert result["first_mismatches"][0] == {"cell": 0, "class": 1, "expected_n": 0.02, "found_n": 0.05}


def test_one_uniform_n_in_the_geometry_fails(prepare_script):
    result = _compare(prepare_script, [0.035] * 8)
    assert not result["passed"] and "mismatches != 0" in result["failed_conditions"]


def test_one_unchecked_cell_fails(prepare_script):
    found = list(_RIGHT)
    found[0] = float("nan")
    result = _compare(prepare_script, found)
    assert (result["cells_total"], result["cells_checked"]) == (8, 7)
    assert not result["passed"] and "cells_checked != cells_total" in result["failed_conditions"]


def test_zero_cells_fail_as_0_of_0(prepare_script):
    result = _compare(prepare_script, [], cells=[])
    assert (result["cells_total"], result["cells_checked"], result["mismatches"]) == (0, 0, 0)
    assert not result["passed"]


def test_a_layer_of_one_class_fails_even_when_every_cell_carries_its_n(prepare_script):
    result = _compare(prepare_script, [0.02] * 8, classes=np.ones((2, 4), dtype="u1"))
    assert result["mismatches"] == 0 and result["cells_discriminating"] == 8
    assert (result["classes_seen"], result["classes_in_layer"]) == (1, 1)
    assert not result["passed"]


def test_class_values_equal_to_the_base_n_fail_with_no_discriminating_cell(prepare_script):
    result = _compare(prepare_script, [_BASE] * 8, class_n={1: _BASE, 2: _BASE})
    assert result["mismatches"] == 0 and result["cells_discriminating"] == 0 and not result["passed"]


def test_a_class_of_the_layer_absent_from_every_checked_cell_fails(prepare_script):
    found = [0.02, 0.02, float("nan"), float("nan")] * 2
    result = _compare(prepare_script, found)
    assert (result["classes_seen"], result["classes_in_layer"]) == (1, 2)
    assert not result["passed"]


def test_cells_off_the_layer_or_at_class_0_must_carry_the_base_n(prepare_script):
    classes = np.array([[1, 1, 2, 0], [1, 1, 2, 0]], dtype="u1")
    cells = [*_CELLS, (100.0, 100.0)]
    right = [0.02, 0.02, 0.05, _BASE] * 2 + [_BASE]
    assert _compare(prepare_script, right, classes=classes, cells=cells)["passed"]
    wrong = [*right[:-1], 0.02]
    assert _compare(prepare_script, wrong, classes=classes, cells=cells)["mismatches"] == 1


def _write_geometry_case(tmp_path, found, cell_count=8):
    with rasterio.open(
        tmp_path / "LandCover.tif", "w", driver="GTiff", height=2, width=4, count=1, dtype="uint8",
        transform=from_origin(0.0, 20.0, 10.0, 10.0),
    ) as dst:  # fmt: skip
        dst.write(_CLASSES, 1)
    (tmp_path / "land_cover_classes.json").write_text(
        json.dumps({"classes": [{"id": i, "name": str(i), "mannings_n": n} for i, n in _CLASS_N.items()]})
    )
    (tmp_path / "proj.prj").write_text("")
    with h5py.File(tmp_path / "proj.g01.hdf", "w") as hdf:
        area = hdf.create_group("Geometry/2D Flow Areas/Perimeter 1")
        # Cell Count real cells, then 2 virtual perimeter rows (a non-class n) that must not be read
        area.create_dataset("Cells Center Coordinate", data=np.array([*_CELLS, (900.0, 900.0), (901.0, 901.0)]))
        area.create_dataset("Cells Center Manning's n", data=np.array([*found, 9.0, 9.0], dtype="f4"))
        hdf["Geometry/2D Flow Areas"].create_dataset(
            "Attributes", data=np.array([(b"Perimeter 1", cell_count)], dtype=[("Name", "S16"), ("Cell Count", "i4")])
        )
    return {
        "stage": "event_prepare",
        "project_dir": str(tmp_path),
        "geometry": "01",
        "landcover_hdf": "unused",
        "landcover_raster": str(tmp_path / "LandCover.tif"),
        "landcover_classes": str(tmp_path / "land_cover_classes.json"),
        "landcover_base_n": _BASE,
        "shared_build": "abc123",
    }


def test_the_step_reads_the_real_cells_of_the_geometry_hdf_and_records_its_phase(prepare_script, tmp_path):
    detail = prepare_script._check_landcover_n(_write_geometry_case(tmp_path, _RIGHT))
    assert detail["passed"] and detail["phase"] == "event" and detail["shared_build"] == "abc123"
    assert detail["cells_total"] == 8


def test_a_failed_check_raises_in_the_event_phase_and_in_the_shared_phase(prepare_script, tmp_path):
    params = _write_geometry_case(tmp_path, [_BASE] * 8)
    with pytest.raises(RuntimeError, match="event phase"):
        prepare_script._check_landcover_n(params)
    with pytest.raises(RuntimeError, match="shared phase"):
        prepare_script._check_landcover_n({**params, "stage": "shared_build"})


def test_an_n_array_shorter_than_the_cell_count_fails(prepare_script, tmp_path):
    params = _write_geometry_case(tmp_path, _RIGHT, cell_count=12)
    with pytest.raises(RuntimeError, match="fewer n or center rows"):
        prepare_script._check_landcover_n(params)


def test_the_step_order_places_the_check_after_complete_geometry_and_after_preprocess_plan(prepare_script):
    shared = prepare_script.SHARED_STEPS
    assert shared[-3:] == ("associate_landcover", "complete_geometry", "check_landcover_n")
    assert prepare_script.EVENT_STEPS == ("preprocess_plan", "check_equation_sets", "check_landcover_n")
