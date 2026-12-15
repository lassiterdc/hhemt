"""The seam conformance suite: the ADR-2 contract over every registered adapter.

TO-3 requires one suite run against the three adapters and one test double that wraps no
compiled executable, so ASR-6 is exercised and not asserted. The suite has two halves:

* **Every registered key** (``test_declare_*`` .. ``test_the_*``): the declarative contract.
  ``declare`` names the registered key, all six acts are implemented, every consolidated
  group a descriptor declares sits under that adapter's tree family, and the three existing
  keys carry DR-4's values (label, coupled derivation, consolidated groups, translated
  sections, launch forms). This half runs against whatever is registered: the three real
  adapters and the double.
* **The double only** (``test_the_six_acts_*`` ..): the lifecycle contract. The six acts
  run in order over a temporary directory and the launch stages start the session's
  Python on a script under ``tests/``, which proves the seam presumes no compiled
  executable. The three real adapters drive the same acts through the solver-bearing
  tiers (the command check and the golden tier), which compile a solver.

AC-1.1 is the suite passing here, against the double.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from hhemt.adapters import base, registry
from hhemt.swmm_runnable import SECTION_ROLE_TABLE
from tests.adapter_double import double_adapter

DOUBLE = double_adapter.DOUBLE_KEY

#: Read once at collection. A registry key registered later in the session is not this
#: module's business: it would make the suite's parametrisation depend on file order.
REGISTERED_KEYS = registry.keys()


#: The registry state at THIS module's import, captured before any of its tests run (F9).
#: The double registers when ``tests.adapter_double.double_adapter`` is imported, which other
#: modules do for themselves; restoring to this state therefore keeps the double registered for
#: them, and undoes only what this module's own tests add.
_REGISTRY_AT_IMPORT = {
    "adapters": dict(registry._ADAPTERS),
    "descriptors": dict(registry._DESCRIPTORS),
    "order": list(registry._REGISTRATION_ORDER),
}


@pytest.fixture(scope="module", autouse=True)
def _leave_the_registry_as_this_module_found_it():
    """Restore the registry to the state it held when this module began (F7 and F9, G18).

    F7 was a leak: a key registered during this module stayed registered and changed a per-model
    table a later suite compares against a literal. F9 is the opposite defect: removing a key that
    was ALREADY registered when this module began breaks the landed suites that import the double
    once and then rely on it. Restoring to ``_REGISTRY_AT_IMPORT`` does both -- a key this module
    adds is undone, and a key registered before it (the double, at import of
    ``tests.adapter_double``) is left exactly as it was.

    F7's table half is repaired in ``utils._summary_model_tiers``: a tier is a family a member
    tree can hold, so an adapter that declared no family is no tier and no longer enters the
    table, whatever is registered.
    """
    yield
    registry._ADAPTERS.clear()
    registry._ADAPTERS.update(_REGISTRY_AT_IMPORT["adapters"])
    registry._DESCRIPTORS.clear()
    registry._DESCRIPTORS.update(_REGISTRY_AT_IMPORT["descriptors"])
    registry._REGISTRATION_ORDER[:] = _REGISTRY_AT_IMPORT["order"]


def _double_case(tmp_path: Path) -> tuple[double_adapter.DoubleScenario, double_adapter.DoubleRun]:
    scenario = double_adapter.DoubleScenario(root=tmp_path / "case")
    return scenario, double_adapter.DoubleRun(scenario=scenario)


def _launch(stage: base.LaunchStage) -> subprocess.CompletedProcess[str]:
    """Start the stage's command the way the core does: one program, the act's env."""
    return subprocess.run(
        [stage.executable, *stage.arguments],
        env={**os.environ, **stage.environment},
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )


# ---------------------------------------------------------------------------------------
# Every registered key: the declarative contract
# ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("key", REGISTERED_KEYS)
def test_declare_returns_the_descriptor_of_its_registered_key(key):
    declared = registry.get(key).declare()
    assert isinstance(declared, base.Descriptor)
    assert declared.key == key
    assert registry.descriptor(key) == declared


@pytest.mark.parametrize("key", REGISTERED_KEYS)
def test_every_act_of_the_seam_is_implemented(key):
    adapter = registry.get(key)
    for act in base.ADAPTER_ACTS:
        assert callable(getattr(adapter, act, None)), f"{key!r} implements no {act!r} act"


@pytest.mark.parametrize("key", REGISTERED_KEYS)
def test_consolidated_groups_live_under_the_adapters_tree_family(key):
    declared = registry.descriptor(key)
    family = registry.family_for(key)
    for renderer_kind, group in declared.consolidated_groups.items():
        assert group.startswith(f"/{family}/"), (
            f"{key!r} writes renderer kind {renderer_kind!r} outside its family {family!r}: {group!r}"
        )


# ---------------------------------------------------------------------------------------
# The three existing keys: DR-4's values
# ---------------------------------------------------------------------------------------

THREE_KEYS = ("triton", "tritonswmm", "swmm")


def test_the_coupled_derivation_is_exactly_tritonswmm():
    """ADR-2: coupled means both the SWMM network and the 2D surface products are accepted."""
    assert [key for key in THREE_KEYS if registry.descriptor(key).is_coupled] == ["tritonswmm"]


def test_the_three_labels_and_tree_families_are_the_ones_the_reports_show():
    assert {key: registry.descriptor(key).label for key in THREE_KEYS} == {
        "triton": "TRITON",
        "tritonswmm": "TRITON-SWMM",
        "swmm": "SWMM",
    }
    assert {key: registry.family_for(key) for key in THREE_KEYS} == {
        "triton": "triton_only",
        "tritonswmm": "tritonswmm",
        "swmm": "swmm_only",
    }


def test_the_consolidated_groups_are_the_matrix_the_renderers_read():
    """DR-4: the matrix ``report_renderers/_model_arms.py`` carried, declared per adapter."""
    assert {key: dict(registry.descriptor(key).consolidated_groups) for key in THREE_KEYS} == {
        "triton": {"peak_flood_depth": "/triton_only/surface/summary"},
        "tritonswmm": {
            "peak_flood_depth": "/tritonswmm/surface/summary",
            "conduit_flow": "/tritonswmm/swmm_link/summary",
        },
        "swmm": {"conduit_flow": "/swmm_only/swmm_link/summary"},
    }


def test_each_adapter_declares_every_section_of_the_swmm_roles_it_reads():
    """DR-8: a role an adapter reads is declared whole; a role it does not read is absent."""
    for key in THREE_KEYS:
        declared = registry.descriptor(key)
        for role, sections in declared.translated_swmm_sections.items():
            carried = {name for name, cells in SECTION_ROLE_TABLE.items() if not cells[role].startswith("D")}
            assert sections == carried, f"{key} under-declares the {role} role"
    assert dict(registry.descriptor("triton").translated_swmm_sections) == {}
    assert set(registry.descriptor("tritonswmm").translated_swmm_sections) == {"hydraulics"}
    assert set(registry.descriptor("swmm").translated_swmm_sections) == {"full"}


def test_the_standalone_drainage_adapter_accepts_the_serial_form_only():
    """DR-5: SWMM is CPU-only and its command is never srun- or mpirun-wrapped."""
    assert registry.descriptor("swmm").launch_capabilities.parallel_forms == {"serial"}
    for key in ("triton", "tritonswmm"):
        assert registry.descriptor(key).launch_capabilities.parallel_forms == {"serial", "openmp", "mpi", "gpu"}


# ---------------------------------------------------------------------------------------
# The double only: the lifecycle contract
# ---------------------------------------------------------------------------------------


def test_a_serial_only_adapter_declares_no_gpu_guard_record(tmp_path):
    """DR-5: an adapter that declares only serial gets no guard, so its description says so."""
    adapter = registry.get(DOUBLE)
    _scenario, run = _double_case(tmp_path)
    stages = adapter.compose_launch(run, pickup_where_leftoff=False)
    assert base.ParallelForm.SERIAL in registry.descriptor(DOUBLE).launch_capabilities.parallel_forms
    assert base.ParallelForm.GPU not in registry.descriptor(DOUBLE).launch_capabilities.parallel_forms
    assert all(stage.gpu_guard_record_key is None for stage in stages)
    assert all(stage.sim_start_reporting_tstep == 0 for stage in stages)


def test_the_double_declares_a_strict_subset_of_the_hydrology_sections():
    """DR-8's fixture: the double under-declares, which is what lets the refusal be exercised."""
    declared = registry.descriptor(DOUBLE)
    needs = declared.translated_sections("hydrology")
    assert needs
    # A section the role model carries is one the table does not drop for that role; the
    # first character of every cell is its code (K keep, D drop, R rewrite, F filter, C convert).
    carried = {name for name, cells in SECTION_ROLE_TABLE.items() if not cells["hydrology"].startswith("D")}
    assert needs < carried


def test_the_six_acts_drive_a_solver_free_run_end_to_end(tmp_path):
    adapter = registry.get(DOUBLE)
    scenario, run = _double_case(tmp_path)

    adapter.provision(object())  # no build lifecycle, and no error either
    adapter.build_inputs(scenario)
    assert scenario.inputs_file.exists()

    stages = base.validate_stage_chain(adapter.compose_launch(run, pickup_where_leftoff=False))
    assert [stage.name for stage in stages] == ["prepare", "solve"]
    assert [stage.image for stage in stages] == [None, double_adapter.SOLVE_IMAGE]
    for stage in stages:
        assert stage.executable == sys.executable
        assert Path(stage.arguments[0]) == double_adapter.LAUNCH_SCRIPT
        assert Path(stage.arguments[0]).parent == Path(double_adapter.__file__).parent
    # The act started nothing: the run's output directory does not exist until the suite
    # starts the processes the stages name, which is the whole point of ADR-2's split.
    assert not scenario.output_dir.exists()
    assert [adapter.judge_completion(run, i) for i in range(len(stages))] == [base.CompletionVerdict.INCOMPLETE] * 2

    for stage in stages:
        completed = _launch(stage)
        assert completed.returncode == 0, completed.stderr

    assert [adapter.judge_completion(run, i) for i in range(len(stages))] == [base.CompletionVerdict.COMPLETE] * 2

    adapter.consolidate(scenario)
    group = double_adapter.CONSOLIDATED_GROUPS["peak_flood_depth"]
    written = scenario.root / "consolidated" / (group.lstrip("/") + ".nc")
    assert written.exists()
    with xr.open_dataset(written) as consolidated:
        np.testing.assert_allclose(consolidated["max_flood_depth"].values, np.loadtxt(scenario.depth_file))
        assert consolidated.attrs["tree_family"] == registry.family_for(DOUBLE)


def test_judge_completion_reads_the_files_and_never_trusts_the_marker(tmp_path):
    """The marker is present in the first two arms, and each stage's verdict still tracks its outputs."""
    adapter = registry.get(DOUBLE)
    scenario, run = _double_case(tmp_path)
    adapter.build_inputs(scenario)
    for stage in adapter.compose_launch(run, pickup_where_leftoff=False):
        completed = _launch(stage)
        assert completed.returncode == 0, completed.stderr
    assert adapter.judge_completion(run, 1) is base.CompletionVerdict.COMPLETE

    scenario.depth_file.unlink()
    assert adapter.judge_completion(run, 1) is base.CompletionVerdict.FAILED

    scenario.done_marker.unlink()
    assert adapter.judge_completion(run, 1) is base.CompletionVerdict.INCOMPLETE


def test_judge_completion_judges_each_stage_by_its_own_files(tmp_path):
    """Stage 0 reads its prepared marker; stage 1's verdict does not move with it, and neither reads an exit code."""
    adapter = registry.get(DOUBLE)
    scenario, run = _double_case(tmp_path)
    adapter.build_inputs(scenario)
    prepare, solve = adapter.compose_launch(run, pickup_where_leftoff=False)
    assert _launch(prepare).returncode == 0
    assert adapter.judge_completion(run, 0) is base.CompletionVerdict.COMPLETE
    assert adapter.judge_completion(run, 1) is base.CompletionVerdict.INCOMPLETE

    scenario.prepared_marker.write_text("")
    assert adapter.judge_completion(run, 0) is base.CompletionVerdict.FAILED

    scenario.prepared_marker.unlink()
    assert adapter.judge_completion(run, 0) is base.CompletionVerdict.INCOMPLETE
    assert _launch(solve).returncode == 0
    assert adapter.judge_completion(run, 1) is base.CompletionVerdict.COMPLETE
    assert adapter.judge_completion(run, 0) is base.CompletionVerdict.INCOMPLETE


def test_the_double_declares_every_new_descriptor_path():
    """DR-12: a keyed and an unkeyed supplementary element kind, and a runoff_sources mapping accepting rain_on_grid."""
    declared = registry.descriptor(DOUBLE)
    (supplementary,) = declared.supplementary_inputs
    kinds = {kind.name: kind for kind in supplementary.element_kinds}
    assert kinds["node"].swmm_section == "JUNCTIONS"
    assert kinds["boundary"].swmm_section is None
    assert "rain_on_grid" in declared.runoff_sources


def test_an_adapter_answers_every_read_the_core_makes_of_it():
    """A class satisfying the protocol answers every per-scenario read and resume act.

    The core asks an adapter for its per-scenario output directory and its checkpoint
    directory, the runner asks the three resume questions (complete the cfgs, retrieve the
    resume cfg, prune above a step), and the descriptor carries the container name, the
    checkpoint flag and the output-directory name. A class that omits one of them crashes the
    launch, the completion read or the runner's checkpoint branch, so every registered adapter
    -- the double included -- is asked here, which is what makes the seam readable as a seam.
    """
    reads = (
        "output_dir",
        "hotstart_cfg_dir",
        "complete_hotstart_cfgs",
        "retrieve_hotstart_cfg",
        "prune_hotstart_cfgs_above_step",
    )
    for key in (*registry.keys(), DOUBLE):
        adapter = registry.get(key)
        missing = [name for name in reads if not callable(getattr(adapter, name, None))]
        assert not missing, f"{key} answers no {missing}"
        declared = adapter.declare()
        assert isinstance(declared.writes_checkpoints, bool), key
        assert isinstance(declared.in_sif_executable, str), key
        assert isinstance(declared.compile_refusal, str), key
        if declared.writes_checkpoints:
            assert declared.output_dir and declared.hotstart_cfg_dir, (
                f"{key} writes checkpoints but names no checkpoint directory"
            )


@pytest.mark.parametrize("key", REGISTERED_KEYS)
def test_g28_evidence_declarations_are_complete(key):
    """Every adapter, including the double, answers the former core's solver questions."""
    declared = registry.descriptor(key)
    assert callable(declared.resource_reader), key
    performance = (
        declared.performance_summary_path,
        declared.performance_summary_reader,
        declared.performance_summary_mode,
    )
    assert all(value is None for value in performance) or all(isinstance(value, str) and value for value in performance)
    if declared.compilation_success_attr is not None:
        assert declared.compilation_label
        assert declared.software_source
    if declared.raw_binary_attr is not None:
        assert declared.raw_binary_name
    assert isinstance(declared.defect_triggers, frozenset)
    assert declared.resume_schedule_evidence in (None, "coupled_stamp", "count")
    if declared.coupling_diagnostics_group is not None:
        assert declared.coupling_diagnostics_group.startswith(registry.family_for(key) + "/")


@pytest.mark.parametrize(
    "key,path,reader,mode,compile_attr,gpu_path,source,schedule",
    [
        (
            "triton",
            "output_triton_only_performance_summary",
            "TRITON_only_performance_summary",
            "triton_only_performance",
            "compilation_triton_only_successful",
            "TRITON_build_dir_gpu",
            "triton",
            "count",
        ),
        (
            "tritonswmm",
            "output_tritonswmm_performance_summary",
            "TRITONSWMM_performance_summary",
            "tritonswmm_performance",
            "compilation_successful",
            "compilation_logfile_gpu",
            "triton",
            "coupled_stamp",
        ),
        ("swmm", None, None, None, "compilation_swmm_successful", None, "swmm", None),
        (DOUBLE, None, None, None, None, None, None, None),
    ],
)
def test_g28_declarations_preserve_the_existing_readers(
    key, path, reader, mode, compile_attr, gpu_path, source, schedule
):
    declared = registry.descriptor(key)
    assert (
        declared.performance_summary_path,
        declared.performance_summary_reader,
        declared.performance_summary_mode,
        declared.compilation_success_attr,
        declared.gpu_compile_path_attr,
        declared.software_source,
        declared.resume_schedule_evidence,
    ) == (path, reader, mode, compile_attr, gpu_path, source, schedule)


def test_double_resource_declaration_needs_no_solver_or_report():
    declared = registry.descriptor(DOUBLE)
    reader = declared.resource_reader
    assert reader is not None
    row = reader(None, None, 0, DOUBLE)
    assert row["backend_used"] == "python"
    assert row["n_gpus"] == 0
    assert row["actual_gpu"] is None


def test_partial_performance_declaration_is_refused():
    with pytest.raises(ValueError, match="performance_summary_reader"):
        base.Descriptor(
            key="partial",
            label="Partial",
            launch_capabilities=base.LaunchCapabilities(frozenset({"serial"})),
            performance_summary_path="summary",
        )


@pytest.mark.parametrize("key", ("triton", "tritonswmm"))
@pytest.mark.parametrize("binding", (None, {"distinct_devices": 2, "verdict": "pass"}))
def test_surface_resource_reader_uses_its_declared_log_and_gpu_artifact(tmp_path, monkeypatch, key, binding):
    """The two adapters read distinct files but share interpretation, with no executable."""
    from types import SimpleNamespace

    from hhemt import gpu_bind_guard, utils

    declared = registry.descriptor(key)
    output = tmp_path / declared.output_dir
    observed_paths = []
    parsed = {
        "nTasks": 2,
        "omp_threads_per_task": 3,
        "gpus_per_task": 0,
        "total_gpus": 0,
        "gpu_backend": "none",
        "build_type": "Release",
        "cpu": "measured CPU",
        "gpu": None,
    }

    def parse(path):
        observed_paths.append(path)
        return parsed

    monkeypatch.setattr(utils, "parse_triton_log_file", parse)
    monkeypatch.setattr(gpu_bind_guard, "read_gpu_bind_artifact", lambda folder, model: binding)
    cfg = SimpleNamespace(run_mode="serial", n_mpi_procs=2, n_omp_threads=3, n_gpus=0, n_nodes=1)
    scenario = SimpleNamespace(
        scen_paths=SimpleNamespace(sim_folder=tmp_path, **{declared.output_dir: output}),
        log=SimpleNamespace(triton_backend_used=SimpleNamespace(get=lambda: "cpu")),
    )
    reader = declared.resource_reader
    assert reader is not None
    row = reader(SimpleNamespace(cfg_analysis=cfg), scenario, 0, key)
    assert observed_paths == [output / "log.out"]
    assert (row["n_mpi_procs"], row["n_omp_threads"], row["n_nodes"]) == (2, 3, 1)
    assert row["actual_nTasks"] == 2
    assert row["actual_omp_threads"] == 3
    assert row["actual_cpu"] == "measured CPU"
    assert row["actual_distinct_gpus"] == (None if binding is None else 2)
    assert row["gpu_binding_verdict"] == (None if binding is None else "pass")


def test_standalone_resource_reader_keeps_cpu_only_expectations(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from hhemt import swmm_output_parser

    report = tmp_path / "full.rpt"
    paths = []

    def parse(path):
        paths.append(path)
        return {"actual_omp_threads": 4}

    monkeypatch.setattr(swmm_output_parser, "retrieve_swmm_performance_stats_from_rpt", parse)
    cfg = SimpleNamespace(n_omp_threads=4, run_mode="gpu", n_gpus=8, n_nodes=2, n_mpi_procs=8)
    scenario = SimpleNamespace(scen_paths=SimpleNamespace(swmm_full_rpt_file=report))
    reader = registry.descriptor("swmm").resource_reader
    assert reader is not None
    row = reader(SimpleNamespace(cfg_analysis=cfg), scenario, 0, "swmm")
    assert paths == [report]
    assert (row["run_mode"], row["n_mpi_procs"], row["n_gpus"], row["n_nodes"]) == ("openmp", 1, 0, 1)
    assert row["actual_omp_threads"] == 4
    assert row["actual_cpu"] is None and row["actual_gpu"] is None


# ---------------------------------------------------------------------------------------
# hecras2d, with its solve stage replaced by the committed 7.0.2 plan HDF (DR-16)
# ---------------------------------------------------------------------------------------

HECRAS_PLAN_HDF = Path(__file__).parent / "fixtures" / "hecras" / "hecras_7_0_2_event_C.p01.hdf"


def _hecras_scenario(tmp_path: Path, dem_offset: np.ndarray | None = None):
    """A scenario whose run directory holds the fixture as the solved plan, and a prepared DEM on its 20 x 20 grid.

    The DEM is the plan's own ground height plus ``dem_offset`` (zero by default), laid out as the solver's cells are:
    row-major from the north-west cell.
    """
    import shutil
    from types import SimpleNamespace

    from hhemt.adapters import _hecras_results

    sim = tmp_path / "sim"
    folder = sim / "out_hecras2d"
    folder.mkdir(parents=True)
    shutil.copy(HECRAS_PLAN_HDF, folder / "proj.p01.tmp.hdf")
    ground = _hecras_results.read_plan_hdf(HECRAS_PLAN_HDF)["ground_elevation"].values.astype("float64")
    dem = ground + (0.0 if dem_offset is None else dem_offset)
    asc = tmp_path / "dem.asc"
    rows = "\n".join(" ".join(f"{v:.6f}" for v in row) for row in dem.reshape(20, 20))
    asc.write_text(
        f"ncols 20\nnrows 20\nxllcorner 500000\nyllcorner 4100000\ncellsize 10\nNODATA_value -9999\n{rows}\n"
    )
    return SimpleNamespace(
        _system=SimpleNamespace(sys_paths=SimpleNamespace(dem_processed=asc)),
        _analysis=SimpleNamespace(cfg_analysis=SimpleNamespace(flood_velocity_min_depth_m=0.001, n_omp_threads=4)),
        scen_paths=SimpleNamespace(sim_folder=sim),
    )


def test_hecras2d_answers_the_checkpoint_reads_as_a_solver_with_no_hotstart(tmp_path):
    """HEC-RAS 7.0.2 has no hotstart: every resume question is answered 'none', and the descriptor says so."""
    adapter = registry.get("hecras2d")
    declared = adapter.declare()
    run = _hecras_scenario(tmp_path)
    assert declared.writes_checkpoints is False and declared.hotstart_cfg_dir is None
    assert adapter.hotstart_cfg_dir(run) is None
    assert adapter.complete_hotstart_cfgs(run) == []
    assert adapter.retrieve_hotstart_cfg(run) is None
    assert adapter.prune_hotstart_cfgs_above_step(run, target_step=0) == 0


def test_hecras2d_resource_reader_reports_the_requested_threads_and_only_what_the_plan_shows(tmp_path):
    scenario = _hecras_scenario(tmp_path)
    analysis = scenario._analysis
    reader = registry.descriptor("hecras2d").resource_reader
    assert reader is not None
    row = reader(analysis, scenario, 0, "hecras2d")
    assert (row["run_mode"], row["n_omp_threads"], row["n_gpus"], row["n_mpi_procs"]) == ("openmp", 4, 0, 1)
    assert "7.0.2" in row["actual_build_type"]
    # nothing in a plan HDF records the threads the solver used, so none is claimed
    assert row["actual_omp_threads"] is None and row["actual_gpus"] is None


def test_hecras2d_consolidates_the_plan_into_a_native_mesh_store_with_its_terrain_residual(tmp_path):
    """The act reads the plan, samples the prepared DEM at the cell centres, and records where the grounds differ."""
    from hhemt import regrid

    offset = np.zeros(400)
    offset[137] = 0.25
    scenario = _hecras_scenario(tmp_path, dem_offset=offset)
    registry.get("hecras2d").consolidate(scenario)
    ds = xr.open_zarr(scenario.scen_paths.sim_folder / "processed" / "hecras2d_mesh_summary.zarr").load()
    regrid.check_mesh_store(ds, "hecras2d/mesh/summary")
    assert ds.sizes["mesh_face"] == 400 and ds.sizes["mesh_node"] == 441
    # a centre sample 0.25 m off is within the 3 x 3 pixel block the plan's cell minimum can come from: no residual
    assert float(ds["max_abs_water_surface_residual"]) == pytest.approx(0.0, abs=1e-5)
    assert float(np.abs(ds["terrain_elevation"] - ds["ground_elevation"]).argmax("mesh_face")) == 137
    assert "prepared DEM" in ds["terrain_elevation"].attrs["terrain_source"]


def test_hecras2d_records_a_residual_where_the_plan_ground_lies_outside_the_prepared_dem_block(tmp_path):
    scenario = _hecras_scenario(tmp_path, dem_offset=np.full(400, 100.0))
    registry.get("hecras2d").consolidate(scenario)
    ds = xr.open_zarr(scenario.scen_paths.sim_folder / "processed" / "hecras2d_mesh_summary.zarr").load()
    # every block's lowest pixel is at least the plan's lowest ground in it plus 100; the plan ground sits below it
    assert float(ds["max_abs_water_surface_residual"]) >= 100.0 - float(
        ds["ground_elevation"].max() - ds["ground_elevation"].min()
    )


def test_hecras2d_consolidate_refuses_a_run_with_no_solved_plan(tmp_path):
    from hhemt.exceptions import ProcessingError

    scenario = _hecras_scenario(tmp_path)
    (scenario.scen_paths.sim_folder / "out_hecras2d" / "proj.p01.tmp.hdf").unlink()
    with pytest.raises(ProcessingError, match="no results"):
        registry.get("hecras2d").consolidate(scenario)


# ---------------------------------------------------------------------------------------
# hecras2dpipe: the route of the measurement record, the post-preparation type checks, the solve-replaced contract
# ---------------------------------------------------------------------------------------

PIPE_KEY = "hecras2dpipe"
PIPE_RECORD = Path(__file__).parent / "fixtures" / "hecras" / "pipe_measurement_record.json"
PIPE_PLAN_HDF = Path(__file__).parent / "fixtures" / "hecras" / "hecras_7_0_2_davis_pipe.p01.hdf"


def _pipe_run(tmp_path: Path, images: dict | None = None):
    from types import SimpleNamespace

    def entry(sha):
        return SimpleNamespace(sha256=sha, engine_dir=None)

    images = {PIPE_KEY: {"prepare": entry("a" * 64), "solve": entry("b" * 64)}} if images is None else images
    sim = tmp_path / "sim"
    log = tmp_path / "log_hecras2dpipe.log"
    return SimpleNamespace(
        _scenario=SimpleNamespace(scen_paths=SimpleNamespace(sim_folder=sim)),
        _analysis=SimpleNamespace(
            _system=SimpleNamespace(cfg_system=SimpleNamespace(solver_images=images)),
            cfg_analysis=SimpleNamespace(n_omp_threads=2),
        ),
        _analysis_level_model_logfile=lambda key: log,
    )


def test_hecras2dpipe_ships_the_route_the_measurement_record_names():
    """The package reads no test file, so the module's route is a copy of the record's, and this pins the two."""
    import json

    from hhemt.adapters import hecras2dpipe

    record = json.loads(PIPE_RECORD.read_text())
    assert hecras2dpipe.SOLVE_ROUTE == record["route"]
    assert PIPE_PLAN_HDF.is_file() == (record["route"] != "none")


def test_hecras2dpipe_is_a_coupled_opt_in_key_that_resolves_on_the_recorded_route():
    declared = registry.get(PIPE_KEY).declare()
    assert PIPE_KEY not in registry.DEFAULT_ADAPTER_KEYS
    assert registry.ADAPTER_SINKS[PIPE_KEY] == ("hhemt.run_simulation:run_image_stage",)
    assert declared.is_coupled
    assert declared.consolidated_groups == {
        "conduit_flow": "/hecras2dpipe/swmm_link/summary",
        "native_mesh_summary": "/hecras2dpipe/mesh/summary",
    }
    assert [item.name for item in declared.supplementary_inputs] == ["pipe_network"]
    assert declared.output_dir == "out_hecras2dpipe" != registry.descriptor("hecras2d").output_dir


def test_a_route_none_refuses_resolution_and_every_act_naming_the_solve_stage(tmp_path):
    from hhemt.adapters.hecras2dpipe import Hecras2dPipeAdapter
    from hhemt.adapters.license import license_refusals
    from hhemt.exceptions import ConfigurationError

    adapter = Hecras2dPipeAdapter("none")
    assert any("solve stage" in text for text in license_refusals(adapter.declare()))
    assert not license_refusals(Hecras2dPipeAdapter("native").declare())
    assert not license_refusals(Hecras2dPipeAdapter("wine").declare())
    with pytest.raises(ConfigurationError, match="solve stage"):
        adapter.provision(object())
    with pytest.raises(ConfigurationError, match="solve stage"):
        adapter.build_inputs(object())
    with pytest.raises(ConfigurationError, match="solve stage"):
        adapter.compose_launch(_pipe_run(tmp_path), pickup_where_leftoff=False)


def test_the_wine_route_solves_with_rasexe_in_the_wine_image_and_reads_the_plan_results_file(tmp_path):
    from hhemt.adapters.hecras2dpipe import Hecras2dPipeAdapter

    run = _pipe_run(tmp_path)
    native = Hecras2dPipeAdapter("native").compose_launch(run, pickup_where_leftoff=False)
    wine = Hecras2dPipeAdapter("wine").compose_launch(run, pickup_where_leftoff=False)
    assert [stage.name for stage in wine] == ["prepare", "solve"] and wine[0] == native[0]
    assert "RasUnsteady" in native[1].arguments[1]
    assert "hecras_compute.json" in wine[1].arguments[1] and "RasUnsteady" not in wine[1].arguments[1]
    assert wine[1].image == "b" * 64
    folder = tmp_path / "sim" / "out_hecras2dpipe"
    assert Hecras2dPipeAdapter("native").results_hdf(folder).name == "proj.p01.tmp.hdf"
    assert Hecras2dPipeAdapter("wine").results_hdf(folder).name == "proj.p01.hdf"


@pytest.mark.skipif(not PIPE_PLAN_HDF.is_file(), reason="route none keeps no plan HDF fixture")
def test_hecras2dpipe_judges_its_solve_stage_by_the_solved_plan_and_the_finish_line(tmp_path):
    """The solve stage replaced by the recorded plan HDF: the judge reads the file and the log, never an exit code."""
    import shutil

    from hhemt.adapters import _hecras_family as family

    run = _pipe_run(tmp_path)
    folder = tmp_path / "sim" / "out_hecras2dpipe"
    folder.mkdir(parents=True)
    adapter = registry.get(PIPE_KEY)
    log = run._analysis_level_model_logfile(PIPE_KEY)
    log.write_text(family.SOLVE_FINISHED_MARKER)
    assert adapter.judge_completion(run, 1) is base.CompletionVerdict.INCOMPLETE
    shutil.copy(PIPE_PLAN_HDF, folder / "proj.p01.tmp.hdf")
    assert adapter.judge_completion(run, 1) is base.CompletionVerdict.COMPLETE
    log.write_text("")
    assert adapter.judge_completion(run, 1) is base.CompletionVerdict.INCOMPLETE


def test_the_shared_build_stamp_gains_the_network_inputs_and_no_other_key_moves():
    import hashlib
    import json
    from types import SimpleNamespace

    from hhemt.adapters import _hecras_family as family
    from hhemt.adapters import _hecras_project as hp

    system = SimpleNamespace(
        cfg_system=SimpleNamespace(system_directory="/s", toggle_use_constant_mannings=True, constant_mannings=0.03)
    )
    mesh, grid = hp.MeshSettings("grid_matched"), hp.PreparedGrid(2, 2, 10.0, 0.0, 20.0)
    unextended = hashlib.sha256(
        json.dumps(
            [
                mesh.mode,
                grid.__dict__,
                family.HECRAS_VERSION,
                "hydrology",
                family.roughness_identity(system.cfg_system),
                hp.preparation_script_sha256(),
            ],
            sort_keys=True,
        ).encode()
    ).hexdigest()
    assert family.shared_build_dir(system, mesh, grid, "hydrology").name == unextended[:16]
    first = family.shared_build_dir(system, mesh, grid, "hydrology", ["SWMM_model:aa"])
    assert first != family.shared_build_dir(system, mesh, grid, "hydrology")
    assert first != family.shared_build_dir(system, mesh, grid, "hydrology", ["SWMM_model:bb"])


def test_the_post_preparation_node_type_rules_each_refuse_naming_the_node_and_its_type():
    from hhemt.adapters import _hecras_family as family

    def refusals(types, **given):
        rules = {"outfall_kinds": {}, "inlet_nodes": [], "storage_nodes": [], "runoff_nodes": []}
        return family.pipe_node_type_refusals(types, **{**rules, **given})

    # An outfall typed Culvert Opening drops a stage series; it accepts a normal depth.
    fixed = refusals({"out": "Culvert Opening"}, outfall_kinds={"out": "fixed"})
    assert len(fixed) == 1 and "'out'" in fixed[0] and "Culvert Opening" in fixed[0]
    assert not refusals({"out": "Culvert Opening"}, outfall_kinds={"out": "normal_depth"})
    assert not refusals({"out": "External"}, outfall_kinds={"out": "fixed"})
    wrong = refusals({"out": "Junction"}, outfall_kinds={"out": "normal_depth"})
    assert len(wrong) == 1 and "'Junction'" in wrong[0]
    # An inlet is valid only at Junction, Start or Closed.
    on_external = refusals({"n1": "External", "n2": "Start"}, inlet_nodes=["n1", "n2"])
    assert len(on_external) == 1 and "'n1'" in on_external[0] and "External" in on_external[0]
    # A translated pond must be a plain Junction.
    pond = refusals({"p": "Closed"}, storage_nodes=["p"])
    assert len(pond) == 1 and "'p'" in pond[0] and "Closed" in pond[0]
    # A flow hydrograph enters only at Start, Closed or Junction.
    runoff = refusals({"a": "External", "b": "Junction", "c": "Closed", "d": "Start"}, runoff_nodes=list("abcd"))
    assert len(runoff) == 1 and "'a'" in runoff[0]


@pytest.mark.skipif(not PIPE_PLAN_HDF.is_file(), reason="route none keeps no plan HDF fixture")
def test_the_node_types_are_read_from_the_pipe_node_table_of_a_geometry_or_plan_hdf():
    import h5py

    from hhemt.adapters import _hecras_family as family

    types = family.read_pipe_node_types(PIPE_PLAN_HDF)
    with h5py.File(PIPE_PLAN_HDF, "r") as hdf:
        names = {bytes(name).decode().strip() for name in hdf["Geometry/Pipe Nodes/Attributes"][:]["Name"]}
    assert types and set(types) == names
    assert all(kind for kind in types.values())


def test_hecras2dpipe_writes_nothing_when_the_analysis_does_not_list_it():
    """The core hands a coupled adapter every scenario a surface adapter runs for, so the act keeps its own gate."""
    from types import SimpleNamespace

    scenario = SimpleNamespace(
        _system=SimpleNamespace(enabled_adapter_keys=("tritonswmm",)), _analysis=SimpleNamespace()
    )
    assert registry.get(PIPE_KEY).build_inputs(scenario) is None


# ---------------------------------------------------------------------------------------
# hecras2dpipe consolidation (DR-7), with the solve replaced by the recorded Davis plan HDF
# ---------------------------------------------------------------------------------------


def _coupled_plan_with_a_2d_area(path: Path) -> None:
    """Graft the 2D area of the recorded plain-2D plan into a copy of the recorded pipe plan, at ``path``.

    The recorded pipe plan holds only the pipe network, while a coupled run's plan holds the 2D area too and its
    consolidation also writes the native-mesh store, so the stand-in plan carries both recorded halves.
    """
    import shutil

    import h5py

    shutil.copy(PIPE_PLAN_HDF, path)
    base = "Results/Unsteady/Output/Output Blocks/Base Output"
    grafts = (
        "Geometry/2D Flow Areas",
        f"{base}/Unsteady Time Series/2D Flow Areas",
        f"{base}/Unsteady Time Series/Time",
        f"{base}/Summary Output/2D Flow Areas",
    )

    def copy_by_value(source, target) -> None:
        # Copied by value: HDF5's own object copy keeps the recorded file's shared datatype messages, which the
        # receiving file does not hold.
        for key, value in source.attrs.items():
            target.attrs[key] = value
        for name, member in source.items():
            if isinstance(member, h5py.Group):
                copy_by_value(member, target.require_group(name))
            else:
                copy = target.create_dataset(name, data=member[()])
                for key, value in member.attrs.items():
                    copy.attrs[key] = value

    with h5py.File(HECRAS_PLAN_HDF, "r") as src, h5py.File(path, "r+") as dst:
        for name in grafts:
            member = src[name]
            if isinstance(member, h5py.Group):
                copy_by_value(member, dst.require_group(name))
            else:
                parent = dst.require_group(name.rsplit("/", 1)[0])
                parent.create_dataset(name.rsplit("/", 1)[1], data=member[()])


def _pipe_plan_dem(plan: Path, path: Path) -> Path:
    """A flat prepared DEM (ASCII grid) covering the 2D area of ``plan``, which the mesh consolidation samples."""
    import h5py

    with h5py.File(plan, "r") as hdf:
        area = next(k for k, v in hdf["Geometry/2D Flow Areas"].items() if isinstance(v, h5py.Group))
        xy = hdf[f"Geometry/2D Flow Areas/{area}/Cells Center Coordinate"][:].astype("float64")
    (x0, y0), (x1, y1) = np.nanmin(xy, axis=0), np.nanmax(xy, axis=0)
    cell = max(x1 - x0, y1 - y0, 1.0) / 20
    ncols, nrows = int((x1 - x0) / cell) + 3, int((y1 - y0) / cell) + 3
    row = " ".join(["20"] * ncols)
    path.write_text(
        f"ncols {ncols}\nnrows {nrows}\nxllcorner {x0 - cell}\nyllcorner {y0 - cell}\ncellsize {cell}\n"
        f"NODATA_value -9999\n" + "\n".join([row] * nrows) + "\n"
    )
    return path


def _pipe_consolidation_scenario(tmp_path: Path, *, enabled: bool = True):
    """A scenario stand-in whose run directory holds the recorded plan HDF as the solved plan and whose log is real."""
    from types import SimpleNamespace

    from hhemt.adapters import hecras2dpipe
    from hhemt.log import TRITONSWMM_model_log
    from hhemt.paths import ScenarioPaths

    sim = tmp_path / "sim"
    folder = sim / "out_hecras2dpipe"
    folder.mkdir(parents=True)
    _coupled_plan_with_a_2d_area(folder / "proj.p01.tmp.hdf")
    declared = hecras2dpipe.scenario_paths(
        sim_folder=sim, processed_output_folder=sim / "processed", out_type="zarr", system=None, enabled=enabled
    )
    assert set(declared.fields) <= set(ScenarioPaths.__dataclass_fields__)
    log = TRITONSWMM_model_log(event_iloc=3, event_idx={}, simulation_folder=sim, logfile=sim / "log_hecras2dpipe.json")
    analysis = SimpleNamespace(
        cfg_analysis=SimpleNamespace(
            target_processed_output_type="zarr", model_dump=dict, flood_velocity_min_depth_m=0.001
        ),
        _dict_of_all_sim_files=lambda event_iloc: {},
    )
    scenario = SimpleNamespace(
        event_iloc=3,
        scen_paths=SimpleNamespace(sim_folder=sim, **declared.fields),
        get_log=lambda key: log,
        latest_sim_date=lambda model_type, astype="dt": "",
        _analysis=analysis,
        _system=SimpleNamespace(
            cfg_system=SimpleNamespace(model_dump=dict),
            sys_paths=SimpleNamespace(dem_processed=_pipe_plan_dem(folder / "proj.p01.tmp.hdf", tmp_path / "dem.asc")),
        ),
    )
    scenario.run = SimpleNamespace(_scenario=scenario)
    return scenario, log


def test_the_pipe_summary_modes_are_rows_of_the_consolidation_tables_with_the_adapters_names():
    from hhemt.adapters import hecras2dpipe
    from hhemt.paths import ScenarioPaths
    from hhemt.processing_analysis import TRITONSWMM_analysis_post_processing as post

    for mode, stem, attr, dim, group in (
        (
            hecras2dpipe.NODE_MODE,
            hecras2dpipe.NODE_SUMMARY_STEM,
            "output_hecras2dpipe_node_summary",
            "node_id",
            "swmm_node",
        ),
        (
            hecras2dpipe.LINK_MODE,
            hecras2dpipe.LINK_SUMMARY_STEM,
            "output_hecras2dpipe_link_summary",
            "link_id",
            "swmm_link",
        ),
    ):
        assert post._MODE_CONFIG[mode] == (attr, dim)
        assert post._MODE_STEM[mode] == stem
        assert post._MODE_TO_TREE_PATH[mode] == f"hecras2dpipe/{group}/summary"
        assert attr in ScenarioPaths.__dataclass_fields__
        assert post._mode_model(mode) == "hecras2dpipe"
    declared_group = registry.descriptor(PIPE_KEY).consolidated_groups["conduit_flow"]
    assert declared_group == "/" + post._MODE_TO_TREE_PATH[hecras2dpipe.LINK_MODE]


def test_the_mode_owner_rule_keeps_every_existing_modes_owner():
    from hhemt.processing_analysis import TRITONSWMM_analysis_post_processing as post

    owners = {mode: post._mode_model(mode) for mode in post._MODE_CONFIG}
    assert owners["swmm_only_link"] == owners["swmm_only_node"] == owners["swmm_only_system"] == "swmm"
    assert owners["tritonswmm_swmm_link"] == owners["tritonswmm_triton"] == "tritonswmm"
    assert owners["triton_only"] == "triton" and owners["triton_loose"] == "tritonloose"


def test_hecras2dpipe_declares_its_summary_paths_and_none_when_it_is_not_listed(tmp_path):
    from hhemt.adapters import hecras2dpipe

    sim = tmp_path / "sim"
    on = hecras2dpipe.scenario_paths(
        sim_folder=sim, processed_output_folder=sim / "processed", out_type="zarr", system=None, enabled=True
    )
    assert on.fields["output_hecras2dpipe_node_summary"] == sim / "processed" / "HECRAS2DPIPE_SWMM_node_summary.zarr"
    assert on.fields["output_hecras2dpipe_link_summary"] == sim / "processed" / "HECRAS2DPIPE_SWMM_link_summary.zarr"
    off = hecras2dpipe.scenario_paths(
        sim_folder=sim, processed_output_folder=sim / "processed", out_type="zarr", system=None, enabled=False
    )
    assert off.fields == {"output_hecras2dpipe_node_summary": None, "output_hecras2dpipe_link_summary": None}


@pytest.mark.skipif(not PIPE_PLAN_HDF.is_file(), reason="route none keeps no plan HDF fixture")
def test_hecras2dpipe_consolidates_the_recorded_plan_into_swmm_named_summaries_and_records_each_write(tmp_path):
    """The solve-replaced contract: the act reads the recorded plan, writes both stores keyed by the geometry's names,
    records each in the key's own log and writes no clearing record."""
    import h5py

    from hhemt.summary_paths import SUMMARY_CLEARING_FIELD

    scenario, log = _pipe_consolidation_scenario(tmp_path)
    registry.get(PIPE_KEY).consolidate(scenario)
    node_path = scenario.scen_paths.output_hecras2dpipe_node_summary
    link_path = scenario.scen_paths.output_hecras2dpipe_link_summary
    nodes = xr.open_zarr(node_path).load()
    links = xr.open_zarr(link_path).load()
    with h5py.File(PIPE_PLAN_HDF, "r") as hdf:
        node_names = {bytes(n).decode().strip() for n in hdf["Geometry/Pipe Nodes/Attributes"][:]["Name"]}
        link_names = {bytes(n).decode().strip() for n in hdf["Geometry/Pipe Conduits/Attributes"][:]["Name"]}
    assert set(nodes["node_id"].values) == node_names and set(links["link_id"].values) == link_names
    assert nodes["event_iloc"].values.tolist() == [3] and links["event_iloc"].values.tolist() == [3]
    assert {"max_depth", "max_hgl"} <= set(nodes.data_vars) and "max_flow" in links.data_vars
    assert "max_over_full_flow" not in links.data_vars
    for path in (node_path, link_path):
        assert log.processing_log.outputs[path.name].success
    assert getattr(log, SUMMARY_CLEARING_FIELD).get() is None
    mesh_path = scenario.scen_paths.sim_folder / "processed" / f"{PIPE_KEY}_mesh_summary.zarr"
    assert "max_flood_depth" in xr.open_zarr(mesh_path).data_vars


@pytest.mark.skipif(not PIPE_PLAN_HDF.is_file(), reason="route none keeps no plan HDF fixture")
def test_hecras2dpipe_consolidate_refuses_a_run_with_no_solved_plan_and_does_nothing_when_not_listed(tmp_path):
    from hhemt.exceptions import ProcessingError

    scenario, log = _pipe_consolidation_scenario(tmp_path / "a")
    (tmp_path / "a" / "sim" / "out_hecras2dpipe" / "proj.p01.tmp.hdf").unlink()
    with pytest.raises(ProcessingError, match="no results"):
        registry.get(PIPE_KEY).consolidate(scenario)
    assert not log.processing_log.outputs

    scenario, log = _pipe_consolidation_scenario(tmp_path / "b", enabled=False)
    registry.get(PIPE_KEY).consolidate(scenario)
    assert not log.processing_log.outputs
