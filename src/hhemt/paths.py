from dataclasses import asdict, dataclass
from pathlib import Path

from hhemt.plot_utils import print_json_file_tree


@dataclass
class MainDataClass:
    def as_dict(self) -> dict[str, Path]:
        """
        Return the dataclass fields as a dictionary.
        """
        return asdict(self)

    def print_existing_files_and_nonempty_directories(self):
        print_json_file_tree(self.as_dict())

    def print_all_paths(self):
        print_json_file_tree(self.as_dict())


@dataclass
class SysPaths(MainDataClass):
    dem_processed: Path
    dem_storage_filled_processed: Path
    mannings_processed: Path

    # Split build directories by backend
    TRITONSWMM_build_dir_cpu: Path  # Always present
    TRITONSWMM_build_dir_gpu: Path | None  # Only if GPU configured

    # Split build directories by backend
    TRITON_build_dir_cpu: Path  # Always present
    TRITON_build_dir_gpu: Path | None  # Only if GPU configured

    SWMM_build_dir: Path | None

    # Split compilation artifacts by backend
    compilation_script_cpu: Path
    compilation_script_gpu: Path | None
    compilation_logfile_cpu: Path
    compilation_logfile_gpu: Path | None

    # Backwards compatibility aliases (point to CPU versions)
    TRITON_build_dir: Path | None = None
    compilation_script: Path | None = None
    compilation_logfile: Path | None = None

    system_datatree_zarr: Path | None = None

    # The directory holding one file per series of the base SWMM model: every series the model defines inline is
    # written there once, keyed by the model's content hash, so no SWMM model the toolkit writes holds series data.
    swmm_model_series_dir: Path | None = None


@dataclass
class AnalysisPaths(MainDataClass):
    f_log: Path
    analysis_dir: Path
    simulation_directory: Path
    analysis_log_directory: Path
    simlog_directory: Path

    # Hierarchical DataTree zarr — aggregates all enabled modes into one store.
    analysis_datatree_zarr: Path | None = None

    # Sensitivity-level hierarchical DataTree zarr (aggregates member trees). It holds each member's `summary` AND
    # `timeseries` branches under `member_{id}/{family}/{kind}/`, so a sensitivity master has no separate series
    # store either.
    experiment_datatree_zarr: Path | None = None

    # The consolidated per-scenario time series live INSIDE analysis_datatree.zarr, in the `timeseries` branch of each
    # group (`{family}/{kind}/timeseries`), appended one scenario at a time on the elapsed_s axis. There is no
    # separate analysis-level time-series store: the reprocess delete keeps every `timeseries` branch, and with
    # toggle_clear_scenario_timeseries_after_consolidation on those branches hold the only copy of the series.

    bash_script_path: Path | None = None


@dataclass
class ScenarioPaths(MainDataClass):
    scenario_prep_log: Path
    sim_folder: Path
    weather_timeseries: Path
    dir_weather_datfiles: Path
    swmm_hydro_inp: Path
    swmm_hydraulics_inp: Path
    swmm_hydraulics_rpt: Path | None
    swmm_full_inp: Path
    swmm_full_rpt_file: Path | None
    swmm_full_out_file: Path | None
    extbc_dir: Path
    extbc_loc: Path
    hyg_timeseries: Path
    hyg_locs: Path

    # Model-specific CFG files
    triton_swmm_cfg: Path  # TRITON-SWMM coupled model CFG
    triton_cfg: Path | None = None  # TRITON-only CFG (no SWMM)

    # Centralized logs directory
    logs_dir: Path | None = None

    # Model-specific output directories
    out_triton: Path | None = None  # TRITON-only outputs
    out_tritonswmm: Path | None = None  # Coupled model outputs

    # Model-specific log files: RETIRED. `log_run_triton` / `log_run_tritonswmm` /
    # `log_run_swmm` declared `{sim_folder}/logs/run_{model}.log` — a path NOTHING has
    # ever written. The real per-sim runtime log is analysis-level and is resolved by
    # `run_simulation.model_logfile_for` (the single source of truth). The dead fields
    # were removed because they were not merely unused: they were a TRAP.
    # `analysis_validation.check_coupled_resume_validity` hand-inlined
    # `Path(scenario_directory)/"logs"/"run_tritonswmm.log"` — byte-identical to the
    # retired `log_run_tritonswmm` — so every read raised, every row was skipped, and the
    # check passed VACUOUSLY on every experiment. A declared-but-never-written path field
    # reads as ground truth to authors and reviewers alike; do not reintroduce one.

    # Executables
    sim_tritonswmm_executable: Path | None = None  # Coupled model executable
    sim_triton_executable: Path | None = None  # TRITON-only executable
    sim_swmm_executable: Path | None = None  # SWMM standalone executable

    # Outputs - TRITON-SWMM Coupled Model
    output_tritonswmm_performance_timeseries: Path | None = None
    output_tritonswmm_performance_summary: Path | None = None
    output_tritonswmm_triton_timeseries: Path | None = None
    output_tritonswmm_triton_summary: Path | None = None
    output_tritonswmm_link_time_series: Path | None = None
    output_tritonswmm_link_summary: Path | None = None
    output_tritonswmm_node_time_series: Path | None = None
    output_tritonswmm_node_summary: Path | None = None

    # Outputs - TRITON-only Model
    output_triton_only_performance_timeseries: Path | None = None
    output_triton_only_performance_summary: Path | None = None
    output_triton_only_timeseries: Path | None = None
    output_triton_only_summary: Path | None = None

    # Outputs - SWMM-only Standalone Model
    output_swmm_only_link_time_series: Path | None = None
    output_swmm_only_link_summary: Path | None = None
    output_swmm_only_node_time_series: Path | None = None
    output_swmm_only_node_summary: Path | None = None
    # The six system series of the standalone SWMM binary output (flood and water-balance quantities, D19). The coupled
    # model has no such store, so there is no coupled counterpart of this path.
    output_swmm_only_system_time_series: Path | None = None

    # TRITON-with-loose-coupled-SWMM-runoff model (adapter key ``tritonloose``). Each field has ONE owner, the
    # tritonloose adapter, and is None when that adapter is not enabled (DR-5).
    out_tritonloose: Path | None = None
    tritonloose_cfg: Path | None = None
    sim_tritonloose_executable: Path | None = None
    output_tritonloose_timeseries: Path | None = None
    output_tritonloose_summary: Path | None = None
    output_tritonloose_performance_timeseries: Path | None = None
    output_tritonloose_performance_summary: Path | None = None
    # The loose SWMM flooding source's paths. More than one adapter reads this source (``tritonloose`` and
    # ``hecras2dloose``), so no adapter owns them: ``scenario.build_scenario_paths`` spells them, and only when an
    # enabled adapter's descriptor declares the flooding runoff source (DR-15). None otherwise.
    swmm_loose_inp: Path | None = None
    swmm_loose_rpt_file: Path | None = None
    swmm_loose_out_file: Path | None = None
    hyg_loose_timeseries: Path | None = None
    hyg_loose_locs: Path | None = None

    # HEC-RAS 2D with a pipe network (adapter key ``hecras2dpipe``). Each field has ONE owner, that adapter, and is None
    # when it is not enabled (DR-7): the per-scenario node and link summaries it consolidates under the SWMM names.
    output_hecras2dpipe_node_summary: Path | None = None
    output_hecras2dpipe_link_summary: Path | None = None

    def extbc_tseries(self, record_index: int) -> Path:
        """The TRITON level-versus-time file of one ``water_level`` record, ``extbc/tseries_{k}.txt``."""
        return self.extbc_dir / f"tseries_{record_index:03d}.txt"

    def water_level_dat(self, record_index: int) -> Path:
        """The SWMM level file of one ``water_level`` record, ``dats/water_level_{k}.dat``."""
        return self.dir_weather_datfiles / f"water_level_{record_index:03d}.dat"
