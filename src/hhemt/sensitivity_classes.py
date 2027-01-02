"""DR-13 sensitivity classes and their persisted, event-independent run matrix.

T2 maps configuration fields to input products, not solver names. Unknown new fields
are conservative (read by every adapter). Role-text digests are a second conjunct,
so a narrow product never hides an effect on a SWMM role an adapter reads.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

from hhemt.adapters import registry
from hhemt.adapters.base import ScenarioInput
from hhemt.config.analysis import ordered_adapter_keys
from hhemt.exceptions import ProcessingError

CLASS_TABLE_NAME = "sensitivity_classes.json"
# Generated member identity is not a swept input; including it would prevent every shared class (AC-4.3).
GENERATED_MEMBER_IDENTITY_FIELDS = frozenset({"analysis.analysis_id", "analysis.analysis_dir"})

# Approved shape T2, including the retired layout-34 fields for a complete historical domain.
_PRODUCT_FIELDS = {
    "surface-dem": """
        system.surface_preparation system.dem_outside_watershed_height system.dem_building_height
        system.target_dem_resolution system.processed_xllcorner system.processed_yllcorner system.ncols system.nrows
        analysis.footprint_treatment
    """,
    "surface": """
        system.landuse_lookup_file system.landuse_raster system.landuse_lookup_class_id_colname
        system.landuse_class_mannings_overrides system.landuse_raster_data_year system.landuse_lookup_data_year
        system.landuse_lookup_mannings_colname system.toggle_use_constant_mannings system.constant_mannings
        analysis.timeseries_keep_triton_gridded analysis.flood_velocity_min_depth_m analysis.TRITON_raw_output_type
        analysis.TRITON_reporting_timestep_s analysis.open_boundaries analysis.open_boundaries_by_adapter
        system.hecras_mesh system.hecras_mannings system.hecras_pipe_node_min_area_m2
        system.hecras_pipe_node_location_override_m system.hecras_pipe_top_inlet_burial_limit_m
        system.hecras_pipe_top_inlet_burial_exempt_nodes system.hecras_pipe_surface_storage_node_area_m2
        analysis.TRITON_courant_number
        analysis.TRITON_hextra_m analysis.TRITON_fixed_timestep analysis.TRITON_domain_decomposition
        analysis.TRITON_domain_decomposition_check_factor analysis.TRITON_progress_print_iterations
        analysis.TRITON_kokkos_print_configuration analysis.TRITON_kokkos_disable_warnings
        analysis.TRITON_kokkos_tune_internals analysis.TRITON_kokkos_tools_libs analysis.TRITON_kokkos_tools_args
        analysis.TRITON_observation_interval_s
        analysis.initial_condition analysis.TRITON_initial_qx_raster analysis.TRITON_initial_qy_raster
        analysis.TRITON_extra_env analysis.hecras_equation_set analysis.hecras_pipe_equation_set
    """,
    "coupling": """
        system.swmm_outfalls_to_couple system.swmm_coupling_mode system.swmm_coupling_nodes_file
        analysis.swmm_snapshot_disable analysis.swmm_snapshot_keep_all analysis.swmm_snapshot_failed_replay
        analysis.toggle_coupling_exchange_flow analysis.toggle_coupling_diagnostics analysis.swmm_diagnostic_links
        analysis.swmm_diagnostic_node_path3_per_step analysis.swmm_coupling_interval analysis.swmm_coupling_lag
        analysis.swmm_substep analysis.swmm_book_surface_flood
        analysis.swmm_diagnostic_node_volume analysis.swmm_stock_ponding analysis.swmm_flood_head_cap
        analysis.swmm_surcharge_method analysis.swmm_head_tolerance_m analysis.swmm_node_area_mean
        analysis.swmm_exchange_end_of_step analysis.swmm_node_volume_exact analysis.swmm_slot_full_area_flow
        analysis.swmm_allow_ungraded_coupling_interval analysis.swmm_diagnostic_conduit_momentum
        analysis.swmm_diagnostic_exchange_hold analysis.require_launch_provenance
        analysis.swmm_diagnostic_conduit_attribution analysis.swmm_diagnostic_node_trace
        analysis.swmm_test_ponded_state_consistent analysis.swmm_test_store_drop_booked
        analysis.swmm_test_min_surfarea_off analysis.swmm_test_relaxation_converged
        analysis.swmm_test_crown_area_off analysis.test_print_step_shared
        analysis.manhole_diameter analysis.manhole_loss_coefficient analysis.manhole_table
        analysis.manhole_table_fill_with_constants analysis.swmm_node_rim_from_dem
        analysis.swmm_node_rim_swmm_fallback analysis.one_coupled_inflow_node_per_dem_cell
    """,
    "hydrology": """
        system.subcatchment_raingage_mapping system.subcatchment_raingage_mapping_gage_id_colname
        system.toggle_use_swmm_for_hydrology
    """,
    "role-text": "system.SWMM_model analysis.swmm_threads analysis.swmm_standalone_threads",
    "launch": """
        analysis.run_mode analysis.n_mpi_procs analysis.n_omp_threads analysis.hecras_threads analysis.n_gpus
        analysis.hecras_solve_requires_launch_manifest analysis.n_nodes
        analysis.multi_sim_run_method analysis.hpc_total_nodes analysis.hpc_total_job_duration_min
        analysis.hpc_mem_allocation_for_sim_output_processing_mb
        analysis.hpc_mem_allocation_for_analysis_output_consolidation_mb
        analysis.hpc_mem_allocation_for_scenario_consolidation_mb analysis.hpc_mem_allocation_for_setup_mb
        analysis.hpc_runtime_min_for_setup analysis.prepare_runtime_min
        analysis.hpc_runtime_min_for_sim_output_processing
        analysis.hpc_runtime_min_for_analysis_output_consolidation
        analysis.hpc_runtime_min_for_scenario_consolidation analysis.hpc_max_wait_for_inflight_min
        analysis.hpc_no_progress_timeout_min analysis.hpc_max_queue_wait_min analysis.resume_interruption_schedule
        analysis.local_cpu_cores_for_workflow analysis.local_gpus_for_workflow analysis.mem_gb_per_cpu
        analysis.hpc_time_min_per_sim analysis.hpc_restart_times_simulate analysis.hpc_restart_times_other
        analysis.hpc_consecutive_failure_budget_simulate analysis.hpc_ensemble_partition
        analysis.hpc_setup_and_analysis_processing_partition analysis.hpc_cpu_sim_partition
        analysis.additional_SBATCH_params analysis.execution_environment
    """,
    "removed": "system.toggle_triton_model system.toggle_tritonswmm_model system.toggle_swmm_model",
    "unmapped": """
        analysis.prebuilt_model_directories
        system.system_directory system.watershed_gis_polygon system.observation_points system.SWMM_software_directory
        system.TRITONSWMM_software_directory system.TRITONSWMM_git_URL system.TRITONSWMM_branch_key
        system.TRITONSWMM_extra_c_flags system.SWMM_git_URL system.SWMM_tag_key system.crs
        analysis.analysis_id analysis.weather_event_indices analysis.weather_timeseries
        analysis.weather_time_series_timestep_dimension_name analysis.weather_time_series_spatial_mean_rainfall_datavar
        analysis.rainfall_units analysis.dataset_license
        analysis.dataset_license_file analysis.toggle_sensitivity_analysis
        analysis.toggle_external_boundaries analysis.external_boundary_gis analysis.external_boundary_type_attribute
        analysis.external_boundary_value_attribute analysis.water_level_boundary_outfall_attribute
        analysis.water_level_boundary_series_source analysis.water_level_boundary_outfall_variables
        analysis.water_level_boundary_variable_units analysis.water_level_boundary_variable_datum_offsets
        analysis.water_level_boundary_unequal_outfall_series analysis.water_level_boundary_outfall_max_distance_m
        analysis.swmm_outfalls_to_keep analysis.swmm_open_water_outfalls analysis.open_water_outfall_representation
        analysis.dem_rim_resolution analysis.weather_event_summary_csv analysis.sensitivity_analysis
        analysis.weather_events_to_simulate analysis.weather_event_windows_csv analysis.weather_event_start_column
        analysis.weather_event_end_column analysis.weather_event_label_column
        analysis.analysis_description analysis.hhemt_sha
        analysis.target_processed_output_type analysis.toggle_consolidate_timeseries analysis.swmm_report_step_s
        analysis.toggle_clear_scenario_timeseries_after_consolidation analysis.timeseries_keep_swmm_node
        analysis.toggle_timeseries_two_pass_fallback
        analysis.timeseries_keep_swmm_link
        analysis.process_output_target_chunksize_mb analysis.process_append_batch_timesteps
        analysis.process_append_batch_memory_budget_mb analysis.process_store_float32 analysis.process_timestep_chunk
        analysis.allow_mixed_version_chapters analysis.hydraulic_timestep_s
        analysis.analysis_dir analysis.is_experiment_member
        analysis.experiment_cfg_yaml analysis.report analysis.brand_theme analysis.static_plot_configs analysis.eda
        analysis.process_in_sim_rule analysis.remove_after_processing analysis.clear_raw analysis.force_rerun
    """,
}
FIELD_PRODUCTS = {name: product for product, names in _PRODUCT_FIELDS.items() for name in names.split()}
DEM_FIELDS = tuple(name for name, product in FIELD_PRODUCTS.items() if product == "surface-dem")


@dataclass(frozen=True, slots=True)
class ClassPair:
    """One member/key pair: head, shared (with its head), or skipped (with a reason)."""

    member_id: str
    adapter_key: str
    status: str
    head: str | None
    reason: str = ""


@dataclass(frozen=True, slots=True)
class ClassTable:
    """The single class table read by planning, completion, consolidation and reports."""

    adapter_keys: tuple[str, ...]
    pairs: tuple[ClassPair, ...]

    def pair(self, member_id, key: str) -> ClassPair:
        return next(p for p in self.pairs if p.member_id == str(member_id) and p.adapter_key == key)

    def head_keys(self, member_id) -> tuple[str, ...]:
        return tuple(p.adapter_key for p in self.pairs if p.member_id == str(member_id) and p.status == "head")

    def head_bearing(self, members: dict) -> dict:
        """``members`` without the headless ones: those whose every pair is shared or skipped (ADR-18).

        Such a member has no run rule, no process rule and no consolidated tree. A member with no row at all is a
        stale or foreign table, not a headless member, so it raises by name instead of dropping out silently.
        """
        listed = {p.member_id for p in self.pairs}
        absent = [str(member_id) for member_id in members if str(member_id) not in listed]
        if absent:
            raise KeyError(f"Members {absent} are in the analysis but have no row in the class table.")
        return {member_id: member for member_id, member in members.items() if self.head_keys(member_id)}

    def sharing_members(self, head, key: str) -> tuple[str, ...]:
        return tuple(p.member_id for p in self.pairs if p.adapter_key == key and p.head == str(head))

    def write(self, analysis_dir: Path) -> None:
        path = Path(analysis_dir) / CLASS_TABLE_NAME
        payload = (
            json.dumps({"adapter_keys": self.adapter_keys, "pairs": [asdict(p) for p in self.pairs]}, indent=2) + "\n"
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists() or path.read_text() != payload:
            path.write_text(payload)

    def print_plan(self, event_counts: dict[str, int]) -> None:
        total = 0
        for key in self.adapter_keys:
            pairs = [p for p in self.pairs if p.adapter_key == key]
            runs = sum(event_counts[p.member_id] for p in pairs if p.status == "head")
            total += runs
            counts = {status: sum(p.status == status for p in pairs) for status in ("head", "shared", "skipped")}
            print(
                f"[Sensitivity] {key}: {counts['head']} heads, {counts['shared']} shared, "
                f"{counts['skipped']} skipped; {runs} planned runs",
                flush=True,
            )
            for pair in pairs:
                detail = pair.reason if pair.status == "skipped" else f"head {pair.head}"
                print(f"[Sensitivity] {key} member {pair.member_id}: {pair.status} ({detail})", flush=True)
        print(f"[Sensitivity] Total: {total} planned runs", flush=True)


def read_class_table(analysis_dir: Path) -> ClassTable | None:
    path = Path(analysis_dir) / CLASS_TABLE_NAME
    if not path.exists():
        return None
    value = json.loads(path.read_text())
    return ClassTable(tuple(value["adapter_keys"]), tuple(ClassPair(**p) for p in value["pairs"]))


def member_class_table(analysis) -> tuple[ClassTable, str] | None:
    """Find the primary's persisted table for a member, including runner subprocesses."""
    if not getattr(analysis.cfg_analysis, "is_experiment_member", False):
        return None
    member_dir = Path(analysis.analysis_paths.analysis_dir)
    if not member_dir.name.startswith("member_"):
        # An analysis flagged as an experiment member but run outside a `members/member_*` directory (a standalone
        # context) has no table row to read, so it plans as an ordinary analysis.
        return None
    table = read_class_table(member_dir.parent.parent)
    if table is None:
        return None
    return table, member_dir.name.removeprefix("member_")


def required_parallel_forms(cfg) -> frozenset[str]:
    mode = cfg.run_mode
    return frozenset({"mpi", "openmp"} if mode == "hybrid" else {mode})


def _dump(cfg) -> dict:
    return cfg.model_dump(mode="json")


def _reads(product: str, descriptor) -> bool:
    surface = descriptor.accepts_input(ScenarioInput.SURFACE_PRODUCTS)
    if product in ("surface", "surface-dem"):
        return surface
    if product == "coupling":
        return descriptor.is_coupled
    if product == "hydrology":
        return surface or descriptor.accepts_input(ScenarioInput.SWMM_NETWORK)
    return product not in ("role-text", "removed")


def role_digests(cfg_system, cfg_analysis, descriptor) -> tuple:
    """The actual role texts, with a conservative processed-DEM key (DR-13 conjunct 2)."""
    from hhemt.runoff import selected_runoff_source
    from hhemt.swmm_utils import role_text_with_effective_threads, swmm_role_text

    roles = set(descriptor.translated_swmm_sections)
    if descriptor.accepts_input(ScenarioInput.SURFACE_PRODUCTS):
        # The adapter's runoff source, under the analysis's runoff_source, names the SWMM role its runoff inputs read.
        # The loose model (flooding) is the full role with ponding off and is not gated by the hydrology switch; the
        # hydrology source reads the hydrology role; rain_on_grid reads no SWMM role.
        source = descriptor.runoff_sources.get(selected_runoff_source(cfg_analysis))
        if source == "flooding":
            roles.add("full")
        elif source == "hydrology" and cfg_system.toggle_use_swmm_for_hydrology:
            roles.add("hydrology")
    result = []
    for role in sorted(roles):
        # Full-role derivation does not read converted depths; do not sample a DEM for it.
        # At preflight a processed DEM is provisional: use its configuration in place of depths.
        processed = getattr(cfg_analysis, "dem_rim_resolution", None) == "processed" and role != "full"
        role_cfg = (
            cfg_analysis.model_copy(update={"dem_rim_resolution": None})
            if processed or role == "full"
            else cfg_analysis
        )
        text = swmm_role_text(cfg_system, role, role_cfg, externalize=False)
        if role in ("hydraulics", "full"):
            text, _ = role_text_with_effective_threads(text, cfg_analysis, role)
        dem_key = (
            tuple((name, _dump(cfg_system).get(name.split(".", 1)[1])) for name in DEM_FIELDS) if processed else ()
        )
        result.append((role, hashlib.sha256(text.encode()).hexdigest(), dem_key))
    return tuple(result)


def build_class_table(members: dict, cfg_analysis) -> ClassTable:
    """Plan in registration order, choosing the first table member as each class head."""
    keys = tuple(ordered_adapter_keys(cfg_analysis))
    pairs = []
    for key in keys:
        descriptor = registry.descriptor(key)
        heads = {}
        for member_id, member in members.items():
            member_id = str(member_id)
            cfg = member.cfg_analysis
            capabilities = descriptor.launch_capabilities
            # A serial-only adapter is run-mode-blind (the launch path never srun-wraps it), so it is planned for every
            # run mode; any other adapter is skipped when it lacks a form the run mode asks for.
            missing = (
                frozenset() if capabilities.serial_only else required_parallel_forms(cfg) - capabilities.parallel_forms
            )
            if missing:
                pairs.append(
                    ClassPair(
                        member_id, key, "skipped", None, f"unsupported parallel forms: {', '.join(sorted(missing))}"
                    )
                )
                continue
            system_cfg = member._system.cfg_system
            fields = {
                f"{root}.{name}": value
                for root, obj in (("system", system_cfg), ("analysis", cfg))
                for name, value in _dump(obj).items()
            }
            compared = {
                name: value
                for name, value in fields.items()
                if name not in GENERATED_MEMBER_IDENTITY_FIELDS
                and _reads(FIELD_PRODUCTS.get(name, "unmapped"), descriptor)
            }
            signature = (json.dumps(compared, sort_keys=True), role_digests(system_cfg, cfg, descriptor))
            # DEM field values may contain lists; JSON makes the entire signature hashable.
            signature = json.dumps(signature, sort_keys=True)
            head = heads.setdefault(signature, member_id)
            pairs.append(ClassPair(member_id, key, "head" if head == member_id else "shared", head))
    return ClassTable(keys, tuple(pairs))


def carry_removed_member_pairs(
    table: ClassTable, persisted: ClassTable | None, removed_ids, member_order
) -> ClassTable:
    """Add each removed member's pairs from the persisted table to a table planned over the active members.

    A member whose directory was removed after the master copied its tree keeps no system config to plan
    from, but its pairs, heads included, were written to the persisted table before the removal. An active
    member that shares a removed member's head keeps its persisted pair, so the removal never moves a head
    onto a member that would run again. A removed member with no persisted pair for a listed adapter is
    refused by name, because its class cannot be recovered.
    """
    removed = {str(mid) for mid in removed_ids}
    if not removed:
        return table
    stored = {(p.member_id, p.adapter_key): p for p in persisted.pairs} if persisted is not None else {}
    absent = sorted(
        f"member {mid} adapter {key}" for mid in removed for key in table.adapter_keys if (mid, key) not in stored
    )
    if absent:
        raise ProcessingError(
            operation="sensitivity_class_table",
            reason=(
                f"No persisted class pair for removed {', '.join(absent)}; "
                "the table the master wrote before the removal is missing"
            ),
        )
    planned = {(p.member_id, p.adapter_key): p for p in table.pairs}
    pairs = []
    for key in table.adapter_keys:
        for mid in (str(m) for m in member_order):
            old = stored.get((mid, key))
            if mid in removed or (old is not None and old.status == "shared" and old.head in removed):
                assert old is not None  # the check above refused a removed pair with no stored class
                pairs.append(old)
            else:
                pairs.append(planned[(mid, key)])
    return ClassTable(table.adapter_keys, tuple(pairs))
