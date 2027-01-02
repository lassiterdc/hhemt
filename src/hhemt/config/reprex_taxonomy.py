"""ADR-10 config Path-field -> reprex taxonomy classifier (reproducibility-system C12).

`field_bucket(field_name)` returns the ADR-10 USER / HPC / EXPERIMENT bucket for a
config **Path** field, derived from its `PathPolicy` in the bundle
`_PATH_FIELD_POLICY` table. The classifier is *provably total over the config
Path-field domain* via two composed totalities:
  (1) config Path field -> PathPolicy, enforced by
      tests/test_bundle.py::test_all_path_fields_have_policy (bidirectional
      set-equality between _PATH_FIELD_POLICY keys and
      enumerate_path_fields(system_config) | enumerate_path_fields(analysis_config));
  (2) PathPolicy -> bucket, enforced by
      tests/test_reprex_taxonomy.py::test_policy_to_bucket_is_total
      (set(_POLICY_TO_BUCKET) == set(PathPolicy)).

Domain is config Path fields ONLY. A field_name outside _PATH_FIELD_POLICY raises
KeyError -- the full non-path taxonomy (toggles, case_name, gpu_hardware, ...) is
deferred to bundle-reprex-roundtrip C8. The "hpc" return value is part of the
shared ADR-10 vocabulary but is UNREACHABLE over the Path-field domain: no config
Path field is HPC-bucketed, because HPC identity lives entirely in
hpc_system_config (partition / account / gpu_hardware), which carries zero Path
fields.

No I/O, no runtime state, no Pydantic introspection at classify time -- the
classifier reads only the static policy table (live introspection via
enumerate_path_fields is the exhaustiveness test's job, not the classify path's).

Package-scope import invariant: this module does ``from hhemt.bundle._path_policy
import ...``, which executes ``hhemt.bundle.__init__`` (NOT stdlib-only -- it eagerly
imports ``_emit`` et al.). Acyclicity therefore rests on the invariant that NO module
reachable from ``hhemt.bundle.__init__`` imports ``hhemt.config.reprex_taxonomy``.
Adding a top-level ``from hhemt.config.reprex_taxonomy import field_bucket`` to any
``hhemt.bundle`` module (e.g. an emit-time bucketing call in ``_emit.py``) WOULD form
an import cycle -- route any such call through a function-body local import instead.
"""

from __future__ import annotations

from typing import Literal

from hhemt.bundle._path_policy import _PATH_FIELD_POLICY, PathPolicy

Bucket = Literal["user", "hpc", "experiment"]

# PathPolicy -> ADR-10 bucket. Total over all 6 PathPolicy values (enforced by
# tests/test_reprex_taxonomy.py::test_policy_to_bucket_is_total). No policy maps
# to "hpc": HPC identity lives in hpc_system_config (non-path), so "hpc" is
# unreachable over this domain.
_POLICY_TO_BUCKET: dict[PathPolicy, Bucket] = {
    PathPolicy.FORCED_DOT: "experiment",
    PathPolicy.BUNDLE_RELATIVE: "experiment",
    PathPolicy.BUNDLE_RELATIVE_OR_NONE: "experiment",
    PathPolicy.BUNDLE_RELATIVE_LIST: "experiment",
    PathPolicy.HELPER_RESOLVED: "experiment",  # unused today; total-map filler
    PathPolicy.IS_NONE_ACCEPTABLE: "user",  # nulled at emit = machine-local host path
}

# Explicit non-Path config-field -> bucket table (C8 full-taxonomy extension).
# Total, WITH _PATH_FIELD_POLICY, over model_fields(system_config) |
# model_fields(analysis_config) -- enforced by
# tests/test_reprex_taxonomy.py::test_field_bucket_is_total (bidirectional).
# RULE: HPC-execution fields -> "hpc"; every other non-Path field -> "experiment";
# no non-Path field is "user" (the two software-dir Path fields are already "user"
# via IS_NONE_ACCEPTABLE -> "user"). The membership below is the RULE enumerated;
# the totality test is what guarantees completeness as fields are added/removed.
_FIELD_BUCKET: dict[str, Bucket] = {
    # ---- HPC-execution fields (hpc: bundled + flagged + revisable on the target machine) ----
    "run_mode": "hpc",
    "n_mpi_procs": "hpc",
    "n_omp_threads": "hpc",
    "swmm_threads": "hpc",
    "swmm_standalone_threads": "hpc",
    "hecras_threads": "hpc",
    "n_gpus": "hpc",
    "n_nodes": "hpc",
    "multi_sim_run_method": "hpc",
    "hpc_total_nodes": "hpc",
    "hpc_total_job_duration_min": "hpc",
    "hpc_mem_allocation_for_sim_output_processing_mb": "hpc",
    "hpc_mem_allocation_for_analysis_output_consolidation_mb": "hpc",
    "hpc_mem_allocation_for_scenario_consolidation_mb": "hpc",
    "hpc_mem_allocation_for_setup_mb": "hpc",
    "hpc_runtime_min_for_setup": "hpc",
    "prepare_runtime_min": "hpc",
    "hpc_runtime_min_for_sim_output_processing": "hpc",
    "hpc_runtime_min_for_analysis_output_consolidation": "hpc",
    "hpc_runtime_min_for_scenario_consolidation": "hpc",
    "hpc_max_wait_for_inflight_min": "hpc",
    "hpc_no_progress_timeout_min": "hpc",  # orchestrator stall backstop; mirrors hpc_max_wait_for_inflight_min
    "hpc_max_queue_wait_min": "hpc",  # queue-starved cap; target-machine revisable, so Amend not Keep
    "local_gpus_for_workflow": "hpc",
    "mem_gb_per_cpu": "hpc",
    "hpc_time_min_per_sim": "hpc",
    "hpc_restart_times_simulate": "hpc",
    "hpc_restart_times_other": "hpc",
    # "hpc" and not "experiment": the budget is a resilience knob a reproducer AMENDS for
    # its own scheduler and nesting depth, exactly like the two retries knobs above it.
    # It bounds how many times a deterministically-failing sim is relaunched; it does not
    # participate in the experiment's identity, and two runs differing only in this value
    # are the same experiment.
    "hpc_consecutive_failure_budget_simulate": "hpc",
    "hpc_ensemble_partition": "hpc",
    "hpc_setup_and_analysis_processing_partition": "hpc",
    # CPU-only sim partition selector (QOSMinGRES fix, 9db7343); sibling of the two above
    "hpc_cpu_sim_partition": "hpc",
    "execution_environment": "hpc",  # native<->container is HPC-revisable (UVA->Frontier, FQ3/FQ4)
    "process_in_sim_rule": "hpc",  # in-rule per-sim processing (2026-09-12): result-neutral scheduling topology
    "hhemt_sha": "experiment",  # the experiment's toolkit identity ([Q331]): Keep, never amend on a reproducer
    "local_cpu_cores_for_workflow": "hpc",  # machine-local exec resource (sibling of local_gpus_for_workflow)
    # ---- every remaining non-Path field of system_config + analysis_config -> "experiment" ----
    "SWMM_git_URL": "experiment",
    "SWMM_tag_key": "experiment",
    "TRITONSWMM_branch_key": "experiment",
    "TRITONSWMM_git_URL": "experiment",
    "TRITON_raw_output_type": "experiment",
    "TRITON_reporting_timestep_s": "experiment",
    "additional_SBATCH_params": "experiment",
    "allow_mixed_version_chapters": "experiment",
    "analysis_description": "experiment",
    "analysis_id": "experiment",
    "clear_raw": "experiment",
    "constant_mannings": "experiment",
    "crs": "experiment",
    "dataset_license": "experiment",
    "dem_building_height": "experiment",
    "dem_outside_watershed_height": "experiment",
    "footprint_treatment": "experiment",
    "prebuilt_model_directories": "experiment",
    "landuse_class_mannings_overrides": "experiment",
    "landuse_lookup_data_year": "experiment",
    "landuse_raster_data_year": "experiment",
    "solver_license_acceptance": "experiment",
    "surface_preparation": "experiment",
    "eda": "experiment",
    "flood_velocity_min_depth_m": "experiment",
    "force_rerun": "experiment",
    "hydraulic_timestep_s": "experiment",
    "TRITON_courant_number": "experiment",
    "TRITON_hextra_m": "experiment",
    "TRITON_fixed_timestep": "experiment",
    "TRITON_domain_decomposition": "experiment",
    "TRITON_domain_decomposition_check_factor": "experiment",
    "TRITON_observation_interval_s": "experiment",  # a per-analysis output cadence, beside TRITON_reporting_timestep_s
    "initial_condition": "experiment",  # what the models start with: part of the initial state
    "TRITON_progress_print_iterations": "hpc",
    "TRITON_kokkos_print_configuration": "hpc",
    "TRITON_kokkos_disable_warnings": "hpc",
    "TRITON_kokkos_tune_internals": "hpc",
    "TRITON_kokkos_tools_libs": "hpc",
    "TRITON_kokkos_tools_args": "hpc",
    "TRITON_extra_env": "hpc",
    "is_experiment_member": "experiment",
    "landuse_lookup_class_id_colname": "experiment",
    "landuse_lookup_mannings_colname": "experiment",
    "manhole_diameter": "experiment",
    "manhole_loss_coefficient": "experiment",
    # "manhole_table" is a Path field: its bucket, "experiment", comes from its bundle path policy.
    "manhole_table_fill_with_constants": "experiment",
    # "experiment": it decides which manholes exchange water with the surface, so it is part
    # of what was modelled and a reproducer keeps it.
    "one_coupled_inflow_node_per_dem_cell": "experiment",
    # "experiment": it decides where each coupled manhole's rim sits, so it is part of what was
    # modelled and a reproducer keeps it.
    "swmm_node_rim_from_dem": "experiment",
    "swmm_node_rim_swmm_fallback": "experiment",
    "ncols": "experiment",
    "nrows": "experiment",
    "open_boundaries": "experiment",
    "open_boundaries_by_adapter": "experiment",
    "process_append_batch_memory_budget_mb": "experiment",
    "process_append_batch_timesteps": "experiment",
    "process_output_target_chunksize_mb": "experiment",
    "process_store_float32": "experiment",
    "process_timestep_chunk": "experiment",
    "processed_xllcorner": "experiment",
    "processed_yllcorner": "experiment",
    "rainfall_units": "experiment",
    # Same class as its sibling cleanup knob `clear_raw` (and `force_rerun`) directly above:
    # a retention policy defines WHAT THE EXPERIMENT KEEPS, so a reproducer must inherit it
    # unchanged rather than re-choose it for their own disk budget -- re-choosing changes
    # which artifacts the reproduction can be checked against.
    "remove_after_processing": "experiment",
    "report": "experiment",
    # The external-boundary layer's columns and the per-outfall water-level settings decide WHICH water level every
    # boundary segment carries, so each one is an experiment field by the RULE above.
    "external_boundary_type_attribute": "experiment",
    "external_boundary_value_attribute": "experiment",
    "water_level_boundary_outfall_attribute": "experiment",
    "water_level_boundary_series_source": "experiment",
    "water_level_boundary_outfall_variables": "experiment",
    "water_level_boundary_variable_units": "experiment",
    "water_level_boundary_variable_datum_offsets": "experiment",
    "water_level_boundary_unequal_outfall_series": "experiment",
    "water_level_boundary_outfall_max_distance_m": "experiment",
    "swmm_outfalls_to_keep": "experiment",
    # "experiment": the list and its representation decide what an open-water outfall does with the water it
    # exchanges with the surface, so they are part of what was modelled and a reproducer keeps them.
    "swmm_open_water_outfalls": "experiment",
    "open_water_outfall_representation": "experiment",
    "dem_rim_resolution": "experiment",
    "subcatchment_raingage_mapping_gage_id_colname": "experiment",
    "rain_on_grid_outside_rate_mm_per_hr": "experiment",
    "runoff_source": "experiment",
    "hecras_mesh": "experiment",
    "hecras_mannings": "experiment",
    "hecras_pipe_node_min_area_m2": "experiment",
    "hecras_pipe_node_location_override_m": "experiment",
    "hecras_pipe_top_inlet_burial_limit_m": "experiment",
    "hecras_pipe_top_inlet_burial_exempt_nodes": "experiment",
    "hecras_pipe_surface_storage_node_area_m2": "experiment",
    "solver_images": "experiment",
    "supplementary_inputs": "experiment",
    "swmm_coupling_mode": "experiment",
    "swmm_outfalls_to_couple": "experiment",
    "target_dem_resolution": "experiment",
    "target_processed_output_type": "experiment",
    "toggle_sensitivity_analysis": "experiment",
    "toggle_external_boundaries": "experiment",
    # The analysis-level model selection (layout 35, ADR-3/ADR-4). It replaces the three
    # per-model system switches, which are no longer config fields at all.
    "adapter_keys": "experiment",
    "toggle_use_constant_mannings": "experiment",
    "toggle_use_swmm_for_hydrology": "experiment",
    "weather_event_indices": "experiment",
    "weather_time_series_spatial_mean_rainfall_datavar": "experiment",
    "weather_time_series_timestep_dimension_name": "experiment",
    # Both added per the RULE above: neither is an HPC-execution field, so both are
    # "experiment". `resume_interruption_schedule` is the multi-resume
    # checkpoint-kill harness knob; `toggle_consolidate_timeseries` gates per-scenario
    # SWMM node/link timeseries consolidation. Their absence was caught by
    # test_every_config_field_appears_exactly_once — the totality gate this table's
    # docstring names — which had been red for both fields.
    "resume_interruption_schedule": "experiment",
    "toggle_consolidate_timeseries": "experiment",
    # Transient switch for the series consolidation path: it decides which code path writes the consolidated
    # series, so it is an experiment field by the RULE above, like its sibling directly above.
    "toggle_timeseries_two_pass_fallback": "experiment",
    # Gates WHAT LANDS in the coupled node time-series store (the exchange flux series and its eight
    # statistics), so it is an experiment field by the RULE above, like its sibling directly above.
    "toggle_coupling_exchange_flow": "experiment",
    # The coupling-diagnostics group. Each is "experiment" by the RULE above and none is an HPC-execution field:
    # the toggle and the links decide WHICH capture files exist, the interval and the lag change what SWMM receives
    # and when (a hydraulics-changing arm by design), the report step decides the time coordinate of the SWMM series,
    # and the extra C flags decide how the coupled solver was built. A reproducer keeps every one of them, because
    # dropping one changes the files or the numbers the reproduction is checked against.
    "toggle_coupling_diagnostics": "experiment",
    "swmm_diagnostic_links": "experiment",
    "swmm_diagnostic_node_path3_per_step": "experiment",
    "swmm_diagnostic_node_volume": "experiment",
    "swmm_stock_ponding": "experiment",
    "swmm_flood_head_cap": "experiment",
    "swmm_diagnostic_exchange_hold": "experiment",
    "swmm_diagnostic_conduit_attribution": "experiment",
    "swmm_diagnostic_node_trace": "experiment",
    "swmm_test_ponded_state_consistent": "experiment",
    "swmm_test_store_drop_booked": "experiment",
    "swmm_test_min_surfarea_off": "experiment",
    "swmm_test_relaxation_converged": "experiment",
    "swmm_test_crown_area_off": "experiment",
    "test_print_step_shared": "experiment",
    "require_launch_provenance": "experiment",
    "hecras_solve_requires_launch_manifest": "experiment",
    "hecras_equation_set": "experiment",
    "hecras_pipe_equation_set": "experiment",
    "swmm_coupling_interval": "experiment",
    "swmm_coupling_lag": "experiment",
    "swmm_substep": "experiment",
    "swmm_book_surface_flood": "experiment",
    "swmm_report_step_s": "experiment",
    "swmm_surcharge_method": "experiment",
    "swmm_head_tolerance_m": "experiment",
    "swmm_node_area_mean": "experiment",
    "swmm_exchange_end_of_step": "experiment",
    "swmm_node_volume_exact": "experiment",
    "swmm_slot_full_area_flow": "experiment",
    "swmm_allow_ungraded_coupling_interval": "experiment",
    "swmm_diagnostic_conduit_momentum": "experiment",
    "TRITONSWMM_extra_c_flags": "experiment",
    # Gates whether the per-scenario time-series stores survive the consolidation, so it decides WHAT LANDS on disk.
    "toggle_clear_scenario_timeseries_after_consolidation": "experiment",
    # The three keep-lists decide which time-series variables survive on disk and in the consolidated store.
    "timeseries_keep_swmm_node": "experiment",
    "timeseries_keep_swmm_link": "experiment",
    "timeseries_keep_triton_gridded": "experiment",
    # "experiment" by the RULE above (non-Path, not an HPC-execution field) and
    # independently by SIBLING CONSISTENCY with `resume_interruption_schedule`
    # directly above: both are resume-EXPERIMENT arm selectors, and this one
    # DEFINES which resume path the arm exercises. A reproducer must KEEP it, not
    # Supply or Amend it — amending it silently converts a replay arm into a
    # snapshot arm, which is the one comparison the arm exists to make.
    "swmm_snapshot_disable": "experiment",
    # "experiment" by the RULE above (non-Path, not an HPC-execution field) and
    # independently by SIBLING CONSISTENCY with swmm_snapshot_disable directly
    # above: both are resume-EXPERIMENT arm selectors, and this one DEFINES the
    # RETENTION DEPTH of the snapshot path whose EXISTENCE that one governs. A
    # reproducer must KEEP it, not Supply or Amend it -- amending it changes which
    # resume mechanism the arm exercises, which is the one thing the arm holds
    # fixed. MANDATORY rather than optional: test_field_bucket_is_total and
    # test_every_config_field_appears_exactly_once both go RED on any new config
    # field carrying no bucket.
    "swmm_snapshot_keep_all": "experiment",
    # "experiment" by the RULE above (non-Path, not an HPC-execution field), and independently by
    # SIBLING CONSISTENCY with the two snapshot fields directly above: it selects how a coupled
    # resume treats a snapshot, so a reproducer must keep it as the experiment set it.
    "swmm_snapshot_failed_replay": "experiment",
    # per-sim-event-labeling: names the presentation column on the user's own
    # weather_events_to_simulate CSV. "experiment" by the RULE above (non-Path,
    # not an HPC-execution field), and independently by SIBLING CONSISTENCY --
    # weather_event_indices names OTHER columns of that SAME file and is already
    # "experiment". Two fields naming columns of one artifact must share a bucket,
    # or the metadata renderer's reproduction guide tells a reproducer to Supply
    # one and Keep the other for the same CSV. Caught by
    # test_field_bucket_is_total / test_every_config_field_appears_exactly_once.
    "weather_event_label_column": "experiment",
    # synthetic-event-window-padding: the two column-name fields of
    # weather_event_windows_csv. "experiment" by the RULE above (non-Path, not an
    # HPC-execution field), and independently by the SIBLING-CONSISTENCY argument
    # written out for weather_event_label_column directly above -- these name columns
    # of weather_event_windows_csv, whose own BUNDLE_RELATIVE_OR_NONE policy already
    # resolves to "experiment". A path and its column names must share a bucket or the
    # reproduction guide tells a reproducer to Keep the file and Supply its headers.
    # Their absence was caught by test_field_bucket_is_total, which had been RED: the
    # sibling Path field got its _PATH_FIELD_POLICY entry and these two got nothing,
    # because the taxonomy is total over TWO composed tables and only one was updated.
    "weather_event_start_column": "experiment",
    "weather_event_end_column": "experiment",
}


def all_field_bucket(field_name: str) -> Bucket:
    """Provably-total user/hpc/experiment bucket over EVERY config field.

    Path fields delegate to their ``_PATH_FIELD_POLICY`` -> bucket mapping;
    non-Path fields read the explicit ``_FIELD_BUCKET`` table. Totality over
    ``model_fields(system_config) | model_fields(analysis_config)`` is enforced
    by ``test_field_bucket_is_total`` (bidirectional set-equality).

    Raises:
        KeyError: ``field_name`` is neither a Path field nor a bucketed non-Path
            field -- a new config field was added without a ``_FIELD_BUCKET``
            entry. The totality test fails loudly on the same condition.
    """
    if field_name in _PATH_FIELD_POLICY:
        return _POLICY_TO_BUCKET[_PATH_FIELD_POLICY[field_name]]
    try:
        return _FIELD_BUCKET[field_name]
    except KeyError:
        raise KeyError(
            f"{field_name!r} has no reprex bucket: add it to _FIELD_BUCKET "
            f"(user/hpc/experiment). All config fields must be bucketed "
            f"(test_field_bucket_is_total)."
        ) from None


def column_bucket(column_name: str) -> Bucket:
    """Bucket a sensitivity CSV/XLSX column by its prefix root (Gotcha 54).

    ``hpc.`` root -> "hpc" (the HPC-revisable axis, e.g. ``hpc.partition``).
    ``system.``/``analysis.`` root -> strip the prefix and delegate to
    ``all_field_bucket`` on the underlying field. A bare (unprefixed) column
    delegates directly.
    """
    if column_name.startswith("hpc."):
        return "hpc"
    for prefix in ("system.", "analysis."):
        if column_name.startswith(prefix):
            return all_field_bucket(column_name[len(prefix) :])
    return all_field_bucket(column_name)


def field_bucket(field_name: str) -> Bucket:
    """Return the ADR-10 USER/HPC/EXPERIMENT bucket for a config Path field.

    Args:
        field_name: A Pydantic Path-field name from system_config or
            analysis_config (a ``_PATH_FIELD_POLICY`` key).

    Returns:
        The reprex bucket: "user" | "hpc" | "experiment".

    Raises:
        KeyError: ``field_name`` is not a config Path field (not in
            ``_PATH_FIELD_POLICY``). Non-path fields (e.g. ``case_name``,
            ``gpu_hardware``) are out of scope for this foundation slice -- see
            bundle-reprex-roundtrip C8 for the full taxonomy.
    """
    try:
        policy = _PATH_FIELD_POLICY[field_name]
    except KeyError:
        raise KeyError(
            f"{field_name!r} is not a config Path field; field_bucket classifies "
            f"only _PATH_FIELD_POLICY keys. Non-path fields are out of scope "
            f"(see bundle-reprex-roundtrip C8)."
        ) from None
    return _POLICY_TO_BUCKET[policy]
