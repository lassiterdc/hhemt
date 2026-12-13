"""The set of tests that build a private analysis tree is a committed, reviewed list.

The build-request census (``tests/test_build_request_census.py``) classifies every run-reaching test by where its
analysis tree comes from. ``override-isolated`` is the expensive class: a test of it builds its own tree, from a case
factory called with a literal ``start_from_scratch=True`` or from a per-test clone helper, instead of reading a shared
cache or a committed golden. Such a test is a deliberate cost, so it must not appear without a reviewer seeing it.

This test measures the class with the census's own collector (``_collect_in_child``) and its own class constant, so the
classification is not restated here, and compares the measured node ids to ``OVERRIDE_ISOLATED_NODE_IDS`` below.

* A new ``override-isolated`` test turns this red, naming the id: add it to the list in the same change, or build its
  tree from a golden or the shared cache instead.
* A test that stops being ``override-isolated`` (converted, renamed or deleted) turns it red too, naming the stale id:
  remove it from the list, so the list shrinks with the suite instead of rotting.

The measurement is static (it reads call sites, as the census does) and runs one collecting child process over
``tests/``, so it takes about half a minute. The census states what its walk cannot see.
"""

from __future__ import annotations

from tests.test_build_request_census import _TREE_OVERRIDE_ISOLATED, _collect_in_child

# The run-reaching test nodes the census classifies ``override-isolated``, sorted. Unit: pytest node ids.
OVERRIDE_ISOLATED_NODE_IDS: tuple[str, ...] = (
    "tests/test_bundle.py::test_reprex_bundle_carries_runnable_set",
    "tests/test_doi_roundtrip_e2e.py::test_leg1_self_contained_roundtrip_runs",
    "tests/test_doi_roundtrip_e2e.py::test_leg2_exclude_config_roundtrip_fetches_by_reference",
    "tests/test_experiments_from_doi.py::test_from_doi_happy_path_is_runnable_and_self_contained",
    "tests/test_experiments_from_doi.py::test_from_doi_missing_input_fails_closed",
    "tests/test_experiments_from_doi.py::test_from_doi_no_main_entity_fails_closed",
    "tests/test_force_rerun_stage_axis.py::test_render_floor_dry_run_preserves_figures",
    "tests/test_force_rerun_stage_axis.py::test_simulate_floor_dry_run_preserves_processing_log",
    "tests/test_force_rerun_stage_axis.py::test_simulate_floor_dry_run_still_deletes_flags",
    "tests/test_model_selection_end_to_end_rivanna.py::test_model_selection_procedure_end_to_end",
    "tests/test_node_local_config_guard.py::test_ack_env_bypasses_the_refusal",
    "tests/test_node_local_config_guard.py::test_explicit_slurm_locus_on_local_family_still_refuses",
    "tests/test_node_local_config_guard.py::test_local_reprocess_does_not_refuse",
    "tests/test_node_local_config_guard.py::test_local_submit_does_not_refuse_node_local_configs",
    "tests/test_node_local_config_guard.py::test_reprocess_refuses_node_local_configs",
    "tests/test_node_local_config_guard.py::test_sensitivity_reprocess_refuses_node_local_configs",
    "tests/test_node_local_config_guard.py::test_sensitivity_submit_workflow_refuses_node_local_configs",
    "tests/test_node_local_config_guard.py::test_slurm_submit_allows_shared_filesystem_configs",
    "tests/test_node_local_config_guard.py::test_slurm_submit_refuses_node_local_configs",
    "tests/test_report_config_run_entry.py::test_control_run_without_report_config_records_none",
    "tests/test_report_config_run_entry.py::test_run_records_the_run_entry_config",
    "tests/test_reprocess_delete_r8.py::test_nonsensitivity_explicit_local_execution_mode_is_not_overridden",
    "tests/test_reprocess_delete_r8.py::test_nonsensitivity_failed_scoped_delete_raises_instead_of_consolidating_stale",
    "tests/test_reprocess_rebuild_invalidation.py::test_reprocess_consolidate_inprocess_preserves_processed",
    "tests/test_reprocess_rebuild_invalidation.py::test_reprocess_regenerate_slurm_route_clears_flags_and_logs",
    "tests/test_reprocess_rebuild_invalidation.py::test_reprocess_regenerate_slurm_route_clears_log_nonsensitivity",
    "tests/test_sensitivity_submit_stamps_master.py::test_direct_sensitivity_submit_stamps_the_master",
    "tests/test_synth_02_multisim.py::test_isolated_fixture_does_not_perturb_session_tree",
    "tests/test_synth_04_multisim_with_snakemake.py::test_completed_default_run_leaves_no_scenario_directory_and_replans_nothing",
    "tests/test_synth_04_multisim_with_snakemake.py::test_export_scenario_status_is_read_only_against_a_removed_analysis",
    "tests/test_synth_04_multisim_with_snakemake.py::test_snakemake_workflow_concurrency_and_process_monitoring",
    "tests/test_synth_04_multisim_with_snakemake.py::test_snakemake_workflow_dry_run",
    "tests/test_synth_04_multisim_with_snakemake.py::test_snakemake_workflow_end_to_end",
    "tests/test_synth_05_sensitivity_analysis_with_snakemake.py::test_snakemake_sensitivity_workflow_dry_run",
    "tests/test_synth_05_sensitivity_analysis_with_snakemake.py::test_snakemake_sensitivity_workflow_execution",
    "tests/test_synth_06_sensitivity_analysis_triton_and_swmm_only.py::test_sensitivity_analysis_swmm_only_execution",
    "tests/test_synth_09_from_doi_run_proof.py::test_from_doi_reconstituted_bundle_runs_locally",
    "tests/test_synth_09_reprex_roundtrip.py::test_analysis_reprex_bundle_degenerate_dispatch",
    "tests/test_synth_09_reprex_roundtrip.py::test_reprex_roundtrip_carries_and_resolves_every_sweep_sheet_path_cell",
    "tests/test_synth_09_reprex_roundtrip.py::test_reprex_roundtrip_native_problem_pairs_and_amendments",
    "tests/test_synth_09_reprex_roundtrip.py::test_reprex_sif_digest_match_and_mismatch",
    "tests/test_synth_analysis_test_end_to_end.py::test_synth_analysis_test_sensitivity",
    "tests/test_synth_footprint_apply.py::test_a_triton_run_reads_the_adapter_owned_treated_dem",
    "tests/test_synth_fungibility_same_named_figures.py::test_same_named_figures_are_fungible",
    "tests/test_synth_manhole_table.py::test_a_coupling_node_without_a_row_refuses_at_run_entry_naming_the_toggle",
    "tests/test_synth_prebuilt_model_entry.py::test_a_prebuilt_copy_of_a_prepared_runs_triton_inputs_reproduces_that_run",
    "tests/test_synth_sensitivity_csv_row_rerun.py::test_empty_independent_vars_degenerate_case",
    "tests/test_synth_sensitivity_csv_row_rerun.py::test_fingerprint_files_written_on_first_invocation",
    "tests/test_synth_sensitivity_csv_row_rerun.py::test_fingerprint_idempotent_when_csv_unchanged",
    "tests/test_synth_sensitivity_csv_row_rerun.py::test_helper_returns_false_on_unchanged_repeat_call",
    "tests/test_workflow_rerun_triggers_empirical.py::test_rerun_triggers_multi_sim_add_remove",
)


def test_override_isolated_set_equals_the_committed_list():
    """Property: the nodes the census classifies ``override-isolated`` equal ``OVERRIDE_ISOLATED_NODE_IDS``.

    Class: every collected node in ``tests/`` that reaches a workflow run. Why it is required: the class marks the
    tests that pay for a private tree, and nothing else in the suite reds when one is added. What kills it: a new
    test calling a case factory with a literal ``start_from_scratch=True`` or a clone helper, a test that leaves the
    class without its list entry being removed, or a collection narrowed by ini ``addopts`` or a conftest hook (the
    ``deselected == 0`` assertion guards that; the collecting child strips the parent's ``-m``, ``-k``,
    ``PYTEST_ADDOPTS`` and xdist variables, so those never reach it). A second correct implementation under which it
    still passes: one that reads the census artifact instead of collecting, since only the two id sets are compared.
    """
    report = _collect_in_child()
    assert report["deselected"] == 0, (
        f"the collecting child deselected {report['deselected']} item(s); a narrowed collection hides nodes from "
        "the comparison. Look for -m/-k/--deselect in pytest addopts or in conftest hooks."
    )
    measured = {n["id"] for n in report["nodes"] if n["sites"] and n["tree"] == _TREE_OVERRIDE_ISOLATED}
    committed = set(OVERRIDE_ISOLATED_NODE_IDS)
    assert len(committed) == len(OVERRIDE_ISOLATED_NODE_IDS), "OVERRIDE_ISOLATED_NODE_IDS lists a node id twice"
    added = sorted(measured - committed)
    removed = sorted(committed - measured)
    assert not added and not removed, (
        "the override-isolated set changed.\n"
        f"  new (build the tree from a golden or the shared cache, or add the id to the list): {added}\n"
        f"  stale (no longer override-isolated or no longer collected; remove the id from the list): {removed}"
    )
