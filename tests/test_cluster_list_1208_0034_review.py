"""Reviewer controls for change 1208-0034 (uncommitted)."""

from __future__ import annotations

import subprocess

from tests import _cluster_membership as cm
from tests.test_build_request_census import _collect_in_child
from tests.test_cluster_membership import _members_whose_cluster_sites_are_all_exempt

NODE = (
    "tests/test_synth_04_multisim_with_snakemake.py"
    "::test_export_scenario_status_is_read_only_against_a_removed_analysis"
)

_COMBINE_NODES_WITH_STUBBED_SWEEP = (
    "tests/test_combine_bundle.py::test_blocking_aborts",
    "tests/test_combine_bundle.py::test_requires_two_bundles",
    "tests/test_combine_zip_io.py::test_a_combine_leaves_every_input_directory_and_zip_unchanged",
    "tests/test_combine_zip_io.py::test_a_directory_and_a_zip_of_the_same_bundle_give_identical_combined_root_files",
    "tests/test_combine_zip_io.py::test_a_failed_render_leaves_no_output_and_no_working_folder",
    "tests/test_combine_zip_io.py::test_a_metadata_only_member_zip_is_refused_before_the_working_folder_or_output_exists",
    "tests/test_combine_zip_io.py::test_a_zip_input_that_is_not_a_bundle_archive_is_refused_with_a_clear_error",
    "tests/test_combine_zip_io.py::test_an_input_without_a_manifest_is_reported_by_the_bundle_loader_and_leaves_no_working_folder",
    "tests/test_combine_zip_io.py::test_an_output_ending_zip_is_used_as_given_and_a_rerun_replaces_it_without_a_partial",
    "tests/test_combine_zip_io.py::test_each_child_tree_is_opened_once_across_the_combine",
    "tests/test_combine_zip_io.py::test_from_zip_unpacks_root_files_and_each_members_render_set_with_refreshed_figures[False]",
    "tests/test_combine_zip_io.py::test_from_zip_unpacks_root_files_and_each_members_render_set_with_refreshed_figures[True]",
    "tests/test_combine_zip_io.py::test_read_models_are_identical_between_full_members_and_the_render_set",
    "tests/test_combine_zip_io.py::test_regenerate_report_on_an_archive_handle_and_on_from_zip_render_in_the_unpacked_folder",
    "tests/test_combine_zip_io.py::test_report_from_bundle_routes_a_combined_zip_to_combinedbundle",
    "tests/test_combine_zip_io.py::test_the_combined_zip_is_deterministic_for_one_set_of_inputs",
    "tests/test_combine_zip_io.py::test_the_default_output_is_one_zip_with_member_zips_root_files_and_refreshed_figures",
    "tests/test_combine_zip_io.py::test_the_working_folder_holds_the_render_set_and_the_unzipped_output_holds_full_members",
    "tests/test_combine_zip_io.py::test_two_inputs_with_one_experiment_id_get_distinct_child_folders",
    "tests/test_combine_zip_io.py::test_unzipped_replaces_an_existing_folder_and_holds_refreshed_figures_over_full_members",
    "tests/test_combine_zip_output_reviewer.py::test_combine_command_called_from_python_passes_real_values_for_every_option",
    "tests/test_cross_solver_provenance_reviewer.py::test_a_one_pin_two_builds_refusal_precedes_the_merge_and_every_write_and_no_flag_waives_it[date-False]",
    "tests/test_cross_solver_provenance_reviewer.py::test_a_one_pin_two_builds_refusal_precedes_the_merge_and_every_write_and_no_flag_waives_it[date-True]",
    "tests/test_cross_solver_provenance_reviewer.py::test_a_one_pin_two_builds_refusal_precedes_the_merge_and_every_write_and_no_flag_waives_it[sha-False]",
    "tests/test_cross_solver_provenance_reviewer.py::test_a_one_pin_two_builds_refusal_precedes_the_merge_and_every_write_and_no_flag_waives_it[sha-True]",
)


def test_old_catalogue_row_is_flagged_on_the_real_tree():
    report = _collect_in_child()
    old = subprocess.run(
        ["git", "show", f"6c60e12f:{cm.CATALOGUE_PATH}"], cwd=cm.ROOT, capture_output=True, text=True, check=True
    ).stdout
    catalogue = cm.read_catalogue(old, cm.ROOT)
    evidence = cm.read_evidence((cm.ROOT / cm.EVIDENCE_PATH).read_text(encoding="utf-8"))
    assert NODE in {r["id"] for r in catalogue}
    # Reviewer finding F7 (xarray reviewer scratch, round 4): the old catalogue lists the combine nodes below, and the
    # exemption rows added for them (a `scheduler_binaries_absent` stub of the squeue call in the combine sweep) make
    # their cluster sites all-exempt, so they are flagged beside NODE. A change that adds or removes one exempt node
    # changes this list and turns the test red.
    flagged = _members_whose_cluster_sites_are_all_exempt(report, evidence, catalogue, cm.ROOT)
    assert flagged == sorted([NODE, *_COMBINE_NODES_WITH_STUBBED_SWEEP])
