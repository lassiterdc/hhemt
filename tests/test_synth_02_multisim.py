"""Synthetic-model multi-sim tier: run the synth multi-sim analysis's sims concurrently,
process and consolidate a finished golden tree, and check that reprocessing a clone
leaves the tree it was cloned from untouched."""

import pytest

import tests.utils_for_testing as tst_ut
from tests.fixtures.golden_trees import construct_golden_analysis


def _prepare_and_run_sims_concurrently(analysis):
    """Prepare every scenario and run every sim concurrently, unprocessed.

    Called by ``test_run_multisim_concurrently``, which owns its producer this way: it
    runs a per-test ``tmp_path`` tree (a0571450) rather than reading a cache that an
    earlier test may or may not have run. The processing test owns its producer through
    ``golden_multisim_analysis`` instead, which extracts a finished tree.
    """
    analysis._system.compile_TRITON_SWMM(recompile_if_already_done_successfully=False)
    prepare_scenario_launchers = analysis.retrieve_prepare_scenario_launchers(
        overwrite_scenario_if_already_set_up=True, verbose=True
    )
    analysis.run_python_functions_concurrently(prepare_scenario_launchers)
    launch_functions = analysis._create_launchable_sims(pickup_where_leftoff=False, verbose=True)
    analysis.run_simulations_concurrently(launch_functions, verbose=True)


# test_run_multisim_concurrently compiles, prepares scenarios and runs concurrent sims in its own body, so it depends on
# the compiled TRITON-SWMM CPU binaries. synth_multi_sim carries toggle_triton_model=True, so preparing its scenarios
# also needs the SHARED TRITON-only build, which only triton_only_cpu_compiled (or the test_synth_00 TEST) produces.
# Requesting both applies their skip-vs-hard-fail gate; see test_synth_00_compile_models for that contract. The
# processing and clone tests below read a golden tree and need neither.
@pytest.mark.contract("multisim-concurrent-run")
@pytest.mark.usefixtures("tritonswmm_cpu_compiled", "triton_only_cpu_compiled")
def test_run_multisim_concurrently(synth_multi_sim_analysis):
    """Simulation-bearing because: it runs several real simulations at once and checks every scenario ran."""
    analysis = synth_multi_sim_analysis
    _prepare_and_run_sims_concurrently(analysis)

    tst_ut.assert_system_setup(analysis)
    tst_ut.assert_scenarios_setup(analysis)
    tst_ut.assert_scenarios_run(analysis)


@pytest.mark.contract("multisim-processing-and-clone-isolation")
def test_concurrently_process_scenario_timeseries(golden_extractor):
    # The golden is configured for the write-through, so consolidating its processed series with no allocation record
    # needs the two-pass fallback, which this test exercises (it processes every scenario itself, then consolidates).
    system_dir = golden_extractor("multisim")
    cfg = system_dir / "analysis_config.yaml"
    cfg.write_text(cfg.read_text() + "toggle_timeseries_two_pass_fallback: true\n")
    analysis = construct_golden_analysis(system_dir)
    enabled_models = tst_ut.get_enabled_model_types(analysis)

    for event_iloc in analysis.df_sims.index:
        proc = analysis._retrieve_sim_run_processing_object(event_iloc)

        for model_type in enabled_models:
            if model_type == "tritonswmm":
                proc.write_timeseries_outputs(which="both", model_type=model_type, override_clear_raw="none")
            elif model_type == "triton":
                proc.write_timeseries_outputs(which="TRITON", model_type=model_type, override_clear_raw="none")
            elif model_type == "swmm":
                proc.write_timeseries_outputs(which="SWMM", model_type=model_type, override_clear_raw="none")

        for model_type in enabled_models:
            if model_type == "tritonswmm":
                proc.write_summary_outputs(
                    which="both",
                    model_type=model_type,
                )
            elif model_type == "triton":
                proc.write_summary_outputs(
                    which="TRITON",
                    model_type=model_type,
                )
            elif model_type == "swmm":
                proc.write_summary_outputs(
                    which="SWMM",
                    model_type=model_type,
                )

    analysis._update_log()

    tst_ut.assert_timeseries_processed(analysis)
    for model_type in enabled_models:
        tst_ut.assert_model_outputs_processed(analysis, model_type)

    # consolidate_to_datatree takes no overwrite parameter, and it returns early, without
    # writing, when the store already exists and is complete and current. Delete the store
    # first so this regenerate-and-check pattern always exercises the writer.
    if analysis.analysis_paths.analysis_datatree_zarr.exists():
        import shutil

        shutil.rmtree(analysis.analysis_paths.analysis_datatree_zarr)
    analysis.process.consolidate_to_datatree()

    assert analysis.analysis_paths.analysis_datatree_zarr.exists(), (
        "analysis_datatree.zarr was not produced by consolidate_to_datatree()"
    )


@pytest.mark.requires_snakemake_subprocess
@pytest.mark.rivanna_only
@pytest.mark.contract("multisim-processing-and-clone-isolation")
def test_isolated_fixture_does_not_perturb_session_tree(golden_multisim_analysis, tmp_path):
    """States the copy-on-read contract: a destructive op on a clone made by ``clone_analysis_to_tmp``
    (the helper the ``*_isolated`` fixtures use) writes no file under the analysis directory it was cloned from.

    The tree cloned from is the multisim golden, so no solver is compiled or run."""
    from tests._failing_fixture_helpers import clone_analysis_to_tmp

    session_dir = golden_multisim_analysis.analysis_paths.analysis_dir

    def _files(root):
        return sorted(
            (str(p.relative_to(root)), p.stat().st_size, p.stat().st_mtime_ns, p.stat().st_ino)
            for p in root.rglob("*")
            if p.is_file() and not p.is_symlink()
        )

    before = _files(session_dir)
    a = clone_analysis_to_tmp(golden_multisim_analysis, tmp_path)
    a.reprocess(
        start_with="consolidate",
        execution_mode="local",
        regenerate_existing=True,
        verbose=False,
    )
    after = _files(session_dir)
    assert before == after, "isolated reprocess leaked into the session tree"
    assert a.analysis_paths.analysis_dir != session_dir, "clone shares the session dir"
