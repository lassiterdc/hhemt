# Admission sink table

The first three sinks retain the compile guard's public boundary:

1. `hhemt.system:TRITONSWMM_system.compile_TRITON_SWMM`
2. `hhemt.system:TRITONSWMM_system.compile_TRITON_only`
3. `hhemt.system:TRITONSWMM_system.compile_SWMM`

List the Python launch-layer call sites, without importing product modules or executing a command from them:

```sh
python3 tests/test_admission_sink_table.py --list
```

`tests/test_admission_sink_table.py::test_sink_table_equals_the_listing` compares the row population with that command's listing function, including duplicates. A site names its file, the qualified function that holds the call, and the call's ordinal among that function's launch-layer calls in source order, as `path::Function.name#ordinal`; a call outside every definition belongs to `<module>`. A line number names no site. Update the ordinal when a call is added to or removed from its function, and review the disposition when behavior changes.

A sink column names the configured project callable that owns the operation (the nearest importable enclosing callable for a nested launcher). Non-launching means no model/build/workflow launch or remote request: local identity/status inspection, cleanup, or a dry run. Such probes may start an inspection subprocess; they are deliberately not a global patch of subprocess.run, which would also block pytest's own collection and mocked tooling tests. SDK constructors and request builders are listed even when they do not themselves make a request. The census resolves imported module/function aliases, subprocess invocation APIs, os.exec variants, HTTP and Snakemake module calls, and the SDK receiver methods declared in the listing code. It is static, not a sandbox: dynamically obtained callables, a new client receiver spelling, string-generated scripts and native libraries need code review. No direct os.exec or Snakemake Python-API calls currently occur; Snakemake CLI calls are in the subprocess rows.

The configuration pins pytest-admission 0.2.1, which reads the isolated-node table list and D's matrix-expanded shard arguments. `tests/simulation_list.txt` holds the reviewed seed of exact node ids, with no patterns; `simulation_lists` declares that file. The registry marks the tests this run adds or edits. The process-concurrency monitoring test is enabled but explicitly deselected from H and the laptop Snakemake-subprocess recipe (TCP-G13 Q1); the coordinator's admission record must retain it as a gap because no configured CI source selects it. The other twelve conditional skips in T12 retain their conditions. The developer regenerates uv.lock and the coordinator alone writes admission_record.json through the plugin command, then commits the record before the first admission check.

| Site | Sink or disposition | Reason |
|---|---|---|
| `src/hhemt/_worktree_guard.py::_checkout_root_of_cwd#1` | non-launching | Reads checkout root with git. |
| `src/hhemt/analysis.py::_capture_binary_provenance#1` | non-launching | Captures binary version provenance. |
| `src/hhemt/analysis.py::TRITONSWMM_analysis._invoke_snakemake_cleanup_metadata#1` | non-launching | Snakemake metadata cleanup, not workflow execution. |
| `src/hhemt/analysis.py::TRITONSWMM_analysis.render_report#1` | `hhemt.analysis:TRITONSWMM_analysis.render_report` | Runs report workflow. |
| `src/hhemt/analysis.py::TRITONSWMM_analysis.cancel#1` | non-launching | Reads accounting to find jobs for cancellation. |
| `src/hhemt/analysis.py::_probe_state#1` | non-launching | Tri-state liveness probe. |
| `src/hhemt/analysis.py::_run_no_raise#1` | non-launching | Cancellation/probe command wrapper, not submission. |
| `src/hhemt/bundle/_combine.py::_sweep_stale_working_folders#1` | non-launching | Reads live queue before stale-folder cleanup. |
| `src/hhemt/cache/keys.py::_first_line_of#1` | non-launching | Reads tool identity for cache key. |
| `src/hhemt/cache/keys.py::toolkit_sha#1` | non-launching | Reads toolkit commit. |
| `src/hhemt/container_labels.py::read_container_labels#1` | non-launching | Inspects container labels. |
| `src/hhemt/experiment_definition.py::_fetch_sdist_chunks#1` | `hhemt.experiment_definition:_fetch_sdist_chunks` | Fetches package-index metadata. |
| `src/hhemt/experiment_definition.py::_fetch_sdist_chunks#2` | `hhemt.experiment_definition:_fetch_sdist_chunks` | Streams source archive. |
| `src/hhemt/experiments.py::TRITON_SWMM_experiment._fetch_deposit_files#1` | `hhemt.experiments:TRITON_SWMM_experiment._fetch_deposit_files` | Reads Zenodo record. |
| `src/hhemt/experiments.py::TRITON_SWMM_experiment._fetch_deposit_files#2` | `hhemt.experiments:TRITON_SWMM_experiment._fetch_deposit_files` | Reads HydroShare resource. |
| `src/hhemt/experiments.py::TRITON_SWMM_experiment._download_hydroshare_bag#1` | `hhemt.experiments:TRITON_SWMM_experiment._download_hydroshare_bag` | Polls/downloads resource archive. |
| `src/hhemt/experiments.py::TRITON_SWMM_experiment._download_hydroshare_bag#2` | non-launching | Writes already downloaded response bytes locally. |
| `src/hhemt/experiments.py::TRITON_SWMM_experiment._fetch_single_hydroshare_zip#1` | `hhemt.experiments:TRITON_SWMM_experiment._fetch_single_hydroshare_zip` | Obtains resource for direct zip fetch. |
| `src/hhemt/experiments.py::TRITON_SWMM_experiment._fetch_single_hydroshare_zip#2` | `hhemt.experiments:TRITON_SWMM_experiment._fetch_single_hydroshare_zip` | Lists remote files. |
| `src/hhemt/experiments.py::TRITON_SWMM_experiment._fetch_single_hydroshare_zip#3` | `hhemt.experiments:TRITON_SWMM_experiment._fetch_single_hydroshare_zip` | Downloads resource file. |
| `src/hhemt/experiments.py::TRITON_SWMM_experiment._fetch_file_by_url#1` | `hhemt.experiments:TRITON_SWMM_experiment._fetch_file_by_url` | Downloads URL. |
| `src/hhemt/experiments.py::TRITON_SWMM_experiment._connect_to_hydroshare#1` | non-launching | Constructs anonymous client; validation request follows separately. |
| `src/hhemt/experiments.py::TRITON_SWMM_experiment._connect_to_hydroshare#2` | `hhemt.experiments:TRITON_SWMM_experiment._connect_to_hydroshare` | Validates public resource remotely. |
| `src/hhemt/experiments.py::TRITON_SWMM_experiment._connect_to_hydroshare#3` | `hhemt.experiments:TRITON_SWMM_experiment._connect_to_hydroshare` | Authenticates credentialed client. |
| `src/hhemt/experiments.py::TRITON_SWMM_experiment._connect_to_hydroshare#4` | `hhemt.experiments:TRITON_SWMM_experiment._connect_to_hydroshare` | Validates credentialed resource. |
| `src/hhemt/experiments.py::TRITON_SWMM_experiment._connect_to_hydroshare#5` | `hhemt.experiments:TRITON_SWMM_experiment._connect_to_hydroshare` | Interactive sign-in. |
| `src/hhemt/export_scenario_status.py::gather_hpc_partition_info#1` | non-launching | Discovers status tool availability. |
| `src/hhemt/export_scenario_status.py::gather_hpc_partition_info#2` | non-launching | Reads partition inventory. |
| `src/hhemt/export_scenario_status.py::gather_hpc_partition_info#3` | non-launching | Reads partition details. |
| `src/hhemt/export_scenario_status.py::gather_hpc_partition_info#4` | non-launching | Reads GPU partition inventory. |
| `src/hhemt/globus_transfer.py::GlobusTransferManager.transfer#1` | `hhemt.globus_transfer:GlobusTransferManager.transfer` | Submits transfer. |
| `src/hhemt/globus_transfer.py::GlobusTransferManager.transfer#2` | `hhemt.globus_transfer:GlobusTransferManager.transfer` | Resubmits transfer after consent. |
| `src/hhemt/globus_transfer.py::GlobusTransferManager.wait#1` | `hhemt.globus_transfer:GlobusTransferManager.wait` | Polls remote transfer status. |
| `src/hhemt/globus_transfer.py::GlobusTransferManager._get_authenticated_client#1` | non-launching | Constructs OAuth client. |
| `src/hhemt/globus_transfer.py::GlobusTransferManager._get_authenticated_client#2` | non-launching | Initializes local OAuth flow parameters. |
| `src/hhemt/globus_transfer.py::GlobusTransferManager._get_authenticated_client#3` | non-launching | Builds authorization URL. |
| `src/hhemt/globus_transfer.py::GlobusTransferManager._get_authenticated_client#4` | `hhemt.globus_transfer:GlobusTransferManager._get_authenticated_client` | Exchanges authorization code remotely. |
| `src/hhemt/globus_transfer.py::GlobusTransferManager._get_authenticated_client#5` | non-launching | Constructs transfer client with authorizer. |
| `src/hhemt/invalidating_fixes_skew.py::fetch_remote_registry#1` | non-launching | Builds request object without opening it. |
| `src/hhemt/invalidating_fixes_skew.py::fetch_remote_registry#2` | `hhemt.invalidating_fixes_skew:fetch_remote_registry` | Reads remote registry. |
| `src/hhemt/provenance.py::_describe_version#1` | non-launching | Reads version from git. |
| `src/hhemt/provenance.py::_is_dirty#1` | non-launching | Reads dirty status. |
| `src/hhemt/publishing.py::_ZenodoTarget.publish#1` | non-launching | Constructs HTTP session. |
| `src/hhemt/publishing.py::_ZenodoTarget.publish#2` | `hhemt.publishing:_ZenodoTarget.publish` | Creates remote draft. |
| `src/hhemt/publishing.py::_ZenodoTarget.publish#3` | `hhemt.publishing:_ZenodoTarget.publish` | Updates metadata. |
| `src/hhemt/publishing.py::_ZenodoTarget.publish#4` | `hhemt.publishing:_ZenodoTarget.publish` | Initializes file upload. |
| `src/hhemt/publishing.py::_ZenodoTarget.publish#5` | `hhemt.publishing:_ZenodoTarget.publish` | Uploads file content. |
| `src/hhemt/publishing.py::_ZenodoTarget.publish#6` | `hhemt.publishing:_ZenodoTarget.publish` | Commits file upload. |
| `src/hhemt/publishing.py::_ZenodoTarget.publish#7` | `hhemt.publishing:_ZenodoTarget.publish` | Publishes draft. |
| `src/hhemt/publishing.py::_ZenodoTarget.publish#8` | `hhemt.publishing:_ZenodoTarget.publish` | Reads published record. |
| `src/hhemt/publishing.py::_ZenodoTarget._backfill_software_edge#1` | `hhemt.publishing:_ZenodoTarget._backfill_software_edge` | Updates related software record. |
| `src/hhemt/publishing.py::_HydroShareTarget.publish#1` | `hhemt.publishing:_HydroShareTarget.publish` | Authenticates HydroShare client. |
| `src/hhemt/publishing.py::_HydroShareTarget.publish#2` | `hhemt.publishing:_HydroShareTarget.publish` | Creates resource. |
| `src/hhemt/publishing.py::_HydroShareTarget.publish#3` | `hhemt.publishing:_HydroShareTarget.publish` | Uploads resource file. |
| `src/hhemt/publishing.py::_HydroShareTarget.publish#4` | `hhemt.publishing:_HydroShareTarget.publish` | Saves remote metadata. |
| `src/hhemt/publishing.py::_HydroShareTarget.publish#5` | `hhemt.publishing:_HydroShareTarget.publish` | Makes remote resource public. |
| `src/hhemt/recompute.py::_in_git_checkout#1` | non-launching | Checks git checkout. |
| `src/hhemt/recompute.py::_repo_is_shallow#1` | non-launching | Checks shallow history. |
| `src/hhemt/recompute.py::_sha_exists#1` | non-launching | Checks commit existence. |
| `src/hhemt/recompute.py::_is_scope_pre_fix#1` | non-launching | Reads commit ancestry. |
| `src/hhemt/report_renderers/cross_experiment_compatibility.py::_derive_version_from_sha#1` | non-launching | Derives version label from git. |
| `src/hhemt/retrieval/descriptors/__init__.py::read_json#1` | `hhemt.retrieval.descriptors:read_json` | Reads a source catalog response over the network. |
| `src/hhemt/retrieval/descriptors/__init__.py::download#1` | `hhemt.retrieval.descriptors:download` | Streams a source file over the network. |
| `src/hhemt/retrieval/descriptors/noaa_crm.py::fetch#1` | `hhemt.retrieval.descriptors.noaa_crm:fetch` | Reads the NOAA coverage capabilities over the network. |
| `src/hhemt/run_simulation.py::probe_slurm_planned_seconds#1` | non-launching | Reads scheduler planned time. |
| `src/hhemt/run_simulation.py::probe_slurm_planned_seconds#2` | non-launching | Reads scheduler planned-time fallback. |
| `src/hhemt/run_simulation.py::run_image_stage#1` | `hhemt.run_simulation:run_image_stage` | Runs a HEC-RAS provision stage in its image outside a run. |
| `src/hhemt/run_simulation.py::TRITONSWMM_run._create_subprocess_sim_run_launcher.launcher#1` | `hhemt.run_simulation:TRITONSWMM_run._create_subprocess_sim_run_launcher` | Returned closure starts simulation runner. |
| `src/hhemt/run_simulation_runner.py::_run_slurm_command#1` | non-launching | Reads scheduler budget/status. |
| `src/hhemt/run_simulation_runner.py::_read_launched_step_id#1` | non-launching | Discovers launched step id. |
| `src/hhemt/run_simulation_runner.py::main#1` | `hhemt.run_simulation_runner:main` | Starts solver process. |
| `src/hhemt/scenario.py::require_triton_reading_key#1` | non-launching | Reads source commit. |
| `src/hhemt/scenario.py::require_triton_reading_key#2` | non-launching | Checks required solver ancestry. |
| `src/hhemt/sensitivity_analysis.py::TRITONSWMM_sensitivity_analysis.render_report#1` | `hhemt.sensitivity_analysis:TRITONSWMM_sensitivity_analysis.render_report` | Runs report workflow. |
| `src/hhemt/setup_workflow.py::main#1` | non-launching | Inspects container before setup. |
| `src/hhemt/sif/driver.py::run_build_dag#1` | `hhemt.sif.driver:run_build_dag` | Runs container-build DAG. |
| `src/hhemt/sif/driver.py::detach#1` | `hhemt.sif.driver:detach` | Starts detached container build. |
| `src/hhemt/sif/pins.py::resolve_full_sha#1` | non-launching | Resolves git ref. |
| `src/hhemt/sif/plan.py::plan_sif_set#1` | non-launching | Reads dirty status before plan. |
| `src/hhemt/sif/transaction.py::_inspect_labels#1` | non-launching | Inspects container labels. |
| `src/hhemt/sif/transaction.py::build_transaction#1` | non-launching | Archives source into staging bytes. |
| `src/hhemt/sif/transaction.py::build_transaction#2` | non-launching | Unpacks local staged archive. |
| `src/hhemt/sif/transaction.py::build_transaction#3` | `hhemt.sif.transaction:build_transaction` | Builds container. |
| `src/hhemt/slurm_job_recovery.py::recover_rows#1` | non-launching | Reads scheduler accounting for recovery. |
| `src/hhemt/slurm_liveness.py::_slurm_job_is_live#1` | non-launching | Reads job liveness. |
| `src/hhemt/slurm_liveness.py::_sacct_states_batched#1` | non-launching | Reads accounting states. |
| `src/hhemt/subprocess_utils.py::run_subprocess_with_tee#1` | `hhemt.subprocess_utils:run_subprocess_with_tee` | Starts delegated command. |
| `src/hhemt/suite/_runner.py::_git#1` | non-launching | Reads git metadata. |
| `src/hhemt/suite/_runner.py::collect#1` | non-launching | Collection only; no test bodies or fixtures. |
| `src/hhemt/suite/_runner.py::warm#1` | `hhemt.suite._runner:warm` | Runs warm-up tests. |
| `src/hhemt/suite/_runner.py::_sibling_resolution#1` | non-launching | Checks imported package location. |
| `src/hhemt/suite/_runner.py::_run_pytest_child#1` | `hhemt.suite._runner:_run_pytest_child` | Runs test process. |
| `src/hhemt/surface/ingest.py::prefetch_surface_inputs#1` | non-launching | The matched call is an append to a local list named `requests`, which the census reads as the HTTP module; no network call is made here, and the descriptor network reads are the retrieval sink rows above. |
| `src/hhemt/system.py::TRITONSWMM_system._download_tritonswmm_source._run_step#1` | `hhemt.system:TRITONSWMM_system._download_tritonswmm_source` | Fetches source through git. |
| `src/hhemt/system.py::TRITONSWMM_system._verify_tritonswmm_pin._rev_parse#1` | non-launching | Resolves configured source pin. |
| `src/hhemt/system.py::TRITONSWMM_system._capture_tritonswmm_provenance#1` | non-launching | Reads producing source commit. |
| `src/hhemt/system.py::TRITONSWMM_system._capture_tritonswmm_provenance#2` | non-launching | Reads producing commit date. |
| `src/hhemt/system.py::TRITONSWMM_system._capture_target_producing_sha#1` | non-launching | Reads target source commit. |
| `src/hhemt/system.py::TRITONSWMM_system._capture_swmm_provenance#1` | non-launching | Reads standalone source commit. |
| `src/hhemt/system.py::TRITONSWMM_system._compile_backend_locked#1` | `hhemt.system:TRITONSWMM_system._compile_backend_locked` | Executes coupled compile script. |
| `src/hhemt/system.py::TRITONSWMM_system._compile_triton_only_backend_locked#1` | `hhemt.system:TRITONSWMM_system._compile_triton_only_backend_locked` | Executes TRITON-only compile script. |
| `src/hhemt/system.py::TRITONSWMM_system._compile_SWMM_locked#1` | `hhemt.system:TRITONSWMM_system._compile_SWMM_locked` | Executes standalone compile script. |
| `src/hhemt/utils.py::fast_rmtree#1` | non-launching | Removes local directory on Windows. |
| `src/hhemt/utils.py::fast_rmtree#2` | non-launching | Removes local directory on POSIX. |
| `src/hhemt/utils.py::run_bash_script#1` | `hhemt.utils:run_bash_script` | Submits script to scheduler. |
| `src/hhemt/validation.py::running_identity#1` | non-launching | Reads running source identity. |
| `src/hhemt/validation.py::running_identity#2` | non-launching | Reads running source dirty status. |
| `src/hhemt/workflow.py::_squeue_live_jobids#1` | non-launching | Reads queue by workflow UUID. |
| `src/hhemt/workflow.py::SnakemakeWorkflowBuilder._check_and_clear_snakemake_lock#1` | non-launching | Clears workflow lock, not execution. |
| `src/hhemt/workflow.py::SnakemakeWorkflowBuilder._recover_inflight_via_comment#1` | non-launching | Recovers job ids from accounting comments. |
| `src/hhemt/workflow.py::SnakemakeWorkflowBuilder.run_snakemake_local#1` | `hhemt.workflow:SnakemakeWorkflowBuilder.run_snakemake_local` | Executes local workflow. |
| `src/hhemt/workflow.py::SnakemakeWorkflowBuilder._run_snakemake_slurm_detached#1` | `hhemt.workflow:SnakemakeWorkflowBuilder._run_snakemake_slurm_detached` | Starts detached workflow driver. |
| `src/hhemt/workflow.py::SnakemakeWorkflowBuilder._validate_batch_job_dry_run#1` | non-launching | Validates submission with dry run. |
| `src/hhemt/workflow.py::SnakemakeWorkflowBuilder._wait_for_slurm_job_completion#1` | non-launching | Polls queue completion. |
| `src/hhemt/workflow.py::SnakemakeWorkflowBuilder._wait_for_slurm_job_completion#2` | non-launching | Polls accounting completion. |
| `src/hhemt/workflow.py::SnakemakeWorkflowBuilder._submit_single_job_workflow#1` | `hhemt.workflow:SnakemakeWorkflowBuilder._submit_single_job_workflow` | Submits workflow job. |
| `src/hhemt/workflow.py::SnakemakeWorkflowBuilder._deprecated_submit_batch_job_workflow#1` | `hhemt.workflow:SnakemakeWorkflowBuilder._deprecated_submit_batch_job_workflow` | Submits the batch workflow job. |
| `src/hhemt/workflow.py::SnakemakeWorkflowBuilder._submit_tmux_workflow#1` | non-launching | Checks tmux availability. |
| `src/hhemt/workflow.py::SnakemakeWorkflowBuilder._submit_tmux_workflow#2` | non-launching | Checks existing session. |
| `src/hhemt/workflow.py::SnakemakeWorkflowBuilder._submit_tmux_workflow#3` | `hhemt.workflow:SnakemakeWorkflowBuilder._submit_tmux_workflow` | Creates detached workflow session. |
| `src/hhemt/workflow.py::SnakemakeWorkflowBuilder._submit_tmux_workflow#4` | `hhemt.workflow:SnakemakeWorkflowBuilder._submit_tmux_workflow` | Sends workflow command into session. |
| `src/hhemt/workflow.py::SnakemakeWorkflowBuilder._submit_tmux_workflow#5` | non-launching | Cleans failed session. |
| `src/hhemt/workflow.py::SnakemakeWorkflowBuilder._get_snakemake_pid_from_tmux#1` | non-launching | Reads pane processes. |
| `src/hhemt/workflow.py::SnakemakeWorkflowBuilder._get_snakemake_pid_from_tmux.find_snakemake_in_descendants#1` | non-launching | Reads child process ids. |
| `src/hhemt/workflow.py::SnakemakeWorkflowBuilder._get_snakemake_pid_from_tmux.find_snakemake_in_descendants#2` | non-launching | Reads child command lines. |
| `src/hhemt/workflow.py::SnakemakeWorkflowBuilder._workflow_has_live_slurm_jobs#1` | non-launching | Reads workflow accounting state. |
| `src/hhemt/workflow.py::SnakemakeWorkflowBuilder._wait_for_tmux_session_completion#1` | non-launching | Polls session existence. |
| `src/hhemt/workflow.py::SnakemakeWorkflowBuilder._wait_for_tmux_session_completion#2` | non-launching | Cleans completed session. |
| `src/hhemt/workflow.py::SnakemakeWorkflowBuilder._wait_for_tmux_session_completion#3` | non-launching | Cleans session after wait. |
| `src/hhemt/workflow.py::SnakemakeWorkflowBuilder.submit_reprocess_workflow#1` | `hhemt.workflow:SnakemakeWorkflowBuilder.submit_reprocess_workflow` | Runs reprocessing workflow. |
| `src/hhemt/workflow.py::SnakemakeWorkflowBuilder.submit_reprocess_workflow#2` | `hhemt.workflow:SnakemakeWorkflowBuilder.submit_reprocess_workflow` | Starts detached reprocessing workflow. |
| `src/hhemt/workflow.py::SnakemakeWorkflowBuilder.submit_static_plots_workflow#1` | `hhemt.workflow:SnakemakeWorkflowBuilder.submit_static_plots_workflow` | Runs static-plot workflow. |
| `src/hhemt/workflow.py::SnakemakeWorkflowBuilder.submit_static_plots_workflow#2` | `hhemt.workflow:SnakemakeWorkflowBuilder.submit_static_plots_workflow` | Starts detached static-plot workflow. |
| `src/hhemt/workflow.py::SnakemakeWorkflowBuilder._tmux_session_is_live#1` | non-launching | Probes tmux session liveness. |
| `src/hhemt/workflow.py::SnakemakeWorkflowBuilder._orchestrator_liveness_gate#1` | non-launching | Probes orchestrator process existence. |
| `src/hhemt/workflow.py::SnakemakeWorkflowBuilder._submit_delete_snakemake#1` | `hhemt.workflow:SnakemakeWorkflowBuilder._submit_delete_snakemake` | Runs delete workflow. |
| `src/hhemt/workflow.py::SensitivityAnalysisWorkflowBuilder.submit_reprocess_workflow#1` | `hhemt.workflow:SensitivityAnalysisWorkflowBuilder.submit_reprocess_workflow` | Runs sensitivity reprocessing workflow. |
| `src/hhemt/workflow.py::SensitivityAnalysisWorkflowBuilder.submit_reprocess_workflow#2` | `hhemt.workflow:SensitivityAnalysisWorkflowBuilder.submit_reprocess_workflow` | Starts detached sensitivity reprocessing workflow. |
