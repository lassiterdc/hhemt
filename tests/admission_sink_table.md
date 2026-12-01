# Admission sink table

The first three sinks retain the compile guard's public boundary:

1. `hhemt.system:TRITONSWMM_system.compile_TRITON_SWMM`
2. `hhemt.system:TRITONSWMM_system.compile_TRITON_only`
3. `hhemt.system:TRITONSWMM_system.compile_SWMM`

List the Python launch-layer call sites, without importing product modules or executing a command from them:

```sh
python3 tests/test_admission_sink_table.py --list
```

`tests/test_admission_sink_table.py::test_sink_table_equals_the_listing` compares the row population with that command's listing function, including duplicates. Locations are source lines, not a second node-id list. Update the location when source moves and review the disposition when behavior changes.

A sink column names the configured project callable that owns the operation (the nearest importable enclosing callable for a nested launcher). Non-launching means no model/build/workflow launch or remote request: local identity/status inspection, cleanup, or a dry run. Such probes may start an inspection subprocess; they are deliberately not a global patch of subprocess.run, which would also block pytest's own collection and mocked tooling tests. SDK constructors and request builders are listed even when they do not themselves make a request. The census resolves imported module/function aliases, subprocess invocation APIs, os.exec variants, HTTP and Snakemake module calls, and the SDK receiver methods declared in the listing code. It is static, not a sandbox: dynamically obtained callables, a new client receiver spelling, string-generated scripts and native libraries need code review. No direct os.exec or Snakemake Python-API calls currently occur; Snakemake CLI calls are in the subprocess rows.

The configuration pins pytest-admission 0.2.1, which reads the isolated-node table list and D's matrix-expanded shard arguments. `tests/simulation_list.txt` holds the reviewed seed of exact node ids, with no patterns; `simulation_lists` declares that file. The registry marks the tests this run adds or edits. The process-concurrency monitoring test is enabled but explicitly deselected from H and the laptop Snakemake-subprocess recipe (TCP-G13 Q1); the coordinator's admission record must retain it as a gap because no configured CI source selects it. The other twelve conditional skips in T12 retain their conditions. The developer regenerates uv.lock and the coordinator alone writes admission_record.json through the plugin command, then commits the record before the first admission check.

| Site | Sink or disposition | Reason |
|---|---|---|
| `src/hhemt/_worktree_guard.py:57` | non-launching | Reads checkout root with git. |
| `src/hhemt/analysis.py:319` | non-launching | Captures binary version provenance. |
| `src/hhemt/analysis.py:1022` | non-launching | Snakemake metadata cleanup, not workflow execution. |
| `src/hhemt/analysis.py:4235` | `hhemt.analysis:TRITONSWMM_analysis.render_report` | Runs report workflow. |
| `src/hhemt/analysis.py:7970` | non-launching | Reads accounting to find jobs for cancellation. |
| `src/hhemt/analysis.py:8121` | non-launching | Tri-state liveness probe. |
| `src/hhemt/analysis.py:8163` | non-launching | Cancellation/probe command wrapper, not submission. |
| `src/hhemt/bundle/_combine.py:457` | non-launching | Reads live queue before stale-folder cleanup. |
| `src/hhemt/cache/keys.py:471` | non-launching | Reads tool identity for cache key. |
| `src/hhemt/cache/keys.py:618` | non-launching | Reads toolkit commit. |
| `src/hhemt/container_labels.py:90` | non-launching | Inspects container labels. |
| `src/hhemt/experiment_definition.py:510` | `hhemt.experiment_definition:_fetch_sdist_chunks` | Fetches package-index metadata. |
| `src/hhemt/experiment_definition.py:519` | `hhemt.experiment_definition:_fetch_sdist_chunks` | Streams source archive. |
| `src/hhemt/experiments.py:1332` | `hhemt.experiments:TRITON_SWMM_experiment._fetch_deposit_files` | Reads Zenodo record. |
| `src/hhemt/experiments.py:1361` | `hhemt.experiments:TRITON_SWMM_experiment._fetch_deposit_files` | Reads HydroShare resource. |
| `src/hhemt/experiments.py:1446` | `hhemt.experiments:TRITON_SWMM_experiment._download_hydroshare_bag` | Polls/downloads resource archive. |
| `src/hhemt/experiments.py:1449` | non-launching | Writes already downloaded response bytes locally. |
| `src/hhemt/experiments.py:1488` | `hhemt.experiments:TRITON_SWMM_experiment._fetch_single_hydroshare_zip` | Obtains resource for direct zip fetch. |
| `src/hhemt/experiments.py:1490` | `hhemt.experiments:TRITON_SWMM_experiment._fetch_single_hydroshare_zip` | Lists remote files. |
| `src/hhemt/experiments.py:1510` | `hhemt.experiments:TRITON_SWMM_experiment._fetch_single_hydroshare_zip` | Downloads resource file. |
| `src/hhemt/experiments.py:1602` | `hhemt.experiments:TRITON_SWMM_experiment._fetch_file_by_url` | Downloads URL. |
| `src/hhemt/experiments.py:1702` | non-launching | Constructs anonymous client; validation request follows separately. |
| `src/hhemt/experiments.py:1704` | `hhemt.experiments:TRITON_SWMM_experiment._connect_to_hydroshare` | Validates public resource remotely. |
| `src/hhemt/experiments.py:1720` | `hhemt.experiments:TRITON_SWMM_experiment._connect_to_hydroshare` | Authenticates credentialed client. |
| `src/hhemt/experiments.py:1721` | `hhemt.experiments:TRITON_SWMM_experiment._connect_to_hydroshare` | Validates credentialed resource. |
| `src/hhemt/experiments.py:1739` | `hhemt.experiments:TRITON_SWMM_experiment._connect_to_hydroshare` | Interactive sign-in. |
| `src/hhemt/export_scenario_status.py:98` | non-launching | Discovers status tool availability. |
| `src/hhemt/export_scenario_status.py:112` | non-launching | Reads partition inventory. |
| `src/hhemt/export_scenario_status.py:135` | non-launching | Reads partition details. |
| `src/hhemt/export_scenario_status.py:180` | non-launching | Reads GPU partition inventory. |
| `src/hhemt/globus_transfer.py:136` | `hhemt.globus_transfer:GlobusTransferManager.transfer` | Submits transfer. |
| `src/hhemt/globus_transfer.py:153` | `hhemt.globus_transfer:GlobusTransferManager.transfer` | Resubmits transfer after consent. |
| `src/hhemt/globus_transfer.py:177` | `hhemt.globus_transfer:GlobusTransferManager.wait` | Polls remote transfer status. |
| `src/hhemt/globus_transfer.py:233` | non-launching | Constructs OAuth client. |
| `src/hhemt/globus_transfer.py:257` | non-launching | Initializes local OAuth flow parameters. |
| `src/hhemt/globus_transfer.py:259` | non-launching | Builds authorization URL. |
| `src/hhemt/globus_transfer.py:265` | `hhemt.globus_transfer:GlobusTransferManager._get_authenticated_client` | Exchanges authorization code remotely. |
| `src/hhemt/globus_transfer.py:276` | non-launching | Constructs transfer client with authorizer. |
| `src/hhemt/invalidating_fixes_skew.py:82` | non-launching | Builds request object without opening it. |
| `src/hhemt/invalidating_fixes_skew.py:85` | `hhemt.invalidating_fixes_skew:fetch_remote_registry` | Reads remote registry. |
| `src/hhemt/provenance.py:98` | non-launching | Reads version from git. |
| `src/hhemt/provenance.py:186` | non-launching | Reads dirty status. |
| `src/hhemt/publishing.py:575` | non-launching | Constructs HTTP session. |
| `src/hhemt/publishing.py:585` | `hhemt.publishing:_ZenodoTarget.publish` | Creates remote draft. |
| `src/hhemt/publishing.py:610` | `hhemt.publishing:_ZenodoTarget.publish` | Updates metadata. |
| `src/hhemt/publishing.py:632` | `hhemt.publishing:_ZenodoTarget.publish` | Initializes file upload. |
| `src/hhemt/publishing.py:643` | `hhemt.publishing:_ZenodoTarget.publish` | Uploads file content. |
| `src/hhemt/publishing.py:654` | `hhemt.publishing:_ZenodoTarget.publish` | Commits file upload. |
| `src/hhemt/publishing.py:662` | `hhemt.publishing:_ZenodoTarget.publish` | Publishes draft. |
| `src/hhemt/publishing.py:673` | `hhemt.publishing:_ZenodoTarget.publish` | Reads published record. |
| `src/hhemt/publishing.py:707` | `hhemt.publishing:_ZenodoTarget._backfill_software_edge` | Updates related software record. |
| `src/hhemt/publishing.py:744` | `hhemt.publishing:_HydroShareTarget.publish` | Authenticates HydroShare client. |
| `src/hhemt/publishing.py:746` | `hhemt.publishing:_HydroShareTarget.publish` | Creates resource. |
| `src/hhemt/publishing.py:750` | `hhemt.publishing:_HydroShareTarget.publish` | Uploads resource file. |
| `src/hhemt/publishing.py:756` | `hhemt.publishing:_HydroShareTarget.publish` | Saves remote metadata. |
| `src/hhemt/publishing.py:757` | `hhemt.publishing:_HydroShareTarget.publish` | Makes remote resource public. |
| `src/hhemt/recompute.py:114` | non-launching | Checks git checkout. |
| `src/hhemt/recompute.py:127` | non-launching | Checks shallow history. |
| `src/hhemt/recompute.py:147` | non-launching | Checks commit existence. |
| `src/hhemt/recompute.py:193` | non-launching | Reads commit ancestry. |
| `src/hhemt/report_renderers/cross_experiment_compatibility.py:204` | non-launching | Derives version label from git. |
| `src/hhemt/run_simulation.py:309` | non-launching | Reads scheduler planned time. |
| `src/hhemt/run_simulation.py:323` | non-launching | Reads scheduler planned-time fallback. |
| `src/hhemt/run_simulation.py:2646` | `hhemt.run_simulation:TRITONSWMM_run._create_subprocess_sim_run_launcher` | Returned closure starts simulation runner. |
| `src/hhemt/run_simulation_runner.py:230` | non-launching | Reads scheduler budget/status. |
| `src/hhemt/run_simulation_runner.py:434` | non-launching | Discovers launched step id. |
| `src/hhemt/run_simulation_runner.py:934` | `hhemt.run_simulation_runner:main` | Starts solver process. |
| `src/hhemt/scenario.py:848` | non-launching | Reads source commit. |
| `src/hhemt/scenario.py:853` | non-launching | Checks required solver ancestry. |
| `src/hhemt/sensitivity_analysis.py:1908` | `hhemt.sensitivity_analysis:TRITONSWMM_sensitivity_analysis.render_report` | Runs report workflow. |
| `src/hhemt/setup_workflow.py:523` | non-launching | Inspects container before setup. |
| `src/hhemt/sif/driver.py:42` | `hhemt.sif.driver:run_build_dag` | Runs container-build DAG. |
| `src/hhemt/sif/driver.py:71` | `hhemt.sif.driver:detach` | Starts detached container build. |
| `src/hhemt/sif/pins.py:36` | non-launching | Resolves git ref. |
| `src/hhemt/sif/plan.py:71` | non-launching | Reads dirty status before plan. |
| `src/hhemt/sif/transaction.py:33` | non-launching | Inspects container labels. |
| `src/hhemt/sif/transaction.py:73` | non-launching | Archives source into staging bytes. |
| `src/hhemt/sif/transaction.py:80` | non-launching | Unpacks local staged archive. |
| `src/hhemt/sif/transaction.py:89` | `hhemt.sif.transaction:build_transaction` | Builds container. |
| `src/hhemt/slurm_job_recovery.py:303` | non-launching | Reads scheduler accounting for recovery. |
| `src/hhemt/slurm_liveness.py:133` | non-launching | Reads job liveness. |
| `src/hhemt/slurm_liveness.py:173` | non-launching | Reads accounting states. |
| `src/hhemt/subprocess_utils.py:50` | `hhemt.subprocess_utils:run_subprocess_with_tee` | Starts delegated command. |
| `src/hhemt/suite/_runner.py:673` | non-launching | Reads git metadata. |
| `src/hhemt/suite/_runner.py:773` | non-launching | Collection only; no test bodies or fixtures. |
| `src/hhemt/suite/_runner.py:821` | `hhemt.suite._runner:warm` | Runs warm-up tests. |
| `src/hhemt/suite/_runner.py:1554` | non-launching | Checks imported package location. |
| `src/hhemt/suite/_runner.py:1624` | `hhemt.suite._runner:_run_pytest_child` | Runs test process. |
| `src/hhemt/system.py:861` | `hhemt.system:TRITONSWMM_system._download_tritonswmm_source` | Fetches source through git. |
| `src/hhemt/system.py:958` | non-launching | Resolves configured source pin. |
| `src/hhemt/system.py:1024` | non-launching | Reads producing source commit. |
| `src/hhemt/system.py:1042` | non-launching | Reads producing commit date. |
| `src/hhemt/system.py:1085` | non-launching | Reads target source commit. |
| `src/hhemt/system.py:1136` | non-launching | Reads standalone source commit. |
| `src/hhemt/system.py:1579` | `hhemt.system:TRITONSWMM_system._compile_backend_locked` | Executes coupled compile script. |
| `src/hhemt/system.py:1984` | `hhemt.system:TRITONSWMM_system._compile_triton_only_backend_locked` | Executes TRITON-only compile script. |
| `src/hhemt/system.py:2290` | `hhemt.system:TRITONSWMM_system._compile_SWMM_locked` | Executes standalone compile script. |
| `src/hhemt/utils.py:580` | non-launching | Removes local directory on Windows. |
| `src/hhemt/utils.py:587` | non-launching | Removes local directory on POSIX. |
| `src/hhemt/utils.py:1222` | `hhemt.utils:run_bash_script` | Submits script to scheduler. |
| `src/hhemt/validation.py:2606` | non-launching | Reads running source identity. |
| `src/hhemt/validation.py:2609` | non-launching | Reads running source dirty status. |
| `src/hhemt/workflow.py:1477` | non-launching | Reads queue by workflow UUID. |
| `src/hhemt/workflow.py:2196` | non-launching | Clears workflow lock, not execution. |
| `src/hhemt/workflow.py:2563` | non-launching | Recovers job ids from accounting comments. |
| `src/hhemt/workflow.py:5291` | `hhemt.workflow:SnakemakeWorkflowBuilder.run_snakemake_local` | Executes local workflow. |
| `src/hhemt/workflow.py:5528` | `hhemt.workflow:SnakemakeWorkflowBuilder._run_snakemake_slurm_detached` | Starts detached workflow driver. |
| `src/hhemt/workflow.py:5676` | non-launching | Validates submission with dry run. |
| `src/hhemt/workflow.py:5777` | non-launching | Polls queue completion. |
| `src/hhemt/workflow.py:5800` | non-launching | Polls accounting completion. |
| `src/hhemt/workflow.py:5919` | `hhemt.workflow:SnakemakeWorkflowBuilder._submit_single_job_workflow` | Submits workflow job. |
| `src/hhemt/workflow.py:6217` | `hhemt.workflow:SnakemakeWorkflowBuilder._deprecated_submit_batch_job_workflow` | Submits legacy workflow job. |
| `src/hhemt/workflow.py:6382` | non-launching | Checks tmux availability. |
| `src/hhemt/workflow.py:6402` | non-launching | Checks existing session. |
| `src/hhemt/workflow.py:6544` | `hhemt.workflow:SnakemakeWorkflowBuilder._submit_tmux_workflow` | Creates detached workflow session. |
| `src/hhemt/workflow.py:6567` | `hhemt.workflow:SnakemakeWorkflowBuilder._submit_tmux_workflow` | Sends workflow command into session. |
| `src/hhemt/workflow.py:6576` | non-launching | Cleans failed session. |
| `src/hhemt/workflow.py:6753` | non-launching | Reads pane processes. |
| `src/hhemt/workflow.py:6772` | non-launching | Reads child process ids. |
| `src/hhemt/workflow.py:6788` | non-launching | Reads child command lines. |
| `src/hhemt/workflow.py:6942` | non-launching | Reads workflow accounting state. |
| `src/hhemt/workflow.py:7094` | non-launching | Polls session existence. |
| `src/hhemt/workflow.py:7236` | non-launching | Cleans completed session. |
| `src/hhemt/workflow.py:7269` | non-launching | Cleans session after wait. |
| `src/hhemt/workflow.py:7886` | `hhemt.workflow:SnakemakeWorkflowBuilder.submit_reprocess_workflow` | Runs reprocessing workflow. |
| `src/hhemt/workflow.py:7919` | `hhemt.workflow:SnakemakeWorkflowBuilder.submit_reprocess_workflow` | Starts detached reprocessing workflow. |
| `src/hhemt/workflow.py:8108` | `hhemt.workflow:SnakemakeWorkflowBuilder.submit_static_plots_workflow` | Runs static-plot workflow. |
| `src/hhemt/workflow.py:8141` | `hhemt.workflow:SnakemakeWorkflowBuilder.submit_static_plots_workflow` | Starts detached static-plot workflow. |
| `src/hhemt/workflow.py:8426` | non-launching | Probes tmux session liveness. |
| `src/hhemt/workflow.py:8823` | non-launching | Probes orchestrator process existence. |
| `src/hhemt/workflow.py:9340` | `hhemt.workflow:SnakemakeWorkflowBuilder._submit_delete_snakemake` | Runs delete workflow. |
| `src/hhemt/workflow.py:12011` | `hhemt.workflow:SensitivityAnalysisWorkflowBuilder.submit_reprocess_workflow` | Runs sensitivity reprocessing workflow. |
| `src/hhemt/workflow.py:12044` | `hhemt.workflow:SensitivityAnalysisWorkflowBuilder.submit_reprocess_workflow` | Starts detached sensitivity reprocessing workflow. |
