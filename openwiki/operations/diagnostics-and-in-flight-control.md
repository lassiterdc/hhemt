---
type: operations
title: Diagnosing and controlling analyses
description: Artifact-first triage, structured validation, scheduler and resume evidence, live-driver safety, and qualified disk accounting.
tags: [diagnostics, operations, status, recovery, liveness]
verified:
  - by: openwiki/0.9.0
    at: 2027-01-02T05:35:57.396Z
sources:
  - id: openwiki-source-fcae922be8b4da21a5427bac
    resource: repo://docs/how-to/diagnosing-a-failed-run.md
  - id: openwiki-source-d0aca4d822ef0805992e41ff
    resource: repo://docs/how-to/in-flight-operations.md
  - id: openwiki-source-8047fbcee71830876d19eaad
    resource: repo://src/hhemt/adapters/_hecras_family.py
  - id: openwiki-source-8557e34153fa65d55b8cec83
    resource: repo://src/hhemt/adapters/_hecras_solve.py
  - id: openwiki-source-b77bcfe884336548810be645
    resource: repo://src/hhemt/adapters/hecras_prepare.py.in
  - id: openwiki-source-27aa71ade9d5e148a1f5cfc6
    resource: repo://src/hhemt/adapters/hecras2dpipe.py
  - id: openwiki-source-9760498c3e46b9bbad0459f1
    resource: repo://src/hhemt/adapters/swmm.py
  - id: openwiki-source-5431e03c2c45d821378132c1
    resource: repo://src/hhemt/adapters/tritonswmm.py
  - id: openwiki-source-b9d0ed732962cf4f4ec1584c
    resource: repo://src/hhemt/analysis_validation.py
  - id: openwiki-source-21b9d8cf4c93042742d6c138
    resource: repo://src/hhemt/analysis.py
  - id: openwiki-source-15bc8d0cbe6b4bd1d7c8f314
    resource: repo://src/hhemt/cli.py
  - id: openwiki-source-84f2133a4654ea7ea78b4b50
    resource: repo://src/hhemt/config/analysis.py
  - id: openwiki-source-60f171403b0ab391199f1a82
    resource: repo://src/hhemt/consolidate_workflow.py
  - id: openwiki-source-fe9082870bdbfebfb0dfa808
    resource: repo://src/hhemt/du_sentinels.py
  - id: openwiki-source-e70681fc40af77dfeddc854e
    resource: repo://src/hhemt/execution.py
  - id: openwiki-source-57c3fde4c7bb08963390ff60
    resource: repo://src/hhemt/export_scenario_status.py
  - id: openwiki-source-daa78a58553c8c43972cd6c7
    resource: repo://src/hhemt/orchestrator_sentinels.py
  - id: openwiki-source-d02496128facc6814b55a337
    resource: repo://src/hhemt/resume_events.py
  - id: openwiki-source-7fd07cc22d36c0fc9ee2b50c
    resource: repo://src/hhemt/run_plan.py
  - id: openwiki-source-cbb6b02e668804cc97a4e3d1
    resource: repo://src/hhemt/run_simulation_runner.py
  - id: openwiki-source-76507eb2d2ecd573f79f8fd2
    resource: repo://src/hhemt/run_simulation.py
  - id: openwiki-source-92b126da4e4928a37957abfc
    resource: repo://src/hhemt/scenario.py
  - id: openwiki-source-311c55f667b580280c8e1378
    resource: repo://src/hhemt/slurm_job_recovery.py
  - id: openwiki-source-c6812a3675c86c4bbea877e7
    resource: repo://src/hhemt/status_recovery.py
  - id: openwiki-source-704d4ea412eaff2fb1236809
    resource: repo://src/hhemt/workflow.py
generated: { by: "omp", at: "2027-01-02T05:35:57.396Z" }
---

# Diagnosing and controlling analyses

## Start with the failed boundary

Use `hhemt run --system-config my_system.yaml --analysis-config my_analysis.yaml --status`, then inspect the first incomplete phase's artifacts. A green solver exit, SLURM `COMPLETED`, or an exited batch-job tmux session does not establish solver completion. The adapter judges completion from its own evidence. TRITON-only requires `Simulation ends` and `performance.txt`; standalone SWMM uses `EPA SWMM completed` without a same-line error as its log fallback and requires a finalized, error-free report. Coupled TRITON-SWMM requires a finalized, error-free `hydraulics.rpt`; missing `performance.txt` there can warn without invalidating execution completion. Use `.snakemake/slurm_logs/` for scheduler attempt history. The model log holds one attempt: a stage-zero launch (or a retry that relaunches a stage the log already holds) moves the earlier log to `{name}.attempt{N}` and starts empty, while a later stage of the same attempt appends. A `{name}.stages` file beside the log records which stages it holds.

For a model with a launch chain, a stage verdict is not a whole-run verdict. The runner stops at the first stage judged failed or incomplete and names it and the stages not started. Whole-run status requires every stage to read complete. A retry starts at the first stage not already complete; a pending force-rerun starts at stage zero. A preparation-only caller stops at its configured stage boundary; if the first incomplete stage is past that boundary, it starts nothing.

The verbose local concurrent executor prints `[Local] Simulation N/M completed` when a future finishes, before checking its result. A raised launch or finalization exception then prints `[Local] Simulation failed with error: …` and records `failed`; quiet mode suppresses those messages, not the failed result. The progress line alone is not success evidence.

The `_status/` ladder is setup (`a_setup_*`) → separate preparation when enabled (`b_prepare_*`) → per-model/event execution (`c_run_*`) → per-model/event processing (`d_process_*`) → regular-analysis per-scenario fan-in (`f_consolidate_scenario_evt-*`) → analysis/member consolidation (`e_consolidate_*`) → experiment consolidation (`f_consolidate_experiment_*`). Follow the affected event and model rather than looking for the last filename in a sorted listing. Flag JSON sidecars identify rule/model/member/event. Native setup failures may require a separate solver compile; container setup uses the image's solver instead.

Choose the least expensive repair consistent with surviving inputs:

| Evidence | Next investigation/remedy |
|---|---|
| No setup flag | Read setup or setup-target logs; inspect input preprocessing and enabled native builds. |
| No run flag | Inspect the scheduler and model logs; absence proves no recorded completion, not that the solver never started. |
| Run flag but no process flag | Inspect processing logs and retained raw outputs before choosing process-stage reprocessing. |
| Correct data, wrong report | Start at render, not simulation. |
| Correct simulations, stale aggregation | Start at consolidate/process as appropriate; first check retained artifacts. |
| Suspected correctness defect | Inspect invalidating-fix and producing-solver findings before planning recomputation. |
| Failed launch mentions PMIx `gds_shmem2` | Inspect the matched line; use `pmix_gds: hash` in the HPC system profile with a toolkit revision that supports it. |

These are routing rules from the [failed-run guide](../../docs/how-to/diagnosing-a-failed-run.md), not permission to assume raw outputs survive configured retention. See [reprocessing and retention](../workflows/reprocessing-and-retention.md).

## Distinguish HEC-RAS preparation from solve

- **Shared setup:** Start with the setup log and the `system_directory/hecras/<stamp>/` directory it names. `shared_build.log` contains stage output; `shared_result.json` contains step verdicts. The geometry HDF and a nonempty, all-successful step record are required. If the adapter's post-preparation check rejects the build, inspect `shared_build_refusal.txt`.
- **Event preparation:** In the model's event output directory, read `prepare_result.json` for the failed step and the model log for Wine or Ras.exe output. Event preprocessing passes a six-hour Ras.exe timeout, not a solve timeout or scheduler walltime. A missing record does not establish a timeout: the script writes it after running the steps. To resume an unsolved event from solve, the adapter needs a nonempty, all-successful preparation record, the launch-input record, and the `.tmp.hdf`, `.b01`, and `.x01` inputs. A published result without a launch-input record also satisfies the preparation verdict.
- **Solve:** Check `proj.p01.solved.hdf` in the event folder and the native attempt's `solve.log`. Native `RasUnsteady` works on copies; only a zero exit with `Finished Unsteady Flow Simulation` publishes the solved HDF. An attempt can leave a plan HDF without publishing success. Retry can reuse valid preparation because the attempt does not mutate the event folder's prepared plan.

An event `check_equation_sets` failure means the compiled plan did not record the configured 2D equation set or, for the pipe adapter, the configured pipe equation set. Missing or mismatched attributes fail preparation after `preprocess_plan`, before solve; look for the values printed in the model log and the failure in `prepare_result.json`.

For the pipe adapter, a shared-build pond refusal means a configured surface-storage node cannot exchange water with its pond as built. The post-preparation geometry check rejects one-way openings, invalid crest elevations, and connected cells that miss the pond. Look in `shared_build_refusal.txt` for the offending nodes; successful checks write `pipe_surface_storage.json` with surface and SWMM volumes. Correct the inputs and rebuild the failed preparation; restoring a completion flag does not fix either check.

When the analysis requires HEC-RAS launch manifests for solve, the run plan lists unreleased planned events as held and omits them from the event/model launch entries. Held means outside the released plan, not a failed solver attempt or a scheduler job state.

For `tritonswmm` with `require_launch_provenance`, inspect the scenario's `logs/launch_record.json` and the rule error before reading a model log as evidence of a new attempt. Refusal occurs before the solver starts and before the runner opens that attempt's model log. The record distinguishes pin resolution failures and missing or mismatched host receipts from a missing partition image. See [solver builds](../integrations/solver-builds-and-containers.md) for the evidence recorded by each route.

On an already prepared scenario, a changed adapter input stamp triggers re-preparation for that adapter alone. Look for the `re-preparing ... alone` message and the model log's `inputs_stamp`. The repair resets that model's run and processing completion evidence, not peer models or aggregate consolidation flags, and records the new stamp last. Missing old stamps and adapters without a stamp are not compared.

## Status and validation are different products

`export_scenario_status_to_csv` serializes the supplied status snapshot, or `analysis.df_status`, to `scenario_status.csv`. `validate_analysis` reuses one status snapshot across applicable checks and combines setup/run/processing, resource, provenance, known-defect, resume, retained-data, EDA, coupling, and consolidated-metadata checks with persisted EDA verdicts.

For resume triage, workflow status reports failed and pending **scenarios**, not attempt counts. A scenario is pending when every unfinished planned model has no log evidence, and failed when at least one has it. The split spans sensitivity members and skips removed scenarios. A run killed before it logs can look pending; the status label does not prove it was never launched.

`persist_validation_report` writes `validation_report.json` via a temporary file replacement, including the producing toolkit stamp. The report renderer consumes this read-model rather than re-inspecting the whole run tree. A rendered finding describes the persisted inspection generation, not continuous monitoring of live jobs. [Durable state](../architecture/durable-state.md) explains artifact ownership; [exploratory analysis](../workflows/exploratory-analysis.md) explains EDA verdicts.

Resource checking distinguishes actual mismatches from informational missing measurements and negative-signature classifications. The summary separately discloses unmeasured GPU binding and SWMM threads. A passing result with missing measurements is not a measured resource certification.

After member consolidation reclaims the scenario directories, the status table can lack the `actual_*` columns entirely. Resource validation treats an absent or entirely null `actual_nTasks` column as unmeasured: it warns, returns success with no mismatch rows, and reports the examined GPU-row count as unknown (`None`), not zero. This permits experiment consolidation without requiring deleted per-scenario logs.

## Restore missing status markers

When phase outputs survive but completion records are missing, start with `hhemt status-recovery --analysis-dir DIR --dry-run`. `DIR` must contain `cfg_system.yaml` and `cfg_analysis.yaml`. Alternatively, pass `--system-config FILE --analysis-config FILE` together instead of `--analysis-dir`. Either form accepts `--hpc-system-config FILE`.

Dry-run mode writes no recovery files; the counts headed “Restored” are proposed repairs. The report separates bare flags, sidecars, and unrestorable artifacts, gives the event, model, phase, and file for each entry, and lists missing members of the required source set. A recovery pass exits `0` only if that set passes and no artifact is unrestorable; `1` means blocked even if some flags were recoverable.

Use the reported `demonstrated_path` to choose the next step: `c_run` maps to an event-scoped force rerun from `simulate`, `d_process` from `process`, and `e_consolidate` from `consolidate`. Preparation and per-scenario consolidation report `no demonstrated path`. Recovery itself does not rerun a phase or query or repair scheduler state. See [durable state](../architecture/durable-state.md#recover-missing-completion-markers) for what surviving evidence can restore and why a missing writer sidecar is different from a missing bare flag.

## Resume and allocation evidence

`resume_events` stores per-simulation JSONL under the model log's `_resume_events/` sibling directory. Appends stamp the cumulative attempt count, optional SLURM job ID, and UTC recording time. Append failure returns `write-failed` instead of failing completed simulation work.

The evidence audit compares attempted resumes with captured solver events. A shortfall can mean an aborted resume, changed solver marker, failed ledger write, degraded log read, or an unreached harvest sink; it does not uniquely diagnose which. More recorded rows than the current counter are not automatically a defect: member force-reruns can restart the counter while older ledger rows survive. Non-monotone attempts disclose these eras.

Scheduler recovery unions plugin-report IDs, the job index, IDs already retained in its store, and submission IDs from Snakemake invocation logs. With `sacct` on `PATH`, it queries `sacct -D` for duplicate job instances, batch rows and numeric step rows; an unavailable binary skips the query, and a timeout or unsuccessful query can leave gaps. Recovery retains partial results and returns explicit coverage counts. The caller's `RunMethod` is essential: numeric steps mean attempts for `batch_job`, but different simulations sharing one allocation for `1_job_many_srun_tasks`. Missing accounting is not a failed-job state or evidence of zero cost or successful execution. Consolidated-store failure warns without destroying the already-written recovery CSV.

For a coupled hotstart using the standard `out_tritonswmm` directory, a missing or interrupted SWMM snapshot can cause the adapter to step back to an older complete checkpoint with a published snapshot. It does not step past a `.failed` snapshot marker to an older checkpoint; the marked checkpoint remains selected for solver refusal or explicitly configured failed-write replay. Forced reruns prune the hotstart configurations and bypass step-back.

## A retry protects one model's output

`sims/{event_id}/attempt_lock_{model_type}.json` identifies the SLURM job holding a model's output directory. Models that share the same scenario directory have separate records. Before pruning or launching, the runner tries to cancel a different, still-active holder of the same record and waits up to its deadline. `NODE_FAIL` and `COMPLETING` are not proof that the old writer is gone. If it remains active, the retry refuses without claiming the lock or marking the solver complete or failed.

Use the refusal's job ID and node to inspect `squeue` and `scontrol`. Do not clear the record to bypass a writer that can still touch the output. A successful holder releases only its own model record, and only if the record still names its job. This is a solver-attempt guard, separate from the analysis-wide driver check below.

The SLURM runner's consecutive terminal-failure budget is separate from Snakemake's per-invocation restart limit and from the workflow-status scenario counts. It persists per member, event, and model: a failure the runner concludes and marks counts even if another attempt is scheduled; a walltime kill does not. Completion or a forced rerun resets the count. When the budget is spent, the runner writes a failed marker without launching the solver.

## In-flight control protects the driver boundary

Orchestrator sentinels live under `_status/_orchestrator/`. Blocking local drivers remove them on return; detached drivers leave them for liveness reclamation. Run/reprocess safety uses this driver authority, not just Snakemake's working-directory lock.

The liveness gate distinguishes alive, dead, and unknown. Alive blocks; dead permits reclamation; unknown blocks until a configured plausible-lifetime age bound. Job-ID probes can answer across hosts. PID/tmux probes are host-local, so an absent process or session on another login node is not death evidence. A negative scheduler answer also needs corroboration; unavailable accounting can leave it unknown.

`--override-live-driver` asserts that one exact named driver is dead and reclaims that sentinel; it does not disable protection against other drivers. Determine death first. For a batch-job tmux driver, cancelling only simulation jobs leaves the driver able to resubmit them. The [in-flight guide](../../docs/how-to/in-flight-operations.md) describes `hhemt cancel`, same-origin-node handling, and single-allocation cancellation.

A regular analysis cannot render partial unconsolidated scenarios; an existing consolidated store shows its older snapshot. Sensitivity consolidation can skip incomplete members. Portable packaging requires a rendered report and is documented as usable while simulations remain in flight.

## Disk totals carry completeness qualifiers

`_status/_du.json` stores live byte totals, breakdowns, reclaimed-byte counters, walk errors, and absent-child counts. Compare-and-write ignores only incidental timestamp changes and preserves mtime when meaningful values match. Parent rollups sum child sentinels and walk their own non-child artifacts; they do not recursively measure children missing sentinels. `_status` trees are excluded, and analysis scope also excludes `_test`.

Treat totals with `walk_errors` or `absent_children` as incomplete accounting. Above eight absent children, the rollup warns and names the scenario sentinel-seeding remedy. These byte counters are not filesystem quota or free-space measurements.

## Verification boundary

No scheduler query, cancellation, solver execution, or live analysis inspection was performed for this page. Commands and diagnostics describe repository-supported operation; actual findings require the affected run's artifacts.
