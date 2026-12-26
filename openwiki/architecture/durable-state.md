---
type: architecture
title: Durable status, liveness, and recovery
description: Distinguishes persisted logs, dependency flags, worker markers, orchestration claims, and records retained after removal.
tags: [state, recovery, orchestration, slurm]
verified:
  - by: openwiki/0.9.0
    at: 2026-12-26T05:24:47.952Z
sources:
  - id: openwiki-source-a88bc56cd570e4f0b6a0fd60
    resource: repo://src/hhemt/adapters/triton.py
  - id: openwiki-source-8eb86505dd5d79a25ac5bae9
    resource: repo://src/hhemt/adapters/tritonloose.py
  - id: openwiki-source-21b9d8cf4c93042742d6c138
    resource: repo://src/hhemt/analysis.py
  - id: openwiki-source-15bc8d0cbe6b4bd1d7c8f314
    resource: repo://src/hhemt/cli.py
  - id: openwiki-source-60f171403b0ab391199f1a82
    resource: repo://src/hhemt/consolidate_workflow.py
  - id: openwiki-source-b6387de1609803d932d36116
    resource: repo://src/hhemt/log.py
  - id: openwiki-source-7fd07cc22d36c0fc9ee2b50c
    resource: repo://src/hhemt/run_plan.py
  - id: openwiki-source-cbb6b02e668804cc97a4e3d1
    resource: repo://src/hhemt/run_simulation_runner.py
  - id: openwiki-source-76507eb2d2ecd573f79f8fd2
    resource: repo://src/hhemt/run_simulation.py
  - id: openwiki-source-42f09cf054486a12425dd94b
    resource: repo://src/hhemt/runoff.py
  - id: openwiki-source-0b4adb1ce413cf639f14defe
    resource: repo://src/hhemt/scenario_records.py
  - id: openwiki-source-92b126da4e4928a37957abfc
    resource: repo://src/hhemt/scenario.py
  - id: openwiki-source-25995bd0e5d97754048ca5f4
    resource: repo://src/hhemt/slurm_liveness.py
  - id: openwiki-source-1c065800b97a0edd46afbc16
    resource: repo://src/hhemt/status_flags.py
  - id: openwiki-source-c6812a3675c86c4bbea877e7
    resource: repo://src/hhemt/status_recovery.py
  - id: openwiki-source-8c4a3f3fad8149d3c4c10fd2
    resource: repo://src/hhemt/summary_paths.py
  - id: openwiki-source-e026674a4e4c40d1fa882dd1
    resource: repo://src/hhemt/system.py
  - id: openwiki-source-704d4ea412eaff2fb1236809
    resource: repo://src/hhemt/workflow.py
generated: { by: "omp", at: "2026-12-26T05:24:47.952Z" }
---

# Durable status, liveness, and recovery

## Different artifacts answer different questions

| Artifact | Question it answers |
| --- | --- |
| Model, scenario, analysis, and system JSON logs | What application state has been persisted? |
| `_status/*.flag` | Has a workflow dependency output been produced? |
| `*.flag.json` | Which rule and context produced a flag? |
| `_queued`, `_submitted`, `_completed`, `_failed` | Where is a scheduler-backed worker in its handoff? |
| `_status/_orchestrator/*.json` | Is an orchestration driver protecting this analysis? |
| `attempt_lock_{adapter_key}.json` in the simulation folder | Which SLURM job holds this scenario's solver attempt for this adapter? |
| `launch_release.json` | Which events are eligible to solve when launch release is required? |
| `launch_inputs_prepared.json` | What did stage 0 produce for the selected adapter, and what was its verdict? |
| Scenario/member records | What remains authoritative after directories are removed? |

These are not interchangeable completion proofs. In particular, a successful process exit does not replace model-specific completion checking.

## Log ownership and dependency timestamps

`TRITONSWMM_log.write()` takes a per-log file lock, reloads disk state, and overlays the fields changed by that instance since its merge baseline. It publishes through `write_json`; failure to acquire the lock within 30 seconds becomes a `ProcessingError`. `deferred_writes()` batches updates and flushes on exit, including exceptional exit. Worker construction explicitly uses observer mode for shared system and analysis logs rather than rewriting them from every simulation process.

`write_status_flag()` creates a missing bare flag through a temporary file and atomic replacement. An existing bare flag is left untouched: rewriting only diagnostic provenance must not advance its mtime and cascade downstream work. The JSON sidecar is replaced independently. A rebuild therefore needs the dependency flag absent, not merely a refreshed sidecar.

## Recover missing completion markers

Use `hhemt status-recovery --analysis-dir DIR` against an analysis with saved `cfg_system.yaml` and `cfg_analysis.yaml`, or pass `--system-config` and `--analysis-config` together. `--dry-run` reports proposed marker repairs without writing them. The command exits 1 if any artifact is unrestorable or the required source set is incomplete; a pass that restores some flags can still exit 1.

- **Bare dependency flag:** Recovery writes a missing flag only when its phase-specific check accepts the surviving evidence. For example, coupled run recovery checks the SWMM report and `Simulation ends` in the model log; processing checks expected summaries or their retention records. Consolidation checks for a DataTree store, not its contents. A retained scenario record can establish a removed event's run completion without restoring the event directory.
- **Writer sidecar:** A missing `*.flag.json` needs both a present or recoverable flag and an authoritative record containing the original `slurm_job_id` and `written_at`. The Python API accepts those records; the CLI does not supply them. A surviving output or a newly restored flag does not identify the original writer.
- **Required sources:** Recovery checks declared sources harvested from `plots` and `eda`, plus expected per-event completion sidecars. Check the missing list even when every expected bare flag exists.

Recovery does not recreate solver outputs or establish scheduler liveness. Unrestorable entries identify an event-scoped rerun stage (`simulate`, `process`, or `consolidate`) where one is demonstrated; other phases are reported as having no demonstrated path.

## Input stamps invalidate one model at a time

During scenario preparation, hhemt computes an adapter's input stamp **before** `build_inputs()` and records it in the model log only **after** that act succeeds. When reusing a prepared scenario, a missing adapter stamp or a legacy log with no recorded stamp does not trigger a rebuild. A changed recorded stamp reruns only that adapter's input builder; hhemt records the new stamp last, so interruption before that write leaves the change detectable on retry.

That rebuild resets the model's `simulation_completed` field, consecutive terminal-failure counter, and processing-output records. It removes only the matching model and event's run/process flags (including sidecars) and `_completed`/`_failed` sentinels. Other models and analysis-level consolidation flags are not reset by this operation.

## Worker handoff and actual completion

With `SLURM_JOB_ID` present, the simulation runner writes `_submitted/{rule_token}.json`, then removes the corresponding `_queued` marker. It clears an earlier failed marker when starting a new attempt. Local execution without a SLURM job identity does not take this marker path; container versus native execution does not change that identity gate. Container execution skips the native compilation-state precondition because its binary comes from the image.

The runner records `simulation_completed` from `model_run_completed(model_type)` and checks that predicate again before returning success. Ordinary failure paths write `_failed`; absent either terminal marker, `finally` writes `_completed` before removing `_submitted`. An attempt-lock refusal publishes neither terminal marker. `--defer-terminal-markers` leaves completion publication and submitted cleanup to the enclosing owner; explicit simulation failures still write `_failed`. Hard termination can bypass `finally`, leaving evidence for the next reconciliation rather than proving a live worker indefinitely.

The terminal log update reloads the model log and batches `simulation_completed` with elapsed minutes, preserving intervening writes such as the resume count. An incomplete return counts against `consecutive_terminal_failures`; completion resets the counter. That budget is separate from `force_rerun_pending`: a failing GPU-binding verdict can set the latter to request a fresh next attempt.

`model_run_completed(model_type)` is a scenario-level read: every launch stage must receive `COMPLETE` from the adapter's `judge_completion(run, stage)`. It uses the optional `stage_count(run)` (one stage by default), not `compose_launch()`, which can prune checkpoints and write launch settings. This verdict does not establish analysis-level output readiness: for example, sensitivity consolidation separately checks that every event in a member has all required scenario summaries.

## Release and preparation precede completion

With `hecras_solve_requires_launch_manifest` enabled, the run plan intersects the non-removed events with the analysis-level `launch_release.json` list of `released_scenario_ids`. It records the rest as held and excludes them from the adapter–scenario pairs. A missing or malformed release record is a configuration error, not an empty successful run.

Preparation runs or reuses stage 0 for the selected adapter on each non-removed scenario, without starting the solver. `launch_inputs_prepared.json` records the adapter, per-scenario verdicts, and file hashes. A non-complete verdict is reported as an error after the record is written; preparation neither sets `simulation_completed` nor emits a runner completion flag.

## Launch attestation is not completion evidence

An actual coupled `tritonswmm` spawn with `require_launch_provenance` enabled runs the attestation gate before spawning. A native build's `build_receipt.json` records the checkout commit and executable SHA-256. The gate writes `launch_record.json` to the scenario log directory and refuses a native launch whose receipt is missing or disagrees with the executable hash or resolved pin. For a container launch the record identifies the SIF by real path and hash and records the internal executable path; it does not compare against the host receipt.

A reused completed run does not enter this gate or write a fresh record. A launch record may document a refusal, and even a non-refused record is written before the process starts. Completion still comes from the adapter's stage verdicts.

## Loose SWMM runoff has its own state

The scenario log tracks loose SWMM runoff once per scenario. When both `tritonloose` and `hecras2dloose` are listed, they share the same `swmm_flooding` run and hydrograph files:

| Field | What it records |
| --- | --- |
| `inp_loose_model_created_successfully` | The full-role SWMM input was written with ponding disabled and passed the flow-unit and report-window checks. |
| `loose_swmm_sim_completed` | The standalone PySWMM execution returned successfully. A fresh attempt clears the field first; a logged success skips execution unless a rerun is requested. |
| `loose_network_dry` | After writing the hydrographs, the volume check passed and classified the event as dry if the SWMM report's Flooding Loss was at most 1 m³. In that case the hydrograph volume must also be at most 1 m³. A closure failure raises before updating this field. |

None proves TRITON completion. The loose adapter inherits the TRITON-only completion check, which reads the adapter's own run files. See [scenario inputs and SWMM](../integrations/scenario-inputs-and-swmm.md).

## Attempt exclusion is scoped to one adapter

Before pruning outputs or preparing the launch command, a SLURM runner checks `attempt_lock_{adapter_key}.json` in the simulation folder. Adapters sharing that folder do not cancel one another through this guard. If a different job still holds the record, the runner checks `squeue` then `sacct`; a job the scheduler no longer knows about or reports as terminal does not block. For a nonterminal or unreadable scheduler state, the runner issues `scancel` and polls for up to 180 seconds. `NODE_FAIL` and `COMPLETING` are not terminal for this purpose. If the holder does not clear, the runner refuses the launch without replacing the record or publishing a terminal marker for that rule.

Acquisition publishes the new record by atomic replacement. On normal Python unwinding, release removes only the record that still names the releasing job, independently of deferred terminal markers. Local runs without `SLURM_JOB_ID` skip this guard. The attempt record is distinct from queued/submitted markers and from the analysis-wide driver claim.

## Liveness is not absence

`job_is_dead_confirmed()` first asks `squeue`; a live result prevents death classification. It then requires a terminal `sacct` state to confirm death. An empty accounting result is not confirmation and keeps the waiter waiting. The lower-level probe distinguishes an unlaunchable `squeue` (`None`) from an answered absence; a timeout takes the not-live path and still needs corroboration.

Reprocessing acquires an orchestration claim before destructive artifact invalidation. Dry runs do not claim. The gate can refuse a live or indeterminate driver; a claim is retained until adopted/released by its workflow owner. Driver sentinels and worker sentinels protect different scopes, so clearing one does not establish that the other scope is idle. See [diagnostics and in-flight control](../operations/diagnostics-and-in-flight-control.md).

## Records survive directory removal

Scenario deletion persists a `pending` record **before** deletion, finishes deletion, then persists `done`. On resume, `pending` is already authoritative: readers use its captured model logs even if part of the directory still exists. Removal resumes deletion without rebuilding facts from that partial directory.

A run-stage force can set a removed record to `superseded`, returning authority to live files. Its caller must delete dependency flags first; the opposite order could leave a superseded record with completed flags and no directory. Removed sensitivity members similarly retain records under the master; a `done` member is exposed through a read-only recorded view instead of being reconstructed as an active member.

Retained status is not equivalent to measured resource telemetry. The consolidation status table only carries `actual_*` columns when scenario `log.out` files were read. After member consolidation removes those directories, resource validation skips absent or entirely null `actual_nTasks`, returning a pass with no issues; the examined GPU-row count is `None` (unknown), not zero. Neither result certifies the resources used by removed runs.

See [reprocessing and retention](../workflows/reprocessing-and-retention.md), [ensemble lifecycle](../workflows/ensemble-lifecycle.md), and [layout migrations](../operations/layout-migrations.md).

## Evidence scope

This page describes source contracts. No solver execution, scheduler query, remote API, or test run was performed while authoring it.
