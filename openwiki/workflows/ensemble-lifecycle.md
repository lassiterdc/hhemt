---
type: workflow
title: Ensemble workflow lifecycle
description: Follow a configured ensemble from CLI or Toolkit through generated Snakemake rules, isolated runners, consolidation, reporting, and launch-versus-completion results.
tags: [workflow, ensemble, snakemake, execution]
verified:
  - by: openwiki/0.9.0
    at: 2027-01-02T05:35:57.396Z
sources:
  - id: openwiki-source-8047fbcee71830876d19eaad
    resource: repo://src/hhemt/adapters/_hecras_family.py
  - id: openwiki-source-8557e34153fa65d55b8cec83
    resource: repo://src/hhemt/adapters/_hecras_solve.py
  - id: openwiki-source-21b9d8cf4c93042742d6c138
    resource: repo://src/hhemt/analysis.py
  - id: openwiki-source-15bc8d0cbe6b4bd1d7c8f314
    resource: repo://src/hhemt/cli.py
  - id: openwiki-source-60f171403b0ab391199f1a82
    resource: repo://src/hhemt/consolidate_workflow.py
  - id: openwiki-source-d09e93f9eb5acb46f8a03c17
    resource: repo://src/hhemt/experiment_definition.py
  - id: openwiki-source-92e2fc947ca4b9baa7efe321
    resource: repo://src/hhemt/orchestration.py
  - id: openwiki-source-a4d8f719ac710d6d204d0826
    resource: repo://src/hhemt/prepare_scenario_runner.py
  - id: openwiki-source-64fd0a61cb1df574cc076b2d
    resource: repo://src/hhemt/process_timeseries_runner.py
  - id: openwiki-source-307087f14bd0c7a3cde6ea8d
    resource: repo://src/hhemt/processing_analysis.py
  - id: openwiki-source-7fd07cc22d36c0fc9ee2b50c
    resource: repo://src/hhemt/run_plan.py
  - id: openwiki-source-cbb6b02e668804cc97a4e3d1
    resource: repo://src/hhemt/run_simulation_runner.py
  - id: openwiki-source-76507eb2d2ecd573f79f8fd2
    resource: repo://src/hhemt/run_simulation.py
  - id: openwiki-source-0b4adb1ce413cf639f14defe
    resource: repo://src/hhemt/scenario_records.py
  - id: openwiki-source-92b126da4e4928a37957abfc
    resource: repo://src/hhemt/scenario.py
  - id: openwiki-source-244df0efdde1c09a688f9ce6
    resource: repo://src/hhemt/setup_workflow.py
  - id: openwiki-source-be1c654ceee953221555e535
    resource: repo://src/hhemt/surface/ingest.py
  - id: openwiki-source-bd45fd2d8ae7365075c468df
    resource: repo://src/hhemt/surface/runner.py
  - id: openwiki-source-e026674a4e4c40d1fa882dd1
    resource: repo://src/hhemt/system.py
  - id: openwiki-source-b0507628fb9723a5ed011ffa
    resource: repo://src/hhemt/toolkit.py
  - id: openwiki-source-5fee4361564019699ffd6a76
    resource: repo://src/hhemt/validation.py
  - id: openwiki-source-704d4ea412eaff2fb1236809
    resource: repo://src/hhemt/workflow.py
generated: { by: "omp", at: "2027-01-02T05:35:57.396Z" }
---

# Ensemble workflow lifecycle

## Entry and ownership

A normal CLI invocation is configuration-driven:

```sh
hhemt run --system-config cfg_system.yaml --analysis-config cfg_analysis.yaml
```

The CLI maps fresh/resume to `analysis.run(from_scratch=...)`, carries overwrite on the independent force-rerun axis, and leaves execution-locus resolution to the analysis. `Toolkit.run` validates the same closed mode set and delegates to `analysis.run`; use the analysis directly for options the facade does not expose.

The analysis owns preflight and orchestration policy; the workflow builder emits and launches the DAG; runner modules reload persisted configs and own stage completion checks. Config files, not the parent process's transient Python objects, cross subprocess boundaries.

## Before launch

`analysis.run` checks solver-license declarations first. In the submitting process, it then prefetches descriptor-backed elevation and footprint inputs for the systems the run uses, including sensitivity target and member systems. Descriptor defaults are filled before the PROJ-grid check because they can supply the source vertical CRS. This happens before workflow generation, including for `analysis.run(dry_run=True)`.

`analysis.run` refuses invalid inflow/coupling declarations before submission and resolves the report configuration from an explicit override or the required analysis report field. There is no silent default-report fallback. It can return a detached SIF-build-chain receipt before the ensemble launches when the build prestep selects that path.

For HEC-RAS, configuration preflight requires an explicit `hecras_equation_set` with a known HEC-RAS text mapping, plus `hecras_pipe_equation_set` for the pipe-coupled adapter. See the [HEC-RAS adapter guide](../integrations/hec-ras-adapters.md) for the plan checks.

Fresh mode is destructive: outside dry-run it calls the deliberate-wipe guard before removing the derived analysis directory. Resume keeps existing work. Layout stamping, stale-metadata handling, and settled-marker pruning occur in the run entry path; a dry-run is DAG validation, not a promise of zero filesystem writes (the code still stamps layout state and writes a Snakefile).

The analysis derives processing selection from the enabled adapters' output families, resolves locus, and defaults to waiting locally but not on SLURM. A pickup override can independently control within-run checkpoint recovery, even after a fresh initial wipe.

## Generated stage graph

The representative regular-ensemble path is:

```text
setup → prepare(event) → run(model,event) → process(model,event)
                                               ↓
                         scenario/analysis consolidation
                                               ↓
                       status export → plots → report targets
```

The generator uses event IDs in wildcarded flags and maps them to integer event indices for runner calls. Processing consumes `c_run_*` flags and emits `d_process_*` flags; analysis consolidation emits `e_consolidate_complete.flag`. Per-scenario consolidation fans in enabled model processing flags. Report targets and active plot inputs are built together; scenario-status CSV and workflow summary are DAG outputs, not late success-hook side effects. An error hook attempts a diagnostic status export when the normal export cannot run.

`RunPlan` enumerates adapter–event pairs in adapter registration order and supplies the keyed run tokens and stage flags. Events with a pending or completed removal record are omitted from per-event work without changing their original integer indices; report page targets still include those events. Sensitivity members use the persisted class table to plan only their head adapters.

With `hecras_solve_requires_launch_manifest` enabled, `RunPlan` intersects the non-removed event set with `released_scenario_ids` in the analysis-level `launch_release.json`. It records the remaining non-removed events in `held_scenario_ids`; those events get no launch entries, but stay in the full event list used for report targets and runner indices. A missing, unreadable, or malformed release record refuses planning. Release membership admits work; it does not certify that preparation or solve has completed.

### Setup and preparation

Generated setup calls each enabled adapter's provision step to assert its native build; it does not request compilation into shared software directories. Build native solver targets before launching. Container execution skips the native build assertion because solver executables live in SIF images.

When system-input processing is requested, setup derives shared surface products in either execution environment; a SIF carries binaries, not the DEM. Terrain ingestion works from explicit paths or the submitted retrieval cache and does not fetch. A missing descriptor manifest or a checksum mismatch is a setup error, not a trigger to download from a worker. Without overwrite, setup can reuse complete prepared products when their recorded input identities still match.

Build HEC-RAS shared geometry before event preparation. Its build identity includes the adapter's terrain values after the configured footprint treatment, so changing those values can require a new shared build even on the same grid. Event preparation copies the matching terrain and preprocessed geometry; its HEC-RAS preparation stage preprocesses only the plan.

`prepare_scenario_runner` runs in an isolated process to avoid PySWMM's multi-simulation limitation. It resolves GPU target information from HPC configuration, preferring the supplied target partition over the analysis partition, and reconstructs system/analysis/scenario objects without rewriting shared system logs. Scenario preparation runs adapter input writers in two phases: hydraulics-only inputs before runoff, surface-dependent inputs after runoff and boundary products. Only a true `scenario_creation_complete` in the refreshed scenario log emits the preparation flag; missing configs produce argument failure and exceptions produce a logged traceback and nonzero exit.

Preparation asks the runoff interface for the sources selected by the enabled adapters, then writes external water-level boundaries and the applicable hydrographs before rendering surface-dependent solver inputs. A separate forcing-window agreement check runs before `scenario_creation_complete` is set.

On a non-overwrite preparation of an already prepared scenario, each enabled adapter that supplies an input stamp is compared with its recorded stamp. A mismatch reruns only that adapter's input writer, resets its simulation completion, failure budget and processing output records, and removes its event's run/process flags and terminal sentinels. Other models and analysis-level consolidation flags are not reset here. The new stamp is written last, so an interruption before that write leaves the adapter eligible for re-preparation. Missing stamps, including those on older scenarios, are not compared. For HEC-RAS this input writer replaces the event run directory with a copy of the shared build before writing the new plan and unsteady inputs.

#### Prepare launch inputs without submitting solve

`hhemt run-experiment --prepare-launch-inputs` takes a separate branch after toolkit-pin verification and override confirmation. Specify `--prepare-launch-inputs-model KEY` when the analysis lists multiple adapters; a single listed key can be inferred. The branch prepares system and scenario inputs, then runs at most stage zero of the selected adapter for each non-removed event, reusing complete preparation. It writes `launch_inputs_prepared.json` with per-event preparation verdicts and file digests, then raises if any event was not judged complete. It does not set simulation completion or emit a run flag. This record describes preparation, not release approval.

### Model execution and processing

The model runner asks the selected adapter to check its native build; container mode skips that check. The solver process exiting is not enough: the runner applies the model's completion check before emitting `c_run`. Processing refuses models that have not completed, checks processing and summary log fields, verifies that expected model summary stores exist and can be loaded, then runs guarded reclaim before emitting `d_process`.

The shared launch loop starts at the first unfinished stage when resuming, asks the adapter to judge each stage after it exits, and starts no later stage after a `FAILED` or `INCOMPLETE` verdict.

With `require_launch_provenance` enabled, the TRITON-SWMM launch is attested just before spawning. A native launch requires a build receipt matching the executable digest and configured solver commit; an image launch records the image identity and in-image executable instead. A reused completed run does not spawn and does not receive a new launch record.

The two HEC-RAS event stages are inside one model/event run rule, not separate DAG rules. `prepare` uses its configured Wine image and requires a successful preparation record and solver input files. `solve` uses native `RasUnsteady`, configured either in an image or through an engine directory, and is complete only when the run exited 0, printed the solver finish line, and renamed its plan HDF to the published result name. The solver runs in a numbered attempt directory holding copies of the event folder's files, so a failed solve leaves the event folder's inputs untouched and a retry reuses complete preparation; composing a launch first removes any earlier published result. The launcher builds each command separately; serial-only launch removes the inner MPI/SLURM launcher, not image wrapping or the scheduler job that hosts the rule. See [HEC-RAS adapters](../integrations/hec-ras-adapters.md).

On the gated native solve path, an incomplete stage zero is a refusal rather than permission to regenerate inputs in the solve job. Even for a released event with complete preparation, the solve command verifies `launch_manifest.sha256` in the event directory before starting `RasUnsteady`; a missing manifest or a failed file check refuses startup. Neither a release record nor a matching manifest substitutes for the finish marker and result HDF.

In a sensitivity master Snakefile, each head adapter has its own run and process rules. For analysis-wide `which="both"`, the process rule receives the descriptor's own scope: `both` for coupled adapters, `TRITON` for surface-input adapters, and `SWMM` otherwise. A narrower explicitly requested scope is passed through unchanged. The rule depends on its own run flag and member inputs, so a standalone SWMM process step does not implicitly wait for a surface solver. Serial-only simulation rules have priority 20 versus 0 for other simulation rules; this is scheduling preference, not an additional dependency.

The process-rule template supports a separate processing stage; the generator also supports a configured combined simulation/processing shell. Do not treat Snakemake grouping as synonymous with that combined shell: their retry semantics differ.

For a separate run rule, the simulation runner normally owns the SLURM terminal marker. In the combined shell it defers the success marker; processing starts only if simulation succeeds and then writes the combined rule's `_completed` or `_failed` marker according to its exit code. Explicit simulation failure paths can still write `_failed` before the processor is reached. These scheduler markers are distinct from the two stage flags.

### Consolidation and reporting

When time-series consolidation is enabled, `allocate_timeseries` can start after the first scheduled event is processed. Each event's `consolidate_scenario` then waits for allocation and its own enabled processors before attempting to write its region of the analysis store. The serial `consolidate` rule waits for those event jobs; if processing is disabled, it waits directly for the run flags instead. See [time-series consolidation](time-series-consolidation.md) for allocation eligibility and fallback.

Scenario consolidation requests four CPUs and configurable memory and runtime when time-series write-through is enabled. With it off, the rule requests one CPU, 2,048 MB, and 10 minutes for the processing-flag fan-in and disk-usage sentinel.

The canonical analysis-consolidation rule does not opt into incomplete analysis processing; its generator leaves `allow_incomplete=False`. Reprocessing has a separate partial-analysis path. Consolidation and status exports feed the report tail; bundling and publishing are separate workflows rather than implied by a successful ensemble launch.

HEC-RAS processing writes a per-event native-mesh store. Analysis consolidation reads each planned adapter's declared mesh-summary group, drops the output-print series, and joins the peak fields on `event_iloc` with `event_id` as a coordinate. Each `/{key}/mesh/summary` group holds one mesh: different IDs, coordinates, or connectivity refuse consolidation rather than interpolating. If a source scenario directory was removed, the existing group is preserved if present; otherwise consolidation refuses.

The consolidation runner emits its completion flag after its DataTree write returns successfully. The subsequent status-export rule publishes the validation report once the scenario-status CSV can be checked; the consolidation flag is not itself a status or report publication receipt.

The generated report tail declares walltime with Snakemake's `runtime` resource in minutes: for example, status export requests 10 minutes and regular report rendering requests 30. Status export is still a local rule, not a separate SLURM submission.

## Submission families and resume adoption

Before generation, submission reconciles in-flight work so live submissions can become wait rules rather than duplicate run rules.

- `1_job_many_srun_tasks`: generate/validate a Snakefile and submit a single allocation; waiting is optional. Partial-failure sweeping occurs only when the caller actually waits.
- `batch_job`: generate/validate against the batch profile and host orchestration in tmux. Queue sentinels are written on launch, before any optional wait.
- Local family: resolve explicit local/SLURM locus, validate first, then use local Snakemake or detached SLURM execution. Local blocking completion sweeps permanent failures; detached execution has no in-process completion point to sweep.

Auto locus comes from configuration, not ambient `SLURM_JOB_ID`: local/unspecified family resolves local, the two SLURM families resolve SLURM, and explicit locus overrides pass through. Native/container is a separate execution-environment axis, not a synonym for local/cluster.

## Interpreting the return value

`WorkflowResult.success` on an unwaited detached launch certifies launch only. `phases_completed` is derived from requested phase flags, and `events_processed` is the in-scope integer-index list; neither is an observed per-stage/per-event completion ledger. Read durable status and produced outputs for actual progress.

Partial failures and retried-to-success disclosures are collected on local blocking and waited single-allocation paths, not tmux batch runs. Empty `partial_failures` on a detached or tmux receipt is not proof that all rules succeeded. The CLI routes the result through a shared reporter that checks `success` even for dry-run and returns workflow-failure exit 3; exceptions use the class-based exit mapping.

A failed blocking local Snakemake run returns its exit code in the message, the log path, and up to ten `Error in rule` blocks, with never-finished jobs first and retried successes in the remaining slots. A missing or unreadable log cannot identify a rule; the message says so. The blocking failure sweep preserves this diagnostic when the run already failed, but replaces a misleading success message if it discovers permanent failures. A retry that later finished is disclosed separately and does not change `success`.

## Adjacent concerns

- [Ownership](../architecture/ownership.md) and [durable state](../architecture/durable-state.md)
- [Solver adapters](../architecture/solver-adapters.md) and [surface preparation and retrieval](../integrations/surface-preparation-and-retrieval.md)
- [HPC execution](../operations/hpc-execution.md)
- [Reporting and portable bundles](reporting-and-portable-bundles.md)
- [Reprocessing and retention](reprocessing-and-retention.md)

This trace is source-based; no ensemble, solver, container, or scheduler run was exercised.
