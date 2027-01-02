---
type: workflow
title: Reprocessing, invalidation, and data retention
description: Choose a rebuild floor, understand mtime and log invalidation, and preserve recovery guarantees when raw or per-scenario data is removed.
tags: [reprocessing, retention, recovery]
verified:
  - by: openwiki/0.9.0
    at: 2027-01-02T05:35:57.396Z
sources:
  - id: openwiki-source-4cbe2a3b27f6672d80e091b7
    resource: repo://docs/how-to/forcing-reruns.md
  - id: openwiki-source-8047fbcee71830876d19eaad
    resource: repo://src/hhemt/adapters/_hecras_family.py
  - id: openwiki-source-27aa71ade9d5e148a1f5cfc6
    resource: repo://src/hhemt/adapters/hecras2dpipe.py
  - id: openwiki-source-8eb86505dd5d79a25ac5bae9
    resource: repo://src/hhemt/adapters/tritonloose.py
  - id: openwiki-source-21b9d8cf4c93042742d6c138
    resource: repo://src/hhemt/analysis.py
  - id: openwiki-source-15bc8d0cbe6b4bd1d7c8f314
    resource: repo://src/hhemt/cli.py
  - id: openwiki-source-60f171403b0ab391199f1a82
    resource: repo://src/hhemt/consolidate_workflow.py
  - id: openwiki-source-51e3de6ce2768ffa36863efa
    resource: repo://src/hhemt/process_simulation.py
  - id: openwiki-source-307087f14bd0c7a3cde6ea8d
    resource: repo://src/hhemt/processing_analysis.py
  - id: openwiki-source-a192b2a3fdd9f24a6b6f55d7
    resource: repo://src/hhemt/recompute.py
  - id: openwiki-source-3cdc0e8fd31c109cfed6a3a7
    resource: repo://src/hhemt/reprocess_snakefile_generator.py
  - id: openwiki-source-7fd07cc22d36c0fc9ee2b50c
    resource: repo://src/hhemt/run_plan.py
  - id: openwiki-source-0b4adb1ce413cf639f14defe
    resource: repo://src/hhemt/scenario_records.py
  - id: openwiki-source-92b126da4e4928a37957abfc
    resource: repo://src/hhemt/scenario.py
  - id: openwiki-source-6f5ee698913e6f2bb99939d1
    resource: repo://src/hhemt/sensitivity_analysis.py
  - id: openwiki-source-c6812a3675c86c4bbea877e7
    resource: repo://src/hhemt/status_recovery.py
  - id: openwiki-source-8c4a3f3fad8149d3c4c10fd2
    resource: repo://src/hhemt/summary_paths.py
  - id: openwiki-source-ac6a13e3578aa4f8c67a15aa
    resource: repo://src/hhemt/timeseries_selection.py
  - id: openwiki-source-3484b6903eff31449250762b
    resource: repo://src/hhemt/wipe_guard.py
  - id: openwiki-source-704d4ea412eaff2fb1236809
    resource: repo://src/hhemt/workflow.py
generated: { by: "omp", at: "2027-01-02T05:35:57.396Z" }
---

# Reprocessing, invalidation, and data retention

## Choose the right reentry

`hhemt reprocess` never simulates. Its `--start-with` selects `process`, `consolidate`, or `render`; `--regenerate-existing` requests rebuilding existing processed/consolidated outputs rather than simply reusing them. For example:

```bash
hhemt reprocess --system-config my_system.yaml --analysis-config my_analysis.yaml \
  --start-with process --regenerate-existing
```

Render-only reentry leaves figures in place. Earlier stages also invalidate regenerable plots. Preserve EDA figures that have no workflow rule to regenerate them; not every file under `plots/eda/` is necessarily outside the report DAG. A dry run is not filesystem-read-only: flag/report-shell invalidation can occur to expose the prospective DAG, while destructive store, figure, and disk-accounting changes are skipped.

Reprocess uses `Snakefile.reprocess`, `--rerun-triggers mtime`, and `--nolock`. Driver sentinels under `_status/_orchestrator` are the concurrency authority rather than Snakemake's ordinary lock. Queued simulations alone need not block reprocessing, but process regeneration refuses submitted-work sentinels that could represent concurrent output writers. Heavy deletion can route through SLURM; processing-log invalidation still happens in the caller because deleting files without clearing the writer's completion records would skip rebuilding.

`Snakefile.reprocess` takes its adapter keys from the shared run plan. The `process` floor emits processing rules for those keys; their processing scopes come from adapter descriptors. Simulation completion flags are inputs, never outputs of this DAG. The generator checks for summaries for every planned adapter; retained clearing records also count as evidence. A removed event can still have a report target, but it is excluded from per-event work. Starting at `process` refuses an analysis with removed events.

The sweep master likewise narrows a `both` processing request to the individual model's declared scope when generating each member rule. A standalone drainage process job must not depend on completion of a surface solver merely because the parent analysis enables both.

With time-series consolidation enabled, `process` and `consolidate` reentry can allocate a shared layout for event writes. Allocation can extend a compatible existing group in place when its event axis is an ordered prefix; events outside a scoped reprocess must already be final or removed. It refuses incompatible layouts or a new or relabelled slot whose source has been cleared. When write-through is configured, the serial two-pass fallback is explicit (`toggle_timeseries_two_pass_fallback: true`), not an automatic retry after such a refusal.

## Force a stage and everything downstream

`--override-force-rerun` overrides the configured value for one invocation. Short forms select all, none, event indices, or sensitivity member IDs and default to the `simulate` floor. The explicit form separates subject and stage:

```bash
hhemt run --system-config my_system.yaml --analysis-config my_analysis.yaml \
  --override-force-rerun '{"subject": "all", "stage": "render"}'
```

The floors are `simulate`, `process`, `consolidate`, and `render`. A render floor is global, not subject-scoped, because aggregate figures span scenarios. Invalidation runs before DAG planning so missing flags/artifacts trigger mtime-driven work. At simulation/process floors, it also clears per-model processing-log output records and chapter sets; flag deletion alone would allow writers to consider stale outputs complete.

Build-stamp reconciliation promotes stale figure builds to a render floor. Report-setting reconciliation compares the recorded settings hash with this invocation's report configuration and promotes a mismatch to global render unless an earlier, stronger floor is already forced. It does nothing without a record or on dry run. These mechanisms repair render reuse; they do not imply automatic rerunning of solver numerics.

## Retention changes recovery options

For non-sensitivity reprocessing that would clear raw output, the completion gate requires a canonical `c_run` flag for every adapter in the run plan crossed with every event in the analysis, even removed events. A missing flag or any `_status/_submitted/*.json` sentinel causes refusal before downstream invalidation or clearing. The sensitivity primary does not authorize raw clearing through this entrypoint.

The consolidated DataTree is canonical, not a disposable convenience copy. Reuse requires presence, a complete log, matching input fingerprint, and matching consolidation build stamp. Per-scenario summary stores can be cleared after every corresponding consolidated slice has been read back equal. A mismatch raises and retains the source stores. Clearing records progress through `pending` to `done`; a resumed pending deletion finishes from verified consolidated state rather than reading partly deleted sources.

Some derived groups in the consolidated tree also become irreplaceable when scenario sources are reclaimed. Reconsolidation leaves an existing coupling-capture or per-rank performance group intact when a scenario's source is gone. If the group is also missing, coupling-capture consolidation raises, while per-rank performance consolidation warns and omits the group instead of writing a partial event axis.

Whole scenario-directory removal has stricter conditions: clearing is enabled, `clear_raw` covers every enabled model, every removable artifact class is selected, models completed, their summary/series stores are recorded cleared, and no processed store remains. Failed or incomplete scenarios retain diagnostic material.

Removal writes an atomic `pending` scenario record before deletion, deletes with disk accounting, then marks it `done`. Pending deletion resumes without using the remaining directory as data. Records preserve model logs, disk information, listings, completion verdicts, and status rows. A simulation-stage force reopens a removed event by invalidating flags before changing its record to `superseded`. Removed sensitivity members similarly retain records/config/log information under the master and are exposed as read-only views rather than reconstructed writable analyses.

Retained status is not a replacement for every live resource measurement. Consolidation skips resource validation if `actual_nTasks` is absent or entirely null, including when member consolidation has removed all scenario directories. The resulting lack of mismatches is not proof of measured resource agreement.

`coupling_interval_status` is a result attribute, not a live resource measurement. Sensitivity consolidation copies the ungraded-interval warning onto the member node and master root before the member's own tree can be cleared. Later master writes preserve the root warning while any retained member node still carries it.

Once raw output has gone, a scenario-processing correction cannot be recovered by reprocessing alone. The recompute resolver explicitly maps simulation defects to rerun, scenario-processing defects to reprocess only if raw data remains (otherwise rerun), consolidation defects to reconsolidation, and cosmetic defects to rendering. Its scope is explicit, not inferred from changed source filenames. Check available rebuild inputs before discarding the only remaining consolidated copy.

Completing an interrupted publication is not a processing correction. If TRITON cleared the last processable raw files after flagging the chapters but before publishing the unified series, retry processing normally. A retry can publish the already-written chapters without rereading raw timesteps when the [chapter recovery checks](../concepts/output-data-model.md#completion-and-crash-recovery) pass. Do not force the `process` floor when those chapters are the only surviving copy: invalidation deletes them and does not rerun the solver.

The shared writer accepts this empty raw frame without estimating a load chunk or reading raw timesteps, then publishes to Zarr or NetCDF according to `target_processed_output_type`. This requires the raw directory to still exist, no unified `.done` marker, and a nonempty flagged chapter sequence contiguous from zero. No usable raw files and no flagged chapters is missing input, not a successful empty publication; a gapped flagged sequence is refused.

### When only a completion marker is missing

Use [status recovery](../architecture/durable-state.md#recover-missing-completion-markers) when outputs already exist and a workflow dependency flag is missing. Recovery checks evidence for the specific phase: for processing, expected summaries or their retention records; for analysis consolidation, presence of a DataTree store, not validation of its contents. It does not publish surviving chapters or recreate missing outputs. If publication never completed, use the processing retry above when its inputs survive.

For a removed event, simulation-flag recovery uses the retained per-model completion verdict when the analysis is available; it does not require the deleted solver directory. If that evidence is unavailable, recovery reports the missing flag as unrestorable rather than creating it.

A restored bare flag does not restore the original writer's identity or time. The Python recovery API can restore a missing `*.flag.json` only with a present or recoverable bare flag and an authoritative record containing `slurm_job_id` and `written_at`; the CLI does not supply such records. Check the missing required sources even if the dependency flags were restored.

### Loose-coupled TRITON artifacts

The adapter owns its raw `out_tritonloose` directory and processed store paths. Scenario setup owns the shared loose SWMM and hydrograph paths because more than one adapter can consume that flooding source.

- `tritonloose` writes `TRITON_loose_tseries` and `TRITON_loose_perf_tseries` in the scenario's processed output directory. Their consolidated copies live at `triton_loose/surface/timeseries` and `triton_loose/performance/timeseries` in `analysis_datatree.zarr`; configured observation points use `triton_loose/triton_observation/timeseries`. With consolidation and clearing enabled, the per-scenario stores are deleted only after read-back verification. Write-through also persists a done record tied to the group layout before deleting the source. Without consolidation, explicitly electing the `timeseries` class in `remove_after_processing` with `clear_raw` covering all enabled models can discard the stores without a consolidated copy; the processing runner declines that discard if observation points still need the source.
- `timeseries_keep_triton_gridded` filters the loose gridded series after summary generation, not the performance series or observation-point variables. Rebuilding summaries from a pruned store is refused; keep the raw output if later variable recovery or a summary rebuild may be necessary.
- `clear_raw` for `tritonloose` targets selected solver-output subdirectories under `out_tritonloose`, not its sibling `swmm_loose/` files or `strmflow_loose/` hydrographs. The scenario-level `hydro_out` and `hydrographs` reclaim classes target the separate hydrology output and ordinary inflow hydrograph paths. This does not preserve loose inputs if the entire scenario directory is removed. A consolidated TRITON copy is not a backup of raw SWMM output or solver checkpoints.

### HEC-RAS pipe summaries

`hecras2dpipe` reads the solved plan HDF and writes per-event node and link summary stores. Its processing log records successful writes, not permission to delete them. Analysis consolidation puts them in `hecras2dpipe/swmm_node/summary` and `hecras2dpipe/swmm_link/summary`; when clearing is enabled, the analysis verifies both consolidated slices before recording and performing deletion. This path publishes summaries, not per-scenario pipe time-series stores. Keep the plan HDF if those summaries may need rebuilding from solver results.

### HEC-RAS native-mesh peaks

Event processing reads the solved plan HDF and samples the adapter's effective DEM at the mesh cell centres, then writes `processed/<key>_mesh_summary.zarr`. Analysis consolidation reads those event stores, not the plan HDFs. It drops the time axis, checks that face IDs, node IDs, node coordinates and face connectivity agree across events, and joins the peaks on `event_iloc` under `<key>/mesh/summary`.

Ordinary summary clearing does not delete the per-event mesh stores. If an event directory has been removed, reconsolidation leaves the existing mesh branch intact; if that branch is missing, consolidation refuses rather than publishing peaks for only the surviving events. A live event with a missing mesh store instead raises `FileNotFoundError` and directs you to process that event.

### When a HEC-RAS build input changes

The solved plan HDF is an input to reprocessing, not a shared geometry build. Reprocessing existing results does not rebuild geometry or rerun the solver. If a changed input selects a new shared-build stamp, provision that build with the adapter's setup compile flag and rerun the affected events at the `simulate` floor before regenerating downstream output. The stamp includes the mesh/grid, HEC-RAS release, inflow source, effective roughness, preparation script, and effective terrain values after footprint treatment. `hecras2dpipe` also keys on the SWMM input, supplied supplementary CSVs, translator source, pipe-node area floors and location overrides, configured top-inlet burial limits and exemptions, and any nonempty surface-storage node map.

## Resume is not a fresh wipe

A fresh run's wipe guard counts completed run flags, consolidated trees, queued/submitted records, and orchestrator sentinels. Existing work causes refusal unless the deliberate-wipe override is provided, in which case the cost is printed. This is separate from deletion-command confirmation/in-flight guards. To add scenarios, resume; do not use fresh mode as an invalidation shortcut.

## Related pages

- [Durable state](../architecture/durable-state.md)
- [Output data model](../concepts/output-data-model.md)
- [Diagnostics and in-flight control](../operations/diagnostics-and-in-flight-control.md)
- [Reporting and portable bundles](reporting-and-portable-bundles.md)
- [Time-series consolidation](time-series-consolidation.md)

No reprocessing, deletion, solver execution, or tests were run for this documentation.
