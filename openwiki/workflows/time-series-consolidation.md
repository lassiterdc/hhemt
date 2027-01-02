---
type: workflow
title: Time-series consolidation and recovery
description: Follow fixed-layout event writes, verification and two-pass recovery into the analysis Zarr, and distinguish them from HEC-RAS native-mesh peak consolidation.
tags: [consolidation, zarr, recovery, snakemake]
verified:
  - by: openwiki/0.9.0
    at: 2027-01-02T05:35:57.396Z
sources:
  - id: openwiki-source-8047fbcee71830876d19eaad
    resource: repo://src/hhemt/adapters/_hecras_family.py
  - id: openwiki-source-84f2133a4654ea7ea78b4b50
    resource: repo://src/hhemt/config/analysis.py
  - id: openwiki-source-60f171403b0ab391199f1a82
    resource: repo://src/hhemt/consolidate_workflow.py
  - id: openwiki-source-51e3de6ce2768ffa36863efa
    resource: repo://src/hhemt/process_simulation.py
  - id: openwiki-source-307087f14bd0c7a3cde6ea8d
    resource: repo://src/hhemt/processing_analysis.py
  - id: openwiki-source-3cdc0e8fd31c109cfed6a3a7
    resource: repo://src/hhemt/reprocess_snakefile_generator.py
  - id: openwiki-source-62130579e62e37fb95f361a6
    resource: repo://src/hhemt/utils.py
  - id: openwiki-source-704d4ea412eaff2fb1236809
    resource: repo://src/hhemt/workflow.py
generated: { by: "omp", at: "2027-01-02T05:35:57.396Z" }
---

# Time-series consolidation and recovery

## Who writes what

Per-model processing produces the scenario source stores. Write-through moves their time series into the `timeseries` branches of that analysis's `analysis_datatree.zarr`; the serial analysis step owns the summary branches and final Zarr metadata. In a sensitivity workflow, the same operations run against each eligible member's own configuration and store before the master aggregates member outputs into `experiment_datatree.zarr`. See [Output data model](../concepts/output-data-model.md) for the branches and [Sensitivity and synthetic experiments](sensitivity-and-synthetic-experiments.md) for the master copy.

An analysis is configured for write-through when `toggle_consolidate_timeseries` is on and no observation points are configured. With observation points, the configured series use the serial two-pass path: observation series must be cut from the gridded source before that source is cleared. Turning consolidation off does not invoke write-through.

## DAG: allocate once, write by event, finish serially

- **Production:** `allocate_timeseries` waits for the first scheduled event's model-process flags, not for the whole ensemble. Each `consolidate_scenario` waits for its own model flags and, when the series toggle is on, the allocation flag. The analysis-level rule fans in on scenario consolidation flags. The scenario runner writes series before scenario reclaim and disk-use accounting.
- **Reprocess:** starting at `process` uses process flags; starting at `consolidate` uses run flags for the selected events with existing summaries. The allocation receives the exact scheduled event positions. An event outside that set must already have a final write record or be recorded as removed; allocation will not assume that an unscheduled event is complete.
- **Sensitivity:** an eligible member with scheduled events gets its own allocation and per-event writer rules. The member consolidate rule waits for the writer flags. The reprocess master derives the writer set from events it schedules for that member, not from the entire parameter sweep.

In the production DAG, `consolidate_scenario` requests four CPUs and reads `hpc_runtime_min_for_scenario_consolidation` and `hpc_mem_allocation_for_scenario_consolidation_mb` when `toggle_consolidate_timeseries` is on (defaults: 120 minutes and 16,384 MB). With the toggle off it requests one CPU, 2,048 MB and 10 minutes for the no-series job. Resource selection follows the toggle, not whether write-through actually occurs: observation points or explicit two-pass fallback can leave series to the serial step even when the toggle is on. The analysis-level `consolidate` rule has a separate walltime setting.

## Allocation is a durable plan

Allocation uses one template event for dimensions, fixed coordinates and dtypes, plus the configured variable set so the layout can hold variables first emitted by later events. Each group is planned over the ordered event positions (`event_iloc`) and IDs of the full analysis. Event-indexed arrays use one chunk per event along that axis and no sharding. Allocation writes layout and labels, not the series payload. It can extend a compatible prefix in place, but rejects layouts that would reorder events or add or relabel a slot whose source has already been cleared.

`_status/timeseries_allocation.json` records the event identities, mode-to-group mapping, axes and per-group layout versions. Allocation records the plan as `provisional` before touching the groups. A retry with the same events and groups resumes array by array and verifies labels before marking it `complete`; a mismatched provisional plan is refused. When re-planning a complete allocation, the allocator first marks it `withdrawn`, keeping its versions for existing event records while preventing writers from taking it as current. Layout and label checks precede publishing `complete`, and invalidated event records are removed.

Allocation removes any consolidated Zarr metadata index before changing the layout and deliberately leaves the store unindexed for the event jobs.

## The done record is the proof, not the scheduler flag

An event writer needs a complete allocation matching the analysis's ordered event positions and IDs. It validates the event's variables and fixed axes against the layout, writes its own region without updating shared metadata, and reads the result back against its source. Before rewriting a stale event, it removes the previous done record so that an interrupted write cannot look complete.

`write_region` refuses an indexed store rather than removing its index. It writes only chunk data in an existing region, so concurrent writers for disjoint event chunks do not share metadata writes.

`_status/g_timeseries_written_evt-{event_id}.json` binds that read-back to each group's layout version, elapsed-time step and length, and stored event labels. The writer also checks source signatures when sources still exist; the signature uses file paths, sizes and modification times so that an in-place source rewrite need not change the Zarr directory timestamp to invalidate the record.

With source clearing enabled, the writer persists read-back proof **before** deleting any source. If interrupted during deletion, it resumes the logged pending clearing from the proof rather than rereading a partly deleted source. In this mode the event is final only after the record marks clearing complete.

The serial step validates final records (except for recorded removed events) and group layout even before reusing an indexed store. Finalization drops empty arrays no event emitted and canonicalizes variable-set labels and attributes from the event records; it does not rewrite the series payload. The enclosing serial consolidation rebuilds the consolidated metadata index.

For serial metadata changes, `deferred_consolidation` removes the index before the first mutation. The outermost block owns the rebuild; nested writes do not rebuild it. A successful exit rebuilds it once unless explicitly disabled, while an exception leaves it absent. `open_store` then reads physical group metadata directly. That low-level read can see an interrupted store; it does not certify publication.

## Refusal versus explicit fallback

`toggle_timeseries_two_pass_fallback` defaults to `false`. A refused allocation or an event without a matching complete allocation fails rather than silently switching algorithms. The transient setting `true` makes allocation and event jobs omit their series writes. The serial step then uses two-pass consolidation if no allocation exists. For a mixed store it retains already-final events, completes a compatible provisional layout if needed, and fills unfinished regions from the remaining sources. It refuses a changed event layout or an unfinished event with missing sources; the allocated store may hold the only surviving copies. After recovery, switch the setting off to resume normal write-through.

## Reopening the store and resuming raw processing

Reopening `analysis_datatree.zarr` is a read path, not recovery. `open_datatree()` reloads the analysis log from disk and requires `datatree_consolidation_complete`; a directory alone is not proof. It opens lazily without automatic chunking, then auto-chunks non-object variables (except index coordinates). Existing object-dtype columns stay lazy and unchunked rather than making the entire tree fail to open.

TRITON chapter recovery happens upstream, in per-model processing. If the raw directory has no processable files and final publication is not flagged, a nonempty set of flagged chapters numbered contiguously from zero allows processing to resume directly at publication without loading raw timesteps. A gapped chapter set is refused. The chapters publish to NetCDF or merge into unified Zarr according to the configured processed-output format. This does not create an analysis-level per-event done record or invoke two-pass fallback.

## HEC-RAS native-mesh peaks are not time-series writes

The HEC-RAS adapter's scenario `consolidate` step writes `processed/<key>_mesh_summary.zarr` from the solved plan HDF. Despite the filename, the event store carries both peak fields and output-print time series on the native mesh. Analysis consolidation drops the time axis and its variables, retaining the peaks, terrain and mesh in `<key>/mesh/summary`. It joins the events on `event_iloc` only after checking that face and node IDs, node coordinates and face connectivity match exactly. It does not resample the mesh onto a common grid.

The serial summary writer owns this branch, not allocation or per-event region writes. Two-pass fallback changes how time-series branches are populated; it cannot reconstruct missing mesh sources. If an event directory was removed, the summary writer keeps an existing mesh branch and refuses if none exists. See [Reprocessing and retention](reprocessing-and-retention.md) for recovery inputs.

## Related pages

- [Durable state](../architecture/durable-state.md)
- [Ensemble lifecycle](ensemble-lifecycle.md)
- [Reprocessing and retention](reprocessing-and-retention.md)
