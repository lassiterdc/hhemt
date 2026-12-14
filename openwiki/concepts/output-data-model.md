---
type: concept
title: Processed stores and consolidated DataTree
description: Traces solver outputs through scenario datasets into analysis and experiment trees, including restartable publication, metadata, selection, and retained canonical copies.
tags: [outputs, datatree, zarr, netcdf, provenance]
verified:
  - by: openwiki/0.9.0
    at: 2026-12-14T05:15:23.570Z
sources:
  - id: openwiki-source-50e34414937b57290a25c934
    resource: repo://docs/reference/output-data-model.md
  - id: openwiki-source-14e1ccc50bd521c20bff45f2
    resource: repo://src/hhemt/adapters/_hecras_pipe_results.py
  - id: openwiki-source-27aa71ade9d5e148a1f5cfc6
    resource: repo://src/hhemt/adapters/hecras2dpipe.py
  - id: openwiki-source-6d908241e06edc8c89a26aeb
    resource: repo://src/hhemt/adapters/registry.py
  - id: openwiki-source-8eb86505dd5d79a25ac5bae9
    resource: repo://src/hhemt/adapters/tritonloose.py
  - id: openwiki-source-5b4f508510e1ffb89526853a
    resource: repo://src/hhemt/cf_conventions.py
  - id: openwiki-source-51e3de6ce2768ffa36863efa
    resource: repo://src/hhemt/process_simulation.py
  - id: openwiki-source-307087f14bd0c7a3cde6ea8d
    resource: repo://src/hhemt/processing_analysis.py
  - id: openwiki-source-6f5ee698913e6f2bb99939d1
    resource: repo://src/hhemt/sensitivity_analysis.py
  - id: openwiki-source-babcd90b587c9eb21aef3222
    resource: repo://src/hhemt/swmm_output_parser.py
  - id: openwiki-source-ac6a13e3578aa4f8c67a15aa
    resource: repo://src/hhemt/timeseries_selection.py
  - id: openwiki-source-62130579e62e37fb95f361a6
    resource: repo://src/hhemt/utils.py
  - id: openwiki-source-704d4ea412eaff2fb1236809
    resource: repo://src/hhemt/workflow.py
generated: { by: "omp", at: "2026-12-14T05:15:23.570Z" }
---

# Processed stores and consolidated DataTree

## Data moves through distinct tiers

```text
TRITON grids/timers + SWMM output/report + optional diagnostic files
  → scenario processed datasets (timeseries, summaries)
  → analysis_datatree.zarr (event-indexed model/artifact branches)
  → experiment_datatree.zarr (sensitivity member branches + parameters)
```

Per-scenario artifacts live under `sims/{event_id}/processed/` and are flat xarray datasets. `target_processed_output_type` selects Zarr or NetCDF for normal model outputs; hydrology capture summaries remain Zarr. Consolidated tiers are hierarchical DataTrees in Zarr. A sensitivity member owns an analysis tree under its member directory; the sensitivity primary owns the experiment tree rather than a second analysis tree.

The system tier, `system_datatree.zarr`, is a separate explicit-call aggregation, not a normal workflow stage. Do not assume it exists after an analysis run.

## Processing boundary

The processing runner produces time series before summaries. The SWMM parser combines binary-output series and report tables; these are different measurements, not interchangeable sources. For example, generic signed series maxima need not equal a report's maximum magnitude. Coupling flux and diagnostic decoding have their own contracts in [coupling diagnostics](coupling-diagnostics.md).

In a sensitivity master Snakefile, the analysis-wide processing scope `both` resolves separately for each member-model process rule: coupled adapters use `both`, surface-only adapters use `TRITON`, and drainage-only adapters use `SWMM`. An explicit narrower scope is passed through. This keeps a standalone SWMM processing rule from requiring a completed surface solve absent from its declared inputs.

`_write_output()` applies mode-specific CF attributes, attaches producing SHA/version coordinates when `event_iloc` is present, records simulation/output timestamps, and chooses the configured output format. Units and quantity descriptions belong to `cf_conventions.py`, not to variable-name suffixes or a renderer's guesses.

## Navigating an analysis tree

Summary groups follow `{family}/{kind}/summary`. An adapter key selects the model; its tree family names the persisted branch. The table lists materialized summary kinds, not every registered adapter or every artifact an adapter can produce.

| Adapter key | Persisted family | Kinds |
| --- | --- | --- |
| `tritonswmm` | `tritonswmm` | `surface`, `swmm_node`, `swmm_link`, `performance` |
| `triton` | `triton_only` | `surface`, `performance` |
| `swmm` | `swmm_only` | `swmm_node`, `swmm_link`, `system` |
| `tritonloose` | `triton_loose` | `surface`, `performance` |
| `hecras2dpipe` | `hecras2dpipe` | `swmm_node`, `swmm_link` |

Summaries combine scenarios along `event_iloc`; spatial results retain `x/y`, `node_id`, or `link_id` as appropriate. Standalone system reductions share a scenario source store with node reductions but are selected into a separate group, avoiding duplicate variable placement.

`hecras2dpipe/swmm_node/summary` carries `max_hgl` and `max_depth` on `(event_iloc, node_id)`; `hecras2dpipe/swmm_link/summary` carries `max_flow` on `(event_iloc, link_id)`. The adapter reduces the solved HEC-RAS plan HDF to SI values using the original SWMM identifiers. Node depth is peak hydraulic grade minus invert elevation; conduit peak flow is the largest available absolute flow at either end. A missing source series leaves its reduction absent. These are HEC-RAS results under SWMM-shaped names, not SWMM output files.

The pipe adapter has no analysis time-series mode. Its two summary modes do not materialize a `hecras2dpipe/surface` group; the surface-only and loose HEC-RAS adapters likewise have no surface groups in the analysis consolidation tables. See [HEC-RAS adapters](../integrations/hec-ras-adapters.md).

The loose adapter writes distinct `TRITON_loose_*` scenario artifacts. Consolidation gives them the same gridded and performance group layout as TRITON-only, including the observation-series group when configured. The loose performance CF modes reuse TRITON-only variable metadata.

With time-series consolidation enabled, supported `timeseries` branches include TRITON per-rank performance series. A summary group does not imply a corresponding time-series group. Time series use `elapsed_s` relative to event start, with axes established from configured event windows rather than whichever source files happen to remain. SWMM can use a different report interval; observations have their own axis. Unavailable values after reindexing are not additional measurements.

TRITON-bearing families also have `performance/summary_by_rank` beside `performance/summary`. It retains per-event, per-rank totals independently of the timeseries toggle. If a scenario has neither the per-rank summary nor the source series, consolidation keeps the existing group if available; otherwise it warns and omits the group instead of publishing a partial result.

Prefer the owned reader after consolidation:

```python
tree = analysis.process.open_datatree()
```

It refreshes the log, refuses an unset completion verdict, and delegates to `open_store(..., chunks="auto")`. Current publication rebuilds a consolidated-metadata index and checks its currency. The older reference's blanket statement that stores have no consolidated metadata does not describe this writer.

## Completion and crash recovery

A gridded TRITON series is built from independently flagged chapter stores. Resume uses covered timestep coordinates, not a count of chapters. Before merging, the Zarr publisher requires chapter indexes contiguous from zero; it refuses a missing interior chapter instead of publishing a gapped result. Publication occurs through a temporary store and rename; the `{artifact}.done` marker follows completed publication and authorizes chapter cleanup. A leftover chapter directory after that marker is not by itself incomplete data. The NetCDF arm similarly publishes one file, flags it, then removes chapters.

Analysis consolidation updates the store in place: it may hold the only remaining copy of the series. The finalizer removes the root consolidation stamp, writes summaries, performs any remaining serial series consolidation, and verifies and clears elected scenario stores. It writes root attributes last inside the write block; deferred metadata consolidation then rebuilds the index. Reuse requires a current root stamp and a matching log completion verdict, input fingerprint, and producing-build check. An allocated store additionally requires current completion records for required events, a compatible layout, and a consolidated index.

Write-through changes who writes the series, not the public group paths. When time-series consolidation is enabled and no observation points are configured, allocation lays out the series groups with one event per chunk. Each event job fills its own region, reads it back, and records completion against the group layout before any source clearing. Configured observation points and the explicit two-pass fallback use serial consolidation instead. See [time-series consolidation](../workflows/time-series-consolidation.md).

Once scenario summaries have been cleared, their pending/done clearing record identifies the canonical groups and variables. Cleared events cannot simply disappear from the analysis: consolidation refuses a rewrite that would lose their only stored slice. See [reprocessing and retention](../workflows/reprocessing-and-retention.md).

## Selection is downstream of statistics

`timeseries_selection.py` defines a closed selectable domain by kind and persisted family, using adapter declarations for family-specific names and capabilities. `None`, blank, empty list, and `all` keep the full domain; `default` is family-specific, and explicit lists are checked against the families' union then intersected with each family's domain.

Pruning runs after summaries and never prunes static variables or unrelated dimensions such as observation-point series. Zarr records removed names before deleting arrays; NetCDF stamps the replacement file and publishes it by rename. Rebuilding summaries from a pruned source is refused rather than silently dropping statistics.

## Experiment trees and heterogeneous inputs

The experiment `parameters` dataset describes every defined member; only completed members have result nodes. `allow_incomplete=True` skips incomplete members as a whole, with diagnostics, rather than assembling partial event subsets under a misleading complete member. Member summaries and series are copied/read back before clearing can remove the source tree; pending/done movement records preserve recovery authority.

The experiment prefixes every copied data group with `member_{id}/`, including per-rank summaries and coupling diagnostics. The copy follows the groups present in the member tree rather than a fixed list of branch names.

Across scenario joins, variable-set comparison runs for every summary mode, not only performance. The `event_iloc` coordinate `variable_set_across_members` preserves the finding through attribute conflict dropping. Missing variables are NaN-filled, so cross-event statistics may cover only a subset. The cause text is separate: only the coupled, TRITON-only, and loose performance modes suggest differing solver builds as the likely cause. Other modes do not diagnose the cause.

## Metadata and provenance ownership

`apply_cf_attributes()` uses `variable_entry()` to resolve mode overrides, base entries, water-quality entries, water-surface entries, and, for `eda_` modes only, static and dynamic EDA entries. Unknown variables get a humanized fallback label, not fabricated units or a standard name. Mixed pollutant units require the per-pollutant unit coordinate and an explanatory comment rather than one false scalar unit.

Annotation and publication are separate checks: consolidation rejects data variables outside the toolkit CF vocabulary plus the extension of the group's owning adapter. An extension does not admit that variable into another adapter's group, and the label fallback does not make an undeclared variable publishable.

Consolidation derives advertised variables and descriptors from the assembled datasets, embeds a deterministic RO-Crate core as `ro_crate_metadata`, and writes the co-located sidecar separately. Per-event producing coordinates remain authoritative; a uniform root producing stamp is only a fast path. See [provenance and publication](../integrations/provenance-and-publication.md) and [reporting and portable bundles](../workflows/reporting-and-portable-bundles.md).

This page is source-grounded; no solver, output-file round trip, scheduler query, or test suite was run during authoring. Stage entrypoints are covered by [ensemble lifecycle](../workflows/ensemble-lifecycle.md).
