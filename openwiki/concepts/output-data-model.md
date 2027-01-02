---
type: concept
title: Processed stores and consolidated DataTree
description: Traces solver outputs through scenario datasets into analysis and experiment trees, including restartable publication, metadata, selection, and retained canonical copies.
tags: [outputs, datatree, zarr, netcdf, provenance]
verified:
  - by: openwiki/0.9.0
    at: 2027-01-02T05:35:57.396Z
sources:
  - id: openwiki-source-50e34414937b57290a25c934
    resource: repo://docs/reference/output-data-model.md
  - id: openwiki-source-8047fbcee71830876d19eaad
    resource: repo://src/hhemt/adapters/_hecras_family.py
  - id: openwiki-source-14e1ccc50bd521c20bff45f2
    resource: repo://src/hhemt/adapters/_hecras_pipe_results.py
  - id: openwiki-source-0fd1e88ce4e51168fcbaff7a
    resource: repo://src/hhemt/adapters/_hecras_results.py
  - id: openwiki-source-27aa71ade9d5e148a1f5cfc6
    resource: repo://src/hhemt/adapters/hecras2dpipe.py
  - id: openwiki-source-6d908241e06edc8c89a26aeb
    resource: repo://src/hhemt/adapters/registry.py
  - id: openwiki-source-8eb86505dd5d79a25ac5bae9
    resource: repo://src/hhemt/adapters/tritonloose.py
  - id: openwiki-source-5b4f508510e1ffb89526853a
    resource: repo://src/hhemt/cf_conventions.py
  - id: openwiki-source-4f89e2f29a238af7aa2648fe
    resource: repo://src/hhemt/comparison.py
  - id: openwiki-source-61d64405d5956ae8ea9a2d7c
    resource: repo://src/hhemt/coupling_diagnostics.py
  - id: openwiki-source-fc5d469d05cd2e1bd2f0012b
    resource: repo://src/hhemt/coupling_exchange.py
  - id: openwiki-source-8d801180266bd00dab7027f9
    resource: repo://src/hhemt/eda/raw_byte_identity.py
  - id: openwiki-source-51e3de6ce2768ffa36863efa
    resource: repo://src/hhemt/process_simulation.py
  - id: openwiki-source-307087f14bd0c7a3cde6ea8d
    resource: repo://src/hhemt/processing_analysis.py
  - id: openwiki-source-21333991bb66bb789b6f0053
    resource: repo://src/hhemt/regrid.py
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
generated: { by: "omp", at: "2027-01-02T05:35:57.396Z" }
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

### SWMM report rows and binary time coordinates

The parser aligns `.rpt` summary rows with `.out` series by `node_id` or `link_id`. A report link ID is the first whitespace-delimited token, kept as text: `207e-207` is not a number, and `0012` is not `12`. The outer merge retains elements even when a report table omits them. After the merge, missing cells in text variables become empty strings so those variables can be written to Zarr as strings. Missing numeric values remain NaN, not zero or additional observations.

The binary reader first checks that the number of timestamps equals `NUM_PERIODS`; a mismatch raises `ProcessingError`. With a `Starting Date` in the sibling `.rpt` and at least two timestamps, it infers a whole-second step from the rounded median spacing. Relative to that start, it snaps timestamps up to the next grid point only if the inferred step is at least one second and every timestamp is already on the grid or at most one second early, within floating-point tolerance. Otherwise it keeps the timestamps as read. This corrects fractional-day truncation in the decoded `date_time` coordinate without adding or dropping report periods. It is separate from the later reindex to the analysis's event-relative `elapsed_s` axis.

Scenario processing and the parsed node/link checks in `compare_swmm_raw()` both call `retrieve_SWMM_outputs_as_datasets()`. The separate `.out` byte comparison compares the files directly; parser normalization cannot change its result.

## Navigating an analysis tree

Mode-table summary groups follow `{family}/{kind}/summary`. An adapter key selects the model; its tree family names the persisted branch. The table lists mode-table summary kinds, not the separate native-mesh groups or every artifact an adapter can produce.

| Adapter key | Persisted family | Kinds |
| --- | --- | --- |
| `tritonswmm` | `tritonswmm` | `surface`, `swmm_node`, `swmm_link`, `performance` |
| `triton` | `triton_only` | `surface`, `performance` |
| `swmm` | `swmm_only` | `swmm_node`, `swmm_link`, `system` |
| `tritonloose` | `triton_loose` | `surface`, `performance` |
| `hecras2dpipe` | `hecras2dpipe` | `swmm_node`, `swmm_link` |

Summaries combine scenarios along `event_iloc`; spatial results retain `x/y`, `node_id`, or `link_id` as appropriate. Standalone system reductions share a scenario source store with node reductions but are selected into a separate group, avoiding duplicate variable placement.

When `toggle_coupling_exchange_flow` is on, the coupled scenario node output includes `coupling_exchange_volume_to_surface_peak_net` on `node_id`, in m³, with NaN for uncoupled nodes. It is the largest cumulative net volume sent from sewer to surface at any solver step end, floored at zero; drainage back into the sewer cancels earlier surcharge. It has no time axis, so the scenario summary carries it unchanged into `tritonswmm/swmm_node/summary` on `(event_iloc, node_id)`. The separate report-interval flow series is excluded from generic summary reduction.

`hecras2dpipe/swmm_node/summary` carries `max_hgl` and `max_depth` on `(event_iloc, node_id)`; `hecras2dpipe/swmm_link/summary` carries `max_flow` on `(event_iloc, link_id)`. Both come from the solved plan HDF and use SI units and original SWMM identifiers. Node depth is peak hydraulic grade minus invert elevation. Parallel barrels of a link are summed at each output time and end before taking the peak absolute flow across the available ends. If the source series for a reduction is absent, the variable is omitted. These are HEC-RAS results, not SWMM output files.

The pipe adapter has no analysis pipe time-series mode. None of the HEC-RAS keys has a gridded `surface` group in the mode tables; their surface results use native-mesh groups instead. See [HEC-RAS adapters](../integrations/hec-ras-adapters.md).

The loose adapter writes distinct `TRITON_loose_*` scenario artifacts. Consolidation gives them the same gridded and performance group layout as TRITON-only, including the observation-series group when configured. The loose performance CF modes reuse TRITON-only variable metadata.

With time-series consolidation enabled, supported `timeseries` branches include TRITON per-rank performance series. A summary group does not imply a corresponding time-series group. Time series use `elapsed_s` relative to event start, with axes established from configured event windows rather than whichever source files happen to remain. SWMM can use a different report interval; observations have their own axis. Unavailable values after reindexing are not additional measurements.

TRITON-bearing families also have `performance/summary_by_rank` beside `performance/summary`. It retains per-event, per-rank totals independently of the timeseries toggle. If a scenario has neither the per-rank summary nor the source series, consolidation keeps the existing group if available; otherwise it warns and omits the group instead of publishing a partial result.

Prefer the owned reader after consolidation:

```python
tree = analysis.process.open_datatree()
```

The reader refreshes the log from disk and requires `datatree_consolidation_complete is True`; a directory on disk is not enough. It opens the tree with caching and initial chunking off, then Dask-auto-chunks non-object variables and non-index coordinates using the stored chunk shape when available. Object columns remain lazy and unchunked because Dask cannot infer their element size; index coordinates are left alone. Current publication rebuilds a consolidated-metadata index and checks its currency. The older reference's blanket statement that stores have no consolidated metadata does not describe this writer.

Coupling diagnostic identifiers, such as decoded node and link labels, use fixed-width Unicode sized to the names rather than object dtype. The object-column handling still matters for existing stores and decoded dates that use object dtype.

Metadata indexing and analysis completion are separate. The underlying `open_store()` uses the Zarr index when the root advertises one, or reads group metadata directly when no index exists. `prefer_index=False` forces a direct read even if an index exists. This fallback permits opening an older unindexed store; it does not bypass the analysis reader's completion gate.

## Native-mesh surface results and GeoTIFF export

Each HEC-RAS key writes `sims/{event_id}/processed/{key}_mesh_summary.zarr` from the solved plan HDF. It holds mesh topology plus water-surface, depth, and cell-velocity output prints on `timestep` (minutes since the run start) alongside peak fields. Peak water surface comes from the solver's running maximum, which sees steps between prints; peak velocity is reduced from the prints subject to the configured depth threshold.

The native-mesh reader keeps the plan's cell ground height separate from the effective adapter terrain sampled at each cell centre. The latter uses the scenario analysis's footprint treatment. The recorded water-surface residual measures how far the plan ground falls outside the sampled terrain range; it does not rewrite the plan's depth or water surface.

Analysis consolidation reads each planned key into its own `{key}/mesh/summary` group. It drops the print axis, stacks the peak fields on `event_iloc` with an `event_id` coordinate, and stores the shared topology once. Within a key, differences in face IDs, node IDs, node coordinates, or connectivity are errors that name the scenario. A missing source store raises `FileNotFoundError`. If a scenario is recorded as removed, consolidation keeps the existing group as written or refuses if there is no group to keep. These groups do not participate in scenario summary clearing.

`hhemt rasterize-mesh` reads that analysis group by default, or takes one event's store via `--store` and discards its prints. It writes one GeoTIFF per selected face field, with one band per event for the analysis group. The prepared grid is the default; a named grid takes `--grid-crs`, `--grid-transform`, and `--grid-shape`. Target cell centres take the value of the containing face. The target must be north-up, overlap the mesh, share its CRS (no reprojection), and meet the finite-cell fraction threshold in every band. A recorded mesh grid ID, if present, must match the prepared grid.

Exporting `max_flood_depth` verifies the adapter's recorded terrain file and SHA-256 and checks that the file still matches the prepared grid's shape and transform. Rasterization maps the stored depth values; it does not recalculate them against a new bed elevation on the target grid.

## Completion and crash recovery

A gridded TRITON series is built from independently flagged chapter stores. Resume uses covered timestep coordinates, not a count of chapters. Before merging, the Zarr publisher requires chapter indexes contiguous from zero; it refuses a missing interior chapter instead of publishing a gapped result. Publication occurs through a temporary store and rename; the `{artifact}.done` marker follows completed publication and authorizes chapter cleanup. A leftover chapter directory after that marker is not by itself incomplete data. The NetCDF arm similarly publishes one file, flags it, then removes chapters.

If per-chapter clearing reclaims the last processable raw file before unified publication, a retry can publish directly from the chapters. The raw directory must still exist, the unified `.done` marker must be absent, and the remaining flagged stores must form a nonempty chapter sequence starting at zero with no gaps. The shared writer loads no raw timesteps on this path; it publishes the chapters as Zarr or NetCDF according to `target_processed_output_type`.

A missing raw directory raises `FileNotFoundError` before the chapter check. An existing directory with no processable files and no flagged stores also raises `FileNotFoundError`, with a distinct message; side files alone do not count as processable output. A nonempty but gapped set raises `ProcessingError`. Index continuity admits publication of the retained chapters; it cannot reconstruct missing raw data.

Analysis consolidation updates the store in place: it may hold the only remaining copy of the series. The finalizer removes the root consolidation stamp, writes summaries, performs any remaining serial series consolidation, and verifies and clears elected scenario stores. It writes root attributes last inside the write block; deferred metadata consolidation then rebuilds the index. Reuse requires a current root stamp and a matching log completion verdict, input fingerprint, and producing-build check. An allocated store additionally requires current completion records for required events, a compatible layout, and a consolidated index.

When the override permits `SLOT` above coupling interval `1`, the analysis root records `coupling_interval_status: ungraded coupling interval`, and the status contributes to the consolidation fingerprint. When replacement results no longer carry that status, the in-place write removes the old attribute rather than retaining it through the metadata merge.

Write-through changes who writes the series, not the public group paths. When time-series consolidation is enabled and no observation points are configured, allocation lays out the series groups with one event per chunk. Each event job fills its own region, reads it back, and records completion against the group layout before any source clearing. Configured observation points and the explicit two-pass fallback use serial consolidation instead. See [time-series consolidation](../workflows/time-series-consolidation.md).

Once scenario summaries have been cleared, their pending/done clearing record identifies the canonical groups and variables. Cleared events cannot simply disappear from the analysis: consolidation refuses a rewrite that would lose their only stored slice. See [reprocessing and retention](../workflows/reprocessing-and-retention.md).

## Selection is downstream of statistics

`timeseries_selection.py` defines a closed selectable domain by kind and persisted family, using adapter declarations for family-specific names and capabilities. `None`, blank, empty list, and `all` keep the full domain; `default` is family-specific, and explicit lists are checked against the families' union then intersected with each family's domain.

Pruning runs after summaries and never prunes static variables or unrelated dimensions such as observation-point series. Zarr records removed names before deleting arrays; NetCDF stamps the replacement file and publishes it by rename. Rebuilding summaries from a pruned source is refused rather than silently dropping statistics.

## Experiment trees and heterogeneous inputs

The experiment `parameters` dataset describes every defined member; only completed members have result nodes. `allow_incomplete=True` skips incomplete members as a whole, with diagnostics, rather than assembling partial event subsets under a misleading complete member. Member summaries and series are copied/read back before clearing can remove the source tree; pending/done movement records preserve recovery authority.

The experiment prefixes every copied data group with `member_{id}/`, including per-rank summaries and coupling diagnostics. The copy follows the groups present in the member tree rather than a fixed list of branch names.

The experiment copies the ungraded interval status from a member tree's root onto its `member_{id}` node and the experiment root. For moved members it can reuse the status already stored on the member node; when rebuilding summaries it checks current inputs first, then falls back to the stored member status. When a rewritten member no longer carries the status, its old attribute is removed. The experiment root retains the marker while any stored member node still has it, including one not rewritten in that pass.

Across scenario joins, variable-set comparison runs for every summary mode, not only performance. The `event_iloc` coordinate `variable_set_across_members` preserves the finding through attribute conflict dropping. Missing variables are NaN-filled, so cross-event statistics may cover only a subset. The cause text is separate: only the coupled, TRITON-only, and loose performance modes suggest differing solver builds as the likely cause. Other modes do not diagnose the cause.

## Metadata and provenance ownership

`apply_cf_attributes()` uses `variable_entry()` to resolve mode overrides, base entries, water-quality entries, water-surface entries, and, for `eda_` modes only, static and dynamic EDA entries. Unknown variables get a humanized fallback label, not fabricated units or a standard name. Mixed pollutant units require the per-pollutant unit coordinate and an explanatory comment rather than one false scalar unit.

Annotation and publication are separate checks: consolidation rejects data variables outside the toolkit CF vocabulary plus the extension of the group's owning adapter. An extension does not admit that variable into another adapter's group, and the label fallback does not make an undeclared variable publishable.

Consolidation derives advertised variables and descriptors from the assembled datasets, embeds a deterministic RO-Crate core as `ro_crate_metadata`, and writes the co-located sidecar separately. Per-event producing coordinates remain authoritative; a uniform root producing stamp is only a fast path. See [provenance and publication](../integrations/provenance-and-publication.md) and [reporting and portable bundles](../workflows/reporting-and-portable-bundles.md).

This page is source-grounded; no solver, output-file round trip, scheduler query, or test suite was run during authoring. Stage entrypoints are covered by [ensemble lifecycle](../workflows/ensemble-lifecycle.md).
