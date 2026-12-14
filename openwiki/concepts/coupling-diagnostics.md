---
type: concept
title: Coupled exchange and hydraulic diagnostics
description: Describes ordered coupling nodes, signed exchange decoding, interval means, optional diagnostic captures, and solver-used manhole metadata.
tags: [coupling, hydraulics, diagnostics, outputs]
verified:
  - by: openwiki/0.9.0
    at: 2026-12-14T05:15:23.570Z
sources:
  - id: openwiki-source-aba496d9ed9e3f204d80eb3e
    resource: repo://docs/how-to/open-water-outfalls.md
  - id: openwiki-source-97f7ba4552e0858d5bfe3a6f
    resource: repo://docs/how-to/per-node-manhole-values.md
  - id: openwiki-source-72b4b68e10f8e0e447896c4e
    resource: repo://docs/reference/coupled-inflow-nodes.md
  - id: openwiki-source-a88bc56cd570e4f0b6a0fd60
    resource: repo://src/hhemt/adapters/triton.py
  - id: openwiki-source-84f2133a4654ea7ea78b4b50
    resource: repo://src/hhemt/config/analysis.py
  - id: openwiki-source-61d64405d5956ae8ea9a2d7c
    resource: repo://src/hhemt/coupling_diagnostics.py
  - id: openwiki-source-fc5d469d05cd2e1bd2f0012b
    resource: repo://src/hhemt/coupling_exchange.py
  - id: openwiki-source-51e3de6ce2768ffa36863efa
    resource: repo://src/hhemt/process_simulation.py
  - id: openwiki-source-307087f14bd0c7a3cde6ea8d
    resource: repo://src/hhemt/processing_analysis.py
  - id: openwiki-source-cbb6b02e668804cc97a4e3d1
    resource: repo://src/hhemt/run_simulation_runner.py
  - id: openwiki-source-76507eb2d2ecd573f79f8fd2
    resource: repo://src/hhemt/run_simulation.py
  - id: openwiki-source-92b126da4e4928a37957abfc
    resource: repo://src/hhemt/scenario.py
  - id: openwiki-source-26a764e36745544ab264a8b2
    resource: repo://src/hhemt/triton_cfg.py
  - id: openwiki-source-24c628094e8ac37c9ddce72a
    resource: repo://src/hhemt/verification/__init__.py
generated: { by: "omp", at: "2026-12-14T05:15:23.570Z" }
---

# Coupled exchange and hydraulic diagnostics

## Identity precedes decoding

Scenario preparation selects coupling nodes and writes them in SWMM model node order. Selection refuses candidates that cannot be placed from their node definition and coordinates. The one-node-per-cell reduction applies only to `legacy` coupling mode; declared `list` and `all_junctions` modes retain their declared coupled set. The exchange binary's slot order is the order of `coupling_nodes.txt`, not the order a plotting consumer happens to request.

Only `tritonswmm` consumes the coupling list. Without it, scenario preparation writes no list and the coupling-specific preflight checks are skipped. The loose adapter's one-way SWMM flooding inputs do not establish a two-way exchange measurement: its outputs use the TRITON-only surface reader over the `tritonloose` family.

See [scenario inputs and SWMM](../integrations/scenario-inputs-and-swmm.md) for preparation and node eligibility.

## Isolated exchange versus SWMM inflow

`coupling_exchange.py` decodes `*_exchange_replay.bin`, the per-surface-step array of exchange flows handed to SWMM. This is the isolated coupling term; SWMM node inflow also includes other sources and is not a substitute.

Both exchange formats are little-endian. V2 (`SWM2`) has a 12-byte header with magic, node count, and value width (4 or 8 bytes). V3 (`SWM3`) adds a 4-byte `coupling_flags` word; bit 0 records whether SWMM sub-stepping was on. Both formats use the same record: `dt` followed by one flow per coupling node, all at the header's value width. The analysis decoder uses the header length to find the first record; it rejects widthless V1 (`SWMM`), mismatched or duplicate node lists, zero records, and a trailing partial record.

On disk, exchange is in cfs. Conversion uses `0.028316847`, preserving the signed convention:

- positive: surface → sewer, drainage;
- negative: sewer → surface, surcharge.

Statistics stream records in blocks, integrating directional and signed volumes with `q * dt`. They retain directional peaks, first peak times, and surcharge duration. Peak times are returned in minutes; surcharge duration is seconds.

## Reporting intervals are volume-weighted

`to_reporting_intervals()` distributes a step across every reporting interval it overlaps, accumulates flow × overlap duration, then divides by interval length. It is not instantaneous sampling. Times must be finite, increasing, and evenly spaced; a single report time requires an explicit interval length. Invalid time axes or insufficient final coverage raise `ProcessingError`.

**Numerical boundary:** final coverage accepts a shortfall of up to `1e-3` of a reporting interval. The source explicitly calls this a guessed floating-point coverage tolerance, not an empirically established solver-error bound. Fractional timestep accumulation can also vary at rounding level with block partitioning. Do not turn these implementation tolerances into physical accuracy guarantees.

Processing maps the decoded series into `coupling_exchange_flow(date_time, node_id)` and eight per-node statistics. Noncoupled nodes receive NaN, while `is_coupling_node` explicitly distinguishes membership. Exactly one exchange replay file is required when flux output is enabled; missing or ambiguous input refuses processing rather than silently omitting the variable.

### Replay coverage for hotstart is a different check

The resume picker reads coverage from a single replay file. It accepts V2 and V3, sums `dt` over whole records in the file's own precision to match the solver, and ignores a trailing partial record. It chooses the newest complete checkpoint whose readable start time is at most coverage plus the solver's `1e-6` s tolerance. If the checkpoint time cannot be parsed it is not treated as uncovered; if file coverage is unknown it falls back to the newest complete checkpoint. If none is covered, it starts fresh.

If the solver still refuses a resume for short replay coverage, the runner can use that refusal to set aside the attempted and later uncovered checkpoint configurations. If no earlier covered checkpoint remains it sets aside the run output directory instead. The existing retry then steps back or starts at step zero; the failed attempt still counts and the files are not deleted.

## Optional hydraulic captures

`coupling_diagnostics.py` decodes SWMM solve-step, path-3 node, link-flow, surface edge-flux, timestep-limiter, domain-balance, wet-cell, and driven-outfall captures. Binary readers require file-specific magic, version 1, eight-byte values, and the appropriate item count; node, link, and outfall sidecars fix column identity. Text readers require the expected percent-header columns.

The SWMM step capture uses `DSP1` for the legacy 48-byte fixed portion of each record, or `DSP2` for a 64-byte fixed portion when sub-stepping is active. Both retain the trailing variable-length list of nonconverged node indices. Only `DSP2` exposes `swmm_step_n_substeps`, `swmm_step_n_nonconv_substeps`, and `swmm_step_swmm_clock` (seconds). A `DSP2` record describes the entire coupled step: trials are summed over sub-steps, and the node count includes nodes that were nonconverged at the end of any sub-step.

SWMM capture volumes/flows are converted from ft³/cfs to SI on read. The lazy per-step path-3 view is an exception: it retains ft³ and carries the conversion factor as metadata. Surface captures are already SI.

For a coupled run, `toggle_coupling_diagnostics` enables the standard captures; `swmm_diagnostic_links` separately requests link flow. Processing writes the captures to `processed/coupling_diagnostics/{name}.{type}`, and analysis consolidation writes them under `tritonswmm/coupling_diagnostics/{name}`. An existing scenario store recorded as written is reused, including after raw reclamation. An expected raw file or sidecar that is missing when ingestion is needed raises an error. `swmm_diagnostic_node_path3_per_step` is separate: processing validates and closes the raw per-step capture without creating a scenario store or analysis group.

Analysis consolidation joins each capture on `event_iloc`, aligning ragged step or interval indexes and padding with NaN. If a scenario store is missing, consolidation preserves the existing analysis group rather than dropping that scenario's slice. If neither source nor group exists, it refuses the rebuild.

### Opt-in coupling controls

`swmm_substep` defaults to `false`: SWMM routes once per TRITON step. On a supporting solver, `true` divides that step into equal routing sub-steps as needed by SWMM's limit. TRITON reads depths at the end of the last sub-step. This can change hydraulic results, and the solver requires the same sub-step setting on resume. Capture still has to be requested separately.

`swmm_book_surface_flood` also defaults to `false`. On a supporting solver, `true` books sewer-to-surface exchange as Flooding Loss and surface-to-sewer exchange as External Inflow, separately from the node's own FLOW inflow. It changes reporting, not the hydraulic values or replay bytes. A resume with a different setting mixes the two accounting conventions in the report. The toolkit emits either CFG key only when enabled for a coupled run; older solver builds may ignore the keys.

### TRITON-only and stand-alone readers

For TRITON-only, the same toggle writes just `diag_domain_balance`, `diag_wet_cells`, and `diag_dt_limiter`, without the SWMM keys. The three decoded captures go to `processed/triton_only_diagnostics/` beside the scenario time series, so a coupled run and a TRITON-only run can retain the same capture name independently. The analysis-level capture writer is coupled-only; it does not consolidate the TRITON-only capture stores.

`read_exchange_hold()` is a stand-alone decoder, not an ingestion entrypoint. It reads SI depths and shared-cell scale factors on the TRITON step axis from `exchange_hold.bin`, using `coupling_nodes.txt` and `outfall_stage.nodes` to check identities and widths. It validates the header and record boundaries and returns an in-memory dataset. The capture is not in the scenario ingestion or raw-only validation lists, so the decoder alone does not create a scenario store or analysis group. Stand-alone verification measures take decoded datasets or arrays, not paths.

## Driven outfall stage is a separate measurement

A configured open-water outfall appears in `is_open_water_outfall`. For `driven_stage`, processing requires the recorded `driven_outfalls.txt`, `outfall_stage.bin`, and its sidecar with matching names and order. It attaches `outfall_stage_m` and `outfall_discharge_m3s` as time-weighted report-interval means on the node axis, with NaN elsewhere. Stage is the elevation set by TRITON; discharge is positive toward open water and negative for backflow. Neither is the coupling exchange flux. Incomplete capture coverage is an error, not a reason to omit the series.

For `crown_rim`, the outfall is instead converted to a coupling junction with its rim raised to the conduit crown and a generated manhole-table row. Both representations receive the open-water flag, but only `driven_stage` attaches the stage/discharge series. Processing matches outfall names by SWMM's ASCII case fold.

## Manhole values are provenance, not a guessed default

A configured per-node manhole CSV needs finite positive diameters and finite nonnegative loss coefficients. Missing coupling-node rows refuse by default; `manhole_table_fill_with_constants: true` fills missing nodes but does not excuse unknown names or malformed rows. Preparation writes a complete `manhole_table.txt` in coupling-node order.

Processing reads that **written** table and attaches `manhole_diameter` and `manhole_loss_coefficient` on `node_id`, with NaN at uncoupled nodes. It does not infer what an earlier run used from the current constants. Native builds must read `swmm_manhole_table`; the current capability guard refuses container mode because its admitted image set for this key is empty.

## Downstream and retention boundary

Exchange, path-3, and driven-outfall time-dependent node variables are excluded from generic node summary reduction. Read their time series through the time-series branch when consolidated, rather than treating an interval mean as an instantaneous measurement. Diagnostic captures have separate DataTree groups. See [output data model](output-data-model.md).

Replay reclamation is gated so enabled exchange processing can read the sidefile before the coupled node store is written. See [reprocessing and retention](../workflows/reprocessing-and-retention.md) before deleting raw captures, and [diagnostics](../operations/diagnostics-and-in-flight-control.md) for operations. No solver, remote service, or tests were exercised for this page.
