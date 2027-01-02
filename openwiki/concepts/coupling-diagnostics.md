---
type: concept
title: Coupled exchange and hydraulic diagnostics
description: Describes ordered coupling nodes, signed exchange decoding, interval means, optional diagnostic captures, and solver-used manhole metadata.
tags: [coupling, hydraulics, diagnostics, outputs]
verified:
  - by: openwiki/0.9.0
    at: 2027-01-02T05:35:57.396Z
sources:
  - id: openwiki-source-aba496d9ed9e3f204d80eb3e
    resource: repo://docs/how-to/open-water-outfalls.md
  - id: openwiki-source-97f7ba4552e0858d5bfe3a6f
    resource: repo://docs/how-to/per-node-manhole-values.md
  - id: openwiki-source-72b4b68e10f8e0e447896c4e
    resource: repo://docs/reference/coupled-inflow-nodes.md
  - id: openwiki-source-a88bc56cd570e4f0b6a0fd60
    resource: repo://src/hhemt/adapters/triton.py
  - id: openwiki-source-8eb86505dd5d79a25ac5bae9
    resource: repo://src/hhemt/adapters/tritonloose.py
  - id: openwiki-source-5431e03c2c45d821378132c1
    resource: repo://src/hhemt/adapters/tritonswmm.py
  - id: openwiki-source-5b4f508510e1ffb89526853a
    resource: repo://src/hhemt/cf_conventions.py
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
  - id: openwiki-source-5fee4361564019699ffd6a76
    resource: repo://src/hhemt/validation.py
  - id: openwiki-source-24c628094e8ac37c9ddce72a
    resource: repo://src/hhemt/verification/__init__.py
generated: { by: "omp", at: "2027-01-02T05:35:57.396Z" }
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

`coupling_exchange_volume_to_surface_peak_net` is the largest cumulative net volume sent to the surface by each node, in m³, measured from the start of the replay to any step end and floored at zero. It reverses the replay sign before taking the maximum, so drainage back into the sewer cancels earlier surcharge in the running total. It is neither gross sewer-to-surface volume nor peak flow.

## Reporting intervals are volume-weighted

`to_reporting_intervals()` distributes a step across every reporting interval it overlaps, accumulates flow × overlap duration, then divides by interval length. It is not instantaneous sampling. Times must be finite, increasing, and evenly spaced; a single report time requires an explicit interval length. Invalid time axes or insufficient final coverage raise `ProcessingError`.

**Numerical boundary:** final coverage accepts a shortfall of up to `1e-3` of a reporting interval. The source explicitly calls this a guessed floating-point coverage tolerance, not an empirically established solver-error bound. Fractional timestep accumulation can also vary at rounding level with block partitioning. Do not turn these implementation tolerances into physical accuracy guarantees.

Processing maps the decoded series into `coupling_exchange_flow(date_time, node_id)` and nine per-node statistics. Noncoupled nodes receive NaN, while `is_coupling_node` explicitly distinguishes membership. Exactly one exchange replay file is required when flux output is enabled; missing or ambiguous input refuses processing rather than silently omitting the variable.

### Replay coverage for hotstart is a different check

The resume picker reads coverage from a single replay file. It accepts V2 and V3, sums `dt` over whole records in the file's own precision to match the solver, and ignores a trailing partial record. It chooses the newest complete checkpoint whose readable start time is at most coverage plus the solver's `1e-6` s tolerance. If the checkpoint time cannot be parsed it is not treated as uncovered; if file coverage is unknown it falls back to the newest complete checkpoint. If none is covered, it starts fresh.

If the solver still refuses a resume for short replay coverage, the runner can use that refusal to set aside the attempted and later uncovered checkpoint configurations. If no earlier covered checkpoint remains it sets aside the run output directory instead. The existing retry then steps back or starts at step zero; the failed attempt still counts and the files are not deleted.

## Optional hydraulic captures

Binary diagnostic readers check file-specific magic, header version `1`, eight-byte values, and the appropriate item counts. A layout revision can have a new magic without changing the header version. Name sidecars label columns in file order and must not repeat names. Readers use fixed-width Unicode for decoded labels such as node and link IDs rather than object arrays, so Dask can size automatic chunks. Text readers require the expected percent-header columns.

The SWMM step capture uses `DSP1` for the legacy 48-byte fixed portion of each record, or `DSP2` for a 64-byte fixed portion when sub-stepping is active. Both retain the trailing variable-length list of nonconverged node indices. Only `DSP2` exposes `swmm_step_n_substeps`, `swmm_step_n_nonconv_substeps`, and `swmm_step_swmm_clock` (seconds). A `DSP2` record describes the entire coupled step: trials are summed over sub-steps, and the node count includes nodes that were nonconverged at the end of any sub-step.

SWMM capture volumes and flows are generally converted from ft³/cfs to SI. The lazy per-step path-3 view retains ft³, and the node trace keeps engine units; both carry conversion metadata for the volume terms. Surface captures are already SI.

For coupled runs, `toggle_coupling_diagnostics` selects the standard six captures: `swmm_step`, `swmm_node_path3`, `edge_flux`, `domain_balance`, `wet_cells`, and `dt_limiter`. `swmm_diagnostic_links` selects link flow separately. Processing writes one store per capture to `processed/coupling_diagnostics/{name}.{type}`, and analysis consolidation writes the corresponding groups under `tritonswmm/coupling_diagnostics/{name}`. An existing scenario store recorded as written is reused, including after raw reclamation. When ingestion is needed, a missing raw file or sidecar is an error.

Capture discovery searches recursively under the active model's output directory (`out_tritonswmm/` for coupled runs) and refuses duplicate files with the requested basename. Sidecars are taken beside the binary when present; otherwise the same one-match rule applies.

Analysis consolidation joins each capture on `event_iloc`, aligning ragged step or interval indexes and padding with NaN. If a scenario store is missing, consolidation preserves the existing analysis group rather than dropping that scenario's slice. If neither source nor group exists, it refuses the rebuild.

`domain_balance.csv` accepts four exact percent headers: the base columns, optionally both driven-outfall columns, and independently an optional `swmm_spill_return_m3` before the edge terms. The spill column is emitted by a supporting solver when `swmm_flood_head_cap=1`; it is the interval volume returned from the sewer, positive into the surface domain and included in the residual. The reader exposes it only when the header contains it, in m³, and the coupled vocabulary recognizes it for consolidation.

### Raw-only captures

These have separate switches and do not depend on `toggle_coupling_diagnostics`:

| Analysis setting | Raw file and name lists | Decoded axes and contents |
| --- | --- | --- |
| `swmm_diagnostic_node_path3_per_step` | `swmm_node_path3_step.bin`, `swmm_node_diag.nodes` | Coupled step and non-outfall node; signed path-3 volume in ft³. |
| `swmm_diagnostic_node_volume` | `swmm_node_volume.bin`, `swmm_node_volume.nodes` | Print interval and ordered non-outfall node. `DNV1` has an SI volume account and branch step counts. `DNV2` adds lost-flow, depth-drop, floor-creation, and split link/lateral/exchange terms. `DNV3` extends DNV2 with maximum ponded volume/depth disagreement and the accepted-step count above 0.003 m³. `DNV4` instead extends DNV2 with `carried_end_m3` (water carried into the next step at interval end) and `carried_level_max_m` (maximum carried water as a level). The magic selects the layout and `record_version` labels it. |
| `swmm_diagnostic_exchange_hold` | `exchange_hold.bin`, `coupling_nodes.txt`, `outfall_stage.nodes` | TRITON step × coupling node or driven outfall; SI depths and shared-cell exchange scale factors. |
| `swmm_diagnostic_conduit_attribution` | `swmm_conduit_attribution.bin`, `swmm_conduit_attribution.links` | `DCA1`: print interval and conduit; SI storage snapshots, end-node attribution, and absolute throughput. |
| `swmm_diagnostic_node_trace` | `swmm_node_trace.bin`, `swmm_node_trace.nodes` | `DNT1`: routing step and selected node; last-trial branch, state and clamp flags, and update terms in engine units. |

For the captures in the table, processing finds the requested raw file and required name lists, checks the format and record boundaries through the decoder, then closes the dataset. None is ingested into a scenario store or consolidated into the analysis tree. `read_exchange_hold()` takes the node and outfall order from the two lists; no outfall sidecar is needed when none is driven. Preflight refuses exchange-hold capture unless the coupling interval is one and the lag is zero; the solver also refuses the capture on checkpoint resume.

`swmm_diagnostic_conduit_momentum` independently requests `swmm_diag_conduit_momentum=1` in the coupled CFG. This is a solver-output record for verification, not a hydraulic change or an entry in the scenario processing capture table. Toolkit scenario processing neither validates it through that table nor ingests it, and analysis consolidation does not include it. See [solver verification](solver-verification.md) for the distinction between a raw measurement and a grade.

`read_exchange_applied()` separately decodes an open-loop driver's `swmm_exchange_applied.bin` (`DEA1`). The header counts delimit a per-routing-step applied-flow section and a per-window directional-volume section, both labeled by the supplied ordered coupling-node list and returned in SI. This reader is not part of the scenario capture ingest or raw validation list.

### Opt-in coupling controls

`swmm_substep` defaults to `false`: SWMM routes once per TRITON step. On a supporting solver, `true` divides that step into equal routing sub-steps as needed by SWMM's limit. TRITON reads depths at the end of the last sub-step. This can change hydraulic results, and the solver requires the same sub-step setting on resume. Capture still has to be requested separately.

`swmm_book_surface_flood` also defaults to `false`. On a supporting solver, `true` books sewer-to-surface exchange as Flooding Loss and surface-to-sewer exchange as External Inflow, separately from the node's own FLOW inflow. It changes reporting, not the hydraulic values or replay bytes. A resume with a different setting mixes the two accounting conventions in the report. The toolkit emits either CFG key only when enabled for a coupled run; older solver builds may ignore the keys.

`swmm_node_volume_exact=1` changes the hydraulic node update and can produce DNV4 when node-volume capture is requested separately. `swmm_slot_full_area_flow=1` caps the momentum equation's flow area at full pipe area without removing slot storage. Both default to off and require `SLOT`. Scenario preparation refuses the nondefault settings and the conduit momentum capture with container images or native builds that do not read the requested key; a configured field is not proof of solver support.

The analysis tree's consolidation fingerprint includes the selected ingested captures and nondefault settings such as the exact-node and full-area-flow switches. It includes the ungraded interval status when the override permits a run that resolves to `SLOT` above interval `1`; the coupled tree root also records that status. This is tree reuse metadata, not a solver verification verdict.

### Surface captures in TRITON-only and loose runs

For both `triton` and `tritonloose`, the same toggle writes just `diag_domain_balance`, `diag_wet_cells`, and `diag_dt_limiter`, without the SWMM keys. Processing uses the active model's raw directory and anchors the decoded stores beside that model's scenario time series:

| Model | Raw capture search | Capture stores |
| --- | --- | --- |
| `triton` | `out_triton/` | `processed/triton_only_diagnostics/` |
| `tritonloose` | `out_tritonloose/` | `processed/tritonloose_diagnostics/` |

An enabled loose run needs no completed TRITON-only run to ingest its captures: it reads its own files and a missing capture is reported against `out_tritonloose`. The analysis-level capture writer is coupled-only; neither set of surface capture stores is consolidated there.

## Driven outfall stage is a separate measurement

A configured open-water outfall appears in `is_open_water_outfall`. For `driven_stage`, processing requires the recorded `driven_outfalls.txt`, `outfall_stage.bin`, and its sidecar with matching names and order. It attaches `outfall_stage_m` and `outfall_discharge_m3s` as time-weighted report-interval means on the node axis, with NaN elsewhere. Stage is the elevation set by TRITON; discharge is positive toward open water and negative for backflow. Neither is the coupling exchange flux. Incomplete capture coverage is an error, not a reason to omit the series.

For `crown_rim`, the outfall is instead converted to a coupling junction with its rim raised to the conduit crown and a generated manhole-table row. Both representations receive the open-water flag, but only `driven_stage` attaches the stage/discharge series. Processing matches outfall names by SWMM's ASCII case fold.

## Manhole values are provenance, not a guessed default

A configured per-node manhole CSV needs finite positive diameters and finite nonnegative loss coefficients. Missing coupling-node rows refuse by default; `manhole_table_fill_with_constants: true` fills missing nodes but does not excuse unknown names or malformed rows. Preparation writes a complete `manhole_table.txt` in coupling-node order.

Processing reads that **written** table and attaches `manhole_diameter` and `manhole_loss_coefficient` on `node_id`, with NaN at uncoupled nodes. It does not infer what an earlier run used from the current constants. Native builds must read `swmm_manhole_table`; the current capability guard refuses container mode because its admitted image set for this key is empty.

## Downstream and retention boundary

Exchange, path-3, and driven-outfall time-dependent node variables are excluded from generic node summary reduction. Read their time series through the time-series branch when consolidated, rather than treating an interval mean as an instantaneous measurement. Diagnostic captures have separate DataTree groups. See [output data model](output-data-model.md).

Replay reclamation is gated so enabled exchange processing can read the sidefile before the coupled node store is written. See [reprocessing and retention](../workflows/reprocessing-and-retention.md) before deleting raw captures, and [diagnostics](../operations/diagnostics-and-in-flight-control.md) for operations. No solver, remote service, or tests were exercised for this page.
