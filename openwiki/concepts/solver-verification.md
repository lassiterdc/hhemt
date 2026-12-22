---
type: concept
title: Solver verification measures
description: Maps decoded TRITON-SWMM captures to scoped verification measures, result rows, and figures, including how to report missing evidence.
tags: [verification, triton, swmm, diagnostics, numerics]
verified:
  - by: openwiki/0.9.0
    at: 2026-12-22T05:21:39.245Z
sources:
  - id: openwiki-source-f425baa24a8f3742358b8875
    resource: repo://src/hhemt/adapters/hecras2d.py
  - id: openwiki-source-27aa71ade9d5e148a1f5cfc6
    resource: repo://src/hhemt/adapters/hecras2dpipe.py
  - id: openwiki-source-61d64405d5956ae8ea9a2d7c
    resource: repo://src/hhemt/coupling_diagnostics.py
  - id: openwiki-source-24c628094e8ac37c9ddce72a
    resource: repo://src/hhemt/verification/__init__.py
  - id: openwiki-source-bb3049136a5f6e741199bc6b
    resource: repo://src/hhemt/verification/agreement.py
  - id: openwiki-source-fa938bdaa7caa627c9712645
    resource: repo://src/hhemt/verification/figures.py
  - id: openwiki-source-eb50826909df7ccad0cd9eab
    resource: repo://src/hhemt/verification/known_answer.py
  - id: openwiki-source-864036417ba785cf137ef626
    resource: repo://src/hhemt/verification/ledger.py
  - id: openwiki-source-e04215da7f73aa1912b74bd9
    resource: repo://src/hhemt/verification/neutrality.py
  - id: openwiki-source-cefc2391ea17432efcb9a982
    resource: repo://src/hhemt/verification/node_tolerance.py
  - id: openwiki-source-ddb1bb25d11bf8ad00ecac4e
    resource: repo://src/hhemt/verification/numerics.py
  - id: openwiki-source-edb1b9c44d8f37b7a83f98b1
    resource: repo://src/hhemt/verification/rows.py
generated: { by: "omp", at: "2026-12-22T05:21:39.245Z" }
---

# Solver verification measures

## From captures to evidence

`hhemt.coupling_diagnostics` and `hhemt.coupling_exchange` read solver captures. `hhemt.verification` consumes decoded datasets or caller-supplied arrays and produces measure results and result rows. It does not compile or run the solvers, read the files itself, or act as a routine analysis-store consolidation stage. `verification.figures` takes results or arrays and returns Matplotlib figures; the caller decides where and whether to save them.

For example, `read_exchange_hold()` decodes the depths the exchange kernel read, rather than inferring them from final outputs. It labels each step by end time and duration, attaches coupling-node and driven-outfall IDs from the name files, and preserves shared-cell identity through `cell_index`. It rejects incompatible headers, inconsistent counts and truncated records. See [coupling diagnostics](coupling-diagnostics.md) for the surrounding capture and storage contracts.

## What the measures judge

| Measure | Interpretation |
| --- | --- |
| M1 — TRITON domain ledger | Storage change minus signed inflows and outflows, checked per interval against an absolute-plus-relative tolerance. Driven-outfall backflow deficit is reported separately, not counted as a flux. |
| M2 — SWMM continuity | The system verdict uses report continuity scalars alone. Node percentages are context (litre entries are excluded); the separate node verdict uses captured local volume closure. |
| M3 — Exchange conservation | Integrates mean node flows over the report interval and checks the sum against the oppositely signed TRITON ledger term. Path-3 volume is summarized separately from the decoded step diagnostic. |
| M4 — Model agreement | Compares coupled fields or node values with standalone results. Wet-cell overlap uses a chosen depth threshold and only jointly finite cells. For the surface difference, the interval budget and signed local check have separate grades. |
| M5 — Outfall transfer | Tests two hops separately: boundary forcing to outfall-cell water surface, then surface to stage supplied to SWMM. Both the measure and figure align them at SWMM step midpoints. |
| M6 — Step behavior | Summarizes realized TRITON step sizes and limiting cells. SWMM nonconvergence and its co-location with node closure failures are diagnostics; harm is graded separately on open-loop pairs. |
| M7 — Courant refinement | Reports successive absolute changes and their ratio for exactly 0.5, 0.25 and 0.125. Coupling-interval variation is exchange-frequency sensitivity relative to the smallest interval, not convergence evidence. |
| M8 — Event table | Requires each requested event and M1–M7 scalar. Production context is an optional distribution alongside the results, not a substitute or a verdict. Absent context is flagged and its statistics left empty. |
| M9 — Neutrality | Compares two repeats with the treatment off and two with it on. Identical results verify neutrality for that quantity; a between-treatment difference exceeding both within-treatment differences fails it; otherwise it is unresolved. For arrays the between-treatment comparison uses treatment means. |
| M10 — Known answers | K1 checks a flat water surface at rest; K2 checks manhole exchange; K3 checks driven-outfall stage and backflow. Input-derived expectations are independent of the quantity being checked, and the caller supplies the tolerances. |

## What decides the separate grades

- **M2 node closure:** At every node and print interval, subtract node volume change and link-attributed storage from summed net inflow. Compare the absolute residual to `max(floor, k × gross inflow)`. The row names the node and interval with the worst residual-to-tolerance ratio. Without the node-volume capture, the node term is `NOT CHECKED`; the system grade is unchanged.
- **M4 interval budget:** For each print interval, compare the coupled-minus-TRITON-only storage change with the differences in sewer exchange, outfall backflow, boundary flow, rain, and clamp terms. Every interval must meet the absolute-plus-relative tolerance. Domain closure does not settle where or when the surface changed.
- **M4 signed local grade:** Check the largest absolute depth differences against exchange in each cell's D8 contributing area. A deeper cell needs prior sewer flooding or outfall backflow; a shallower cell needs prior intake. Unrecorded divergence or potentially decisive missing exchange gives `NOT CHECKED`. A failed cell takes precedence over missing ones.
- **M6 intervention harm:** Compare two open-loop arms replaying the same recorded series, with only `MAX_TRIALS` raised or `HEAD_TOLERANCE` lowered. At a node where nonconverged steps decrease, compare closure magnitudes against the node tolerance. A larger base closure beyond tolerance is `NOT VERIFIED`; a larger intervention closure beyond tolerance is `UNRESOLVED`; a difference within tolerance is `VERIFIED`. Missing pairs or tolerances and nodes without fewer nonconverged steps are `NOT CHECKED`.

### Read the node-volume layout before selecting a tolerance

The M2 node-closure formula above is the legacy `DNV1` check. It keeps the e4ee1f5 calibration (0.18 m³ floor, multiplier 48), and physical loss or creation is `NOT CHECKED` because that capture has neither `d_drop` nor `c_floor`. For `DNV2`, supply the V2 tolerance YAML: the loader requires node and conduit floors and multipliers, the solver build URL and commit, fitted events, and the fit rule. There is no fallback to the legacy calibration.

| DNV2 evidence | What the grade establishes |
| --- | --- |
| Node update | Subtract node storage change, link-attributed storage, and booked loss from net inflow to obtain `R_node`. Grade its magnitude against `max(floor, k × G_ind)`, where `G_ind` sums the captured independent link, lateral, and exchange terms. The reconstructed `H = R_node − d_drop + c_floor` is diagnostic, not a verdict. |
| Physical store loss or creation | Compare `d_drop` and `c_floor` separately to their accumulation roundoff bounds based on routing-step counts. One cannot cancel the other, and a passing node-update grade does not clear this separate check. |
| Conduit-end attribution (`DCA1`) | The geometric half-volume changes must agree with the recorded conduit volume change within a roundoff bound before either end can be graded. For admitted ends, compare attribution minus half-volume change to the link floor/throughput tolerance. An admitted failure makes the row `NOT VERIFIED`; otherwise any gated-out ends make it `NOT CHECKED`. |
| System identity | Subtract aggregate conduit residual `E_link` from aggregate node residual `R_node`. Keep interval values for inspection, but grade the magnitude of the whole-run total against the system tolerance. This is separate from the SWMM report-based continuity verdict and does not prove local closure. |

The P2 reducer asks whether conduit attribution or booked loss supports the hypothesis at a failing node and interval. If any attached conduit is outside its gap bound, the attribution channel is undecided; booked loss is still tested against its own precision. Either supporting channel is sufficient for support, and both must reject for rejection. P2 is falsified only when every examined failing node-interval rejects; an undecided result is not falsification.

## Reading a verdict

A `ResultRow` names the measure and quantity, the expectation and tolerance to state before measuring, and the evidence path relative to the campaign data root. `VERIFIED`, `NOT VERIFIED`, and `UNRESOLVED` require a measured value, finite if numeric. `DIAGNOSTIC` also requires a value but expresses no verdict. `NOT CHECKED` requires a reason for missing evidence; `NOT APPLICABLE` requires the run purpose that makes the check inapplicable. For example, K3 can record the examined outfalls when none is an eligible water-level boundary cell. Malformed input can raise `VerificationInputError` instead of producing a row.

The tally counts every row by status. Its failing count is `NOT VERIFIED` plus `UNRESOLVED`; its missing count is `NOT CHECKED` alone. Diagnostics and inapplicable rows enter neither count.

These are evidence contracts, not campaign results. A figure or a configured tolerance does not establish a verdict without the corresponding measured row and source evidence.

## A measured route is not a numerical verdict

The plain HEC-RAS 2D adapter refuses supplied initial-water rasters and rain-on-grid. It declares variable meshes using hhemt-generated seed points rather than the Wine mesher that failed; that declaration does not establish solver acceptance of arbitrary nonuniform point sets. The Davis example records the pipe adapter's default native `RasUnsteady` route outside Wine. A separate Wine preparation measurement accepted the generated pipe-node boundary text; preprocessing is not a completed numerical run. Neither observation supplies an M1–M10 verdict. See [HEC-RAS adapters](../integrations/hec-ras-adapters.md).
