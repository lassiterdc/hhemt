---
type: concept
title: Solver verification measures
description: Maps decoded TRITON-SWMM captures to scoped verification measures, result rows, and figures, including how to report missing evidence.
tags: [verification, triton, swmm, diagnostics, numerics]
verified:
  - by: openwiki/0.9.0
    at: 2026-12-14T05:15:23.570Z
sources:
  - id: openwiki-source-89268c2c76dccde01e70ed85
    resource: repo://docs/how-to/compiling-the-solver.md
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
  - id: openwiki-source-ddb1bb25d11bf8ad00ecac4e
    resource: repo://src/hhemt/verification/numerics.py
  - id: openwiki-source-edb1b9c44d8f37b7a83f98b1
    resource: repo://src/hhemt/verification/rows.py
generated: { by: "omp", at: "2026-12-14T05:15:23.570Z" }
---

# Solver verification measures

## From captures to evidence

`hhemt.coupling_diagnostics` and `hhemt.coupling_exchange` read solver captures. `hhemt.verification` consumes decoded datasets or caller-supplied arrays and produces measure results and result rows. It does not compile or run the solvers, read the files itself, or act as a routine analysis-store consolidation stage. `verification.figures` takes results or arrays and returns Matplotlib figures; the caller decides where and whether to save them.

For example, `read_exchange_hold()` decodes the depths the exchange kernel read, rather than inferring them from final outputs. It labels each step by end time and duration, attaches coupling-node and driven-outfall IDs from the name files, and preserves shared-cell identity through `cell_index`. It rejects incompatible headers, inconsistent counts and truncated records. See [coupling diagnostics](coupling-diagnostics.md) for the surrounding capture and storage contracts.

## What the measures judge

| Measure | Interpretation |
| --- | --- |
| M1 — TRITON domain ledger | Storage change minus signed inflows and outflows, checked per interval against an absolute-plus-relative tolerance. Driven-outfall backflow deficit is reported separately, not counted as a flux. |
| M2 — SWMM continuity | Checks report continuity percentages and checks node flow-balance percentages where available. A node reported in litres is not a percent observation. |
| M3 — Exchange conservation | Integrates mean node flows over the report interval and checks the sum against the oppositely signed TRITON ledger term. Path-3 volume is summarized separately from the decoded step diagnostic. |
| M4 — Model agreement | Compares coupled fields or node values with the corresponding standalone run. The wet-cell overlap depends on the chosen depth threshold and excludes cells nonfinite in either field. |
| M5 — Outfall transfer | Tests two hops separately: boundary forcing to outfall-cell water surface, then surface to stage supplied to SWMM. Both the measure and figure align them at SWMM step midpoints. |
| M6 — Step behavior | Summarizes realized TRITON step sizes and limiter cells, and SWMM nonconvergence from the step diagnostics. |
| M7 — Courant refinement | Reports successive absolute changes and their ratio for exactly 0.5, 0.25 and 0.125. Coupling-interval variation is exchange-frequency sensitivity relative to the smallest interval, not convergence evidence. |
| M8 — Event table | Requires each requested event and M1–M7 scalar. Production context is an optional distribution alongside the results, not a substitute or a verdict. Absent context is flagged and its statistics left empty. |
| M9 — Neutrality | Compares two repeats with the treatment off and two with it on. Identical results verify neutrality for that quantity; a between-treatment difference exceeding both within-treatment differences fails it; otherwise it is unresolved. For arrays the between-treatment comparison uses treatment means. |
| M10 — Known answers | K1 checks a flat water surface at rest; K2 checks manhole exchange; K3 checks driven-outfall stage and backflow. Input-derived expectations are independent of the quantity being checked, and the caller supplies the tolerances. |

## Reading a verdict

A `ResultRow` names the measure and quantity, the expectation and tolerance to state before measuring, and the evidence path relative to the campaign data root. `VERIFIED` and `NOT VERIFIED` apply to that check and input, not to the solver generally. `UNRESOLVED` is a measured result without a decisive verdict. Those three outcomes require a measured value; numerical values must be finite. `NOT CHECKED` carries a reason instead of claiming the check passed. For example, K3 records the examined outfalls when none is an eligible water-level boundary cell; an eligible cell cannot be reported as missing by that helper. Malformed input is distinct from either case and can raise `VerificationInputError`.

These are evidence contracts, not campaign results. A figure or a configured tolerance does not establish a verdict without the corresponding measured row and source evidence.

## A measured route is not a numerical verdict

The HEC-RAS 7.0.2 Rivanna measurement informs the plain 2D adapter's input restrictions: it refuses variable meshes, supplied initial-water rasters and rain-on-grid. The Davis pipe example establishes the pipe adapter's native `RasUnsteady` route outside Wine for that example; it does not establish that the toolkit's inferred pipe-node boundary text works for a newly generated event. Neither measurement supplies an M1–M10 verdict or validates HEC-RAS across inputs. See [HEC-RAS adapters](../integrations/hec-ras-adapters.md) for the adapter contracts.
