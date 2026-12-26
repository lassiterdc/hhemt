---
type: workflow
title: EDA and sensitivity verification
description: In-process exploratory calculations, exact and magnitude comparison boundaries, persisted verdicts and artifacts, and their reporting and bundle integration.
tags: [eda, sensitivity, validation, reproducibility, reporting]
verified:
  - by: openwiki/0.9.0
    at: 2026-12-26T05:24:47.952Z
sources:
  - id: openwiki-source-5875ee0e4ad357ecdc2127d4
    resource: repo://docs/how-to/model-selection-procedure.md
  - id: openwiki-source-16a7e9a20df016cd4209c0dc
    resource: repo://docs/how-to/running-eda.md
  - id: openwiki-source-c26c3d0fa341d015d80eb178
    resource: repo://docs/reference/reporting-sets.md
  - id: openwiki-source-b9d0ed732962cf4f4ec1584c
    resource: repo://src/hhemt/analysis_validation.py
  - id: openwiki-source-21b9d8cf4c93042742d6c138
    resource: repo://src/hhemt/analysis.py
  - id: openwiki-source-ea7b56af0faf7307f82de86d
    resource: repo://src/hhemt/bundle/_emit.py
  - id: openwiki-source-4f89e2f29a238af7aa2648fe
    resource: repo://src/hhemt/comparison.py
  - id: openwiki-source-528b694574404109ed10c3da
    resource: repo://src/hhemt/eda/_plotting.py
  - id: openwiki-source-a98b885dc567b03f7525d98f
    resource: repo://src/hhemt/eda/_promote.py
  - id: openwiki-source-d3474cfe2a1a9e0001438024
    resource: repo://src/hhemt/eda/_result.py
  - id: openwiki-source-4c41ea31a3fda8c2af0e56d9
    resource: repo://src/hhemt/eda/compute_sensitivity.py
  - id: openwiki-source-49e56d7729b15ab09c10378e
    resource: repo://src/hhemt/eda/cross_sim_identity.py
  - id: openwiki-source-8d801180266bd00dab7027f9
    resource: repo://src/hhemt/eda/raw_byte_identity.py
  - id: openwiki-source-48480b114c749528f24e49b1
    resource: repo://src/hhemt/eda/two_sample.py
  - id: openwiki-source-307087f14bd0c7a3cde6ea8d
    resource: repo://src/hhemt/processing_analysis.py
  - id: openwiki-source-630a3d49c499442e264038ab
    resource: repo://src/hhemt/report_renderers/errors_and_warnings.py
generated: { by: "omp", at: "2026-12-26T05:24:47.952Z" }
---

# EDA and sensitivity verification

## Separate from simulation and consolidation

`analysis.eda()` runs a local, in-process calculation → plot → notebook loop against existing results. It is not the ensemble consolidation DAG and does not submit an allocation or rerun simulations. The operator guide requires consolidated outputs and per-scenario summaries.

The consolidated input boundary follows the member's run plan: summary groups are selected by planned output family, and optional time-series groups by their owning adapter. A missing group for an unselected solver is not itself evidence of a failed simulation.

```sh
hhemt eda --analysis-dir ANALYSIS_DIR
# Or use explicit input configs:
hhemt eda --system-config system.yaml --analysis-config analysis.yaml
```

An optional `--override-eda-config` supplies a different EDA selection. In a Python session, `tk.analysis.eda()` returns `EdaReportResult`: notebook path, optional HTML report path, emitted plot paths, and calculation verdicts. `Bundle.eda()` is a separate portable render surface whose result has no newly computed verdicts.

The analysis facade calls cross-simulation identity, rank sensitivity, resume sensitivity, cross-hardware magnitude, and raw identity calculations on each invocation. Plot selection does not skip those calculations. It rewrites persisted `cfg_analysis.yaml` and `cfg_system.yaml`, emits `eda_local/`, renders enabled produced kinds, seeds a notebook, and attempts HTML conversion. HTML execution/conversion failure degrades to `report_path=None`, not failure of the calculation loop.

## Artifact and verdict contracts

A calculation returns `EdaResult` with optional `CheckResult`, artifact path, plot ID, and `skipped`. Applicable calculations write backing data under `eda/` plus verdict JSON and provenance sidecars. `raw_byte_identity` is an exception to absence-on-skip: it always writes either its comparison grid or an explicit degraded artifact so its report target can render.

| Artifact | Consumer |
| --- | --- |
| `eda/{stem}.zarr` | Standalone/report figure renderer |
| `eda/{stem}.manifest.json` | Provenance/source harvesting for portable artifacts |
| `eda/{stem}.verdict.json` | Analysis validation aggregation |
| `plots/eda/{kind}.html` | Standalone exploratory figures |
| `eda.ipynb`, then numbered variants | Preserved user exploration and refreshed seed cells |
| `eda_report/eda_report.html` | Best-effort executed notebook export |

Read `CheckResult.applicable` **before** `passed`. Not-applicable checks can have `passed=True`; that is not evidence of a comparison. Read `instrument` and `detection_floor` alongside the result: raw rasters and float32 summary depth cannot support the same precision claim. `details` is optional; raw identity currently leaves it empty even when failing, so gate on `passed` and report `summary`, not detail-list length.

**Current aggregation limitation:** `_read_persisted_eda_verdicts` reconstructs only name, level, passed, summary, and details. It does not restore persisted applicability/instrument/detection-floor fields, so those fields revert to dataclass defaults in the aggregate validation report. Inspect the original EDA verdict JSON for the complete instrument/applicability evidence; do not assume aggregate rendering preserves it.

## Exact equality is scoped, not archive-byte identity

`compare_variable_exact` aligns coordinates exactly, transposes dimensions, checks dtype equality, and compares decoded arrays without tolerance. Floating arrays use `equal_nan=True`; NaN versus a number fails. Coordinate mismatch is non-identical. This is decoded-value equality, not identical Zarr compression or file metadata.

The cross-simulation check normally compares sensitivity members against a reference within their own CPU/GPU family, preferring the serial CPU or minimum-device GPU reference with deterministic fallbacks. Cross-family equality is not asserted by that strict path. An explicit cross-family mode instead records characterized divergence and can return `passed=True` without claiming equality.

Summary checks read through each member's combined-output retrieval, which can resolve a verified consolidated summary slice after per-scenario stores were reclaimed. They label the instrument `summary_tier`, with float32 epsilon as the coarsest disclosed floor when depth is included. They cannot establish raw double-precision identity below that floor.

Cross-solver hydraulic comparison is not an exact-equality check. Its reader checks grid identity, projects native mesh fields onto the prepared DEM grid, and derives missing depth or elevation against the verified terrain used by that adapter. Matching variable names are not sufficient: the comparison also checks that their mode-specific definitions agree.

## Compare surface results across analyses

`hhemt.comparison.compare_analyses(analysis_a, key_a, analysis_b, key_b)` joins the two simulation tables by `(year, event_type, event_id)`, or by configured `weather_event_indices` when the standard columns are unavailable. Both sides must use the same key columns and contain exactly one row per storm. A storm missing from either side or duplicated within one side raises a `ProcessingError`. Each matched key resolves to its own `event_iloc` on each side, so table or output event order need not agree.

The comparator computes each prepared-grid digest from its system's actual CRS, affine transform, and shape. Matching digests permit direct comparison. Otherwise pass a `ResamplingRecord` containing already-resampled fields; the comparator does not perform the resampling. Its source digest must match one analysis, and the resampled fields must carry that analysis's `event_iloc` labels. The comparator recomputes the destination digest from the supplied fields' CRS, cell centres, and shape and rejects a mismatch against the other analysis's grid, regardless of digest strings declared in the record.

For each storm, a cell enters the comparison only if depth and water-surface elevation are finite on both sides and either depth is strictly above `wet_threshold_m` (default 0.10 m). Results keyed by storm include the number of cells compared, wet counts for each side and their intersection, flood area for each side, signed A-minus-B bias and RMSE for both fields, and maximum absolute depth difference. An empty wet union gives zero counts and areas and `None` for the error statistics.

## Raw identity versus clean/resume comparison

`check_raw_byte_identity` compares the passed primary's **own** configurations against minimum-device references within CPU/GPU device classes. It applies on either a clean or resume primary. Clean-versus-resume between separate primaries belongs on the combined-experiment intercomparison surface, not a fabricated pair inside a single-arm primary.

For each member, the check selects an enabled adapter that writes TRITON rasters, preferring a coupled adapter if present. It looks for the first nonempty `out_{adapter}/{raw_output_type}` directory under that member's simulations. A member without a raster-writing adapter or retained rasters does not contribute. If no comparison data remain, or if a device class mixes grid shapes, the verdict is degraded. Keep raw outputs for this check; use the `dem_resolution` reporting set to compare different grid resolutions.

The reusable raw TRITON kernel enumerates H/MH/QX/QY rasters, decodes them using index coordinates, and applies exact comparison per shared reporting timestep. Timesteps present in only one endpoint are outside that kernel's comparison. A verdict does not attest every file under a run directory: ghost-ring/checkpoint side files are not the raster denominator.

The standalone SWMM helper compares shared variables in parsed node/link datasets and separately compares `hydraulics.out` bytes with `shallow=False`; report text is not byte-compared because it contains run-date headers. Parse errors are disclosed as data rather than silently treated as equality. The EDA raw identity producer does not call this helper: its verdict covers only rasters, reports `raw_rasters` and float64 epsilon, and fails when degraded.

## Rank, resume, and hardware magnitude

- **Rank sensitivity:** compare MPI rank N against rank 1 within its partition family; a family without a rank-1 reference is disclosed/skipped rather than anchored across unrelated modes.
- **Resume sensitivity:** classify clean/resume using `df_status.n_resumes`, pair members with the same compute identity, and skip when no pair exists. It is a within-primary check, distinct from cross-experiment clean/resume comparison.
- **Cross-hardware magnitude:** compare one-GPU endpoints against a one-rank serial CPU reference, characterizing differences without requiring bit identity. `passed=True` means the characterization was emitted, not that arrays were equal.

The magnitude kernel measures maximum absolute difference, wetted-footprint RMSE and extent disagreement over the union of wet cells. Relative differences use baseline depth above a physical threshold and Type-8 percentiles; newly wetted area is reported separately because a baseline ratio cannot represent it. With no wet union, CSI is undefined (`None`), not perfect agreement.

## Paired inference across events

`hhemt.eda.two_sample.two_sample` is a separate Python calculation for two models run on the same events. Build one finite scalar per model per event, align both vectors by event before calling, and supply one `blocks` label per pair plus a named `unit` such as `calendar_year`. The function checks shapes and finiteness, not event IDs. Events in a block swap model labels together; the null assumes exchangeability under those swaps and independent flips across blocks. Use one block per event only when justified. There is no independent-sample null, even for the statistics that compare marginal distributions.

KS, Cramér–von Mises and Anderson–Darling use upper tails of the marginal statistics. The mean and median rows take the mean or median of signed event differences and test its magnitude. Signed-rank and sign use block sums, so each block contributes at most one sign and rank. The returned table identifies the test, statistic, p-value, method, counts of blocks and events, and unit.

With $B$ blocks, the default is descriptive-only below 40 possible assignments ($2^B$): the statistics are returned with missing p-values. Otherwise the null enumerates every block flip through 100,000 assignments; above that it uses seeded Monte Carlo with the observed assignment counted in the p-value. The defaults are seed 0 and 20,000 total draws, including that assignment. A descriptive row neither rejects nor confirms the null.

This answers a different question from exact decoded-value identity or RMSE against the configured model-selection base. The model-selection guide describes the report as a diagnostic comparison against that base, not as block-flip inference. Call `two_sample` explicitly; the calculation is not an automatic report page.

## Reporting, bundles, and promotion

The facade re-persists the whole-tree `validation_report.json` after calculations so new EDA verdicts reach Errors and Warnings. That recomputes core validation too; failure is logged non-fatally. EDA then calls the shared figure renderer without checking age: it redraws an existing figure in place, never creates a missing one, and logs redraw failures non-fatally. Calling `render_report()` alone does not execute stale figure rules.

[Bundle emission](reporting-and-portable-bundles.md) uses the same redraw helper only if both files exist and the figure is strictly older than the read-model. It then checks that the figure is no older than the read-model before harvesting. That refresh transcribes existing validation results; it does not run EDA.

Rendering validates every enabled kind against the registry before narrowing. Missing backing artifacts ordinarily warn and skip, while enumerated report targets render degradation panels instead of leaving missing outputs. Raw identity is always-emitted; DEM-resolution renderers read the experiment tree directly and bypass the EDA-backing-store gate. `config_diff_maps` reads `eda_cross_sim_identity.zarr`, not a same-named store.

Select the report question independently of running EDA. `compute_sensitivity` and `dem_resolution` require the corresponding sweep axis; `compute_config_byte_identity` requires retained raw outputs. The separate `model_selection` reporting set requires an explicit base adapter and member, and compares hydraulic accuracy and cost rather than asserting compute identity.

For a sensitivity run, compose `[sensitivity, model_selection]`. The standalone model-selection section lacks the common workflow pages and is rejected before workflow generation.

Run EDA before bundling if its figures/data should travel: figure manifests declare the derived source artifacts for harvesting. Emitting a bundle before EDA omits that content.

Promotion APIs do not create a new renderer implementation. `promote_eda_plot_to_static_config` writes a validated base static-plot YAML, but its current header explicitly notes that EDA-ID dispatch in the static consumer is deferred. `register_eda_plot_in_reporting_set` validates names and requires an existing EDA-capable reporting set, then returns an intent record; it does not mutate a live renderer selection or install arbitrary routing. Selecting an existing reporting adapter and registering a new arbitrary plot are different operations.

## Related topics

- [Output data model](../concepts/output-data-model.md)
- [Sensitivity and synthetic experiments](sensitivity-and-synthetic-experiments.md)
- [Diagnostics and in-flight control](../operations/diagnostics-and-in-flight-control.md)
- [Reporting and portable bundles](reporting-and-portable-bundles.md)
- [Solver verification](../concepts/solver-verification.md)

Source inspection only; no EDA calculation, notebook kernel, solver, or test was executed.
