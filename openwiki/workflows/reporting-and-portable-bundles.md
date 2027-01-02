---
type: workflow
title: Reporting, render bundles, and experiment combination
description: Select report renderer sets, consume portable bundles without rerunning simulations, and combine compatible completed experiments.
tags: [reporting, bundles, portability]
verified:
  - by: openwiki/0.9.0
    at: 2027-01-02T05:35:57.396Z
sources:
  - id: openwiki-source-5875ee0e4ad357ecdc2127d4
    resource: repo://docs/how-to/model-selection-procedure.md
  - id: openwiki-source-c26c3d0fa341d015d80eb178
    resource: repo://docs/reference/reporting-sets.md
  - id: openwiki-source-8047fbcee71830876d19eaad
    resource: repo://src/hhemt/adapters/_hecras_family.py
  - id: openwiki-source-14e1ccc50bd521c20bff45f2
    resource: repo://src/hhemt/adapters/_hecras_pipe_results.py
  - id: openwiki-source-f425baa24a8f3742358b8875
    resource: repo://src/hhemt/adapters/hecras2d.py
  - id: openwiki-source-27aa71ade9d5e148a1f5cfc6
    resource: repo://src/hhemt/adapters/hecras2dpipe.py
  - id: openwiki-source-1e6bf8fb0554c9f030b787ad
    resource: repo://src/hhemt/bundle/__init__.py
  - id: openwiki-source-faeebb5f7c329d37d48cc997
    resource: repo://src/hhemt/bundle/_combine.py
  - id: openwiki-source-ea7b56af0faf7307f82de86d
    resource: repo://src/hhemt/bundle/_emit.py
  - id: openwiki-source-8ff8b8461603e28cd76778f9
    resource: repo://src/hhemt/bundle/_path_policy.py
  - id: openwiki-source-503a9ab885e58522492ef290
    resource: repo://src/hhemt/bundle/_sheet.py
  - id: openwiki-source-c7ef139d7ebf2fb02364af2e
    resource: repo://src/hhemt/bundle/_swmm_refs.py
  - id: openwiki-source-f284df848939c12549e95bd9
    resource: repo://src/hhemt/bundle/combined_snakefile_generator.py
  - id: openwiki-source-9c5a4300c0336bdd51577f1e
    resource: repo://src/hhemt/bundle/snakefile_generator.py
  - id: openwiki-source-15bc8d0cbe6b4bd1d7c8f314
    resource: repo://src/hhemt/cli.py
  - id: openwiki-source-4f89e2f29a238af7aa2648fe
    resource: repo://src/hhemt/comparison.py
  - id: openwiki-source-0939f8f536ea2d1f3219be0f
    resource: repo://src/hhemt/config/report.py
  - id: openwiki-source-21333991bb66bb789b6f0053
    resource: repo://src/hhemt/regrid.py
  - id: openwiki-source-639aaeeb8c5962c62c096fc9
    resource: repo://src/hhemt/report_renderers/_reporting_sets.py
  - id: openwiki-source-8a6a2682e3af41ba344a0e7a
    resource: repo://src/hhemt/report_renderers/model_selection.py
  - id: openwiki-source-f763c09ac8ac0fa3c2a7be9e
    resource: repo://src/hhemt/report_renderers/per_sim_conduit_flow.py
  - id: openwiki-source-c6812a3675c86c4bbea877e7
    resource: repo://src/hhemt/status_recovery.py
  - id: openwiki-source-704d4ea412eaff2fb1236809
    resource: repo://src/hhemt/workflow.py
generated: { by: "omp", at: "2027-01-02T05:35:57.396Z" }
---

# Reporting, render bundles, and experiment combination

## Select a report before computation

`report.reporting_set` selects one registered set or an ordered list of sets. An omitted or empty selection resolves through the `default` sentinel: ordinary analyses use the default report, sensitivity analyses use `sensitivity`. Sets determine renderer membership and sidebar ordering; `disabled_renderers` subtracts named renderers rather than selecting a different report. See `docs/reference/reporting-sets.md` for the selection recipes.

Run-entry validation checks each set's analysis shape and required varied axes, then composes the selection. `combined` belongs to cross-experiment reporting and cannot be selected on an analysis. Unknown disabled renderer keys fail against the composed selection. Benchmarking validation runs once when required by the composed set. These checks prevent an unsuitable report configuration from silently proceeding to compute.

Composition merges a shared renderer once and rejects sets that gate it on different conditions. For example, `compute_config_byte_identity` cannot be composed with `compute_sensitivity` or `dem_resolution`: they gate the same EDA renderer on different inputs.

Generated plot and export rules declare scheduler walltime in minutes through Snakemake's `runtime` resource. Report-only regeneration uses the same resource key: its `render_report` rule requests 30 minutes, separate from the budgets of individual figure rules.

Sensitivity master and reprocess workflows pair each eligible member with the event IDs from that member's own simulation table. Per-member flood-depth and conduit plot targets expand those pairs together, not as a product with the primary analysis's events.

Renderer selection and source declarations serve different purposes. The bundle harvest reads the manifests under `plots/` and `eda/` for declared inputs; status recovery uses the same harvest to check whether those inputs still exist. See [recover missing completion markers](../architecture/durable-state.md#recover-missing-completion-markers) for the operator procedure.

## Select models and compute configurations

Use `reporting_set: [sensitivity, model_selection]` on a sensitivity run. Run entry rejects `model_selection` alone because it lacks the common pages the master workflow always builds; render-only selection does not run that check. Select the physics through `analysis.adapter_keys`, and set both `report.model_selection.base_adapter_key` and `base_member_id`. Preflight checks the member/adapter pair against the class table: unlisted or skipped pairs are refused, and a shared pair uses its class head as the comparison base.

The four pages cover the run matrix, device-hour benchmarking, hydraulic RMSE against the modeled base, and accuracy versus cost. Read the requested pair and resolved head on each page before interpreting the comparison. The modeled base is a reference for agreement, not observational truth. See `docs/how-to/model-selection-procedure.md` for a worked configuration.

If the base and planned heads use different runoff sources, the pages disclose the hydrology difference rather than presenting the comparison as like-for-like.

The renderer resolves each quantity through the adapter descriptor's consolidated-group map. An undeclared group gives a blank RMSE with an absence reason, not zero error. A missing declared group or missing non-conduit variable is a processing error. Conduit variables in an existing link summary are the exception: if either summary omits the variable, the hydraulic comparison leaves RMSE blank. A configuration with no comparable quantity stays in the cost-only panel and is not accuracy-ranked.

For gridded model-selection inputs, the renderer checks the declared surface grid identity and aligns equal-grid coordinates exactly. When the raster grids differ it uses the guarded DEM-resolution kernel on the finer grid, even if the configured base is coarser. Named network elements also require exact alignment. That renderer does not convert the HEC-RAS native-mesh group into a `peak_flood_depth` report input: HEC-RAS declares the mesh under a different group kind. A separate comparison reader, `comparison.surface_fields`, can project native faces onto the prepared DEM grid in memory and derive a missing depth or water-surface elevation against verified terrain.

When `comparison.surface_fields` derives a missing field, it uses that analysis and adapter's `adapter_inputs/{key}/terrain.json`. HEC-RAS records the effective DEM, including a separate raster when footprint treatment is applied. A shared grid identifies where values sit, not which ground elevations a solver used. The reader checks the recorded file's digest, shape, and transform; it refuses missing or changed terrain rather than borrowing a DEM from the other analysis. Existing depth and elevation fields are used as stored when both are present.

The per-simulation conduit figure uses the same optional link-variable reader. For example, HEC-RAS pipe results can supply peak flow but do not supply a full-flow capacity denominator. The utilization panel therefore says **not available** rather than displaying a zero or an empty map. An expected link group missing from an otherwise readable consolidated tree is still an error; that is different from an absent variable in the group.

The HEC-RAS pipe reader writes SI maxima keyed by SWMM names. It reconstructs node result order from first appearances at conduit ends; maximum depth is maximum water-surface elevation less invert elevation. For multi-barrel links it sums barrel flows at each output time for each available end before taking the peak magnitude over time and ends. An uncomputed element can be NaN in a present variable; a missing source quantity has no variable.

## Export a native mesh explicitly

Use `hhemt rasterize-mesh --system-config SYSTEM.yaml --analysis-config ANALYSIS.yaml --key hecras2d --out-dir RASTERS`. It reads the consolidated `/{key}/mesh/summary` for all events, or one event's processed mesh store with `--store`. It writes one GeoTIFF per selected face field, with bands for event slices when present. The prepared grid is the default; a named grid is allowed, but the rasterizer does not reproject. Target cells take the containing face's value at their centres; unassigned cells remain nodata and insufficient valid coverage is refused. Depth export also checks the terrain record. The exports are not a prerequisite for the report or an automatic addition to its bundle.

## Consume results, not an executable analysis

`Bundle` is deliberately separate from `TRITONSWMM_analysis`: a completed bundle supports report regeneration and EDA, not `Analysis.run()`. Typical Python consumption is:

```python
from hhemt.bundle import Bundle
bundle = Bundle.from_directory("unpacked_bundle")
bundle.regenerate_report()
```

Construction requires a manifest and validated `cfg_analysis.yaml`. Bundle schema compatibility is exact: newer bundle schemas require upgrading the reader; older schemas require re-emission from the source analysis. A differing producing toolkit SHA is separately warned about as a provenance caveat, not treated as a schema failure.

The loader also requires a layout stamp of at least 35, when `adapter_keys` moved model selection into the analysis config. Render bundles are not migrated at load time. For a missing or older stamp, re-emit from the source analysis with the current toolkit; this is separate from migrating a runnable analysis.

Portable archived configuration uses explicit per-field path policies. Carried inputs become bundle-relative paths, roots become `.` where required, and host-specific binary paths can become `None`. Consumers rebase relative `Path` fields against the bundle root before model validation. This validation checks archive shape, not universal file existence: each consuming operation owns its actual input requirements. In particular, regeneration checks a declared branding file before opening it.

For self-contained emission, the same enumeration drives both the config rewrite and the input copy plan. It visits local terrain source paths individually (`surface_preparation.sources[*].path`), the optional footprint path, per-adapter prebuilt-model paths, configured initial-condition raster or polygon files, and the HEC-RAS mesh breakline and refinement-region paths. Descriptor-only entries carry no local path to copy. The plan stages existing inputs at the rewritten locations, including adjacent shapefile sidecars for carried files. Excluded files instead need citation coordinates and get digest-pinned `input_deposit` records; excluded directories are refused because this mechanism hashes files, not directory trees.

An enabled sweep extends this plan to nonempty carried-Path cells in `system.*` and `analysis.*` columns. Cell files are named under `sheet_inputs/{field}/{digest}/{basename}`, with a truncated SHA-256 directory to distinguish content. The carried sheet and `sensitivity_analysis_definition.csv` use these bundle-relative names; ordinary cell text is preserved. Missing files, directory cells, per-member `system_config_yaml` cells and ambiguous same-name excluded files are refused. Ingest resolves the rewritten cells from the bundle root.

### Files referenced inside a SWMM model

When the top-level `SWMM_model` is carried, emission writes a rewritten copy, leaving the producer model untouched. It replaces recognized file-path tokens with model-relative names of the form `hhemt_ref_<section>_<row>`, preserving the other model bytes. The row number is the zero-based data-row index within the section.

| SWMM row | Bundle disposition |
| --- | --- |
| `[TIMESERIES] FILE`, `[TEMPERATURE] FILE`, `[FILES] USE` | Carry the input beside the rewritten model. A missing input refuses emission with the model, section, and row. |
| `[FILES] SAVE`, `[RAINGAGES] FILE`, `[BACKDROP] FILE` | Rewrite the path but carry no file: these are solver outputs, per-event replacements, or ignored by the solver, respectively. |

Before staging, emission checks the rewritten model bytes and planned files with its producer-information scanner. The `swmm_model_refs` manifest block records the before/after model digests and each carried file's minted name, section, row index, and digest, not the original paths or filenames. A model with no recognized file row has no such block.

### Figure freshness at emission

If both the Errors and Warnings figure and `validation_report.json` exist and the figure is older, emission redraws it in place before harvesting. It then refuses a figure that is still older; equal timestamps pass, and a missing file skips this check. This is not a general plot refresh. Separately, regenerable figures for removed sensitivity members normally block emission unless `allow_stale_figures` is set; the override records their paths rather than redrawing them. Orphan figure families with no declared plot rule are pruned separately.

## Regenerate a report locally

Regeneration checks bundled plot build stamps before rendering; `declare_stale_plots=True` explicitly permits stale plots. This override does not rebuild solver results. It stages report artifacts and generates a report-only Snakefile, then uses Snakemake touch/report subprocesses rooted at the bundle. No simulation, processing, or consolidation rules are generated on this path.

For a regular analysis, emission carries its full consolidated DataTree and existing per-scenario time-series stores by default, independently of figure declarations. This automatic carriage does not extend to a sensitivity primary's experiment tree or its member stores; those can still be harvested as declared sources. With `--omit-output-zarrs`, carried output Zarr stores contain metadata but no chunks. Report-only regeneration uses existing figures; if a plot rule is rerun and its manifest declared an omitted store in full, the rule refuses rather than plotting fill values.

The full tree is what carries the consolidated native-mesh group when present. Regenerating from existing figures does not establish that the mesh data are available for a fresh raster export or comparison: those operations need the underlying data, not the metadata-only form or the rendered figures.

The report format defaults to the bundled configuration. `auto` chooses HTML below 15 million figure bytes and ZIP otherwise; explicit HTML or ZIP overrides that choice. Python callers must resolve stale Snakemake locks themselves: regeneration refuses nonempty `.snakemake/locks`. A missing declared render input indicates an incomplete bundle and requires re-emission, not silently using defaults.

## Combine completed experiments

```bash
hhemt combine bundle_a.zip bundle_b.zip -o combined
hhemt report-from-bundle combined.zip
```

`combine_bundle` requires at least two directory or ZIP inputs. Before staging, it refuses a root consolidated tree carried metadata-only. It extracts each input's render set into a private working directory, checks compatibility and solver provenance, verifies root consolidated trees, writes cross-experiment read-models, and renders the `combined` report. It does not modify the inputs.

For combined reports, each child must resolve to one reporting set. The combined report generator rejects a child that used a composed selection, even though standalone report regeneration supports composition.

Blocking compatibility differences abort. `declare_solver_split` permits a deliberate differing solver pin, but does not waive the check that bundles sharing one branch key agree on producing solver SHA and commit date. Comparing experiments across compute configurations is distinct from accepting inconsistent solver provenance.

The default output is a ZIP, with child bundle archives and refreshed child figures; `--unzipped` produces a directory with child crates. Existing output is replaced. Temporary working state is removed in a `finally` block, with SIGTERM cleanup also installed. Use `--workdir` when the default temporary filesystem cannot hold the staged render set.

## Boundaries and further reading

- [Output data model](../concepts/output-data-model.md): consolidated trees consumed by reports.
- [HEC-RAS adapters](../integrations/hec-ras-adapters.md): mesh inputs and native pipe result limits.
- [Provenance and publication](../integrations/provenance-and-publication.md): identity and publication contracts.
- [Experiment reproduction](experiment-reproduction.md): executing an experiment rather than merely rendering its outputs.
- [Surface preparation and retrieval](../integrations/surface-preparation-and-retrieval.md): local and descriptor-backed inputs.
- [Exploratory analysis](exploratory-analysis.md): EDA artifact production and bundle consumption.

This page documents source behavior; no solver execution, report rendering, remote API call, or test execution was performed while writing it.
