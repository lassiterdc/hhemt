---
type: workflow
title: Reporting, render bundles, and experiment combination
description: Select report renderer sets, consume portable bundles without rerunning simulations, and combine compatible completed experiments.
tags: [reporting, bundles, portability]
verified:
  - by: openwiki/0.9.0
    at: 2026-12-14T05:15:23.570Z
sources:
  - id: openwiki-source-5875ee0e4ad357ecdc2127d4
    resource: repo://docs/how-to/model-selection-procedure.md
  - id: openwiki-source-c26c3d0fa341d015d80eb178
    resource: repo://docs/reference/reporting-sets.md
  - id: openwiki-source-14e1ccc50bd521c20bff45f2
    resource: repo://src/hhemt/adapters/_hecras_pipe_results.py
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
  - id: openwiki-source-f284df848939c12549e95bd9
    resource: repo://src/hhemt/bundle/combined_snakefile_generator.py
  - id: openwiki-source-9c5a4300c0336bdd51577f1e
    resource: repo://src/hhemt/bundle/snakefile_generator.py
  - id: openwiki-source-0939f8f536ea2d1f3219be0f
    resource: repo://src/hhemt/config/report.py
  - id: openwiki-source-639aaeeb8c5962c62c096fc9
    resource: repo://src/hhemt/report_renderers/_reporting_sets.py
  - id: openwiki-source-8a6a2682e3af41ba344a0e7a
    resource: repo://src/hhemt/report_renderers/model_selection.py
  - id: openwiki-source-f763c09ac8ac0fa3c2a7be9e
    resource: repo://src/hhemt/report_renderers/per_sim_conduit_flow.py
generated: { by: "omp", at: "2026-12-14T05:15:23.570Z" }
---

# Reporting, render bundles, and experiment combination

## Select a report before computation

`report.reporting_set` selects one registered set or an ordered list of sets. An omitted or empty selection resolves through the `default` sentinel: ordinary analyses use the default report, sensitivity analyses use `sensitivity`. Sets determine renderer membership and sidebar ordering; `disabled_renderers` subtracts named renderers rather than selecting a different report. See `docs/reference/reporting-sets.md` for the selection recipes.

Run-entry validation checks each set's analysis shape and required varied axes, then composes the selection. `combined` belongs to cross-experiment reporting and cannot be selected on an analysis. Unknown disabled renderer keys fail against the composed selection. Benchmarking validation runs once when required by the composed set. These checks prevent an unsuitable report configuration from silently proceeding to compute.

Composition merges a shared renderer once and rejects sets that gate it on different conditions. For example, `compute_config_byte_identity` cannot be composed with `compute_sensitivity` or `dem_resolution`: they gate the same EDA renderer on different inputs.

## Select models and compute configurations

Use `reporting_set: [sensitivity, model_selection]` on a sensitivity run. Run entry rejects `model_selection` alone because it lacks the common pages the master workflow always builds; render-only selection does not run that check. Select the physics through `analysis.adapter_keys`, and set both `report.model_selection.base_adapter_key` and `base_member_id`. Preflight checks the member/adapter pair against the class table: unlisted or skipped pairs are refused, and a shared pair uses its class head as the comparison base.

The four pages cover the run matrix, device-hour benchmarking, hydraulic RMSE against the modeled base, and accuracy versus cost. Read the requested pair and resolved head on each page before interpreting the comparison. The modeled base is a reference for agreement, not observational truth. See `docs/how-to/model-selection-procedure.md` for a worked configuration.

If the base and planned heads use different runoff sources, the pages disclose the hydrology difference rather than presenting the comparison as like-for-like.

The renderer resolves each quantity through the adapter descriptor's consolidated-group map. An undeclared group gives a blank RMSE with an absence reason, not zero error. A missing declared group or missing non-conduit variable is a processing error. Conduit variables in an existing link summary are the exception: if either summary omits the variable, the hydraulic comparison leaves RMSE blank. A configuration with no comparable quantity stays in the cost-only panel and is not accuracy-ranked.

The per-simulation conduit figure uses the same optional link-variable reader. For example, HEC-RAS pipe results can supply peak flow but do not supply a full-flow capacity denominator. The utilization panel therefore says **not available** rather than displaying a zero or an empty map. An expected link group missing from an otherwise readable consolidated tree is still an error; that is different from an absent variable in the group.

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

## Regenerate a report locally

Regeneration checks bundled plot build stamps before rendering; `declare_stale_plots=True` explicitly permits stale plots. This override does not rebuild solver results. It stages report artifacts and generates a report-only Snakefile, then uses Snakemake touch/report subprocesses rooted at the bundle. No simulation, processing, or consolidation rules are generated on this path.

By default, emission carries the full analysis tree and existing per-scenario time-series stores even when no figure declares them. With `--omit-output-zarrs`, carried Zarr stores contain metadata but no chunks. Report-only regeneration uses existing figures; if a plot rule is rerun and its manifest declared an omitted store in full, the rule refuses rather than plotting fill values.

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
