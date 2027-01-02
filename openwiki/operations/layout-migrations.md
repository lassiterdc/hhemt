---
type: operations
title: Persisted layout versions and migrations
description: How HHEMT identifies persisted layouts, plans forward migrations, records progress, and separates layout migration from render-bundle compatibility.
tags: [migration, persistence, operations, compatibility]
verified:
  - by: openwiki/0.9.0
    at: 2027-01-02T05:35:57.396Z
sources:
  - id: openwiki-source-8bbfffd92ffa0983590024a5
    resource: repo://_layout_relevant_files.yaml
  - id: openwiki-source-382af0b12a087a97295aa93b
    resource: repo://HISTORY.md
  - id: openwiki-source-8047fbcee71830876d19eaad
    resource: repo://src/hhemt/adapters/_hecras_family.py
  - id: openwiki-source-21b9d8cf4c93042742d6c138
    resource: repo://src/hhemt/analysis.py
  - id: openwiki-source-1e6bf8fb0554c9f030b787ad
    resource: repo://src/hhemt/bundle/__init__.py
  - id: openwiki-source-faeebb5f7c329d37d48cc997
    resource: repo://src/hhemt/bundle/_combine.py
  - id: openwiki-source-ea7b56af0faf7307f82de86d
    resource: repo://src/hhemt/bundle/_emit.py
  - id: openwiki-source-84f2133a4654ea7ea78b4b50
    resource: repo://src/hhemt/config/analysis.py
  - id: openwiki-source-88825e64a5247cf5e2aa69d7
    resource: repo://src/hhemt/config/system.py
  - id: openwiki-source-61d64405d5956ae8ea9a2d7c
    resource: repo://src/hhemt/coupling_diagnostics.py
  - id: openwiki-source-b6387de1609803d932d36116
    resource: repo://src/hhemt/log.py
  - id: openwiki-source-307087f14bd0c7a3cde6ea8d
    resource: repo://src/hhemt/processing_analysis.py
  - id: openwiki-source-76507eb2d2ecd573f79f8fd2
    resource: repo://src/hhemt/run_simulation.py
  - id: openwiki-source-92b126da4e4928a37957abfc
    resource: repo://src/hhemt/scenario.py
  - id: openwiki-source-26a764e36745544ab264a8b2
    resource: repo://src/hhemt/triton_cfg.py
  - id: openwiki-source-5fee4361564019699ffd6a76
    resource: repo://src/hhemt/validation.py
  - id: openwiki-source-2308e05998320ea9be66f713
    resource: repo://src/hhemt/version_migration/__main__.py
  - id: openwiki-source-5625a6ae130efaad51f81621
    resource: repo://src/hhemt/version_migration/constants.py
  - id: openwiki-source-d23d68e541de179e2cc0e56e
    resource: repo://src/hhemt/version_migration/context.py
  - id: openwiki-source-103a6a79e350e163478264c7
    resource: repo://src/hhemt/version_migration/registry.py
  - id: openwiki-source-eb8509ccf04b604568ad78ec
    resource: repo://src/hhemt/version_migration/runner.py
  - id: openwiki-source-5ebd876dc43bf2b09c1c0565
    resource: repo://src/hhemt/version_migration/state.py
  - id: openwiki-source-b0702e80b7bd8c48e4c854da
    resource: repo://src/hhemt/version_migration/versions/V0035__analysis_adapter_list.py
  - id: openwiki-source-bd20bfeecb28e28513bc511b
    resource: repo://src/hhemt/version_migration/versions/V0036__surface_preparation_stanza.py
  - id: openwiki-source-4b6fd0f4c3c1591e47e49900
    resource: repo://src/hhemt/version_migration/versions/V0037__surface_group_kind.py
  - id: openwiki-source-7c66383c290ec0150c7417e3
    resource: repo://src/hhemt/version_migration/versions/V0038__initial_condition_stanza.py
  - id: openwiki-source-b79bc2c17088545eb5134c70
    resource: repo://src/hhemt/version_migration/versions/V0039__hecras_published_results.py
generated: { by: "omp", at: "2027-01-02T05:35:57.396Z" }
---

# Persisted layout versions and migrations

## Version ownership and first writes

`LAYOUT_VERSION` is the persisted analysis/system layout contract (currently 39), not the installed package version. Render bundles have separate contracts: member `BUNDLE_SCHEMA_VERSION` is 7 and combined-bundle schema is 8. Do not baseline an analysis to repair a bundle-reader mismatch.

Analysis execution and submission paths call `stamp_new_target` on first materialization; static-plot submission and the cleanup path also gate their work with a stamp. Stamping is not automatic migration:

- A matching record is returned unchanged, preserving history.
- Fresh mode refuses a different existing version and refuses an unstamped tree containing recognized migratable artifacts. Those artifacts include a pre-39 HEC-RAS run folder: an event folder under `sims/` or a member's `sims/` whose `out_hecras2d*` directory holds `proj.p01.tmp.hdf` but no `launch_inputs.sha256`.
- Construction mode warns and preserves a differing record, but can stamp an absent record without inspecting content.
- Established mode permits content because the migration runner has already inferred its version.

Malformed `_version.json` raises `VersionFileUnreadableError`; it is not treated as an absent record.

## Determine the starting version

The inference ladder first trusts the target's own record, then positive legacy iloc-prefixed simulation-directory evidence (version 0). A nested `members/` or legacy `subanalyses/` target can inherit its primary's record only after that local legacy check. A unified `experiment_datatree.zarr` without a record establishes the lower bound 21, not the current toolkit version. Flat per-mode stores without an analysis tree imply version 1; an analysis tree uses its own metadata heuristic. No recognized signal raises `BaselineRequiredError` in the runner.

Baseline is an explicit assertion, not a conversion. It accepts versions within the supported range, refuses to change an existing record without `--force`, and clears migration history when force-baselining downward.

## Operator sequence

Run these in an environment where HHEMT and its migration dependencies are installed, substituting the actual target directory:

```sh
python -m hhemt.version_migration status /path/to/analysis
python -m hhemt.version_migration migrate /path/to/analysis
python -m hhemt.version_migration migrate /path/to/analysis --apply
python -m hhemt.version_migration verify /path/to/analysis
```

`migrate` defaults to dry-run. After the target it also migrates the system directory of the analysis. Those directories come from `--system-config`, from the `--system-config` of each Snakefile, `cfg_system.yaml` and `_generated/target_*.yaml`, or, when the analysis records no system config, from a parent folder that holds a layout record and a system log. A system directory with no record or one already at the target is reported and left alone, and one that cannot be located prints the command that names it. Migrating a system directory skips operations that touch analysis directories nested below it. Migrations requiring scenario slug reconstruction, notably V0001, need **both** `--system-config` and `--analysis-config`; the CLI only constructs the configuration mapping when both are supplied. The slug-reconstruction helper suppresses constructor log updates and, during dry-run, layout-state materialization.

If the layout cannot be inferred, inspect its artifacts before explicitly asserting a version:

```sh
python -m hhemt.version_migration baseline /path/to/analysis N
```

`verify` only checks that `_version.json` equals current `LAYOUT_VERSION`. It does **not** walk the tree or prove data/schema integrity.

## Chain, commit boundaries, and failure

Migration modules declare consecutive `version_from`/`version_to` edges and an `upgrade(ctx)` callable. Planning rejects downgrades, duplicate edges, and missing edges in the requested slice. Full registry validation separately checks the complete supported chain.

The runner builds a context, calls `upgrade` to accumulate operations, prints the plan, and executes it only under `--apply`. An inferred starting version is stamped before the first applied migration. Each successful migration records its new layout version and a timestamped history entry only after context execution returns.

This is a **per-migration progress record, not a whole-run rollback transaction**: operations execute sequentially, and the runner has no global rollback around them. A failure can leave partial filesystem changes before the version is advanced. Inspect the failed operation and its migration-specific idempotency/conflict behavior before retrying; do not manually advance the version to skip unfinished work. Selected filesystem/argument errors during planning are wrapped as `MigrationConflictError`; programming errors such as `AttributeError` are deliberately allowed to propagate.

Take an independent backup of the target before applying changes. A migration's labeled Snakemake metadata backup is not a backup of the analysis YAML or Zarr stores.

Version-file writes use a temporary file plus `os.replace`. Writes and history read-modify-write use the version-file lock; history updates also require the on-disk version to match the expected predecessor. These locks protect version records, not an exclusive lock around the complete migration chain. JSON-log primitives use their own log locks. The Snakemake metadata-clearing primitive renames metadata to a labeled backup and preserves an existing backup on retries.

## Layout 35: migrate the stored model selection

V0035 reads the retired model switches in root `cfg_system.yaml` and `_generated/target_*.yaml`. It refuses migration and names the conflicting files if the configs that still carry switches select different adapters. Otherwise it writes the agreed `adapter_keys` in registration order to the existing root `cfg_analysis.yaml` and YAML copies under `members/*/`, then removes the old switches from the system configs.

The migration plans moves for queued `simulation_member_{member}_evt-{event}.json` records to `simulation_{key}_member_{member}_evt-{event}.json`, in adapter order, skipping destinations that already exist. These are moves, not copies: only the first available destination gets the old file. If an interrupted run left no switches, planning uses the first stored nonempty adapter list for any remaining unkeyed records.

## Layout 36: replace the stored single-DEM field

V0036 rewrites the existing root `cfg_system.yaml` and `_generated/target_*.yaml` copies that still carry `DEM_fullres`. It replaces that field with one local source named `dem` at the same path. The source inherits `crs.horizontal_epsg` and `crs.vertical_epsg`; a missing horizontal key is refused, and only an absent vertical key is set to EPSG:5703 (NAVD88 height in meters). The three missing-cell policies default to `refuse`, and outside-watershed treatment becomes `open`. A config naming a land-cover raster also gets `roughness_unsupported: {method: refuse}`.

During planning, an existing referenced raster with no declared nodata value and a minimum below −100 is refused: those values would otherwise enter aggregation as elevations. Correct the raster's nodata declaration or fill the gaps before retrying. The migration changes stored YAML only; it does not alter the raster, produce prepared surface files, or rewrite configs without the retired field. See [surface preparation and retrieval](../integrations/surface-preparation-and-retrieval.md) for setup after migration.

The nodata guard only opens a referenced DEM that exists as a file. A successful YAML migration therefore does not certify the availability of a missing source raster; that remains a prerequisite of surface setup.

## Layout 37: rename consolidated surface branches

V0037 moves registered families' `<family>/triton/{summary,timeseries}` groups to `<family>/surface/{summary,timeseries}` in analysis stores and member nodes of experiment stores. Other branches are left in place. A destination `surface` sibling alongside a legacy `triton` group is a planning conflict; the migration does not merge them.

A moved branch gets `common_grid_id` only when its CRS and coordinate arrays match the grid derived from saved configuration anchors. The migration does not open source DEMs to infer a grid. Branches that cannot be verified are reported as unstamped, and their store's consolidation stamp is cleared. The migration also rewrites old group keys in recorded clearing metadata, including on a retry that finds the store move already complete.

## Layout 38: migrate the initial-water configuration

V0038 checks the root `cfg_analysis.yaml` and each `*.yaml` directly inside a `members/` child directory. A named `TRITON_initial_depth_raster` becomes `initial_condition: {source: supplied_raster, path: …, kind: …}`. It carries over `units`, `datum_offset` and `nodata_fill` only where present and non-null. A raster without a kind blocks planning and names the YAML copy; set `depth` or `water_surface_elevation` rather than guessing from the grid.

The migration removes all five retired initial-depth keys, including orphaned settings from a copy with no raster. It leaves the two initial discharge raster fields untouched. An existing `initial_condition` is not overwritten, and copies without retired keys plan no writes. See [TRITON inputs](../../docs/how-to/triton-inputs.md#5-start-from-initial-conditions) for the current stanza and its open-water alternative.

## Layout 39: publish finished HEC-RAS results

V0039 renames `proj.p01.tmp.hdf` to `proj.p01.solved.hdf` in each event folder's `out_hecras2d`, `out_hecras2dloose` and `out_hecras2dpipe` that holds no `launch_inputs.sha256`, but only when `Results/Unsteady/Summary` states `Solution = "Unsteady Finished Successfully"`. A readable file with any other content stays in place and the migration prints why. An unreadable plan HDF or unsearchable folder raises `ValueError` before any rename is queued, dry run included, naming each path, because recording layout 39 over such a result would let a later launch solve over it. Folders that hold a record were prepared by a toolkit that publishes the name itself and are left alone. The migration does not protect against a changed input stamp: a finished folder whose recorded stamp no longer matches its current inputs is prepared again, which removes its result.

## Additive state does not require a migration

The layout allowlist records changes that leave older analyses readable without moving their persisted data. A model log can omit `inputs_stamp`: the current reader defaults it to unset, and scenario preparation compares stamps only when both an adapter stamp and a recorded stamp exist. A difference re-prepares that model, not the analysis layout. The migration chain does not backfill legacy stamps.

HEC-RAS pipe node and link summaries are separate `hecras2dpipe/swmm_node/summary` and `hecras2dpipe/swmm_link/summary` branches, not renamed TRITON-SWMM branches. Native-mesh summaries likewise use the declaring adapter's own branch. Consolidation selects planned adapters and needs producer outputs to create their groups; an older analysis or one that did not run those adapters need not have them.

`hecras_threads` and `hecras_pipe_node_min_area_m2` have defaults for older YAMLs. `swmm_diagnostic_exchange_hold` and `require_launch_provenance` default to `false` in the analysis config. These are additive settings: loading old YAML does not require rewriting it or moving persisted data. Exchange-hold capture is opt-in and raw-only; the launch record is written on the gated coupled launch path, not when a completed run is reused.

`hecras_solve_requires_launch_manifest` also defaults to `false`. Enabling it adds release prerequisites for a future solve; it does not migrate prior analysis trees. `swmm_flood_head_cap` defaults to `0` and does not change the emitted coupled cfg at that value. Enabling it changes hydraulic results and adds `swmm_spill_return_m3` to the raw balance file; the reader accepts both the old and extended headers. Reading old balance files therefore needs no conversion, but a migration cannot produce results for the new setting.

The HEC-RAS equation-set fields and the pipe surface-storage map also leave layout 39 unchanged. Older YAML still loads, but preflight refuses an enabled HEC-RAS adapter if `hecras_equation_set` is unset. Choose `diffusion_wave` to retain the earlier implicit 2D choice. The pipe equation set defaults to `diffusion_wave`, and the surface-storage map defaults to empty.

Rebuild existing HEC-RAS shared geometry with the adapter's setup build flag before running with the current toolkit. The shared directory stamp now includes the effective terrain values as well as the preparation-script digest; changing that terrain can select a new build even on the same grid. V0039 renames finished result files; it does not build terrain, update geometry, or make a config pass preflight.

Bundle emission has its own artifact selection: missing renderer-declared sources are recorded rather than manufactured, and a Zarr source can be packaged metadata-only. A matching version is not evidence that a particular group, capture, or record was produced or shipped.

## Bundle compatibility is separate

Member and combined bundle readers require exact matches against their respective local schema constants. A newer member schema requires upgrading the toolkit; an older one must be re-emitted from the source analysis. Even with the correct schema, the member reader rejects manifests with missing `layout_version` or a value below the fixed floor of 35. Meeting that floor does not migrate the bundled YAML or guarantee it will validate against the current config models. Migrate the source analysis as needed and re-emit. Combined bundles use their own schema guard and must be re-combined when incompatible.

## Related workflows

- [Durable state](../architecture/durable-state.md): state owners outside migration records.
- [Output data model](../concepts/output-data-model.md): stores affected by layout evolution.
- [Experiment reproduction](../workflows/experiment-reproduction.md): portable bundle lifecycle.
- [Testing and development](testing-and-development.md): development and validation recipes.

This page is based on source inspection; no migration or solver execution was performed.
