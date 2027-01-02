# Release history

## Unreleased

`hhemt reprex emit` now carries a sweep whose members are named by `system_config_yaml`: each member's system config is rewritten to `member_configs/{member}.yaml` with its inputs under `sheet_inputs/`. The bundle also carries the pipe CSVs of `supplementary_inputs` and the `surface_preparation.storage.fill_layer` file. A relative `system_config_yaml` cell now resolves against the analysis directory, or the bundle root inside a bundle, and no longer against the working directory.

The new system field `hecras_pipe_surface_storage_node_area_m2` maps a SWMM storage node whose pond the 2D surface holds to the base area of the small node that replaces it in the `hecras2dpipe` pipe network. While the map is not empty, `hecras2dpipe` reads the terrain without storage fill. The shared build refuses a mapped node whose opening does not reach its pond, and records the pond's volume on the surface beside the SWMM volume in `pipe_surface_storage.json`.

Each HEC-RAS adapter now builds its geometry from the terrain it reads. The analysis's `footprint_treatment` is applied to it (before, it was accepted and never applied), and `hecras2dloose` and `hecras2dpipe` read the storage-filled DEM when `surface_preparation.storage` is set. `tritonloose` now reads it too, and storage preflight covers all three. The shared build directory's name now includes the terrain values, so every existing HEC-RAS shared build must be built again with the adapter's build flag. HEC-RAS adapters now write the terrain record that cross-analysis flood comparison reads.

An analysis that lists a HEC-RAS adapter must now set `hecras_equation_set` to `diffusion_wave`, `swe_elm` or `swe_em`; preflight refuses it unset. Earlier plans named no set, so HEC-RAS solved the diffusion wave; state `diffusion_wave` to keep that. `hecras_pipe_equation_set` (`diffusion_wave` by default, or `shallow_water`) sets the pipe solver of `hecras2dpipe`. The preparation stage now fails unless the compiled plan records the configured sets. The changed preparation script makes a new HEC-RAS shared build.

`python -m hhemt.version_migration migrate {analysis_dir}` now also migrates the system directory of the analysis. Every other analysis under that directory stays unchanged. When the system directory is unknown, the command prints a command line with `--system-config` to run.

Scenario preparation now refuses a run that sets one of 19 solver options on a TRITON build that would ignore its cfg key and run without the setting. The fields are `toggle_coupling_diagnostics`, `swmm_diagnostic_links`, `swmm_diagnostic_node_path3_per_step`, `swmm_diagnostic_node_volume`, `swmm_diagnostic_exchange_hold`, `swmm_diagnostic_conduit_attribution`, `swmm_diagnostic_node_trace`, `swmm_stock_ponding`, `swmm_flood_head_cap`, `swmm_coupling_interval`, `swmm_coupling_lag`, `swmm_substep`, `swmm_book_surface_flood`, `swmm_test_ponded_state_consistent`, `swmm_test_store_drop_booked`, `swmm_test_min_surfarea_off`, `swmm_test_relaxation_converged`, `swmm_test_crown_area_off` and `test_print_step_shared`. A native build passes when its `src/config_utils.h` reads the key. A container run that sets one of these fields is also refused unless its image was built at a commit the toolkit lists for that key, even where the image reads the key: the list holds the fork commit `0a928f28c961` for every key except `swmm_flood_head_cap`, and no commit for `swmm_flood_head_cap`. To run, set `TRITONSWMM_branch_key` to a commit that reads the key and rebuild (for a container, build the image at a listed commit), use a native build for `swmm_flood_head_cap`, or return the field to its default.
A container run can now use the `driven_stage` open-water representation when the image's TRITON commit equals
`TRITONSWMM_branch_key` and is listed in `SWMM_DRIVEN_OUTFALLS_CONTAINER_SHAS`. The list holds the fork commit
`bc7936957a20`, whose `src/config_utils.h` reads `swmm_driven_outfalls`, `swmm_coupling_nodes` and `swmm_node_rim_from_dem`; the commit is listed for all three keys. Every other container commit is refused as before.
The standalone SWMM now uses the OpenMP thread count of the run mode by default, and `swmm_standalone_threads` sets it explicitly; `swmm_threads` is now the coupled SWMM's count only. The stock SWMM member is also planned under `openmp`, `mpi`, `hybrid` and `gpu` run modes of a sweep, where it was silently skipped. The thread count written to each model, logged and checked is the effective one: 1 when the model has fewer than 4 links per thread.
A sweep sheet's Path cells are carried under `sheet_inputs/` and rewritten bundle-relative; `hhemt ingest` and `hhemt reprex check` resolve them against the bundle. A Path cell naming a missing file is refused at emit. Bundles emitted from this version cannot be loaded by an older toolkit.
Setup now writes the processed terrain file (`elevation_{res}m.dem`) for an analysis that enables no TRITON-family model (a SWMM-only analysis), because the stock SWMM adapter opens it to place a water-level boundary. A resume with the process-system-inputs flag False stays broken for trees already built SWMM-only: run setup again, or pass the overwrite flag, to write the file.
A sweep's `tritonloose` members are now planned by the full SWMM role its loose model reads: they share a run when only an outfall conversion differs, and split when only the network detail or the standalone thread count differs.
The sweep-plan dry run accepts `system.*` and `system_config_yaml` columns.
The four image recipes also pass `-DCMAKE_C_FLAGS='-O3'` to the coupled build, so the SWMM C library compiles optimised.
The analysis config now states the initial water in one solver-neutral `initial_condition` stanza, `{source: supplied_raster, path, kind, units, datum_offset, nodata_fill}` or `{source: seed_from_open_water, polygons, outfall_attribute}`. It replaces the five TRITON-named fields `TRITON_initial_depth_raster`, `TRITON_initial_depth_raster_kind`, `TRITON_initial_depth_raster_units`, `TRITON_initial_depth_raster_datum_offset` and `TRITON_initial_depth_nodata_fill`; a config that sets any of them is refused with the stanza named as the replacement, and layout migration V0038 moves a stored analysis (layout 38). `TRITON_initial_qx_raster` and `TRITON_initial_qy_raster` keep their names. Each adapter now declares whether it reads an initial water surface: preflight refuses an analysis that sets `initial_condition` and lists one that does not (standalone SWMM), and each reading adapter prints `initial water volume loaded: {V} m^3`. Bundles emitted from this version cannot be loaded by an older toolkit.
A finished native HEC-RAS solve is now published as `proj.p01.solved.hdf` in the event folder; `proj.p01.tmp.hdf` is the preparation's input and no longer holds results. This is layout 39, so every existing analysis is migrated once: `python -m hhemt.version_migration migrate {analysis_dir} --apply` (without `--apply` it only lists the changes). A HEC-RAS analysis tree with no `_version.json` is refused until you state its version first with `python -m hhemt.version_migration baseline {analysis_dir} 38`. The migration renames the result of each finished solve under `out_hecras2d`, `out_hecras2dloose` and `out_hecras2dpipe`, and prints every plan HDF it leaves in place with the reason. An unreadable plan HDF or an unsearchable event folder refuses the migration, dry run included. The refusal names each such path, and no file is renamed. Layout 39 stays unrecorded until you make every path readable. You can also move a damaged file aside, and the scenario of that file is then solved again. It does not protect a finished result from a changed input stamp: in any of the three folders, a finished scenario whose recorded stamp differs from that of its current inputs is prepared again when it is next prepared, which removes its result. Measured for pipe solves only: of 165 finished ones, 86 carry a recorded stamp, which this release's translator no longer matches, and 79 carry none and are never compared. The plain and loose folders are not measured. Reading, consolidating and reprocessing a migrated result do not prepare the scenario.
`swmm_diagnostic_exchange_hold` now works on a model with no driven outfall: the solver writes no `outfall_stage.nodes` for it, and result processing no longer requires that file.
The Norfolk case study's system config template now pins `TRITONSWMM_branch_key` to commit `0a928f28c961842ff3e0d63f795e48988573a03a` of the `develop` branch of the TRITON fork. That commit reads each solver-option cfg key except `swmm_flood_head_cap`, and the toolkit lists it for the container checks of `swmm_node_rim_from_dem`, `swmm_coupling_nodes` and the water-quality snapshot.

## v0.3.0 (2026-11-29)

hhemt now runs a regular, runnable SWMM model as a coupled TRITON-SWMM model. Set
`SWMM_model` in the system config to a plain SWMM 5.2 `.inp` file. The toolkit derives the
coupled hydraulics model, the hydrology model and the standalone SWMM model from it, and
for each event rewrites only the simulation window, the rain gauges and the file each
rain series points to.

Every outfall of the coupled model is now a stated decision. List an outfall in
`swmm_outfalls_to_couple` to turn it into a node that exchanges water with the TRITON
surface, or in `swmm_outfalls_to_keep` to keep it an outfall. A variable-water-level
outfall can instead be named by a water-level record of the external-boundary layer: the
toolkit converts it and drives the TRITON boundary along the record's line from the
weather variable the config names for it, in the units and datum the config states. The
layer may also hold free-outflow, normal-slope and Froude-number segments. SWMM models the
toolkit writes hold no time-series data: every series points to a file written once. A
converted node's SWMM depth comes from the DEM the config names. SWMM's thread count is
its own setting, `swmm_threads`, default 1. Boundary names carry no coastal terms:
`toggle_storm_tide_boundary` and `storm_tide_boundary_line_gis` are now
`toggle_external_boundaries` and `external_boundary_gis`; a config with an old key is
refused with the new name to write, and stored analyses migrate to layout version 34.

The fillable SWMM templates and the TRITON configuration template are retired: a config
that sets `SWMM_hydraulics`, `SWMM_hydrology`, `SWMM_full` or
`triton_swmm_configuration_template` is refused with a message that says what replaces it.
The TRITON settings the template fixed are now config settings, so an analysis
config sets `TRITON_courant_number` and `TRITON_hextra_m`.

Two further TRITON inputs are now config settings. List observation points in the
`observation_points` file of the system config, and TRITON writes depth and unit
discharge at those points; the series are consolidated into the analysis zarr store, and
no extra store is written. Set `TRITON_initial_depth_raster`, `TRITON_initial_qx_raster`
and `TRITON_initial_qy_raster` to start a run from initial-condition rasters.

## v0.2.1 (2026-11-14)

The home page and the README no longer carry the statement about outside use of the release. Nothing else changed.

## v0.2.0 (2026-11-14)

Relicensed under the GNU Affero General Public License v3.0 or later
(AGPL-3.0-or-later). Release 0.1.0, on PyPI and Zenodo, was published under the
PolyForm Noncommercial License 1.0.0.

A report whose figure files total fewer than 15,000,000 bytes is now a single HTML file
instead of a zip. The `report_html_mode` setting, `auto` by default, chooses the
container on every render that is given no explicit format, and the `report_formats`
argument of `run()` and `submit_workflow()` is now `override_report_formats`.

`hhemt run` now takes `--mode {resume,fresh}`, as `hhemt run-experiment` does, in place of `--from-scratch` and `--resume`. `--mode fresh` replaces `--from-scratch`, and `--mode resume`, the default, replaces `--resume`. `--overwrite` is unchanged.

The `compile_TRITON_SWMM` keyword of `submit_workflow()` is now `run_setup_phase`, because the setup rule it controls asserts the solver tier and compiles nothing; a call that passes the old keyword raises `TypeError`. The `System.compile_TRITON_SWMM()` method keeps its name.

A bundle now carries the report settings its report was rendered with, and a run or re-process whose report settings differ from the existing report's re-renders the figures and the report.

A bundle written before layout 29 that sets a report, EDA or land-use column setting that no module read fails to load, because the models refuse an unknown key; write the bundle again from its migrated analysis with the current toolkit.

## v0.1.0 (2026-07-14)

First public release of the H&H Ensemble Modeling Toolkit (hhemt). Coupled
TRITON-SWMM flood-ensemble orchestration across local + HPC (NVIDIA/AMD), full
preprocessing→compile→run→process→consolidate→report lifecycle, interactive
analysis report, and a portable render-bundle. Docs at
https://hhemt.readthedocs.io. Cite via the Zenodo DOI (see README).

**Installation — pip works; conda is recommended for HPC.** `pip install hhemt`
installs the package and pins the SWMM engine (`swmm-toolkit` and `pyswmm`)
directly, so a pip environment resolves a stack that passes the toolkit's runtime
validation guard. That guard is a deliberate fail-closed contract: before running
SWMM the toolkit checks the installed engine versions and raises rather than run
against a build it cannot vouch for. Conda is the recommended path for running
simulations because `environment.yaml` pins the whole HPC stack, including the
Snakemake SLURM executor plugins, not because pip cannot run SWMM.
