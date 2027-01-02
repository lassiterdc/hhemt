---
type: integration
title: Scenario inputs and SWMM model preparation
description: Event forcing, runnable SWMM role derivation, runoff generation, and explicit surface coupling and boundary files.
tags: [scenario, swmm, forcing, coupling, preparation]
verified:
  - by: openwiki/0.9.0
    at: 2027-01-02T05:35:57.396Z
sources:
  - id: openwiki-source-b1ae0087c7e56f2b038e52f9
    resource: repo://src/hhemt/adapters/_hecras_pipe.py
  - id: openwiki-source-a6e64a9e870fd90853fbe3e5
    resource: repo://src/hhemt/adapters/_triton_family.py
  - id: openwiki-source-9476ec8f72911d35c1c996fe
    resource: repo://src/hhemt/adapters/hecras2dloose.py
  - id: openwiki-source-27aa71ade9d5e148a1f5cfc6
    resource: repo://src/hhemt/adapters/hecras2dpipe.py
  - id: openwiki-source-9760498c3e46b9bbad0459f1
    resource: repo://src/hhemt/adapters/swmm.py
  - id: openwiki-source-a88bc56cd570e4f0b6a0fd60
    resource: repo://src/hhemt/adapters/triton.py
  - id: openwiki-source-8eb86505dd5d79a25ac5bae9
    resource: repo://src/hhemt/adapters/tritonloose.py
  - id: openwiki-source-5431e03c2c45d821378132c1
    resource: repo://src/hhemt/adapters/tritonswmm.py
  - id: openwiki-source-c7ef139d7ebf2fb02364af2e
    resource: repo://src/hhemt/bundle/_swmm_refs.py
  - id: openwiki-source-a4d8f719ac710d6d204d0826
    resource: repo://src/hhemt/prepare_scenario_runner.py
  - id: openwiki-source-5b9f5518b8c292c67f0c089e
    resource: repo://src/hhemt/provenance.py
  - id: openwiki-source-76507eb2d2ecd573f79f8fd2
    resource: repo://src/hhemt/run_simulation.py
  - id: openwiki-source-42f09cf054486a12425dd94b
    resource: repo://src/hhemt/runoff.py
  - id: openwiki-source-51208d52fef3a5c875db333f
    resource: repo://src/hhemt/scenario_inputs.py
  - id: openwiki-source-92b126da4e4928a37957abfc
    resource: repo://src/hhemt/scenario.py
  - id: openwiki-source-b05c0506a3c39062473ff2fb
    resource: repo://src/hhemt/supplementary_inputs.py
  - id: openwiki-source-27172e4c40cd8a4fbc8244a4
    resource: repo://src/hhemt/surface/locator.py
  - id: openwiki-source-04443c3466e25262a54b89fb
    resource: repo://src/hhemt/swmm_runnable.py
  - id: openwiki-source-ca40d3b1e19cec7df122de70
    resource: repo://src/hhemt/swmm_runoff_modeling.py
  - id: openwiki-source-456ef1d1785196c694800cc0
    resource: repo://src/hhemt/swmm_utils.py
  - id: openwiki-source-26a764e36745544ab264a8b2
    resource: repo://src/hhemt/triton_cfg.py
  - id: openwiki-source-5fee4361564019699ffd6a76
    resource: repo://src/hhemt/validation.py
generated: { by: "omp", at: "2027-01-02T05:35:57.396Z" }
---

# Scenario inputs and SWMM model preparation

## Preparation boundary

A scenario joins an indexed weather event to the system's terrain and runnable SWMM model. Unless overwrite is requested, `prepare_scenario` reuses completed shared preparation but reruns an adapter's input writer when its recorded input stamp changes. Only that adapter's completion records are reset. An absent old stamp is not treated as a change. Full preparation checks the required native TRITON or SWMM build in native mode only and checks forcing-window agreement before recording completion. HEC-RAS adapters check their own shared builds. See [solver builds and containers](solver-builds-and-containers.md).

The preparation entrypoint is `python -m hhemt.prepare_scenario_runner`. Its subprocess boundary isolates PySWMM preparation to avoid concurrent-simulation conflicts; it can be launched with or without `srun`. It resolves the GPU target from `--target-partition` or, if absent, the analysis's ensemble partition. It creates observer system and analysis objects with `skip_log_update=True` and only returns preparation success after refreshing the event's log and observing `scenario_creation_complete`. Missing config paths return 2; exceptions or incomplete preparation return 1.

Shared preparation writes weather, rainfall and water-level files, and the hydraulics model once. Network-only adapters build their inputs before runoff: the standalone SWMM adapter writes and checks the full model at this point. The shared stage then prepares runoff, writes the external-boundary files, and publishes any runoff forcing before surface adapters build their inputs. TRITON and `tritonloose` write their own configurations. The coupled input hook is reached for surface runs, but the legacy `TRITONSWMM.cfg` writer runs only for `triton` or `tritonswmm`. Only enabled `tritonswmm` writes its coupling selection.

`RunoffSource` separates model writing, execution, and forcing publication. The analysis chooses `runoff_source` (default `swmm_hydrographs`); enabled surface adapters map that selection to a concrete source in their descriptors. The dispatcher selects each distinct source once, in registration order. Under `swmm_hydrographs`, SWMM hydrology produces the `hyg_locs` and `hyg_timeseries` pair. Turning off `toggle_use_swmm_for_hydrology` omits that source without substituting another; it does not disable the flooding source shared by `tritonloose` and `hecras2dloose`.

The scenario uses `_swmm_hydrology_runs()` for both the ordinary TRITON inlet count and the simulation window. Rain-on-grid, loose-only and standalone SWMM runs do not require `hydro.inp`: with hydrology absent, the ordinary inlet count is zero without reading `strmflow/loc.txt`, and timing comes from the always-written `hydraulics.inp`. Both INPs use the same event start and end. Loose TRITON counts its separate flooding locations; standalone SWMM has no TRITON CFG to check.

The final agreement check counts rows in the rainfall files and in any weather-sourced external level files. For more than one row, the SWMM window must equal `(rows − 1) × weather step`, using the step from the saved weather coordinate. If `TRITONSWMM.cfg` exists and declares `sim_duration`, that duration must equal the SWMM window. Model-sourced level files have their own sampling and are checked for coverage when written, not counted here. The row-count check returns when no eligible artifacts are present.

`rain_on_grid` instead rasterizes the SWMM subcatchment polygons against the prepared DEM into a headerless integer grid, assigning one zone per mapped rain gauge and one extra zone for cells outside all polygons. It runs no runoff model and writes gross rainfall in mm/h by zone, including the configured outside rate. The TRITON CFG writes `num_runoffs`, `runoff_filename`, and `runoff_map` together; under `swmm_hydrographs` it writes a zero count and no file keys. The selection is recorded on the run's provenance action.

Preflight refuses rain-on-grid when an enabled adapter lacks support (including both loose keys), a coupled adapter reads SWMM subcatchment loading, or the gauge mapping or outside-zone rate is absent. TRITON-family use also requires a full SHA on `CONFIRMED_RAIN_ON_GRID_COMMITS`. The current entries are `deefa6e6fcb26184a60eb8242dc82dcc3cab9618` and the custom-solver option-keys pin (`SHA_TRITON_CUSTOM_OPTION_KEYS_PIN`), each confirmed on Rivanna; a branch name or abbreviated SHA does not satisfy the gate.

## Supplementary inputs are descriptor-driven

Preflight checks `system_config.supplementary_inputs[adapter_key][input_name][element_kind]` for each declared kind. A keyed CSV uses its first column for element names from the declared SWMM section (filtered by the kind's selector, if any) and named columns for required values. An unkeyed CSV has no name column and normally needs at least one data row. A kind declared `may_be_empty` accepts an absent entry or a CSV without data rows; a supplied path must still exist, and a nonempty file is checked normally. The gate reports missing required paths, files, required columns or keyed rows, unknown element names, and blank required values. This is an input-completeness check, not a solver translation; see [HEC-RAS adapters](hec-ras-adapters.md) for the pipe network's supplementary inputs.

## Weather event identity and extent

`compute_event_id_slug` joins event indexer names and values in mapping order. `resolve_event_window` uses exactly one matching row of the declared event-window CSV, or the weather coordinate's full endpoints when no CSV is supplied. A malformed declared CSV raises instead of falling back to inferred missingness.

Writing scenario weather selects the event and clips to that window. Zero selections and CSV endpoints that snap inward off the weather axis are refused. Reading `ds_event_ts` also checks zero-length and missing forcing values, including when an old scenario weather file already exists. The toolkit refuses incomplete forcing rather than padding or inferring a shorter valid interval; the forcing-agreement helper also requires a uniform time step.

## One source model, three roles

`SWMM_model` is a runnable source, not a placeholder template. The operator guide requires SWMM 5.2 CMS inputs and a rain-gauge mapping. `derive_role_model` uses an explicit section/role table:

- `full`: retains the standalone model without converting outfalls.
- `hydraulics`: supplies the drainage network to TRITON-SWMM.
- `hydrology`: supplies runoff generation, setting routing to `KINWAVE`.

Requested outfalls become junctions in hydraulics and hydrology, with supplied DEM-derived depths; an unknown outfall name raises `ConfigurationError`. If no outfall remains, a reserved `hhemt_dummy_*` chain is inserted so SWMM has an outlet. Series pointers and outfall stage-series retargeting are handled during derivation; event timing and forcing rewriting are a separate responsibility.

Preparation refuses non-CMS hydraulics and standalone inputs, and US-unit hydrology inputs. Gauge rainfall files come from the event dataset using unique mapped gauge IDs. Optional hydrology execution uses `Simulation.execute()`, resets completion before running, and sets it only afterwards; the validated SWMM-stack and declared-test-venue checks run before solver execution.

Thread requests are role-specific: `swmm_threads` for hydraulics, `swmm_standalone_threads` (or the run mode's OpenMP count when unset) for full. The writer clamps the effective count to one when there are fewer than four links per requested thread, writes `THREADS`, and records the written count in the scenario log. Hydrology uses kinematic-wave routing and receives no thread setting from this writer.

### File references when the INP moves

SWMM resolves relative input paths against the directory containing the INP. When a role is written into an event directory, hhemt rebases retained `[TEMPERATURE] FILE` and `[FILES] USE` paths to absolute paths resolved from `SWMM_model`'s directory. Base `[TIMESERIES]` entries point back to the original data files or to files extracted once from inline series. `[FILES] SAVE` is an output, not an input: derivation keeps its path text, so a relative destination resolves beside the event INP.

A portable [reprex bundle](../workflows/reporting-and-portable-bundles.md) instead rewrites the carried **source** INP to use bundle-local names. It copies engine-opened `[TIMESERIES] FILE`, `[TEMPERATURE] FILE`, and `[FILES] USE` inputs, and refuses to emit when one is missing. It also rewrites, but does not copy, `[FILES] SAVE` outputs, per-event-replaced `[RAINGAGES] FILE` paths, and engine-ignored `[BACKDROP] FILE` paths.

## Loose flooding driver and prebuilt surface

Both loose adapters use one full-role stock SWMM flooding run per event, with `ALLOW_PONDING NO`, CMS units, and reporting starting at the simulation start. The core owns all five paths (`loose.inp`, `loose.rpt`, `loose.out` and the `strmflow_loose` hydrograph pair) when any enabled adapter declares the flooding source. It groups non-outfall node flooding from `loose.out` by DEM cell and supplies the same pair to `TRITON_loose.cfg` and the loose HEC-RAS event writer when both are enabled. Neither surface solve feeds water back into SWMM.

Preparation compares the integrated loose hydrographs with `loose.rpt` Flooding Loss and fails on a mismatch beyond the greater of 5% and 1 m³. At or below 1 m³ reported loss it requires the hydrograph volume to stay at or below 1 m³ and records `loose_network_dry`. If no cells receive flooding, the files still carry the time axis and location header; the TRITON source count is zero.

Both loose adapters declare that the network holds storage, so they read storage-filled terrain when system storage preparation is configured. The flooding hydrograph source still groups nodes on the prepared grid; the surface adapters select their solver terrain separately.

`hecras2dpipe` does not consume the shared loose flooding files. First it builds shared pipe geometry from the SWMM description and `pipe_network` supplementary CSVs, samples the selected terrain at the geometry node locations, and checks the compiled node types. Then each event maps hydrology columns to translated runoff-receiving pipe nodes and uses the recorded types to render pipe boundaries. HEC-RAS owns surface–pipe exchange; stock SWMM is not a separate hydraulic driver. By default the pipe network holds the storage. A nonempty `hecras_pipe_surface_storage_node_area_m2` map instead selects the regular prepared DEM and keeps named ponds on the surface. See [HEC-RAS adapters](hec-ras-adapters.md).

Prebuilt model directories are adapter-specific. Preflight requires a registered adapter that declares accepted contents, an existing path, and per-dataset license entries. `triton` copies the prebuilt DEM and any Manning's file into the scenario and points its configuration at the copies instead of applying an analysis footprint treatment to that surface. `tritonloose` declares no prebuilt contents. For generated terrain, see [surface preparation and retrieval](surface-preparation-and-retrieval.md).

## Runoff versus exchange declarations

Hydrology produces runoff forcing; the coupling declaration selects where network/surface exchange is allowed. `ScenarioInputGenerator` writes `coupling_nodes.txt` alongside `hydraulics.inp` without adding or deleting its `[INFLOWS]` rows. It selects candidates against the processed DEM and link table, writes the final list, and optionally writes a manhole table. Ineligible dropped nodes are warned about; the one-per-cell option writes `_status/inflow_node_selection.json`, even when no cells were reduced.

The method's historical name mentions one node per grid cell, but the actual selection is controlled by configuration. Do not infer that every scenario collapses all junctions to one per cell. Solver compatibility with the explicit list is a separate preflight contract; see [coupling diagnostics](../concepts/coupling-diagnostics.md).

Open-water declarations also depend on the selected coupling set. A `driven_stage` outfall must stay outside that set and goes into `driven_outfalls.txt`; a `crown_rim` outfall must belong to it and, when DEM-derived rims are enabled, goes into `dem_rim_exempt_nodes.txt`. Container builds are checked against feature-specific commit lists; the Norfolk pin `bc7936957a20` is listed for explicit coupling nodes, driven outfalls, and the node-rim key.

## Boundary files and terrain relationship

External-boundary records generate `extbc/loc.extbc` in record order. Supported types are water level, free outflow, normal slope, and Froude number. Water-level records additionally write a series in meters with hours relative to the first level timestamp. Slopes and Froude numbers write scalar values. With the toggle off, only the location header is written.

Generation snaps records against the processed DEM and checks matched outfalls, refusing collected placement/distance problems before writing. Scenario logs retain record types, transformed endpoints, snapped cells, and outfall distances. Under weather-sourced boundaries, SWMM water-level `.dat` files and TRITON level files call the same `boundary_level_series` function, so they share the converted values. Under model-sourced boundaries, the SWMM model keeps its own series rather than generating weather-source `.dat` files.

The HEC-RAS pipe writer also calls `boundary_level_series` for each mapped outfall, then interpolates the converted values at the event's hydrograph timestamps. A weather-sourced record needs the outlet's variable mapping. Missing records or variables, non-finite values, and records that do not cover the full clock fail by outlet name. Only an unmapped outlet keeps its translated template boundary. To check the written unsteady file, `check_outlet_blocks()` compares each expected series against the parsed stage values, requiring equal lengths and finite values within 0.001 m by default; it reports a verdict and the file digest per outlet.

The [runnable SWMM guide](../../docs/how-to/using-a-runnable-swmm-model.md) explains outfall keep/convert decisions, unit/datum mappings, DEM rim resolution, and validation remedies. Run `analysis.validate()` before submission; see [configuration and validation](../concepts/configuration-and-validation.md) and [ensemble lifecycle](../workflows/ensemble-lifecycle.md).

## Verification boundary

This page is source-grounded; no SWMM/TRITON simulation or scheduler launch was performed. The runner's completion log is the operational success check, not evidence that every existing prepared directory is current after an input change.
