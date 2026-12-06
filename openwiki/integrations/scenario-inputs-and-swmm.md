---
type: integration
title: Scenario inputs and SWMM model preparation
description: Event forcing, runnable SWMM role derivation, runoff generation, and explicit surface coupling and boundary files.
tags: [scenario, swmm, forcing, coupling, preparation]
verified:
  - by: openwiki/0.9.0
    at: 2026-12-06T05:10:44.247Z
sources:
  - id: openwiki-source-a6e64a9e870fd90853fbe3e5
    resource: repo://src/hhemt/adapters/_triton_family.py
  - id: openwiki-source-9760498c3e46b9bbad0459f1
    resource: repo://src/hhemt/adapters/swmm.py
  - id: openwiki-source-a88bc56cd570e4f0b6a0fd60
    resource: repo://src/hhemt/adapters/triton.py
  - id: openwiki-source-8eb86505dd5d79a25ac5bae9
    resource: repo://src/hhemt/adapters/tritonloose.py
  - id: openwiki-source-5431e03c2c45d821378132c1
    resource: repo://src/hhemt/adapters/tritonswmm.py
  - id: openwiki-source-a4d8f719ac710d6d204d0826
    resource: repo://src/hhemt/prepare_scenario_runner.py
  - id: openwiki-source-42f09cf054486a12425dd94b
    resource: repo://src/hhemt/runoff.py
  - id: openwiki-source-51208d52fef3a5c875db333f
    resource: repo://src/hhemt/scenario_inputs.py
  - id: openwiki-source-92b126da4e4928a37957abfc
    resource: repo://src/hhemt/scenario.py
  - id: openwiki-source-04443c3466e25262a54b89fb
    resource: repo://src/hhemt/swmm_runnable.py
  - id: openwiki-source-ca40d3b1e19cec7df122de70
    resource: repo://src/hhemt/swmm_runoff_modeling.py
  - id: openwiki-source-456ef1d1785196c694800cc0
    resource: repo://src/hhemt/swmm_utils.py
  - id: openwiki-source-5fee4361564019699ffd6a76
    resource: repo://src/hhemt/validation.py
generated: { by: "omp", at: "2026-12-06T05:10:44.247Z" }
---

# Scenario inputs and SWMM model preparation

## Preparation boundary

A scenario joins an indexed weather event to the system's terrain and runnable SWMM model. `prepare_scenario` skips a completed scenario unless overwrite is requested. It checks the native build only in native mode, prepares inputs, and checks agreement between the forcing files, SWMM window, and TRITON configuration before recording completion. See [solver builds and containers](solver-builds-and-containers.md).

The preparation entrypoint is `python -m hhemt.prepare_scenario_runner`. Its subprocess boundary isolates PySWMM preparation to avoid concurrent-simulation conflicts; it can be launched with or without `srun`. It resolves the GPU target from `--target-partition` or, if absent, the analysis's ensemble partition. It creates observer system and analysis objects with `skip_log_update=True` and only returns preparation success after refreshing the event's log and observing `scenario_creation_complete`. Missing config paths return 2; exceptions or incomplete preparation return 1.

Shared preparation writes weather, rainfall and water-level files, and the hydraulics model once. Network-only adapters build their inputs before runoff: the standalone SWMM adapter writes and checks the full model at this point. The shared stage then prepares runoff, writes the external-boundary files, and publishes any hydrographs before surface adapters build their inputs. TRITON and `tritonloose` write their own configurations. The coupled adapter writes `TRITONSWMM.cfg` for any enabled surface model, but writes the coupling selection only when the coupled model itself is enabled.

`RunoffSource` separates model writing, execution, and hydrograph publication. Enabled surface adapters choose a source; each distinct source runs once in registration order. SWMM hydrology produces the `hyg_locs` and `hyg_timeseries` pair. Turning off `toggle_use_swmm_for_hydrology` omits that source without substituting another; it does not disable the flooding source selected by `tritonloose`.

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

## Loose flooding driver and prebuilt surface

`tritonloose` runs a separate full-role SWMM driver with `ALLOW_PONDING NO`, CMS units, and reporting starting at the simulation start. It groups non-outfall node flooding from `loose.out` by DEM cell and feeds the separate `strmflow_loose` hydrographs to `TRITON_loose.cfg`. This is one-way forcing: TRITON does not feed water back into the SWMM network.

Preparation compares the integrated loose hydrographs with `loose.rpt` Flooding Loss and fails on a mismatch beyond the greater of 5% and 1 m³. At or below 1 m³ reported loss it requires the hydrograph volume to stay at or below 1 m³ and records `loose_network_dry`. If no cells receive flooding, the files still carry the time axis and location header; the TRITON source count is zero.

Prebuilt model directories are adapter-specific. Preflight requires a registered adapter that declares accepted contents, an existing path, and per-dataset license entries. `triton` copies the prebuilt DEM and any Manning's file into the scenario and points its configuration at the copies instead of applying an analysis footprint treatment to that surface. `tritonloose` declares no prebuilt contents. For generated terrain, see [surface preparation and retrieval](surface-preparation-and-retrieval.md).

## Runoff versus exchange declarations

Hydrology produces runoff forcing; the coupling declaration selects where network/surface exchange is allowed. `ScenarioInputGenerator` writes `coupling_nodes.txt` alongside `hydraulics.inp` without adding or deleting its `[INFLOWS]` rows. It selects candidates against the processed DEM and link table, writes the final list, and optionally writes a manhole table. Ineligible dropped nodes are warned about; the one-per-cell option writes `_status/inflow_node_selection.json`, even when no cells were reduced.

The method's historical name mentions one node per grid cell, but the actual selection is controlled by configuration. Do not infer that every scenario collapses all junctions to one per cell. Solver compatibility with the explicit list is a separate preflight contract; see [coupling diagnostics](../concepts/coupling-diagnostics.md).

Open-water declarations also depend on the selected coupling set. A `driven_stage` outfall must stay outside that set and goes into `driven_outfalls.txt`; a `crown_rim` outfall must belong to it and, when DEM-derived rims are enabled, goes into `dem_rim_exempt_nodes.txt`. Container builds are checked against feature-specific commit lists; the Norfolk pin `bc7936957a20` is listed for explicit coupling nodes, driven outfalls, and the node-rim key.

## Boundary files and terrain relationship

External-boundary records generate `extbc/loc.extbc` in record order. Supported types are water level, free outflow, normal slope, and Froude number. Water-level records additionally write a series in meters with hours relative to the first level timestamp. Slopes and Froude numbers write scalar values. With the toggle off, only the location header is written.

Generation snaps records against the processed DEM and checks matched outfalls, refusing collected placement/distance problems before writing. Scenario logs retain record types, transformed endpoints, snapped cells, and outfall distances. Under weather-sourced boundaries, SWMM water-level `.dat` files and TRITON level files call the same `boundary_level_series` function, so they share the converted values. Under model-sourced boundaries, the SWMM model keeps its own series rather than generating weather-source `.dat` files.

The [runnable SWMM guide](../../docs/how-to/using-a-runnable-swmm-model.md) explains outfall keep/convert decisions, unit/datum mappings, DEM rim resolution, and validation remedies. Run `analysis.validate()` before submission; see [configuration and validation](../concepts/configuration-and-validation.md) and [ensemble lifecycle](../workflows/ensemble-lifecycle.md).

## Verification boundary

This page is source-grounded; no SWMM/TRITON simulation or scheduler launch was performed. The runner's completion log is the operational success check, not evidence that every existing prepared directory is current after an input change.
