---
type: architecture
title: Solver adapters and the ensemble run plan
description: Traces adapter selection through preflight, scenario preparation, execution, completion, and persisted output. Distinguishes the six-act protocol from the production processing path.
tags: [architecture, solver-adapters, orchestration, sensitivity]
verified:
  - by: openwiki/0.9.0
    at: 2027-01-02T05:35:57.396Z
sources:
  - id: openwiki-source-8047fbcee71830876d19eaad
    resource: repo://src/hhemt/adapters/_hecras_family.py
  - id: openwiki-source-b1ae0087c7e56f2b038e52f9
    resource: repo://src/hhemt/adapters/_hecras_pipe.py
  - id: openwiki-source-a342decbf98cd6d81c16811d
    resource: repo://src/hhemt/adapters/base.py
  - id: openwiki-source-f425baa24a8f3742358b8875
    resource: repo://src/hhemt/adapters/hecras2d.py
  - id: openwiki-source-9476ec8f72911d35c1c996fe
    resource: repo://src/hhemt/adapters/hecras2dloose.py
  - id: openwiki-source-27aa71ade9d5e148a1f5cfc6
    resource: repo://src/hhemt/adapters/hecras2dpipe.py
  - id: openwiki-source-a1a58a4305a84c6533b8a485
    resource: repo://src/hhemt/adapters/license.py
  - id: openwiki-source-6d908241e06edc8c89a26aeb
    resource: repo://src/hhemt/adapters/registry.py
  - id: openwiki-source-9760498c3e46b9bbad0459f1
    resource: repo://src/hhemt/adapters/swmm.py
  - id: openwiki-source-a88bc56cd570e4f0b6a0fd60
    resource: repo://src/hhemt/adapters/triton.py
  - id: openwiki-source-8eb86505dd5d79a25ac5bae9
    resource: repo://src/hhemt/adapters/tritonloose.py
  - id: openwiki-source-5431e03c2c45d821378132c1
    resource: repo://src/hhemt/adapters/tritonswmm.py
  - id: openwiki-source-21b9d8cf4c93042742d6c138
    resource: repo://src/hhemt/analysis.py
  - id: openwiki-source-84f2133a4654ea7ea78b4b50
    resource: repo://src/hhemt/config/analysis.py
  - id: openwiki-source-64fd0a61cb1df574cc076b2d
    resource: repo://src/hhemt/process_timeseries_runner.py
  - id: openwiki-source-307087f14bd0c7a3cde6ea8d
    resource: repo://src/hhemt/processing_analysis.py
  - id: openwiki-source-7fd07cc22d36c0fc9ee2b50c
    resource: repo://src/hhemt/run_plan.py
  - id: openwiki-source-cbb6b02e668804cc97a4e3d1
    resource: repo://src/hhemt/run_simulation_runner.py
  - id: openwiki-source-76507eb2d2ecd573f79f8fd2
    resource: repo://src/hhemt/run_simulation.py
  - id: openwiki-source-42f09cf054486a12425dd94b
    resource: repo://src/hhemt/runoff.py
  - id: openwiki-source-0b4adb1ce413cf639f14defe
    resource: repo://src/hhemt/scenario_records.py
  - id: openwiki-source-92b126da4e4928a37957abfc
    resource: repo://src/hhemt/scenario.py
  - id: openwiki-source-bae0507f05524397f6961f98
    resource: repo://src/hhemt/sensitivity_classes.py
  - id: openwiki-source-244df0efdde1c09a688f9ce6
    resource: repo://src/hhemt/setup_workflow.py
  - id: openwiki-source-27172e4c40cd8a4fbc8244a4
    resource: repo://src/hhemt/surface/locator.py
  - id: openwiki-source-5fee4361564019699ffd6a76
    resource: repo://src/hhemt/validation.py
  - id: openwiki-source-704d4ea412eaff2fb1236809
    resource: repo://src/hhemt/workflow.py
generated: { by: "omp", at: "2027-01-02T05:35:57.396Z" }
---

# Solver adapters and the ensemble run plan

## Identity, capabilities, and storage

The adapter key identifies a run. Built-in registration order is `triton` (surface-only), `tritonswmm` (coupled), `swmm` (standalone drainage), `tritonloose` (one-way SWMM flooding into TRITON), `hecras2d` (HEC-RAS surface), `hecras2dloose` (one-way SWMM flooding into HEC-RAS), and `hecras2dpipe` (HEC-RAS surface and pipe network). The selection helper's internal fallback remains `triton`, `tritonswmm`, and `swmm`; it does not supply a default for analysis YAML, which requires an explicit `adapter_keys` list. The registry loads modules on demand. Registration checks the six callable acts, the descriptor, the key grammar, and compatibility with pinned tree families; two different instances cannot register the same key.

A descriptor declares the inputs and parallel forms an adapter accepts, plus output, checkpoint, and reader metadata. Preflight rejects unknown keys separately from input compatibility. The capability check tests `SWMM_model` for the network and the local paths from `surface_preparation` plus `watershed_gis_polygon` for surface products; descriptor-keyed sources add no local path to that check. A path alone is not a selection: common scenario paths come from the scenario, while model paths come from optional adapter-module declarations, and historical compatibility fields can remain populated when a model is not selected.

Terrain selection is a separate capability. `SurfaceProducts` selects the storage-filled DEM only when storage preparation is configured, the descriptor declares `network_holds_storage`, and its optional `network_storage_moved_by` field is not set to a nonempty value. The two loose adapters declare network-held storage even though their surface solver does not accept a network. For `hecras2dpipe`, a nonempty `hecras_pipe_surface_storage_node_area_m2` selects the DEM without storage fill.

The five loose SWMM flooding files are shared scenario paths, not adapter declarations. The scenario core adds them when an enabled adapter declares the `flooding` source; duplicate or unknown path fields are declaration errors.

The **tree family** is the top-level output branch, not the adapter key. The three original branches stay pinned to `/triton_only`, `/tritonswmm`, and `/swmm_only`; an unpinned key defaults to its own family unless it declares another. `tritonloose` declares `/triton_loose`. Descriptors can also name the groups that report renderers read. **Persisted run names** instead use the key: for example `run_{key}_evt-{event_id}` and `_status/c_run_{key}_evt-{event_id}_complete.flag`. The registry's name templates validate event/member fragments and preserve existing spellings.

## How the run set becomes workflow work

`analysis.adapter_keys` is a set expressed as a list. `run_plan()` validates membership in the registry, orders built-ins by registry table order rather than YAML order, and takes the adapter-major product with event IDs derived from the analysis's weather table. A pending or done removal record excludes an event from active work, but the plan retains the all-event IDs for reporting and for the completion-flag check before reprocessing with raw clearing.

With `hecras_solve_requires_launch_manifest` enabled, the plan includes only non-removed events named in `launch_release.json`. Events omitted by the release are held across all adapters in that analysis; the all-event list still includes them.

A sensitivity member with a persisted class table restricts its adapter keys to the pairs for which that member is the class head. Child runners read the same table from the primary's directory; other members of that class are not duplicate launches for the adapter. Workflow generation takes active and report event lists from this plan; worker handoff tokens and reprocessing also consume plan-derived names or keys.

For a regular launch, the adapter-list check reports a change before submission and records the new list in `_status/_adapter_list.json`; an identical list does not rewrite the file. Dropping a key stops planning runs for it without deleting its existing model outputs.

## One-way runoff and shared provisioning

`tritonloose` runs standalone EPA SWMM during preparation, groups non-outfall flooding by DEM cell, and passes the resulting hydrographs to the TRITON-only binary. There is no flow back into SWMM during the surface run. In contrast, `tritonswmm` gives the coupled solver both the network and the surface products. The loose adapter reads only surface products at the solver boundary; its flooding source is independent of `toggle_use_swmm_for_hydrology`.

When `tritonloose` and `hecras2dloose` are both selected, preparation runs the shared SWMM flooding source once and both solvers consume its hydrographs.

For each enabled surface adapter, the selector looks up the analysis's `runoff_source` in the descriptor's map, then runs each distinct implementation once in registry order. Network-only adapters do not contribute a source. A missing mapping or an unknown implementation raises `ProcessingError`. `swmm_hydrographs` is the default; `rain_on_grid` supplies gross rainfall by zone only where the adapter declares support.

The loose adapter shares the TRITON-only compile flag and build state. When native setup successfully builds a solver, it removes further build requests for adapters with the same compilation-success field; their provision acts then check that build instead of rebuilding it.

HEC-RAS shared build identity is independent of registry membership and the analysis run set. It incorporates the inflow source, mesh and prepared grid, solver release, roughness, preparation script, and the terrain values after applying any footprint treatment. The pipe build also keys on translation inputs, including the SWMM model and supplemental tables. A terrain change on the same grid can therefore require a new shared build without changing the adapter key.

## License checks

Registration and `is_registered()` establish identity, not license clearance. Resolving an adapter with `get()` (also used by `descriptor()`) refuses a missing declaration or unresolved terms. Preflight and the analysis run derive routes from the adapter's configured stages. Each declared program must permit at least one of those routes and satisfy any required terms-version acceptance in `system.solver_license_acceptance`. A configured stage image selects the container route; a configured engine directory selects the user-supplied-binary route. Without a stage entry, the cluster container setting decides between container image and source build. `tritonloose` declares both TRITON and SWMM even though its solver descriptor is not coupled.

## Six acts and their callers

| Act | Current boundary |
| --- | --- |
| `declare` | The registry calls it at registration and retains the descriptor. It must not load a solver or read files. |
| `provision` | Native setup invokes the selected adapters to build or check builds according to the system's requested-build policy. The native simulation runner checks the selected adapter; container runs skip that host build check. |
| `build_inputs` | Scenario preparation dispatches built-ins before or after runoff according to whether they need surface products. For compatibility it can still write the coupled CFG for a surface-only run without thereby planning a coupled run. |
| `compose_launch` | Returns a non-empty ordered tuple of named stages with executable, arguments, environment, and optional resume or image information. The adapter does not start a process; the core assembles the selected stage's wrapper and launches it. |
| `judge_completion` | Reads solver files for one stage; an exit code alone is not a verdict. `model_run_completed()` requires `COMPLETE` for every stage without composing the chain. |
| `consolidate` | After checking model completion, the production runner calls this act for HEC-RAS: the adapter writes native-mesh outputs and, for the pipe key, node/link summaries. The TRITON/SWMM branch still calls `write_summary_outputs()` directly with a model key and scope. Analysis assembly is separate: it discovers native-mesh groups from planned adapter descriptors. |

An adapter can supply `input_stamp(scenario)` as an optional read, not a seventh act. Scenario preparation reads it before invoking the builder and saves it after success. On reuse, a changed recorded stamp rebuilds and invalidates only that adapter's event inputs and completion records; unstamped adapters and legacy unstamped logs keep their prior behavior. See [durable state](durable-state.md).

The shared loop starts at the first incomplete stage on a normal restart (stage zero on a forced run), waits for each launched stage, and does not start later stages after a non-`COMPLETE` verdict. The TRITON and standalone SWMM adapters use one `solve` stage; all three HEC-RAS adapters use an ordered `prepare` → `solve` chain. See [HEC-RAS adapters](../integrations/hec-ras-adapters.md) for route and stage details.

For HEC-RAS with launch manifests required, a normal launch refuses to regenerate incomplete stage-0 inputs. The native solve stage runs `sha256sum -c launch_manifest.sha256` in the event directory and exits before starting `RasUnsteady` if the check fails. Release controls which events are planned; the per-event manifest controls whether that solve can start. The pipe adapter's Wine route rejects both manifest-required solves and the explicit preparation-only operation.

This is a dispatch seam, not a guarantee that an arbitrary external solver has end-to-end support. Scenario preparation enumerates built-ins, path declarations use the existing `ScenarioPaths` schema, and the production tree assembler still has a mode map. The tracked conformance test exercises all six acts with a solver-free double, including explicit process launch after composition and checking that the written summary matches the run output. The declaration-residue test checks selected core files for model-name branches and tables and verifies that planted examples are detected. These tests were inspected in Git, not executed.

See [ownership](ownership.md), [ensemble lifecycle](../workflows/ensemble-lifecycle.md), [solver builds and containers](../integrations/solver-builds-and-containers.md), [layout migrations](../operations/layout-migrations.md), and [sensitivity experiments](../workflows/sensitivity-and-synthetic-experiments.md).
