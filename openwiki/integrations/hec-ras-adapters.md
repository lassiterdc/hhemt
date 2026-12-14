---
type: integration
title: HEC-RAS preparation, coupling, and results
description: Compares the three opt-in HEC-RAS adapters and traces system geometry, event preparation, solve completion, and supported outputs.
tags: [hec-ras, swmm, coupling, solvers, outputs]
verified:
  - by: openwiki/0.9.0
    at: 2026-12-14T05:15:23.570Z
sources:
  - id: openwiki-source-89268c2c76dccde01e70ed85
    resource: repo://docs/how-to/compiling-the-solver.md
  - id: openwiki-source-8047fbcee71830876d19eaad
    resource: repo://src/hhemt/adapters/_hecras_family.py
  - id: openwiki-source-b1ae0087c7e56f2b038e52f9
    resource: repo://src/hhemt/adapters/_hecras_pipe.py
  - id: openwiki-source-f425baa24a8f3742358b8875
    resource: repo://src/hhemt/adapters/hecras2d.py
  - id: openwiki-source-27aa71ade9d5e148a1f5cfc6
    resource: repo://src/hhemt/adapters/hecras2dpipe.py
  - id: openwiki-source-6d908241e06edc8c89a26aeb
    resource: repo://src/hhemt/adapters/registry.py
  - id: openwiki-source-307087f14bd0c7a3cde6ea8d
    resource: repo://src/hhemt/processing_analysis.py
generated: { by: "omp", at: "2026-12-14T05:15:23.570Z" }
---

# HEC-RAS preparation, coupling, and results

## Choose the inflow and coupling model

All three HEC-RAS 7.0.2 keys are opt-in via `adapter_keys`.

| Key | Network and runoff | Return flow | Processed coverage |
| --- | --- | --- | --- |
| `hecras2d` | SWMM hydrology hydrographs enter the 2D surface at subcatchment outlet cells. | No hydraulic network to receive return flow. | Per-scenario native-mesh Zarr. |
| `hecras2dloose` | Stock SWMM routes the network with ponding off; node flooding enters the 2D surface in the cell holding the node. One loose SWMM run per event can also feed `tritonloose`. | No flow returns to SWMM. | Per-scenario native-mesh Zarr. |
| `hecras2dpipe` | The SWMM network description is translated into HEC-RAS pipes. Runoff hydrographs enter at pipe nodes, not 2D inflow lines. | HEC-RAS solves the coupled surface and pipe network; there is no return handoff to a separate SWMM hydraulic solve. | Per-scenario node/link summaries and corresponding analysis summary groups. |

The shared capability bounds are `grid_matched` mesh, water-level or normal-slope external boundaries, and no open edge. The adapters do not accept rain-on-grid or a supplied initial-water raster. Although the descriptor declares open-water seeding, the event writer refuses it because the Initial Conditions Point text is not implemented. See [configuration and validation](../concepts/configuration-and-validation.md).

## Build once, prepare each event

Use `--build-hecras2d`, `--build-hecras2dloose`, or `--build-hecras2dpipe` with setup. This is a terrain and geometry build, not compilation of the solver. Normal provisioning checks the build and names the corresponding flag if it is missing. Configure `solver_images.<key>.prepare` with the Wine preparation image and `solver_images.<key>.solve` with a native solve image or engine directory. The preparation stage does not take an engine directory.

The build lives under `<system_directory>/hecras/<stamp>`. The stamp includes mesh mode, prepared grid, HEC-RAS version and inflow source, so hydrology and flooding geometries are not interchangeable. The pipe adapter adds SHA-256 digests of the SWMM file and each supplied supplementary CSV. The shared stage pads the DEM by two cells around the grid, preprocesses terrain and geometry, and records completion in `shared_result.json`; both successful recorded steps and the geometry HDF are required.

Each event copies the shared build, writes its own unsteady inputs and plan, and runs `prepare` then `solve`. Preparation stages a node-local Wine prefix and creates native solver inputs; the standard solve calls Linux `RasUnsteady` outside Wine. Stage completion is not inferred from exit code alone: preparation requires successful recorded steps and solver input files; the solve requires its finish marker and a plan HDF with results. See [solver builds and containers](solver-builds-and-containers.md).

The shipped pipe route is `native`, based on the Davis pipe example. Code also distinguishes the alternate Wine full-compute route (`.p01.hdf` instead of `tmp.hdf`) from `none`, which refuses to resolve the solve stage. The Davis result does not verify the inferred pipe-node boundary record used in newly generated event text. See [solver verification](../concepts/solver-verification.md).

## Pipe network preparation

Supply the SWMM description and `supplementary_inputs.hecras2dpipe.pipe_network` CSVs for junctions, outfalls, conduits and normal-depth outfalls. Top- and side-inlet kinds may be absent or empty. The translator reports unsupported SWMM objects and invalid supplementary values rather than silently dropping them. Once geometry text exists, the adapter samples the prepared DEM at network nodes and writes the translated network into the geometry HDF before the preparation image preprocesses it. A node without finite terrain is refused.

The adapter then reads the node types HEC-RAS actually assigned. An outfall may be `External`; `Culvert Opening` is allowed only for normal depth because it cannot carry a stage boundary. Inlet and runoff nodes must be `Junction`, `Start` or `Closed`; translated storage must be a `Junction`. Failure records the refusal beside the build and marks its completion record failed, blocking event preparation. Success records the assigned types in `pipe_node_types.json`.

Event preparation uses those types when writing pipe boundaries. It maps hydrology columns from DEM-cell centers to runoff-receiving nodes. It refuses multiple receiving nodes in one cell (the cell's summed hydrograph cannot be split) or an input column with no receiving node. A dry event supplies zero hydrographs. See [scenario inputs and SWMM](scenario-inputs-and-swmm.md).

## Result and log ownership

Plain and loose 2D processing read the solved plan HDF into `processed/<key>_mesh_summary.zarr` on the native mesh; neither has a surface group in analysis consolidation. Pipe processing instead writes `HECRAS2DPIPE_SWMM_node_summary` and `HECRAS2DPIPE_SWMM_link_summary` scenario stores through the normal output writer and records successful writes in the pipe model log. Analysis consolidation owns the corresponding `hecras2dpipe/swmm_node/summary` and `hecras2dpipe/swmm_link/summary` groups and any verified clearing records; the pipe adapter does not publish a time-series branch. See [output data model](../concepts/output-data-model.md) and [solver adapter ownership](../architecture/solver-adapters.md).
