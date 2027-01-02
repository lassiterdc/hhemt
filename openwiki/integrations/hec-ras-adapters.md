---
type: integration
title: HEC-RAS preparation, coupling, and results
description: Compares the three opt-in HEC-RAS adapters and traces system geometry, event preparation, solve completion, and supported outputs.
tags: [hec-ras, swmm, coupling, solvers, outputs]
verified:
  - by: openwiki/0.9.0
    at: 2027-01-02T05:35:57.396Z
sources:
  - id: openwiki-source-8047fbcee71830876d19eaad
    resource: repo://src/hhemt/adapters/_hecras_family.py
  - id: openwiki-source-b1ae0087c7e56f2b038e52f9
    resource: repo://src/hhemt/adapters/_hecras_pipe.py
  - id: openwiki-source-b030a5bb579a6c43eb1465bc
    resource: repo://src/hhemt/adapters/_hecras_project.py
  - id: openwiki-source-8557e34153fa65d55b8cec83
    resource: repo://src/hhemt/adapters/_hecras_solve.py
  - id: openwiki-source-b77bcfe884336548810be645
    resource: repo://src/hhemt/adapters/hecras_prepare.py.in
  - id: openwiki-source-f425baa24a8f3742358b8875
    resource: repo://src/hhemt/adapters/hecras2d.py
  - id: openwiki-source-9476ec8f72911d35c1c996fe
    resource: repo://src/hhemt/adapters/hecras2dloose.py
  - id: openwiki-source-27aa71ade9d5e148a1f5cfc6
    resource: repo://src/hhemt/adapters/hecras2dpipe.py
  - id: openwiki-source-6d908241e06edc8c89a26aeb
    resource: repo://src/hhemt/adapters/registry.py
  - id: openwiki-source-21b9d8cf4c93042742d6c138
    resource: repo://src/hhemt/analysis.py
  - id: openwiki-source-d09e93f9eb5acb46f8a03c17
    resource: repo://src/hhemt/experiment_definition.py
  - id: openwiki-source-307087f14bd0c7a3cde6ea8d
    resource: repo://src/hhemt/processing_analysis.py
  - id: openwiki-source-7fd07cc22d36c0fc9ee2b50c
    resource: repo://src/hhemt/run_plan.py
  - id: openwiki-source-27172e4c40cd8a4fbc8244a4
    resource: repo://src/hhemt/surface/locator.py
  - id: openwiki-source-5fee4361564019699ffd6a76
    resource: repo://src/hhemt/validation.py
generated: { by: "omp", at: "2027-01-02T05:35:57.396Z" }
---

# HEC-RAS preparation, coupling, and results

## Choose the inflow and coupling model

All three HEC-RAS 7.0.2 keys are opt-in via `adapter_keys`.

| Key | Network and runoff | Return flow | Processed coverage |
| --- | --- | --- | --- |
| `hecras2d` | SWMM hydrology hydrographs enter the 2D surface at subcatchment outlet cells. | No hydraulic network to receive return flow. | Native mesh per scenario and in the analysis tree. |
| `hecras2dloose` | Stock SWMM routes the network with ponding off; non-outfall node flooding enters the 2D surface in the cell holding the node. One loose SWMM run per event can also feed `tritonloose`. | No flow returns to SWMM. | Native mesh per scenario and in the analysis tree. |
| `hecras2dpipe` | The SWMM network description is translated into HEC-RAS pipes. Runoff hydrographs enter at pipe nodes, not 2D inflow lines. | HEC-RAS solves the coupled surface and pipe network; there is no return handoff to a separate SWMM hydraulic solve. | Native mesh plus separate pipe node and link summaries. |

The current descriptors accept `grid_matched` and `variable` meshes, water-level or normal-slope external boundaries, and no open edge. The adapters do not accept rain-on-grid or a supplied initial-water raster. Although the descriptor declares open-water seeding, the event writer refuses it because the Initial Conditions Point text is not implemented. For mesh support, use the current descriptor and writer rather than the older grid-matched-only compile guide. See [configuration and validation](../concepts/configuration-and-validation.md).

## Build once, prepare each event

Use `--build-hecras2d`, `--build-hecras2dloose`, or `--build-hecras2dpipe` with setup. This is a terrain and geometry build, not compilation of the solver. Normal provisioning checks the build and names the corresponding flag if it is missing. Configure `solver_images.<key>.prepare` with the Wine preparation image and `solver_images.<key>.solve` with a native solve image or engine directory. The preparation stage does not take an engine directory.

The build lives under `<system_directory>/hecras/<stamp>`. Its key includes the prepared grid, HEC-RAS version, mesh mode, inflow source, effective Manning roughness, shipped preparation script digest, and the shape and values of the terrain the adapter actually reads. Variable meshes add layer digests, spacings and the point-placement version; pipe builds add SWMM and supplied CSV digests, the translator digest, node area and location tables, and configured burial and pond-transfer controls. The shared stage pads the selected DEM by two cells and preprocesses terrain and geometry. Reuse requires a nonempty `shared_result.json` step list with every step successful and the geometry HDF present.

The terrain starts from the regular prepared DEM or, when the network holds storage and storage preparation is configured, the filled DEM. A nonempty pipe pond-transfer map selects the regular DEM. The adapter applies the analysis's footprint treatment before hashing and building the terrain. Pipe node elevation and burial checks, mesh consolidation, and the comparison `terrain.json` use that same terrain selection. For treated terrain, the comparison record points to a value-named raster under `adapter_inputs/<key>/`.

In `grid_matched` mode, hhemt writes a computation point at every prepared-DEM cell centre. In `variable` mode, it writes a nominal lattice with finer points in refinement polygons and rows along breaklines, culling nearby points at transitions. Both write the points directly into geometry text rather than invoking the HEC-RAS mesher under Wine.

With constant Manning roughness off, `hecras_mannings: raster_mean` uses one wet-domain mean, while `land_cover_raster` classes the aligned roughness raster and uses that mean as the base value for unclassed cells. The land-cover route keys the build on the raster digest and class spacing. Before completing geometry, preparation writes and reads back four fixed-length `/Geometry` attributes because the Wine association command did not persist them. Both shared and event preparation compare actual per-cell Manning values in the HDF with the class sampled at each real cell centre (or the base value); mismatch fails the step before solve.

Each event copies the shared build and writes its own plan, unsteady text and preparation parameters. Its input stamp hashes the shared build ID, rendered inputs, hydrograph file digests, script digest, and stage parameters. Preparation stages a node-local Wine prefix and creates native solver inputs; the standard solve calls Linux `RasUnsteady` outside Wine. Preparation requires successful recorded steps and solver input files; solve requires its finish marker and a plan HDF with a `Results` group. If native solve leaves results without the finish marker, preparation is marked incomplete so the next launch regenerates the plan HDF. See [solver builds and containers](solver-builds-and-containers.md).

Set `hecras_equation_set` explicitly for every HEC-RAS analysis, and `hecras_pipe_equation_set` for the pipe adapter. Preflight refuses an unset choice or one without measured text. After preprocessing, the event stage reads `2D Equation Set` and, for pipes, `PS Equation Set` from `Plan Data/Plan Parameters` in the compiled `.tmp.hdf`. Missing attributes or text that differs from the configured expectations fail preparation rather than trusting the plan text alone.

The shipped pipe route is `native`, based on the Davis pipe example. The alternate `wine` route uses Ras.exe full compute and writes `.p01.hdf` instead of `tmp.hdf`; `none` refuses the solve stage. Davis has no pipe-node boundary. Separate Wine preprocessing accepted the generated pipe-node record, which is evidence for that text format, not a numerical verdict. See [solver verification](../concepts/solver-verification.md).

`run-experiment --prepare-launch-inputs` runs only stage 0 for non-removed scenarios and writes `launch_inputs_prepared.json` with per-scenario verdicts and file digests, without declaring a simulation complete. For a multi-adapter analysis, name one listed adapter with `--prepare-launch-inputs-model`. This record is not a launch release or a per-event manifest. With `hecras_solve_requires_launch_manifest` enabled, normal planning includes only scenarios released in `launch_release.json`; the launch refuses incomplete preparation rather than rebuilding it, and native solve refuses missing or mismatched `launch_manifest.sha256` before starting `RasUnsteady`. The pipe Wine solve route refuses both preparation-only and manifest-gated operation.

## Pipe network preparation

Supply the SWMM description and `supplementary_inputs.hecras2dpipe.pipe_network` CSVs for junctions, outfalls, conduits and normal-depth outfalls. Top- and side-inlet kinds may be absent or empty. The translator reports unsupported SWMM objects and invalid supplementary values rather than silently dropping them. Once geometry text exists, the adapter samples the prepared DEM at network nodes and writes the translated network into the geometry HDF before the preparation image preprocesses it. A node without finite terrain is refused.

`hecras_pipe_node_location_override_m` moves named nodes in the system CRS when writing the shared geometry; the event runoff mapping still uses their translated, unshifted coordinates. Unknown override names are refused in both paths. Set `hecras_pipe_top_inlet_burial_limit_m` to refuse top inlets deeper than the limit below the DEM sampled at the final geometry coordinates; side inlets are not checked. `hecras_pipe_top_inlet_burial_exempt_nodes` skips named nodes, logs their elevations, and rejects unknown names when the check runs.

The translator maps barrels to parallel conduits, supported orifices to equivalent short conduits, and depth-varying storage to volume-equivalent base area. To limit instability, it lowers the larger end of non-outfall pairs with base-area ratios above 1000 toward a ratio of 90, reducing storage. It then applies named `hecras_pipe_node_min_area_m2` floors and rejects unknown names. These adjustments change the translated hydraulics, not just the solver settings.

Use `hecras_pipe_surface_storage_node_area_m2` to keep a named SWMM pond on the 2D surface. The translator retains the node and its pipe connections but replaces its storage area with the supplied small junction area before the usual area adjustments. The map must name `[STORAGE]` nodes with top-inlet rows. After preprocessing, the adapter reads the opening's compiled 2D cell and refuses a surcharge-only opening, a crest below the invert or more than 0.05 m above the cell minimum, or a cell that does not overlap the connected ground that fills to the pond's full level near its published point. `pipe_surface_storage.json` records the cell, crest, cell minimum and full level, the terrain volume between crest and full level, and the original SWMM volume. These volumes are reported, not required to match.

If more than one conduit enters an outfall, the translator routes those conduits through a new confluence junction and adds one stub to the outfall. This keeps the outfall boundary at the original node while avoiding multiple conduits directly attached there.

The adapter then reads the node types HEC-RAS actually assigned. An outfall may be `External`; `Culvert Opening` is allowed only for normal depth because it cannot carry a stage boundary. Inlet and runoff nodes must be `Junction`, `Start` or `Closed`; translated storage must be a `Junction`. Failure records the refusal beside the build and marks its completion record failed, blocking event preparation. Success records the assigned types in `pipe_node_types.json`.

Event preparation uses the recorded types when writing pipe boundaries. It maps hydrology columns from DEM-cell centres to runoff-receiving nodes and refuses a column with no receiving node. If several nodes share a cell, they split the cell's summed discharge equally: the volume is preserved, not each node's own runoff. An empty locations file leaves zeros at every receiving node. See [scenario inputs and SWMM](scenario-inputs-and-swmm.md).

An outlet mapped by `water_level_boundary_outfall_variables` or named in an external `water_level` record gets stage from that record, interpolated onto the event hydrograph clock. A mapped outlet without a usable record, with non-finite stages, or with insufficient time coverage is refused by name, not clamped or silently replaced. An unmapped outlet keeps its translated template boundary.

## Result and log ownership

All three adapters write `processed/<key>_mesh_summary.zarr` from the solved plan HDF. The analysis tree stores peaks at `<key>/mesh/summary`, not on a gridded `surface` branch. The pipe adapter also writes `HECRAS2DPIPE_SWMM_node_summary` and `HECRAS2DPIPE_SWMM_link_summary` scenario stores and records successful writes in the model log. Analysis consolidation owns the corresponding `hecras2dpipe/swmm_node/summary` and `hecras2dpipe/swmm_link/summary` groups and their verified clearing records. It does not publish pipe time series. See [output data model](../concepts/output-data-model.md) and [solver adapter ownership](../architecture/solver-adapters.md).
