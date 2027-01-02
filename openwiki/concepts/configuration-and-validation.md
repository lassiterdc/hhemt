---
type: concept
title: Configuration loading and preflight validation
description: Explains configuration ownership, strict input-path loading, conditional requirements, aggregated diagnostics, and launch-time guards.
tags: [configuration, validation, preflight]
verified:
  - by: openwiki/0.9.0
    at: 2027-01-02T05:35:57.396Z
sources:
  - id: openwiki-source-7c7ce9fe78fdbc933b114210
    resource: repo://hooks/config_reference.py
  - id: openwiki-source-8047fbcee71830876d19eaad
    resource: repo://src/hhemt/adapters/_hecras_family.py
  - id: openwiki-source-b1ae0087c7e56f2b038e52f9
    resource: repo://src/hhemt/adapters/_hecras_pipe.py
  - id: openwiki-source-a6e64a9e870fd90853fbe3e5
    resource: repo://src/hhemt/adapters/_triton_family.py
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
  - id: openwiki-source-b9d0ed732962cf4f4ec1584c
    resource: repo://src/hhemt/analysis_validation.py
  - id: openwiki-source-21b9d8cf4c93042742d6c138
    resource: repo://src/hhemt/analysis.py
  - id: openwiki-source-15bc8d0cbe6b4bd1d7c8f314
    resource: repo://src/hhemt/cli.py
  - id: openwiki-source-84f2133a4654ea7ea78b4b50
    resource: repo://src/hhemt/config/analysis.py
  - id: openwiki-source-a2676b551372a0e1c0280717
    resource: repo://src/hhemt/config/base.py
  - id: openwiki-source-8c5027a2ab5d04823b61b767
    resource: repo://src/hhemt/config/hpc_system.py
  - id: openwiki-source-f8786678943e3866638cadbf
    resource: repo://src/hhemt/config/loaders.py
  - id: openwiki-source-0939f8f536ea2d1f3219be0f
    resource: repo://src/hhemt/config/report.py
  - id: openwiki-source-88825e64a5247cf5e2aa69d7
    resource: repo://src/hhemt/config/system.py
  - id: openwiki-source-307087f14bd0c7a3cde6ea8d
    resource: repo://src/hhemt/processing_analysis.py
  - id: openwiki-source-76507eb2d2ecd573f79f8fd2
    resource: repo://src/hhemt/run_simulation.py
  - id: openwiki-source-b05c0506a3c39062473ff2fb
    resource: repo://src/hhemt/supplementary_inputs.py
  - id: openwiki-source-b51a8bc30a6bc6410c75a4e0
    resource: repo://src/hhemt/surface/config.py
  - id: openwiki-source-37cdeaa6af1f79bff4553809
    resource: repo://src/hhemt/surface/footprints.py
  - id: openwiki-source-456ef1d1785196c694800cc0
    resource: repo://src/hhemt/swmm_utils.py
  - id: openwiki-source-26a764e36745544ab264a8b2
    resource: repo://src/hhemt/triton_cfg.py
  - id: openwiki-source-5fee4361564019699ffd6a76
    resource: repo://src/hhemt/validation.py
  - id: openwiki-source-b0702e80b7bd8c48e4c854da
    resource: repo://src/hhemt/version_migration/versions/V0035__analysis_adapter_list.py
  - id: openwiki-source-704d4ea412eaff2fb1236809
    resource: repo://src/hhemt/workflow.py
generated: { by: "omp", at: "2027-01-02T05:35:57.396Z" }
---

# Configuration loading and preflight validation

## Ownership and precedence

- **System config:** study-area inputs, terrain and hydrology settings, and software locations owned by `TRITONSWMM_system`. Its hydrology-only SWMM switch controls rainfall–runoff preparation, not the set of simulation models.
- **Analysis config:** required `adapter_keys`, selected weather/events, run resources and method, retention, sensitivity, toolkit identity, and rendering settings.
- **HPC system config:** reusable cluster partition capabilities, GPU backend information, modules, and executor-profile extras. Its models use plain Pydantic `BaseModel`, not the local-input-path base class: remote cluster descriptions are not local file-existence assertions.
- **Report config:** a required inline `report:` block in the analysis YAML. An explicit `analysis.run(report_config=...)` path overrides that block.

Use the generated configuration reference in `docs/reference/config-schema.md` through the documentation build rather than maintaining a second field inventory. `hooks/config_reference.py` derives field records and conditional requiredness from live model metadata.

## Load-time contract

The common loader reads YAML with `safe_load`, rejects an empty/top-level-null document, and invokes `model_validate` with a document-level existence context. Pydantic schema failures become `ConfigurationError` with the originating YAML path. Missing files remain `FileNotFoundError`; empty documents remain `ValueError`.

For models inheriting `cfgBaseModel`, extra fields are forbidden. Conditional `required_when` declarations are enforced before field conversion; omitted trigger fields use their declared defaults, so omission cannot evade a conditional requirement.

`adapter_keys` must be nonempty and contain distinct keys matching `^[a-z][a-z0-9]*$`. The loader checks list shape and key syntax; preflight checks registry membership. The old system `toggle_*_model` fields are gone; layout migration V0035 transfers their selection into each analysis. YAML list order does not control run order. The four keys beyond the original three (`tritonloose` and the three HEC-RAS keys) are opt-in; the internal three-key fallback does not make the YAML field optional. See [solver adapters](../architecture/solver-adapters.md).

Existence modes describe the current read, not a promise of later validation:

| Mode | Meaning |
| --- | --- |
| `runnable` (default) | Declared input paths must exist now. |
| `template` | Placeholder path strings are not yet runnable paths. |
| `metadata` | Read final metadata without asserting local input availability. |

The wildcard path validator runs **after** Pydantic conversion, so YAML strings typed as `Path` receive the check. It expands `~` and skips toolkit-owned output fields; output/build directories need not already exist. Lists of paths are outside this scalar validator and need their owning field's validation. These functions do not rebase relative paths against the YAML file's directory: the path is checked as supplied after user expansion. Template mode is not an environment-variable substitution mechanism.

The required system `surface_preparation` stanza lists uniquely named sources and declares missing-value and outside-watershed policies. Each source or footprint reference names exactly one local `path` or retrieval `descriptor`. Local terrain sources must supply horizontal and vertical EPSG codes; a descriptor can fill omitted references. In runnable mode a dedicated nested validator checks local source and footprint paths without trying to fetch descriptor inputs.

`assert_both_configs_load()` attempts both system and analysis loaders and collects their `ConfigurationError`s into one diagnostic. It deliberately does not aggregate missing-file or empty-document errors into schema errors.

## Preflight is a second layer

`preflight_validate()` returns a combined `ValidationResult` rather than stopping at the first issue. It merges system, analysis, and data-consistency checks, then checks sensitivity definitions/member configs, selected forcing extents and event windows, partition caps, report runtime dependencies, container configuration, retention settings, and model/boundary compatibility. Some checks warn rather than refuse; for example setup memory sizing is advisory, whereas an unavailable Plotly static-export backend is an error.

Preflight rejects unregistered adapters and reports the system fields needed when a selected adapter lacks a declared scenario input. The capability probe uses `SWMM_model` for the drainage network; for surface products it checks `watershed_gis_polygon` and any local source files in `surface_preparation`. Descriptor sources contribute no file to that probe. Preflight also rejects a sensitivity row that changes the primary adapter list and checks the SWMM role sections declared by enabled adapters.

### Runoff and supplementary inputs

- `runoff_source` defaults to `swmm_hydrographs`. `rain_on_grid` needs support from every enabled adapter, a subcatchment-to-gauge mapping, and an explicit outside-subcatchment rain rate. Preflight also refuses coupled roles that still load `SUBCATCHMENTS`, which would add runoff on top of the direct rainfall, and requires a confirmed full commit SHA for supporting TRITON-family adapters. The allowlist contains `deefa6e6fcb26184a60eb8242dc82dcc3cab9618`.
- Supplementary CSVs are configured under `system.supplementary_inputs[adapter_key][input_name][element_kind]`. A SWMM-keyed CSV starts with element names from the declared section; an unkeyed CSV normally needs a data row. A kind marked `may_be_empty` can omit its entry or supply an existing CSV with no data rows. A supplied path must still exist, and a populated CSV still undergoes the usual column, row, and required-value checks. For `hecras2dpipe`, this exception covers `top_inlet` and `side_inlet`, not the keyed `junction_node`, `outfall_node`, or `conduit` CSVs.

### Surface and prebuilt input checks

- Before retrieval, preflight can resolve descriptor metadata, check vertical transform availability and adapter mask support, and enforce the fetch-area contract. A descriptor-backed source or footprint requires `fetch_buffer_m` when any target grid anchor is unset; otherwise preflight rejects that field.
- Preflight only opens source rasters for the finest-source resampling check and missing-cell audit when every source is a local file. The finest source must omit `resampling`; the others must specify it. At run entry, hhemt checks solver licenses, fetches descriptor inputs, then fetches the PROJ grids needed for their resolved vertical references before writing the workflow.
- `footprint_treatment` is required exactly when the system names a footprint source. A surface adapter must support the chosen treatment or have a prebuilt entry covering surface products. Preflight checks each `prebuilt_model_directories` entry for a registered adapter that declares prebuilt contents, an existing path, and a nonempty dataset-license list.
- `initial_condition` is optional and solver-neutral: `seed_from_open_water` takes the event's initial boundary water level; `supplied_raster` supplies depth or elevation converted to depth against the solver DEM. An unset stanza starts dry; a resume checkpoint overrides it. If set, preflight names each adapter that cannot read it and rejects seeding polygons that overlap or do not name a configured water-level outfall.
- Initial discharge rasters are checked separately against each adapter's discharge capability. HEC-RAS declares only `seed_from_open_water`, not a supplied raster, but its event writer also refuses seeding: the Initial Conditions Point representation is not implemented there. Passing the descriptor check does not make that branch runnable.

### Mesh and boundary capabilities

- HEC-RAS adapters accept both `system.hecras_mesh` modes and have no default. `grid_matched` places one cell per DEM cell and rejects variable-mesh inputs. `variable` requires `nominal_cell_size_m` and can add breaklines and refinement polygons with their own spacing. Preflight checks the selected mode against each adapter's declaration.
- Every enabled HEC-RAS adapter requires an explicit `analysis.hecras_equation_set`: `diffusion_wave`, `swe_elm` (Eulerian-Lagrangian shallow water), or `swe_em` (Eulerian shallow water). Only `hecras2dpipe` also reads `analysis.hecras_pipe_equation_set`, which defaults to `diffusion_wave` and also accepts `shallow_water`. Preflight checks the selections; preparation checks what the compiled plan actually records.
- With external boundaries enabled, `external_boundary_type_attribute` names the GIS column holding each record's explicit kind: `water_level`, `free_outflow`, `normal_slope`, or `froude_number`. Preflight checks the records against each selected adapter; HEC-RAS translates only `water_level` and `normal_slope`.
- `open_boundaries_by_adapter` overrides `open_boundaries` for the named registered adapter only. Preflight rejects an effective value of `1` for adapters that cannot give an open edge; for a mixed ensemble, override those adapters to `0` without closing the edge for the others. See [HEC-RAS adapters](../integrations/hec-ras-adapters.md).
- With nonconstant roughness, `system.hecras_mannings: refuse` (the default) fails preflight for HEC-RAS. `raster_mean` reduces the prepared raster to one value; `land_cover_raster` preserves spatial variation as roughness classes and uses the mean as the base value where no valid roughness is available.
- `system.hecras_pipe_node_min_area_m2` sets positive, finite base-area floors by translated node name. The pipe translator applies these floors after the base-area ratio cap and refuses unknown names. The table contributes to the shared-build stamp, so changing a floor selects a new shared geometry build.
- `system.hecras_pipe_node_location_override_m` takes finite `[x, y]` pairs in the system CRS. Translation refuses unknown names; only HEC-RAS geometry moves. The shared build samples the prepared DEM at the moved node and refuses locations without a terrain value.
- `system.hecras_pipe_top_inlet_burial_limit_m` is an optional positive depth. The shared build checks top inlets against terrain at their final locations, not side inlets. `hecras_pipe_top_inlet_burial_exempt_nodes` requires a limit and unique names; the build refuses unknown names and logs known exemptions while still checking other nodes. The location table, configured limit, and nonempty exemption list enter the shared-build stamp.
- `system.hecras_pipe_surface_storage_node_area_m2` maps each pond kept on the surface to a positive, finite replacement pipe-node area. A nonempty map selects terrain without storage fill. Preflight requires every named fill polygon's node to be in the map and every mapped node to have a top-inlet row. Translation also requires a SWMM `[STORAGE]` node. After geometry preprocessing, the build checks that the opening is two-way, the crest is neither below the invert nor more than 0.05 m above the connected cell's lowest ground, and that cell intersects the pond. The nonempty map changes the shared-build stamp.

Surface checks concern terrain and solver inputs, not report suitability. Preflight checks renderer dependencies when given a report config; the analysis run separately validates each selected reporting set against the analysis shape and required sensitivity axes before composing the sets.

### SWMM thread counts

`swmm_threads` controls coupled SWMM; `swmm_standalone_threads` is the standalone override. An unset standalone count inherits the run mode's OpenMP count. Explicit counts above one must fit the available OpenMP count and, when the base SWMM model is available, require at least four links per thread.

### Coupling captures and experiment switches

Preflight rejects enabled coupling-only settings unless `adapter_keys` includes `tritonswmm`. Link selectors must be `ALL` or name an existing file; a node-trace selector must name an existing file. Exchange-hold capture additionally requires interval `1` and lag `0`.

The coupled surcharge method uses an explicit `EXTRAN` or `SLOT` first, then the SWMM model's setting. With neither, interval `1` selects `SLOT` and higher intervals select `EXTRAN`. Both `swmm_node_volume_exact` and `swmm_slot_full_area_flow` require `SLOT`; the exact node update also conflicts with `swmm_stock_ponding`, `swmm_test_ponded_state_consistent`, and `swmm_test_store_drop_booked`.

Preflight and the coupled model writer reject `SLOT` above interval `1`, including when only the model file selects it. Setting `swmm_allow_ungraded_coupling_interval: true` makes that preflight refusal a warning and lets the writer proceed; it does not waive other checks. Consolidated results carry `coupling_interval_status: ungraded coupling interval`.

Capture settings request diagnostic files without changing hydraulic state. In contrast, `swmm_test_*` switches deliberately change node-depth or storage behavior; compare them as separate experiment arms, not as more verbose baseline runs. The coupled configuration omits these settings at their defaults. Passing preflight does not prove that the pinned solver recognizes a capture or switch; see [coupling diagnostics](coupling-diagnostics.md).

`analysis.swmm_flood_head_cap` accepts `0` (off) or `1` (limit head by the surface depth and return spill to the surface cell). Preflight rejects the cap with stock ponding, surface flood booking, either ponded-state consistency or storage-drop booking switch, or nonzero coupling lag. The repair experiments are also hydraulic changes: `swmm_test_crown_area_off` removes crown-area blending, and `test_print_step_shared` changes adaptive steps near output times and is refused with fixed stepping.

### HEC-RAS solve resources

An explicit `analysis.hecras_threads` sets the HEC-RAS solver's OpenMP and MKL thread counts and makes the workflow request one CPU-only task with that many CPUs. Unset, the solver uses `n_omp_threads` or one, and the workflow retains the run-mode request. This controls resources, not which mesh, boundary, or input types an adapter accepts.

The HEC-RAS `solver_images` prepare entry supplies the Wine image for both shared geometry and per-event preparation. The solve entry is separate: the native route uses its image or a configured engine directory, whereas the pipe Wine route requires an image for its compute stage.

### Per-scenario consolidation resources

The `consolidate_scenario` SLURM rule reads the analysis's scenario-consolidation memory and runtime settings and requests four CPUs when writing event regions into the shared time-series store. With time-series consolidation off, it requests one CPU, 2048 MB, and 10 minutes instead. These settings do not size the separate analysis-level `consolidate` rule.

### Post-run setup certification

The setup check always validates the processed DEM, but only opens and compares Manning's raster when an enabled TRITON-family model reads nonconstant roughness; otherwise its summary discloses the skip. Native compilation checks apply to enabled models only; container runs instead rely on subsequent execution evidence.

The CLI run path schema-checks both files, constructs and links the objects, and calls `analysis.validate(build_sifs=...)` before dispatch. A normal workflow preview is:

```bash
hhemt run --system-config my_system.yaml --analysis-config my_analysis.yaml --dry-run
```

A dry run is not a solver correctness test, nor a blanket guarantee of no filesystem effects: object construction and workflow preparation have their own persistence contracts. See [ownership](../architecture/ownership.md) and [ensemble lifecycle](../workflows/ensemble-lifecycle.md).

## Launch-time guards and execution axes

Passing schema validation does not establish binary compatibility or cross-node visibility. Analysis construction independently enforces the configured toolkit SHA and clean running identity. Container-mode preflight resolves a container specification and image identity; native runs instead depend on host build state. See [solver builds and containers](../integrations/solver-builds-and-containers.md).

`analysis.require_launch_provenance` defaults to false and is independent of HEC-RAS capability and resource checks. Preflight requires `tritonswmm` in `adapter_keys` and a configured `system.TRITONSWMM_branch_key` when the option is on. At an actual coupled spawn the runtime gate resolves that pin and checks the native build receipt, or records the container image identity without comparing the host receipt. See [durable state](../architecture/durable-state.md).

For SLURM-locus submission, `assert_configs_visible_cross_node()` checks YAML locations and declared system/analysis paths against the resolved system temporary directory. It refuses node-local staging before compute is spent. `HHEMT_ALLOW_NODE_LOCAL_CONFIGS=1` bypasses that guard at the operator's risk; it does not make the filesystem shared. Explicit local execution avoids dispatching rules to other nodes. The guard is bounded to the roots it checks, not proof that every arbitrary mount is shared.

Cluster profile extras cannot override toolkit-emitted per-rule resources through `set-resources` or `default-resources`; the HPC model raises rather than allowing a profile to silently replace correctness-critical scheduling values. See [HPC execution](../operations/hpc-execution.md).

No configuration command, solver, scheduler query, or test suite was executed for this page.
