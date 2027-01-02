---
type: workflow
title: Sensitivity members and synthetic experiments
description: Trace sensitivity member identities and reusable system targets, primary aggregation, synthetic input generation, and descriptor-driven experiment execution.
tags: [sensitivity, synthetic-models, experiments]
verified:
  - by: openwiki/0.9.0
    at: 2027-01-02T05:35:57.396Z
sources:
  - id: openwiki-source-5875ee0e4ad357ecdc2127d4
    resource: repo://docs/how-to/model-selection-procedure.md
  - id: openwiki-source-dd57620d9cc3d063f1be32a1
    resource: repo://docs/how-to/running-an-experiment-definition.md
  - id: openwiki-source-ceb95076c798426aadbb39e4
    resource: repo://scripts/experiments/synth_compute_config.py
  - id: openwiki-source-f425baa24a8f3742358b8875
    resource: repo://src/hhemt/adapters/hecras2d.py
  - id: openwiki-source-9476ec8f72911d35c1c996fe
    resource: repo://src/hhemt/adapters/hecras2dloose.py
  - id: openwiki-source-8eb86505dd5d79a25ac5bae9
    resource: repo://src/hhemt/adapters/tritonloose.py
  - id: openwiki-source-21b9d8cf4c93042742d6c138
    resource: repo://src/hhemt/analysis.py
  - id: openwiki-source-503a9ab885e58522492ef290
    resource: repo://src/hhemt/bundle/_sheet.py
  - id: openwiki-source-84f2133a4654ea7ea78b4b50
    resource: repo://src/hhemt/config/analysis.py
  - id: openwiki-source-0939f8f536ea2d1f3219be0f
    resource: repo://src/hhemt/config/report.py
  - id: openwiki-source-88825e64a5247cf5e2aa69d7
    resource: repo://src/hhemt/config/system.py
  - id: openwiki-source-d09e93f9eb5acb46f8a03c17
    resource: repo://src/hhemt/experiment_definition.py
  - id: openwiki-source-c3394bd8f68a2ad12edd49b3
    resource: repo://src/hhemt/member_identity.py
  - id: openwiki-source-307087f14bd0c7a3cde6ea8d
    resource: repo://src/hhemt/processing_analysis.py
  - id: openwiki-source-639aaeeb8c5962c62c096fc9
    resource: repo://src/hhemt/report_renderers/_reporting_sets.py
  - id: openwiki-source-8a6a2682e3af41ba344a0e7a
    resource: repo://src/hhemt/report_renderers/model_selection.py
  - id: openwiki-source-7fd07cc22d36c0fc9ee2b50c
    resource: repo://src/hhemt/run_plan.py
  - id: openwiki-source-42f09cf054486a12425dd94b
    resource: repo://src/hhemt/runoff.py
  - id: openwiki-source-6f5ee698913e6f2bb99939d1
    resource: repo://src/hhemt/sensitivity_analysis.py
  - id: openwiki-source-bae0507f05524397f6961f98
    resource: repo://src/hhemt/sensitivity_classes.py
  - id: openwiki-source-64bdcc307bf1eb261abe492c
    resource: repo://src/hhemt/synthetic_experiment.py
  - id: openwiki-source-edd6ec14540e8b482b2323f8
    resource: repo://src/hhemt/synthetic_model/_build.py
  - id: openwiki-source-e026674a4e4c40d1fa882dd1
    resource: repo://src/hhemt/system.py
  - id: openwiki-source-b0507628fb9723a5ed011ffa
    resource: repo://src/hhemt/toolkit.py
  - id: openwiki-source-26a764e36745544ab264a8b2
    resource: repo://src/hhemt/triton_cfg.py
  - id: openwiki-source-5fee4361564019699ffd6a76
    resource: repo://src/hhemt/validation.py
  - id: openwiki-source-704d4ea412eaff2fb1236809
    resource: repo://src/hhemt/workflow.py
generated: { by: "omp", at: "2027-01-02T05:35:57.396Z" }
---

# Sensitivity members and synthetic experiments

## One experiment, many member analyses

`TRITONSWMM_sensitivity_analysis` owns the sensitivity table, member construction, primary workflow, and final cross-member consolidation. Each active member is a full analysis under `members/member_{member_id}`. Member configuration inherits the primary analysis, applies nonempty `analysis.*` and supported `hpc.*` cells, disables nested sensitivity analysis, and records the parent experiment configuration.

If the primary does not explicitly set `toggle_clear_scenario_timeseries_after_consolidation`, each member resolves the default against its own `toggle_consolidate_timeseries` after applying row overrides. An explicit primary value or a clearing override in the row is carried as written.

The input table requires unique wildcard-safe `member_id` values matching `^[A-Za-z0-9_.]+$`. Retired `sa_id` table headers are rejected with a rename instruction; unknown parameter columns are rejected rather than ignored. This differs from artifact readers: `member_identity.py` accepts legacy `sa_id` in already-written output artifacts while preferring canonical `member_id`. Do not use legacy output-reader support as permission to author an old-format sensitivity table.

CSV and first-sheet XLSX inputs share a Path-cell reader. Relative carried Path cells resolve against the analysis directory for ordinary sweeps and the bundle root for extracted bundles, independently of the working directory.

## System reuse and per-row hardware

A row can supply a separate `system_config_yaml`, use `system.*` overlays, or inherit the primary system. A row cannot combine the first two mechanisms. Reusable compile targets are keyed by DEM resolution, extra coupled compiler flags, solver checkout (URL, branch key and software directory), and the GPU hardware/backend derived from the row's partition. Distinct partitions can share a target if these inputs match. Sharing a compile target does not replace the member's own system configuration with the first row's.

`system.TRITONSWMM_extra_c_flags` is also compared conservatively in run equivalence: rows that differ in it do not share a class head for the same adapter. That is not a claim that every adapter uses those flags. Native coupled builds append them to `CMAKE_C_FLAGS` after `-fopenmp`; the TRITON-only build does not use them. Preflight rejects a nonempty value in container mode or when `tritonswmm` is not selected.

`surface_preparation` is a required system stanza. Setup reads it once per compile target, so preflight rejects rows sharing a target that disagree on it. Changing the stanza alone does not create a separate target. See [Surface preparation and retrieval](../integrations/surface-preparation-and-retrieval.md) for its inputs and policies.

`hpc.partition` and `hpc.setup_partition` alias analysis resource selectors. Each row's ensemble partition determines its GPU target. The main orchestrator owns generated target YAML refresh; runner reconstruction avoids purging that shared directory. Member YAML materialization similarly avoids repeated writes by reader subprocesses.

## Plan runs by adapter class

The primary evaluates active members against every selected adapter. Unsupported parallel forms are skipped, with a reason. For each adapter, the first active member in table order with a given effective-input signature is its class head. The signature uses validated configuration filtered by the adapter's input capabilities and digests of the SWMM role texts it reads. For example, `system.surface_preparation` and `analysis.footprint_treatment` contribute to the signature for surface adapters. Later members with the same signature share the head instead of rerunning its events. Class identity is separate from the compile-target grouping above.

Serial-only adapters are exempt from the parallel-form skip test: they are planned even for a row requesting MPI or hybrid execution. Role digests include effective SWMM threads for hydraulic and full roles. The adapter's selected runoff source determines any additional role: loose coupling uses the full SWMM role for flooding even when hydrology is disabled, the hydrology source adds its role only when that switch is on, and rain-on-grid adds no SWMM role.

Adapter selection and runoff selection are separate. Listing `tritonloose` and `hecras2dloose` with `runoff_source: swmm_hydrographs` selects two solver adapters but one shared SWMM flooding run per event when both are scheduled. This shares runoff inputs, not solver results or equivalence classes. `hecras2dloose` inherits HEC-RAS's serial-only launch capability; `tritonloose` declares parallel launch forms.

`analysis.swmm_substep` and `analysis.swmm_book_surface_flood` are coupling-class inputs: changing either can split a coupled adapter's class but does not split a surface-only adapter's class on its own. The coupled TRITON-SWMM config writes each option only when enabled.

The same coupling filter covers `swmm_stock_ponding`, `swmm_flood_head_cap`, the node-volume, exchange-hold, conduit-attribution and node-trace captures, the SWMM hypothesis-test switches, and `require_launch_provenance`. A diagnostics-only change can split class heads without changing the hydraulic equations. The coupled TRITON config omits these capture and test keys at defaults; a configured node trace is quoted, enabled boolean switches are written as `=1`, and the flood head cap is emitted only at `1`, not at its default `0`.

The coupling signature also compares the surcharge method, head tolerance, node-area mean, end-of-step exchange, exact node-volume update, slot flow area, ungraded-interval override, and conduit momentum capture. These fields can split coupled classes without splitting surface-only classes.

Classification is conservative: HEC-RAS mesh, roughness, pipe-node area floors and location overrides, top-inlet burial limits and exemptions, surface-storage node mapping, and both equation sets are compared for every surface-capable adapter. The surface DEM product also compares terrain preparation and footprint treatment. Launch settings such as HEC-RAS threads, the launch-manifest requirement, and setup or processing walltimes are compared for every adapter, even where they do not change solver inputs. Pair skipping is a separate check against the adapter's supported parallel forms.

The main orchestrator writes `sensitivity_classes.json` and prints head, shared, and skipped pairs before launch. Member run plans, including those built by runner subprocesses, read that table and plan events only for the member's head adapters. Inspect it before launching a sweep if a requested member/adapter pair must run independently.

The class filter answers which adapter a member owns; it does not release storms. When `hecras_solve_requires_launch_manifest` is enabled, the run plan also holds events absent from `launch_release.json` out of its scheduled entries.

When the master has removed a member directory after a verified copy, reconstruction carries forward that member's persisted pairs and the persisted pairs that share its heads. It refuses to proceed if a removed member has no stored pair for a selected adapter.

## Scheduling and aggregation

The primary submits a Snakemake workflow spanning members and final primary consolidation. Execution locus and execution method are different controls: explicit local mode skips SLURM cross-node visibility checks, but `batch_job` and `1_job_many_srun_tasks` launch routing is determined by the method rather than the mode argument. For a local-method configuration, auto resolves locally, not from the presence of SLURM environment variables.

For a master processing request covering both solver families, each member-model process rule receives its own adapter's scope rather than the master-wide scope. This keeps the process job's prerequisites aligned with the model that actually ran.

The member's own configuration selects write-through: time-series consolidation must be enabled and observation points absent. When time-series processing is scheduled, an eligible member gets an allocation rule that waits for the first scheduled event's model flags and one writer per scheduled event. Each writer waits for allocation and its own event's model flags. The member's serial consolidation waits for all writer flags before the master can aggregate its output.

Per-member flood-depth and conduit plots use paired `(member_id, event_id)` targets derived from each eligible member's own `df_sims`, not a Cartesian product with the primary event list. The reprocess workflow uses the same pairing with a member-completion filter.

Do not assume the generated setup phase compiles solvers. Native generated setup rules assert the solver tier; container rules rely on the SIF's binary. Compile or build the appropriate solver/container through the separate build workflow before execution.

The primary's `experiment_datatree.zarr` contains a root `parameters` dataset and subtrees for members that head at least one adapter class. Head nodes record parameter attributes and each adapter's sharing members. Summary groups enter the in-memory primary tree; time series are copied to the persisted tree one event at a time. With clearing enabled, each member's data is read back equal before its source tree is removed. Missing data with no recorded move is not silently accepted as a completed transfer. See [Output data model](../concepts/output-data-model.md) for tree layout and readers.

Once a member tree has moved, the primary can reuse its recorded summary groups from the master when they exist and the member's consolidation fingerprint still matches. Otherwise it attempts to rebuild summaries from surviving per-event stores and refuses if a required store is gone. The ungraded `coupling_interval_status` follows a member into the master; the master root retains the warning while any persisted member node carries it, including after the source tree is cleared.

## Match reporting sets to swept axes

At run entry the analysis compares each selected reporting set against the union of the varied analysis and system fields. `benchmarking`, `compute_sensitivity`, and `compute_config_byte_identity` require at least one compute-configuration axis; varying only the requested walltime does not count. `dem_resolution` requires variation in `target_dem_resolution`. Composing sets does not waive either requirement; plain `sensitivity` imposes none.

For `model_selection`, set both `report.model_selection.base_adapter_key` and `base_member_id`; the toolkit does not infer a base. The pair must appear in the class table and cannot be skipped. A shared base uses its head's output without creating another execution; the pages identify both the requested pair and the resolved head.

## Generate synthetic inputs before executing an ensemble

```bash
hhemt synth-experiment --config synth_experiment.yaml --dry-run
hhemt synth-experiment --config synth_experiment.yaml \
  --hpc-system-config hpc_system_config_uva.yaml --dest-dir runs/synth_cc/
```

The synthetic command validates the configuration and builds the matrix in memory on a dry run. Otherwise it writes `experiment_matrix.csv` and generates raw case inputs under `model/`; it does not write a runnable ensemble configuration or execute one. The repository compute-config driver `scripts/experiments/synth_compute_config.py` is the clean/resume runner, not the generic generator. It selects separate coupled (`tritonswmm`) and surface (`triton`) sensitivity primaries through single-key `adapter_keys` overlays. That is a choice of this experiment, not a limit of sensitivity analysis. Combine their completed bundles for cross-arm reporting.

`experiment_matrix_rows` is shared by matrix emission and capacity validation. A DEM-resolution ladder switches the matrix from compute configurations to resolution rows; its construction checks whether in-line coupling nodes collapse onto the same DEM cell before emitting rows. The generic generator passes grid dimensions, cell size, and rainfall peak to `SyntheticModelParams`; richer production event shaping belongs to the repository driver, not implicitly to every generic generation call.

The source-level case builder creates DEM and landuse rasters, lookup CSV, watershed/boundary vectors, SWMM model, raingage mapping, and weather NetCDF, then checks junction rim elevations against the DEM. It is deterministic parameter-to-files generation with a caller-owned destination; cache locking and completion sentinels are not owned by this builder.

## Execute a portable experiment definition

```bash
hhemt run-experiment --experiment experiments/my_experiment --cluster uva --dry-run
hhemt run-experiment --experiment experiments/my_experiment --cluster uva
```

`experiment.yaml` supplies config paths, inputs, per-cluster HPC profile, toolkit pin, and optional container declaration. The directory names the definition; the analysis configuration supplies analysis identity. The runner loads/validates the descriptor, verifies its toolkit source-archive digest when specified, gates descriptor overrides, constructs a Toolkit, and runs it. An overriding noninteractive invocation must explicitly accept the override table; that acceptance is separate from authorizing a fresh wipe.

Before Toolkit construction, system and analysis `${VAR}` placeholders expand into resolved copies under `$SCRATCH_DIR/resolved_configs`, falling back to a temporary directory if scratch is unset. Unresolved placeholders fail. Shared visibility matters for dispatched compute-node rules; the HPC profile itself is passed through without this expansion. Account and declared-container root prerequisites fail early.

For preparation without solving, see [Run an experiment definition](experiment-reproduction.md#run-an-experiment-definition), including how to select one adapter from a multi-adapter analysis.

Resume is the default. Unless explicitly overridden, execution waits inside a SLURM allocation and detaches on a login node; a detached success reports submission, not completion. No generation command, solver job, remote API, or tests were executed to produce this page.

## Related workflows

- [Solver builds and containers](../integrations/solver-builds-and-containers.md)
- [Ensemble lifecycle](ensemble-lifecycle.md)
- [Exploratory analysis](exploratory-analysis.md)
