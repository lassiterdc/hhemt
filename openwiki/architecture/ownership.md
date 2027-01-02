---
type: architecture
title: System, analysis, and scenario ownership
description: Maps the public Toolkit facade to shared system resources, analysis orchestration, event-local scenarios, and cross-process workers.
tags: [architecture, ownership, orchestration]
verified:
  - by: openwiki/0.9.0
    at: 2027-01-02T05:35:57.396Z
sources:
  - id: openwiki-source-8047fbcee71830876d19eaad
    resource: repo://src/hhemt/adapters/_hecras_family.py
  - id: openwiki-source-a6e64a9e870fd90853fbe3e5
    resource: repo://src/hhemt/adapters/_triton_family.py
  - id: openwiki-source-8eb86505dd5d79a25ac5bae9
    resource: repo://src/hhemt/adapters/tritonloose.py
  - id: openwiki-source-21b9d8cf4c93042742d6c138
    resource: repo://src/hhemt/analysis.py
  - id: openwiki-source-84f2133a4654ea7ea78b4b50
    resource: repo://src/hhemt/config/analysis.py
  - id: openwiki-source-e70681fc40af77dfeddc854e
    resource: repo://src/hhemt/execution.py
  - id: openwiki-source-cbb6b02e668804cc97a4e3d1
    resource: repo://src/hhemt/run_simulation_runner.py
  - id: openwiki-source-42f09cf054486a12425dd94b
    resource: repo://src/hhemt/runoff.py
  - id: openwiki-source-92b126da4e4928a37957abfc
    resource: repo://src/hhemt/scenario.py
  - id: openwiki-source-6f5ee698913e6f2bb99939d1
    resource: repo://src/hhemt/sensitivity_analysis.py
  - id: openwiki-source-244df0efdde1c09a688f9ce6
    resource: repo://src/hhemt/setup_workflow.py
  - id: openwiki-source-e026674a4e4c40d1fa882dd1
    resource: repo://src/hhemt/system.py
  - id: openwiki-source-b0507628fb9723a5ed011ffa
    resource: repo://src/hhemt/toolkit.py
generated: { by: "omp", at: "2027-01-02T05:35:57.396Z" }
---

# System, analysis, and scenario ownership

## Public facade and object graph

`Toolkit.from_configs()` schema-checks both documents, constructs a `TRITONSWMM_system` and a linked `TRITONSWMM_analysis`, then optionally runs analysis validation. The facade does not replace these objects: `tk.analysis` exposes the detailed API. `Toolkit.run()` validates its public mode, translates `fresh` into `from_scratch=True`, and delegates to `analysis.run()`; fresh mode is therefore potentially destructive, not just a different scheduling preference.

```text
Toolkit
  system: TRITONSWMM_system
    cfg_system, sys_paths, system log, plot, process
    analysis: TRITONSWMM_analysis
      cfg_analysis, optional HPC config, analysis_paths
      event table, workflow builder, analysis post-processing
      optional sensitivity controller
      scenario(event_iloc)
        event identity, scen_paths, prep log, per-model logs
        run, input generator, runoff modeler, full-model builder
```

## Shared system versus analysis state

The system owns processed DEM/Manning inputs, separate CPU/GPU build paths, compilation artifacts, `system_log.json`, and the system DataTree path. GPU hardware, compilation backend, and additional modules are injected into its constructor rather than being inferred from each scenario. Observer construction suppresses shared-log publication; `skip_layout_state` separately suppresses layout stamping.

The setup runner calls `process_system_level_inputs()` to write solver-neutral products beneath `system_directory/surface/<resolution>m`, then format inputs for enabled TRITON-family adapters. The system writes the unfilled ASCII DEM even on a SWMM-only setup; grid and background readers still need it. These products belong to the system, not to individual events.

For HEC-RAS, the adapter provisions a shared terrain and preprocessed geometry build under the system directory. Setup can request construction or recompilation; an ordinary provisioning check requires the selected build to exist. Event preparation copies that build into the adapter's event directory and supplies the event plan rather than rebuilding the terrain or geometry.

The first analysis linked to a system instance remains its analysis for system-level HEC-RAS terrain reads, including the footprint treatment used during provisioning. Constructing a sensitivity member on that system does not replace the link. Scenario preparation and consolidation pass the scenario's own analysis explicitly, so a member's terrain record and native-mesh reads use that member's footprint treatment rather than the primary's.

An analysis chooses an explicit `analysis_dir` or defaults to `system_directory / analysis_id`. It binds `sims/`, analysis logs, event selection, execution strategy, workflow builder, and post-processing. A regular analysis binds `analysis_datatree.zarr`; a sensitivity primary instead binds `experiment_datatree.zarr` and constructs the sensitivity controller. The primary's `nsims` includes members; it is not the enabled-model run count.

The analysis config owns the run set in the required `adapter_keys` field; system YAML does not select models. Construction passes that selection to the system for consumers such as provisioning and executable probes. A sensitivity member passes its own analysis selection. Ordered consumers use registry order rather than YAML order.

The analysis also chooses `runoff_source` (SWMM hydrographs by default, or gross rainfall by rain zone where supported) and may specify a solver-neutral `initial_condition` (seed from event boundary levels or supply a raster). These settings govern what enabled adapters receive, not which system owns the base surface products.

Analysis construction checks that the configured toolkit SHA equals the running toolkit and refuses a dirty running checkout before creating its simulation directory. The event table is loaded during construction; the analysis log is lazy for observers. See [configuration and validation](../concepts/configuration-and-validation.md).

## Scenario-local responsibility

A scenario derives its stable event identity from the analysis's weather event indexers and roots its paths under `sims/{event_id}`. `build_scenario_paths()` supplies the shared paths and asks registered adapters for model-specific fields and directories using the analysis selection. An adapter may retain a compatibility path even when not selected, so path presence does not establish run membership. The scenario owns preparation inputs and helpers, a `TRITONSWMM_run`, and independent per-adapter JSON logs so concurrent models do not share one model-log document.

Path merging rejects duplicate or unknown fields. The scenario core, not either loose adapter, declares the SWMM input, report, binary output, and hydrograph pair when an enabled adapter declares the `flooding` source. `tritonloose` and `hecras2dloose` can therefore share those files without sharing solver paths or model logs; runoff dispatch runs each distinct source only once.

Event preparation writes weather and boundary inputs and dispatches the runoff sources named by enabled adapters. Adapter input builders that need surface products run after event hydrographs are written. For example, `tritonloose` writes an event-local TRITON configuration referencing the loose SWMM flooding hydrographs; it does not prepare a new system surface.

The scenario owns the input-stamp record in each model log, even when the inputs include an adapter-owned shared build. When a recorded stamp changes on reuse, the scenario rebuilds that adapter's event inputs and invalidates its event/model completion records before committing the new stamp. It does not reset other models or analysis-level consolidation flags. See [durable state](durable-state.md) for the write order.

Construction is not universally read-only: active scenarios create directories. For an event already represented by a pending/done removal record, construction keeps path arithmetic but avoids directory recreation and binds guarded preparation components. This distinction matters for status/report consumers after retention has removed raw directories; see [durable state](durable-state.md).

## Orchestration versus direct execution

The high-level `analysis.run()` resolves local versus SLURM execution locus, defaults to waiting only outside SLURM, and calls `submit_workflow()`. Submission routes a sensitivity primary to its sensitivity controller and a regular analysis to its `SnakemakeWorkflowBuilder`. Detached drivers retain enriched orchestration sentinels; a blocking local driver removes its sentinel on return.

The direct execution strategies in `execution.py` are a different layer. They consume `(launcher, finalize_sim)` pairs, not a Snakemake DAG. Selection is `SlurmExecutor` for `1_job_many_srun_tasks`, `LocalConcurrentExecutor` for `local`, and `SerialExecutor` otherwise. Serial execution launches/finalizes one pair at a time. Local concurrency uses a thread pool and records caught future errors as `failed`; its automatic parallelism branch refuses desktop GPU execution. The SLURM strategy validates allocated nodes/CPUs/GPUs, then polls a bounded set of running subprocesses. These direct strategies should not be mistaken for the high-level submission router.

## Cross-process boundary

Simulation workers reconstruct system, analysis, and scenario objects from configuration, with shared-log observer flags and `is_main_orchestrator=False`. The worker resolves the requested adapter by key. Native workers call that adapter's provisioning check; container workers use the image binary and skip that native check. Persisted logs, dependency flags, and sentinels—not Python object identity—carry progress between processes.

Follow [ensemble lifecycle](../workflows/ensemble-lifecycle.md) for stage ordering and [output data model](../concepts/output-data-model.md) for result ownership. Source contracts were inspected; no solver, scheduler, or test execution is asserted here.
