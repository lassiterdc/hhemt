---
type: architecture
title: Solver adapters and the ensemble run plan
description: Traces adapter selection through preflight, scenario preparation, execution, completion, and persisted output. Distinguishes the six-act protocol from the production processing path.
tags: [architecture, solver-adapters, orchestration, sensitivity]
verified:
  - by: openwiki/0.9.0
    at: 2026-12-02T16:34:19.743Z
sources:
  - id: openwiki-source-a342decbf98cd6d81c16811d
    resource: repo://src/hhemt/adapters/base.py
  - id: openwiki-source-6d908241e06edc8c89a26aeb
    resource: repo://src/hhemt/adapters/registry.py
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
  - id: openwiki-source-0b4adb1ce413cf639f14defe
    resource: repo://src/hhemt/scenario_records.py
  - id: openwiki-source-92b126da4e4928a37957abfc
    resource: repo://src/hhemt/scenario.py
  - id: openwiki-source-bae0507f05524397f6961f98
    resource: repo://src/hhemt/sensitivity_classes.py
  - id: openwiki-source-244df0efdde1c09a688f9ce6
    resource: repo://src/hhemt/setup_workflow.py
  - id: openwiki-source-5fee4361564019699ffd6a76
    resource: repo://src/hhemt/validation.py
  - id: openwiki-source-704d4ea412eaff2fb1236809
    resource: repo://src/hhemt/workflow.py
generated: { by: "omp", at: "2026-12-02T16:34:19.743Z" }
---

# Solver adapters and the ensemble run plan

## Identity, capabilities, and storage

The adapter key identifies a run. The built-in keys, in configured ordering, are `triton` (surface-only), `tritonswmm` (coupled), and `swmm` (standalone drainage). The registry loads their modules on demand. Registration checks the six callable acts, the descriptor, the key grammar, and compatibility with pinned tree families; two different instances cannot register the same key.

A descriptor declares the inputs and parallel forms an adapter accepts, plus output, checkpoint, and reader metadata. Preflight distinguishes registration from input compatibility: it rejects an unknown key and checks declared inputs against system files (`SWMM_model` for the network; `DEM_fullres` and `watershed_gis_polygon` for surface products). A path alone is not a selection: common scenario paths come from the scenario, while model paths come from optional adapter-module declarations, and historical compatibility fields can remain populated when a model is not selected.

The **tree family** is the top-level output branch, not the adapter key. Existing branches stay `/triton_only`, `/tritonswmm`, and `/swmm_only`; a new key defaults to its own family unless it declares another. Descriptors can also name the groups that report renderers read. **Persisted run names** instead use the key: for example `run_{key}_evt-{event_id}` and `_status/c_run_{key}_evt-{event_id}_complete.flag`. The registry's name templates validate event/member fragments and preserve existing spellings.

## How the run set becomes workflow work

`analysis.adapter_keys` is a set expressed as a list. `run_plan()` validates membership in the registry, orders built-ins by registry table order rather than YAML order, and takes the adapter-major product with event IDs derived from the analysis's weather table. A pending or done removal record excludes an event from active work, but the plan retains the all-event IDs for reporting and for the completion-flag check before reprocessing with raw clearing.

A sensitivity member with a persisted class table restricts its adapter keys to the pairs for which that member is the class head. Child runners read the same table from the primary's directory; other members of that class are not duplicate launches for the adapter. Workflow generation takes active and report event lists from this plan; worker handoff tokens and reprocessing also consume plan-derived names or keys.

For a regular launch, the adapter-list check reports a change before submission and records the new list in `_status/_adapter_list.json`; an identical list does not rewrite the file. Dropping a key stops planning runs for it without deleting its existing model outputs.

## Six acts and their callers

| Act | Current boundary |
| --- | --- |
| `declare` | The registry calls it at registration and retains the descriptor. It must not load a solver or read files. |
| `provision` | Native setup invokes the selected adapters to build or check builds according to the system's requested-build policy. The native simulation runner checks the selected adapter; container runs skip that host build check. |
| `build_inputs` | Scenario preparation dispatches built-ins before or after runoff according to whether they need surface products. For compatibility it can still write the coupled CFG for a surface-only run without thereby planning a coupled run. |
| `compose_launch` | `TRITONSWMM_run.prepare_simulation_command()` asks the adapter for its executable, arguments, solver environment, and resume step. The adapter does not start a process; the core owns wrappers such as `srun`, `mpirun`, and the host container environment. |
| `judge_completion` | `model_run_completed()` accepts only the selected adapter's `COMPLETE` verdict. Solver file evidence, not an exit code alone, determines the verdict. |
| `consolidate` | The built-in implementations expose per-scenario summary writing through the protocol. The production time-series runner still calls `write_summary_outputs()` directly with a model key and scope. Analysis-level assembly is a separate step: it filters its supported output modes by planned tree family before populating the DataTree. |

This is a dispatch seam, not a guarantee that an arbitrary external solver has end-to-end support. Scenario preparation enumerates built-ins, path declarations use the existing `ScenarioPaths` schema, and the production tree assembler still has a mode map. The tracked conformance test exercises all six acts with a solver-free double, including explicit process launch after composition and checking that the written summary matches the run output. The declaration-residue test checks selected core files for model-name branches and tables and verifies that planted examples are detected. These tests were inspected in Git, not executed.

See [ownership](ownership.md), [ensemble lifecycle](../workflows/ensemble-lifecycle.md), [solver builds and containers](../integrations/solver-builds-and-containers.md), [layout migrations](../operations/layout-migrations.md), and [sensitivity experiments](../workflows/sensitivity-and-synthetic-experiments.md).
