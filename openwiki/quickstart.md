---
type: guide
title: Quickstart and task routing
description: Install the supported environment, enter through CLI or Toolkit, preview execution safely, and find the wiki page for each modeling and development task.
tags: [quickstart, navigation, installation]
verified:
  - by: openwiki/0.9.0
    at: 2027-01-02T05:35:57.396Z
sources:
  - id: openwiki-source-701ea48ca27e88217baaad35
    resource: repo://docs/_snippets/install-commands.md
  - id: openwiki-source-193053215eb2d471ac4f675e
    resource: repo://docs/contributing.md
  - id: openwiki-source-89268c2c76dccde01e70ed85
    resource: repo://docs/how-to/compiling-the-solver.md
  - id: openwiki-source-2e06aac4578f4a397547ca94
    resource: repo://docs/how-to/installation.md
  - id: openwiki-source-830668a989b5de3f7924699f
    resource: repo://docs/quickstart.md
  - id: openwiki-source-c59fe4336a371ea1052a01dd
    resource: repo://justfile
  - id: openwiki-source-05ccef8d4cf1698187f20464
    resource: repo://pyproject.toml
  - id: openwiki-source-23775c3de52f3ab95a13cb8b
    resource: repo://README.md
  - id: openwiki-source-998f86849be36c8415518127
    resource: repo://scripts/check.py
  - id: openwiki-source-e4e3b234839bf932f2ec7085
    resource: repo://src/hhemt/_compile_venue.py
  - id: openwiki-source-8047fbcee71830876d19eaad
    resource: repo://src/hhemt/adapters/_hecras_family.py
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
  - id: openwiki-source-8eb86505dd5d79a25ac5bae9
    resource: repo://src/hhemt/adapters/tritonloose.py
  - id: openwiki-source-21b9d8cf4c93042742d6c138
    resource: repo://src/hhemt/analysis.py
  - id: openwiki-source-15bc8d0cbe6b4bd1d7c8f314
    resource: repo://src/hhemt/cli.py
  - id: openwiki-source-84f2133a4654ea7ea78b4b50
    resource: repo://src/hhemt/config/analysis.py
  - id: openwiki-source-88825e64a5247cf5e2aa69d7
    resource: repo://src/hhemt/config/system.py
  - id: openwiki-source-d09e93f9eb5acb46f8a03c17
    resource: repo://src/hhemt/experiment_definition.py
  - id: openwiki-source-7fd07cc22d36c0fc9ee2b50c
    resource: repo://src/hhemt/run_plan.py
  - id: openwiki-source-42f09cf054486a12425dd94b
    resource: repo://src/hhemt/runoff.py
  - id: openwiki-source-c6812a3675c86c4bbea877e7
    resource: repo://src/hhemt/status_recovery.py
  - id: openwiki-source-b51a8bc30a6bc6410c75a4e0
    resource: repo://src/hhemt/surface/config.py
  - id: openwiki-source-b0507628fb9723a5ed011ffa
    resource: repo://src/hhemt/toolkit.py
  - id: openwiki-source-5fee4361564019699ffd6a76
    resource: repo://src/hhemt/validation.py
generated: { by: "omp", at: "2027-01-02T05:35:57.396Z" }
---

# Quickstart and task routing

hhemt orchestrates surface-only, coupled surface–drainage, and standalone drainage flood ensembles on local workstations and SLURM systems. Snakemake drives execution; processed results consolidate into hierarchical stores used by reports and portable bundles.

## Install the supported stack

From the repository checkout, use the pinned conda **runtime** environment for production, especially on HPC. The package supports Python 3.11 and 3.12. Install the environment and then apply the two dependency-preserving pip steps:

```bash
conda env create -n hhemt --file environment.yaml
conda activate hhemt
pip install --no-deps "swmm-toolkit==0.15.5" "pyswmm==2.1.0" "swmmio==0.8.2"
pip install -e . --no-deps
```

Do not omit `--no-deps` within this route: pip dependency resolution can displace the conda numerical stack. `PYTHONNOUSERSITE=1` prevents user-site packages from shadowing the environment when that is a concern. The lightweight pip route is reduced-support; `[hpc]` supplies the SLURM executor/jobstep/storage plugins. Snakemake itself is a core dependency. See `docs/how-to/installation.md` for environment constraints and alternatives.

The Python installation does not provide a solver build. Native TRITON and SWMM runs need a separate build; container runs use the solver in the image. HEC-RAS uses a separate terrain and geometry provisioning step with a supplied solver. See [Solver builds and containers](integrations/solver-builds-and-containers.md).

## Start with two configurations

An analysis minimally takes a system YAML and an analysis YAML. A separate HPC system profile supplies partition capacities, GPU targets, and account information for cluster use. `Toolkit.from_configs` validates both schemas, constructs linked system/analysis objects, and runs preflight by default. Configurations also need real input files and valid identity pins; examples below assume those are already filled, not that two empty YAML files suffice.

The system YAML requires a `surface_preparation` stanza: terrain sources in precedence order, an explicit policy for each of `inside_source`, `between_sources`, and `outside_sources`, and an outside-watershed treatment. Each source specifies either a local `path` or a retrieval `descriptor`, not both. See [Surface preparation and source retrieval](integrations/surface-preparation-and-retrieval.md) for the input contract.

Select the solver in `analysis.yaml` with the required top-level `adapter_keys` list. For the coupled example below:

```yaml
adapter_keys: [tritonswmm]
```

Use `triton` for surface-only flow, `swmm` for standalone drainage, or explicitly list `tritonloose` for one-way forcing of TRITON by flooding from a separate SWMM run. The internal fallback for callers without a selection still contains only `triton`, `tritonswmm`, and `swmm`; it does not make `adapter_keys` optional in analysis YAML. A regular ensemble plans one run per active event for each listed adapter. When `hecras_solve_requires_launch_manifest` is enabled, only events released in `launch_release.json` enter the run plan; unreleased active events are held, not removed or counted as launched. The system YAML supplies inputs and solver source paths; it does not select which adapters run.

The HEC-RAS keys are also opt-in: `hecras2d` uses SWMM hydrology hydrographs, `hecras2dloose` uses flooding from a separate SWMM run, and `hecras2dpipe` translates the SWMM network for a coupled HEC-RAS solve. Check the [HEC-RAS integration guide](integrations/hec-ras-adapters.md) for mesh, solver-image, and result limits before choosing one.

For every HEC-RAS key, set `hecras_equation_set` in `analysis.yaml` to `diffusion_wave`, `swe_elm`, or `swe_em`. There is no default; preflight refuses an unset value. For `hecras2dpipe`, the separate `hecras_pipe_equation_set` defaults to `diffusion_wave` and also accepts `shallow_water`. Event preparation checks that the compiled plan records the configured equation sets.

```bash
hhemt --help
hhemt run --system-config system.yaml --analysis-config analysis.yaml --dry-run
```

The installed `hhemt` console entrypoint is `hhemt.cli:app`. The run command validates the Snakemake DAG without executing it when `--dry-run` is selected. Preview is not a universal promise of zero writes: configuration materialization and status/report trigger handling depend on the entrypoint. In particular, reprocess dry runs can remove flag/report-shell triggers while sparing destructive figure/store deletion. Review [Reprocessing and retention](workflows/reprocessing-and-retention.md) before previewing rebuilds on valuable existing outputs.

## Use Python when inspecting state interactively

```python
from hhemt import Toolkit

tk = Toolkit.from_configs("system.yaml", "analysis.yaml")
tk.system.compile_TRITON_SWMM()  # native coupled build, once per machine/target
preview = tk.run(mode="resume", dry_run=True)
result = tk.run(mode="resume")
status = tk.get_status()
```

Compile the solver matching your enabled model and hardware; the coupled compile call is not the build recipe for every model. `tk.run` is a supported high-level facade. For controls it does not expose, use `tk.analysis.run(...)`, whose fresh/resume control is `from_scratch`, not `mode`. The facade maps `mode="fresh"` to a full-tree fresh start and defaults to resume. Existing work makes a fresh wipe refuse without explicit authorization. Use scoped force-rerun rather than a wipe to redo selected work.

For native builds, use `python -m hhemt.setup_workflow` with the same `--system-config` and `--analysis-config` and the matching flag: `--compile-triton-swmm` for `tritonswmm`, `--compile-triton-only` for `triton` or `tritonloose` (one shared build), or `--compile-swmm` for `swmm`. For a GPU target, pass `--hpc-system-config` and `--target-partition`.

Before running a HEC-RAS analysis, use the same setup entrypoint with the flag for the selected key: `--build-hecras2d`, `--build-hecras2dloose`, or `--build-hecras2dpipe`. Each produces terrain and preprocessed geometry for that adapter to reuse across events; it does not compile the solver. In the system YAML, configure `solver_images.<adapter>.prepare` and `solver_images.<adapter>.solve` for the selected key. Ordinary setup checks for the matching build and names the build flag if it is missing.

To prepare without starting a solver, use `hhemt run-experiment --prepare-launch-inputs` with the experiment and cluster arguments. If the analysis lists several adapters, add `--prepare-launch-inputs-model KEY` to select one listed adapter. The preparation record `launch_inputs_prepared.json` is not a release and does not launch held storms. See [Run an experiment definition](workflows/experiment-reproduction.md#run-an-experiment-definition) and [HEC-RAS launch preparation](integrations/hec-ras-adapters.md#build-once-prepare-each-event).

## Development checks

Run `just check` for the local gate: static checks, admission, sliced fast tests, and isolated tests. It launches through the separate Python 3.12 uv-backed hook environment, but its static type checks also need the `hhemt` conda environment. That prefix is a typing dependency, not permission to run a solver; `just check` builds nothing. Use `just check --only STEP` for a single step. `just qa` formats and fixes lint/import order, runs structural checks, then invokes `just check`.

For a focused pytest run, use `just test tests/path_to_test.py::test_name`. For documentation gates, use `just docs-check`. Both use the hook environment rather than the gated solver-test recipe.

`just test-gated` uses the `hhemt` conda environment for the native toolchain and sets `HHEMT_REQUIRE_COMPILE_TIER=1`, so compile-tier skips fail. It does not declare a venue. Only on a machine permitted to build and run the solver, export `HHEMT_COMPILE_VENUE=toolchain` to allow compilation and SWMM execution in pytest. See [Testing and development](operations/testing-and-development.md) for the local checks, Rivanna campaigns, and release gates.

## Try the Norfolk example

The repository's `docs/quickstart.md` also provides a Norfolk example through `NorfolkIreneExperiment.load(hhemt_sha=...)`. It requires your actual full toolkit commit and can fetch the public case-study data; this page has not fetched it. The example's serial/local configuration requires no HPC. Auto execution follows configuration, not merely the presence of a SLURM environment.

## Choose a task

| Task or question | Wiki entry |
|---|---|
| Understand object ownership and public layers | [Architecture and ownership](architecture/ownership.md) |
| Choose solver adapters or trace how selection becomes runs | [Solver adapters and the ensemble run plan](architecture/solver-adapters.md) |
| Diagnose flags, logs, sentinels, and persisted completion | [Durable state](architecture/durable-state.md) |
| Phase outputs survive but completion flags are missing: preview `hhemt status-recovery --analysis-dir DIR --dry-run`. It checks evidence and proposes repairs without writing flags or rerunning phases. | [Restore missing status markers](operations/diagnostics-and-in-flight-control.md#restore-missing-status-markers) |
| Fill system/analysis/HPC/report configs and understand validation | [Configuration and validation](concepts/configuration-and-validation.md) |
| Read DataTrees, summaries, time series, and dimensions | [Output data model](concepts/output-data-model.md) |
| Export native-mesh results as GeoTIFFs with `hhemt rasterize-mesh` | [Output data model: native-mesh groups and export](concepts/output-data-model.md#native-mesh-surface-results-and-geotiff-export) |
| Configure optional coupled exchange captures | [Coupling diagnostics](concepts/coupling-diagnostics.md) |
| Interpret solver captures, verification measures, and missing-evidence verdicts | [Solver verification measures](concepts/solver-verification.md) |
| Prepare weather, GIS, SWMM inputs and coupling boundaries | [Scenario inputs and SWMM](integrations/scenario-inputs-and-swmm.md) |
| Configure terrain sources, retrieval, missing cells, or building footprints | [Surface preparation and source retrieval](integrations/surface-preparation-and-retrieval.md) |
| Compile native solvers or build/resolve SIFs | [Solver builds and containers](integrations/solver-builds-and-containers.md) |
| Choose a HEC-RAS adapter or provision terrain, geometry, and solver images | [HEC-RAS preparation, coupling, and results](integrations/hec-ras-adapters.md) |
| Run or resume a normal ensemble | [Ensemble lifecycle](workflows/ensemble-lifecycle.md) |
| Diagnose time-series allocation, per-event writes, or two-pass recovery | [Time-series consolidation and recovery](workflows/time-series-consolidation.md) |
| Reproduce a published or descriptor-based experiment | [Experiment reproduction](workflows/experiment-reproduction.md) |
| Build parameter/compute sweeps or synthetic cases | [Sensitivity and synthetic experiments](workflows/sensitivity-and-synthetic-experiments.md) |
| Select EDA figures and notebooks | [Exploratory analysis](workflows/exploratory-analysis.md) |
| Select reports, compare models and compute configurations, or combine completed bundles | [Reporting and portable bundles](workflows/reporting-and-portable-bundles.md) |
| Rebuild outputs or understand what deletion makes unrecoverable | [Reprocessing and retention](workflows/reprocessing-and-retention.md) |
| Configure SLURM resources, launch methods, and execution locus | [HPC execution](operations/hpc-execution.md) |
| Inspect failure or safely control in-flight work | [Diagnostics and in-flight control](operations/diagnostics-and-in-flight-control.md) |
| Upgrade existing output layouts | [Layout migrations](operations/layout-migrations.md) |
| Understand provenance, RO-Crates, transfers, and publishing | [Provenance and publication](integrations/provenance-and-publication.md) |
| Find supported development and verification recipes | [Testing and development](operations/testing-and-development.md) |

## Evidence boundary

Commands are usage recipes grounded in repository sources, not commands executed during wiki authoring. No installation, solver execution, remote download, rendering, or test run is asserted. See the development page for verification recipes and the snapshot's test-availability limits.
