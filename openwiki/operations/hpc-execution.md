---
type: operations
title: SLURM execution and resource contracts
description: Configuration-selected execution locus, per-rule versus single-allocation dispatch, partition resource emission, and measured GPU binding safeguards.
tags: [hpc, slurm, resources, mpi, gpu]
verified:
  - by: openwiki/0.9.0
    at: 2027-01-02T05:35:57.396Z
sources:
  - id: openwiki-source-285b1969e3dfb9f60551e7ab
    resource: repo://docs/how-to/hpc-profile-setup.md
  - id: openwiki-source-e4e3b234839bf932f2ec7085
    resource: repo://src/hhemt/_compile_venue.py
  - id: openwiki-source-8047fbcee71830876d19eaad
    resource: repo://src/hhemt/adapters/_hecras_family.py
  - id: openwiki-source-8557e34153fa65d55b8cec83
    resource: repo://src/hhemt/adapters/_hecras_solve.py
  - id: openwiki-source-a342decbf98cd6d81c16811d
    resource: repo://src/hhemt/adapters/base.py
  - id: openwiki-source-b77bcfe884336548810be645
    resource: repo://src/hhemt/adapters/hecras_prepare.py.in
  - id: openwiki-source-f425baa24a8f3742358b8875
    resource: repo://src/hhemt/adapters/hecras2d.py
  - id: openwiki-source-9476ec8f72911d35c1c996fe
    resource: repo://src/hhemt/adapters/hecras2dloose.py
  - id: openwiki-source-27aa71ade9d5e148a1f5cfc6
    resource: repo://src/hhemt/adapters/hecras2dpipe.py
  - id: openwiki-source-a1a58a4305a84c6533b8a485
    resource: repo://src/hhemt/adapters/license.py
  - id: openwiki-source-21b9d8cf4c93042742d6c138
    resource: repo://src/hhemt/analysis.py
  - id: openwiki-source-f284df848939c12549e95bd9
    resource: repo://src/hhemt/bundle/combined_snakefile_generator.py
  - id: openwiki-source-9c5a4300c0336bdd51577f1e
    resource: repo://src/hhemt/bundle/snakefile_generator.py
  - id: openwiki-source-84f2133a4654ea7ea78b4b50
    resource: repo://src/hhemt/config/analysis.py
  - id: openwiki-source-8c5027a2ab5d04823b61b767
    resource: repo://src/hhemt/config/hpc_system.py
  - id: openwiki-source-d09e93f9eb5acb46f8a03c17
    resource: repo://src/hhemt/experiment_definition.py
  - id: openwiki-source-18752212556e556350263bc4
    resource: repo://src/hhemt/gpu_bind_guard.py
  - id: openwiki-source-92e2fc947ca4b9baa7efe321
    resource: repo://src/hhemt/orchestration.py
  - id: openwiki-source-454953ddf0b30226a6c97b53
    resource: repo://src/hhemt/resource_management.py
  - id: openwiki-source-76507eb2d2ecd573f79f8fd2
    resource: repo://src/hhemt/run_simulation.py
  - id: openwiki-source-bae0507f05524397f6961f98
    resource: repo://src/hhemt/sensitivity_classes.py
  - id: openwiki-source-5fee4361564019699ffd6a76
    resource: repo://src/hhemt/validation.py
  - id: openwiki-source-704d4ea412eaff2fb1236809
    resource: repo://src/hhemt/workflow.py
generated: { by: "omp", at: "2027-01-02T05:35:57.396Z" }
---

# SLURM execution and resource contracts

## Separate the three execution decisions

1. **Locus:** `resolve_execution_locus` honors explicit `local`/`slurm`; `auto` or null derives local for a local/null run method and SLURM for `batch_job` or `1_job_many_srun_tasks`. Unknown values raise. Merely inheriting `SLURM_JOB_ID` does not promote a local workflow to SLURM.
2. **Dispatch family:** the workflow builder has dedicated `batch_job` and `1_job_many_srun_tasks` branches. These are not aliases for the local executor.
3. **Binary environment:** `execution_environment` selects the run's default native or container execution independently of scheduler placement. An image-bearing launch stage uses its own image even in a native run. See [solver builds and containers](../integrations/solver-builds-and-containers.md).

Provisioning is tracked separately, per adapter and stage. License preflight uses `container_image` for an explicitly named image, `user_supplied_binary` for an explicitly configured engine, then the HPC profile's container setting to distinguish the container and source-build defaults. Preflight checks configured image or engine digests and rejects an image stage without container settings. At launch, the stage image resolves by SHA-256 under `container.sif_root` and runs the stage's executable inside that image.

The [test venue](testing-and-development.md) is a separate pytest guard: `HHEMT_COMPILE_VENUE=toolchain` permits guarded compilation and SWMM execution in tests. It does not select scheduler placement or a solver provisioning route.

Allocation environment still matters for resource sizing even when it does not decide locus. `ResourceManager` detects an existing SLURM allocation for concurrency sizing; outside one it can bound parallelism by physical cores and available memory. Per-simulation estimates multiply MPI ranks by OpenMP threads, and sensitivity estimates take maxima across member demands.

## Driver and allocation ownership

| Family | Driver and work placement | Important consequence |
|---|---|---|
| `batch_job` | tmux orchestration drives the Snakemake SLURM executor's per-rule jobs | Stopping a simulation job is not stopping its driver. |
| `1_job_many_srun_tasks` | One submitted exclusive-node allocation hosts Snakemake and simulation steps | Concurrency is sized from the allocation rather than treating each step as its own job. |
| Local-family execution | Uses resolved locus; an explicit SLURM override is supported | Do not infer placement solely from the run-method label or ambient allocation. |

Before emitting either HPC-family workflow, the builder reconciles existing submissions so live work can become wait-rules instead of duplicate run-rules. The single-allocation path validates a dry-run DAG before submission, records queued simulation sentinels against the allocation ID, and only sweeps final failures if it actually waited for completion. Returning a detached job ID is not completion evidence.

Use [durable state](../architecture/durable-state.md) for sentinel semantics and [diagnostics and in-flight control](diagnostics-and-in-flight-control.md) for cancellation and unknown-driver handling.

## Cluster profiles describe capability, not discovery

An HPC profile owns account, modules, GPU request flavor, job/CPU concurrency budgets, and partition limits. `PartitionSpec` includes runtime, memory, CPUs/task, nodes, GPU limits, MPI support, and physical topology. The selected partition supplies `gpu_hardware` and `gpu_compilation_backend`; these are not analysis-wide hardware declarations. Simulation and setup/postprocessing partitions can differ.

`executor_profile_extras` is a guarded escape hatch. Config loading refuses overrides of toolkit-emitted per-rule resources such as tasks, MPI flags, GPU requests, CPUs/task, and `hhemt_cpus`. Profile merging also refuses conflicting scalar keys or duplicate named list resources rather than silently replacing the toolkit's constraints.

Use site documentation to author caps and measure optional guard inputs. The [HPC profile guide](../../docs/how-to/hpc-profile-setup.md) warns that a CPU budget only tracks a site ceiling that meters CPU rather than another billing quantity; `statvfs` free space is not necessarily an account quota.

## Resource requests and launch shape

`_build_resource_block` emits partition, runtime, memory, task/thread counts, and nodes, increasing node count if GPU topology requires it. CPU MPI jobs emit `mpi=True` so the executor honors task counts.

GRES multi-GPU jobs deliberately use `tasks=N`, `mpi=True`, and `tasks_per_gpu=0`. Suppressing inherited `--ntasks-per-gpu` avoids multiple copies of the Python runner racing on one scenario. Full-node GPU requests add `--exclusive`; strict GPU subsets do not. The actual per-rank GPU mapping is established in the inner launch, not proven by this allocation request.

When `max_concurrent_cpus` is set, each resource block carries `hhemt_cpus`. CPU rules use tasks × CPUs/task; GPU rules use GPUs × CPUs/task, except full-node exclusive GPU jobs, whose weight is nodes × physical CPUs/node. Missing topology in that exclusive case raises instead of undercounting charged CPUs.

The adapter declares its supported parallel forms and composes an ordered chain of `LaunchStage` values. Each supplies a name, executable, arguments, solver-specific environment, resume step, and optional image and GPU guard record key. The runner owns scheduler/MPI wrapping, the container host environment, module loads, and process startup. A serial-only adapter such as standalone SWMM runs without an MPI wrapper even at a SLURM locus. Other adapters use `srun` for either HPC family or a resolved SLURM locus; without `srun`, MPI/hybrid uses `mpirun` and the other forms use no MPI launcher.

The HEC-RAS family declares only the serial launch form. Both `prepare` and `solve` therefore run without an inner `srun`, `mpirun`, or GPU-binding guard, even inside a SLURM-scheduled job. Serial here describes launch shape, not thread count: native `RasUnsteady` sets `OMP_NUM_THREADS` and `MKL_NUM_THREADS` to `hecras_threads`, falling back to `n_omp_threads` and then one.

The serial `prepare` stage still runs under Apptainer in its own Wine image. In the current native solve route, `solve` runs the Linux engine in a separate image or, for a `solve` engine entry, directly from the installed engine directory. The shared geometry build uses the same digest-based image resolution through a setup helper rather than an event launch. Neither an image nor a host engine entry changes the workflow's scheduler locus. See [HEC-RAS adapters](../integrations/hec-ras-adapters.md) for the stage and route details.

An explicit `hecras_threads` also changes the regular and sensitivity simulation rules: they request the CPU simulation partition, one task on one node, that many CPUs per task, no GPUs, and at least 32,000 MB. Without it, the rules keep the run mode's resource request even though the HEC-RAS launch remains serial.

`hhemt run-experiment --prepare-launch-inputs` bypasses that workflow submission path. It runs stage zero for the selected adapter through the same stage assembly and image wrapping, without starting solve or writing simulation completion evidence. Its preparation record is not evidence that a SLURM simulation rule ran.

The HEC-RAS shared geometry and event plan preprocessors each pass a six-hour Ras.exe timeout. The alternate pipe Wine compute route has its own six-hour Ras.exe limit; the shipped native solve route invokes `RasUnsteady` without that script timeout. These internal limits do not extend the simulation job's allocation: the event rule's runtime is based on `hpc_time_min_per_sim` (30 minutes if unset), with any applicable in-rule allowance in the regular workflow. Size that budget for the whole event chain, not just the native solve.

Event preparation reads the equation sets back from the compiled plan before the launch-input record is written. A missing or mismatched 2D equation set (or pipe equation set for `hecras2dpipe`) stops preparation inside the job; neither a valid allocation request nor a resolved solver image proves the plan passed.

The batch-job GRES multi-GPU inner launch uses explicit `--ntasks=N --gpus-per-task=1`, drops `--overlap`, and inserts the GPU guard when the adapter supplies a record key. The same multi-GPU branch at a SLURM locus outside `batch_job` keeps `--overlap` and has no wrapper. Single-GPU and shared-allocation GRES retain `--ntasks-per-gpu=1`; the `gpus` flavor uses explicit tasks with per-task GPUs and keeps `--overlap`.

Sweep class planning applies the same serial-only distinction: a serial-only adapter is eligible for every member regardless of the member's run mode. Other adapters are skipped for a member if any required parallel form is unsupported. Eligibility is separate from whether the member shares an equivalent class head.

### Postprocessing and report budgets

Plot, export, and render rule walltime is a Snakemake `runtime` resource in minutes, not `time_min`. For example, the system overview plot declares 10 minutes and 2,000 MB; `export_scenario_status` declares 10 minutes and 1,000 MB but is a `localrules` target, not a separate SLURM submission. The regular `render_report` rule declares 30 minutes and one CPU; the single-bundle regeneration rule declares 30 minutes, 2,000 MB and one CPU. A combined bundle declares `runtime` for its plot rules but has no `render_report` rule: it uses `snakemake --report` directly.

| Consolidation boundary | Runtime and memory request | CPU request |
|---|---|---|
| Regular `consolidate_scenario`, series off | Fixed 10 minutes and 2,048 MB for flag fan-in and the disk-use sentinel | 1 CPU |
| Regular `consolidate_scenario`, series on | `hpc_runtime_min_for_scenario_consolidation` (120 minutes) and `hpc_mem_allocation_for_scenario_consolidation_mb` (16,384 MB) for writing the event's region | 4 CPUs |
| Regular analysis `consolidate` | `hpc_runtime_min_for_analysis_output_consolidation` (30 minutes) and `hpc_mem_allocation_for_analysis_output_consolidation_mb` (12,000 MB) | One task with 2 CPUs |

The parent `consolidate` rule is a separate single-task request, not the per-event write-through budget. Sensitivity member and experiment consolidation also use the analysis consolidation runtime field but request one CPU per task; the member rule takes its memory request from `hpc_mem_allocation_for_sim_output_processing_mb`. See [time-series consolidation](../workflows/time-series-consolidation.md) for the data flow. These are declared requests, not observations of scheduler placement, elapsed time, or resource usage.

## Guard layers and limits

### Paths across nodes

Submit and reprocess facades call `assert_configs_visible_cross_node` before materialization. For a SLURM locus it rejects supplied config YAMLs and enumerated config paths beneath the resolved system temporary directory. `HHEMT_ALLOW_NODE_LOCAL_CONFIGS=1` acknowledges/bypasses that check, and local locus skips it. This is a path-location heuristic, **not a compute-node mount probe** and not proof that every non-temporary path is shared. Stage inputs on a genuinely shared filesystem.

### CPU threads and allocation size

Snakemake child commands default unset/empty `OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS`, and `MKL_NUM_THREADS` to 1 without overriding user exports or mutating the caller's environment. Solver commands set their own OpenMP count and binding. For `srun`-capable launches in a SLURM job, positive CPU/GPU allocation readings below the request cause refusal; the GPU check applies only to GPU runs. Missing/zero task readings are treated as unavailable evidence, not proof of a zero-sized allocation. These parent-budget checks exclude serial-only adapters and single-allocation mode, where the parent environment describes the pool rather than an individual simulation step.

### GPU binding evidence

The guarded batch-job multi-GPU GRES branch executes a host wrapper once per task before the solver/container command. L1 refuses missing/short per-node GPU counts (exit 99). L2 waits a bounded interval for task records, then checks distinct device identities (exit 98 on sharing). An early watchdog detects known binding-error signatures and terminates the process group.

The consolidated artifact under the scenario's `_status/` preserves records and verdict precedence: `short_step` → `shared_device` → `watchdog_bind_error` → `not_evaluated` → `pass`. Missing measurements are not synthesized passes. Older per-task launches can be classified by a nonempty log's negative signature, but that result is named `pass_by_negative_signature`, never a measured `pass`.

## Verification boundary

No cluster caps, node mounts, scheduler jobs, MPI fabric, or GPU placement were measured for this page. Configuration and source contracts are documented here; actual site correctness requires the generated command, allocation records, and per-task evidence from the target cluster. See [configuration and validation](../concepts/configuration-and-validation.md) before submission.
