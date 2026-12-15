# Compile the solver

## Goal

Build the TRITON-SWMM solver once on the machine that runs your simulations, so that the setup step of every analysis finds the solver.

## Prerequisites

- A working [installation](installation.md) with the `hhemt` environment activated.
- `git` and `make` on your `PATH`. The operating system provides both. The conda environment provides the compiler, `cmake`, and MPI.

## Key references

- [Diagnosing a failed analysis](diagnosing-a-failed-run.md) reads the `_status/` ladder and the logs.
- [HPC-profile setup](hpc-profile-setup.md) describes the GPU hardware entry and the modules that a build uses.
- [Configuration schema](../reference/config-schema.md) lists the `toggle_*` and `TRITONSWMM_*` fields.

## Compilation as a separate step

In native mode, the default `execution_environment: native`, an analysis executes the solver under `TRITONSWMM_software_directory` of your system config. The setup step of every analysis checks that each enabled model is compiled there and stops with an error when a model is missing. The setup step never compiles. You run the build once per machine and once per GPU target, and later calls skip a backend whose build succeeded.

The system config fields that select the models and the source location look like this.

```yaml
TRITONSWMM_software_directory: /path/to/triton
TRITONSWMM_git_URL: https://code.ornl.gov/hydro/triton.git
```

In container mode the solver ships inside the image, and [Building container images](building-container-images.md) covers the images.

## On a workstation

Compile with the standalone setup command. The command takes the same system and analysis configs as an analysis.

```bash
python -m hhemt.setup_workflow \
    --system-config my_system.yaml \
    --analysis-config my_analysis.yaml \
    --compile-triton-swmm
```

On first use the command clones the pinned TRITON-SWMM source into `TRITONSWMM_software_directory`, writes a build script named `compile_cpu.sh` into your system directory, and runs the script. A build takes a few minutes. The command prints `[CPU] ✓ Compilation successful!` when the build finishes. After a failure the command prints `[CPU] ✗ Compilation failed` and the path of the log to read. An existing build makes the command print `[CPU] Already compiled successfully (skipping)` and return at once.

Pass one flag for each model that the analysis's `adapter_keys` lists.

| Adapter key | Command-line flag |
|---|---|
| `tritonswmm` | `--compile-triton-swmm` |
| `triton` | `--compile-triton-only` |
| `swmm` | `--compile-swmm` |
| `tritonloose` | `--compile-triton-only` |
| `hecras2dpipe` | `--build-hecras2dpipe` |

The `tritonloose` adapter runs the TRITON-only binary, so `tritonloose` takes the same flag and the same build as `triton`. A build for either serves both.

Run the same command again to list the built backends. The command skips and reports a backend whose build succeeded.

## On a cluster

An analysis on a GPU partition needs a GPU build keyed to the partition. The partition entry in your HPC system profile sets the GPU architecture and backend, as [Choose a partition](hpc-profile-setup.md#choose-a-partition) describes. The build script loads the environment modules that the profile lists. The command reads the profile only when you pass `--hpc-system-config`, and without the flag the command builds the CPU backend alone. A cluster build takes the profile and the partition that `hpc_ensemble_partition` of your analysis config names.

```bash
python -m hhemt.setup_workflow \
    --system-config my_system.yaml \
    --analysis-config my_analysis.yaml \
    --hpc-system-config hpc_system_config_uva.yaml \
    --target-partition gpu-a6000 \
    --compile-triton-swmm
```

Add `--compile-triton-only` or `--compile-swmm` for the other models that you enabled. The command builds the CPU backend and, when the partition declares a `gpu_compilation_backend`, the GPU backend as well. Each backend gets a directory under `TRITONSWMM_software_directory`, named `build_tritonswmm_cpu` or `build_tritonswmm_gpu_{gpu_hardware}`. Run the command once per GPU partition that you submit to. A CPU partition needs only the CPU build. A second call also lists the built backends, because the command skips a backend whose build succeeded.

An [experiment definition](running-an-experiment-definition.md) supplies the config paths as the resolved copies that `hhemt run-experiment --dry-run` writes to `$SCRATCH_DIR/resolved_configs/`.

## Recompilation triggers

The check of an analysis reads the log that the build left in the build directory and asks whether the build succeeded. The check compares no value against your config or the source pin, so a change to either needs your action.

- **You changed `TRITONSWMM_branch_key`.** Remove the clone at `TRITONSWMM_software_directory` and compile again. The build directories live inside the clone. A compile refuses to proceed while the checkout of the clone disagrees with the pin, and the message names the directory to remove.
- **You changed `TRITONSWMM_git_URL`.** Remove the clone the same way. No check compares the remote of the clone against the config, so a clone from the old URL with a checkout that matches the pin is reused silently.
- **You will submit to a GPU partition whose `gpu_hardware` has no build.** Compile with that partition as `--target-partition`. The new build lands in a separate directory, and the existing builds stay untouched.
- **You want an existing backend rebuilt** after a change to the modules that the profile loads, or because a build is suspect. Pass `--recompile-if-already-done` to the command.

No other change calls for a rebuild. Updating hhemt, changing `execution_mode` or `multi_sim_run_method`, editing the analysis config, and `hhemt run --mode fresh` all leave the build in place. Under `--mode`, the value `fresh` clears the analysis directory. The build lives under the software directory.

## Build the HEC-RAS terrain and geometry

The `hecras2d` adapter compiles no solver. The build of the adapter is the terrain and the meshed, preprocessed geometry. The preparation image makes the build once per system and mesh setting, so every event copies the build and preprocesses only the plan of that event. Run setup with `--build-hecras2d` to make the build. Any other call asserts that the build exists and stops with the same flag in the message.

The build needs the preparation image and the native-solver entry named in `solver_images` under `hecras2d`, as `prepare` and `solve`, and `hecras_mesh.mode: grid_matched`. The image holds the Wine prefix tarball at `/opt/hhemt/hecras/prefix.tgz`. A `solve` image holds the native solver folder of the HEC-RAS 7.0.2 installer at `/opt/hhemt/hecras/Linux/Linux`. A `solve` engine entry names that folder as `engine_dir`.

The measured behaviour of HEC-RAS 7.0.2 limits the input that the adapter accepts. The adapter refuses the variable mesh, because `pythonnet` fails to start under Wine. The adapter refuses a supplied initial-water raster, because the solver ignores an initial-condition results file. The adapter refuses rain on the grid, because no precipitation values were written. Open-water seeding is the one initial-water source the adapter declares, as one Initial Conditions Point per open-water polygon. The text form of that record is not written yet, so an analysis that seeds stops when the inputs of the event are built.

The `hecras2dloose` adapter is the HEC-RAS counterpart to `tritonloose`. Stock SWMM routes the network with `ALLOW_PONDING` set to NO, and the flooding of each node enters HEC-RAS in the cell that holds the node. No water returns to the network. The adapter takes the same measured limits as `hecras2d`, and needs the same `solver_images` entries and `hecras_mesh` stanza under the key `hecras2dloose`. Make the build with `--build-hecras2dloose`. The build is separate from the `hecras2d` build, because the geometry holds one inflow line in every cell that holds a node, where `hecras2d` holds one only at the outlets that subcatchments drain to. When an analysis lists `tritonloose` and `hecras2dloose` together, one loose SWMM run per event serves both.

The `hecras2dpipe` adapter couples the HEC-RAS 2D surface to the SWMM pipe network and translates the network into a HEC-RAS pipe network. The adapter takes the same measured limits as `hecras2d`, and needs the same `solver_images` entries and `hecras_mesh` stanza under the key `hecras2dpipe`. Make the build with `--build-hecras2dpipe`. The adapter declares the `pipe_network` supplementary input in `supplementary_inputs` of the system config, with one CSV for each type of network element. The adapter consolidates results in the `hecras2dpipe/swmm_node` and `hecras2dpipe/swmm_link` groups.

## If an analysis stops at setup

An analysis stops at the first step when the setup check finds a model that is not compiled. [Diagnosing a failed analysis](diagnosing-a-failed-run.md#setup-says-a-model-is-enabled-but-not-compiled) shows the line that the setup check leaves in the setup log and the remedy. The compile on this page for your machine satisfies the check.
