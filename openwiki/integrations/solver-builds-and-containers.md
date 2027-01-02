---
type: integration
title: Solver builds and container identity
description: Native TRITON and SWMM builds, HEC-RAS geometry preparation and stage identity, and transactional verification of partition SIFs.
tags: [solver, compilation, containers, apptainer, identity]
verified:
  - by: openwiki/0.9.0
    at: 2027-01-02T05:35:57.396Z
sources:
  - id: openwiki-source-9b00d480292dea607c832ef8
    resource: repo://containers/README.md
  - id: openwiki-source-193053215eb2d471ac4f675e
    resource: repo://docs/contributing.md
  - id: openwiki-source-89268c2c76dccde01e70ed85
    resource: repo://docs/how-to/compiling-the-solver.md
  - id: openwiki-source-c59fe4336a371ea1052a01dd
    resource: repo://justfile
  - id: openwiki-source-e4e3b234839bf932f2ec7085
    resource: repo://src/hhemt/_compile_venue.py
  - id: openwiki-source-8047fbcee71830876d19eaad
    resource: repo://src/hhemt/adapters/_hecras_family.py
  - id: openwiki-source-a342decbf98cd6d81c16811d
    resource: repo://src/hhemt/adapters/base.py
  - id: openwiki-source-f425baa24a8f3742358b8875
    resource: repo://src/hhemt/adapters/hecras2d.py
  - id: openwiki-source-27aa71ade9d5e148a1f5cfc6
    resource: repo://src/hhemt/adapters/hecras2dpipe.py
  - id: openwiki-source-a1a58a4305a84c6533b8a485
    resource: repo://src/hhemt/adapters/license.py
  - id: openwiki-source-5431e03c2c45d821378132c1
    resource: repo://src/hhemt/adapters/tritonswmm.py
  - id: openwiki-source-15bc8d0cbe6b4bd1d7c8f314
    resource: repo://src/hhemt/cli.py
  - id: openwiki-source-8c5027a2ab5d04823b61b767
    resource: repo://src/hhemt/config/hpc_system.py
  - id: openwiki-source-76507eb2d2ecd573f79f8fd2
    resource: repo://src/hhemt/run_simulation.py
  - id: openwiki-source-92b126da4e4928a37957abfc
    resource: repo://src/hhemt/scenario.py
  - id: openwiki-source-244df0efdde1c09a688f9ce6
    resource: repo://src/hhemt/setup_workflow.py
  - id: openwiki-source-2ab907e5933670879507da45
    resource: repo://src/hhemt/sif/identity.py
  - id: openwiki-source-66329bacc5e41fc7c3fb155e
    resource: repo://src/hhemt/sif/plan.py
  - id: openwiki-source-87fde414d99b546f46eb9f4a
    resource: repo://src/hhemt/sif/preflight.py
  - id: openwiki-source-d9b20f27c2eb53df570245c2
    resource: repo://src/hhemt/sif/recipes/cray-mpich-cpu.def
  - id: openwiki-source-f81cffb2758df3a894444713
    resource: repo://src/hhemt/sif/recipes/cray-mpich-rocm.def
  - id: openwiki-source-f5752a1473003f27f1b15e72
    resource: repo://src/hhemt/sif/recipes/openmpi-cpu.def
  - id: openwiki-source-f4fd1c3741f3025517289950
    resource: repo://src/hhemt/sif/recipes/openmpi-cuda.def
  - id: openwiki-source-7cd78a9884b01094e2e04a2e
    resource: repo://src/hhemt/sif/solver_recipes/hecras-prepare.def
  - id: openwiki-source-bda2f5f6d2d9c00643c31899
    resource: repo://src/hhemt/sif/solver_recipes/hecras-solve.def
  - id: openwiki-source-8bbca6700397a3d803641bab
    resource: repo://src/hhemt/sif/transaction.py
  - id: openwiki-source-e026674a4e4c40d1fa882dd1
    resource: repo://src/hhemt/system.py
  - id: openwiki-source-26a764e36745544ab264a8b2
    resource: repo://src/hhemt/triton_cfg.py
  - id: openwiki-source-5fee4361564019699ffd6a76
    resource: repo://src/hhemt/validation.py
generated: { by: "omp", at: "2027-01-02T05:35:57.396Z" }
---

# Solver builds and container identity

## Native TRITON and SWMM builds

Native setup dispatches `provision` once per enabled adapter. A workflow setup asserts the compiled tier without building it. Direct `python -m hhemt.setup_workflow` invocations can request `--compile-triton-swmm`, `--compile-triton-only`, or `--compile-swmm`: an enabled, requested adapter builds and verifies its tier; an enabled adapter without a request verifies the existing tier. Requests for disabled adapters are skipped. Container mode skips native provisioning, but `--process-system-inputs` still works independently: the image supplies binaries, not the DEM or Manning's raster.

`triton` and `tritonloose` share `--compile-triton-only` and the same native build tier. The flag requests both keys, but only enabled adapters are provisioned. If both are enabled, the first successful provision clears the build request for adapters sharing its tier; the next adapter checks that tier without rebuilding it, even when recompilation was requested.

The test venue is separate from requiring a test tier. `just test-gated` sets `HHEMT_REQUIRE_COMPILE_TIER=1`, making a compile-tier skip a failure, but does not declare `HHEMT_COMPILE_VENUE`. During a pytest test phase, compilation and SWMM execution require a permitted venue; set `HHEMT_COMPILE_VENUE=toolchain` only on a machine permitted to build and run the solver. Ordinary standalone invocations outside a test phase are not subject to that refusal. The compile refusal points to `just check` for a build-free run and names the cluster harness scripts (`submit_suite_uva.sh` and `rerun.sh`) that set the venue for solver-side runs.

GPU hardware and compilation backend belong to the selected HPC partition. `resolve_gpu_target` returns that pair or `(None, None)` when no configured GPU target resolves. Setup explicitly refuses requested GPUs without a resolved backend. A workstation invocation without an HPC profile takes the CPU path. See the [compilation guide](../../docs/how-to/compiling-the-solver.md) for commands and [HPC execution](../operations/hpc-execution.md) for scheduler placement.

The TRITON-only compiler downloads missing source, verifies the source pin, captures solver provenance, and builds the requested CPU/GPU backends. Per-build-directory locking surrounds the backend build/reuse boundary. Existing successful-build markers are not a general content-addressed invalidation system: the operator guide requires deliberate recompilation after relevant source/module changes and warns that remote-URL changes are not independently checked. Native build reuse is therefore weaker than the SIF identity contract below.

For the native coupled build, `TRITONSWMM_extra_c_flags` appends to `-fopenmp` in CMake's C flags for CPU, CUDA, and the other GPU backend. It is empty by default and does not change the TRITON-only compiler. The native coupled link selects the Conda `libstdc++.so.6` by exact soname via `CMAKE_CXX_STANDARD_LIBRARIES`, rather than relying on the executable linker flags that the CUDA link can drop. The compile helper omits this library override in container mode.

A successful native coupled compile writes `build_receipt.json` beside the executable when the clone has a resolvable Git HEAD. The receipt records the commit, executable name, and executable SHA-256. Reusing an existing build does not backfill its receipt.

With `require_launch_provenance` enabled, a `tritonswmm` launch checks provenance immediately before spawning, after the completed-run reuse decision. It resolves the configured pin in the checkout. On the host it records the real executable path and hash and refuses a missing receipt or a receipt whose executable hash or commit differs. In a partition container it records the real SIF path and hash plus the executable path inside the image, not a host receipt or the binary's own hash. The scenario's `logs/launch_record.json` records the evidence and any refusal reasons from the gate.

## HEC-RAS shared geometry is not a solver build

In native setup, `--build-hecras2d`, `--build-hecras2dloose`, and `--build-hecras2dpipe` request terrain and preprocessed geometry for their respective adapters, not compilation of HEC-RAS. Without a request, provisioning checks for a successful shared preparation record and the geometry HDF, and names the flag if those are missing. Events reuse the shared artifacts and preprocess their own plans.

The shared directory is keyed by mesh mode and variable-mesh settings where applicable, prepared grid, HEC-RAS release, inflow source, effective roughness identity, shipped preparation-script digest, and the effective terrain's shape and values after footprint treatment. The land-cover roughness identity includes the prepared roughness raster's hash and class step. The pipe adapter also keys the directory on the SWMM model, supplied supplementary CSVs, pipe translator source, node minimum areas and location overrides, any burial limit, and nonempty exemption and surface-storage maps. A changed effective DEM on the same grid, or a changed preparation script, selects a different directory: run the relevant `--build-hecras*` setup flag before preparing events. Replacing or reimporting a solver image does not perform that geometry build.

The shared build and per-event plan preprocessing run in the user-provisioned Wine `prepare` image. A new shared build requires both `solver_images.<key>` stage entries to be configured, but it executes only `prepare`. An event's native `solve` stage runs `RasUnsteady` in a separate image or a user-installed engine directory; the alternate pipe Wine route runs Ras.exe and refuses an engine directory for that stage. These per-adapter entries identify execution artifacts, not shared geometry freshness, and are distinct from the partition-derived TRITON SIF. The native solve recipe takes the user-supplied Linux solver and adds two MKL vector-math libraries from a pinned, checksum-verified wheel. See [HEC-RAS adapters](hec-ras-adapters.md) for the stage completion checks.

## Images are resolved from identity

`SifIdentity` carries MPI family, accelerator, GPU hardware/backend and Kokkos architecture, TRITON URL and resolved SHA, optional standalone SWMM tag, toolkit SHA, base-image digest, and recipe digest. Its key hashes the full identity; its filename stem contains family/hardware and abbreviated TRITON/toolkit SHAs. The resolver uses `{sif_root}/{family}/{stem}.sif`. Because the filename is less complete than the identity, the manifest and validation gates matter: a plausible filename alone is not proof.

`derive_identity` requires a full running toolkit SHA, derives the image family and partition architecture, resolves the solver pin, and hashes the selected recipe. A wheel-only driver without that Git identity is refused. Four packaged recipe families cover OpenMPI CPU/CUDA and Cray-MPICH CPU/ROCm; `containers/` is operator guidance, not the recipe owner.

The recipe digest covers the complete family recipe text, not just the base image or build argument values. All four recipes now pass `-DCMAKE_C_FLAGS=-O3` to the coupled build for the vendored SWMM C library, alongside their C++ settings. An image built from the earlier recipe has a different identity.

`plan_sif_set` deduplicates identities over all required experiment partitions. It refuses dirty toolkit trees, non-container experiments, incompatible toolkit pins, and identities with queued/submitted producer sentinels. Without force it regards a SIF with its adjacent manifest as already built; that planning shortcut is not the runtime integrity check.

## Transactional publication

`build_transaction` requires `SLURMD_NODENAME`, including when a user already holds an allocation: the build must execute in a job step. It stages a `git archive` of the exact toolkit commit and runs `apptainer build --fakeroot` into a temporary image. Cache, temporary files, and staged source are isolated beneath the identity's `_build` directory.

After a successful build, it reads labels back with `apptainer inspect --json` and compares identity plus expected measured labels. Mismatches retain a `.rejected.*` image for diagnosis instead of publishing it. Build failure removes the temporary image and leaves any prior final image intact.

A passing image is hashed and accompanied by a manifest containing identity, read-back labels, digest, size, host/job information, recipe/build-argument digests, and duration. Publication replaces the image, then its digest sidecar, then its manifest **last**. This is an ordered multi-file transaction, not a single atomic replacement of all three artifacts. A rename failure preserves the built image and raises with a recovery message. Successful publication removes the working directory.

## Runtime preflight and binding

Container preflight recomputes identity for each required partition. It requires the image and manifest, compares manifest identity, rehashes image bytes, and checks recorded identity/TRITON/toolkit labels plus standalone SWMM when declared. The ordinary path refuses missing images; `build_sifs=True` can downgrade that particular absence to a warning so a build pre-step can supply it. Existing corrupt or mismatched images are not thereby accepted. Runtime preflight uses the transaction's recorded label set; the build transaction is where fresh image label inspection occurs.

For the built-in partition-image path, the core resolves the partition SIF and the adapter's executable with `apptainer exec`. It adds the configured GPU flag only in GPU mode and binds the adapter's declared writable output directory. The ordinary executable closure runs before the already-completed gate and before the adapter can prune or pick checkpoints. A refusal at that point leaves those records untouched.

A `LaunchStage` instead can name its own image digest and executable inside that image. The core resolves that digest under the cluster's `container.sif_root` and wraps the stage even in a native analysis. This uses the stage executable, not the partition SIF's `exe_in_sif` lookup or TRITON-specific output bind. Stage-image resolution occurs after the completed gate, once the adapter has supplied the chain.

Both wrappers receive the configured, system, and analysis binds. Serial-only adapters get the bind-only host environment; other adapters also use configured pre-exec modules, optional Cray ABI setup, and library injection.

To file a user-built SIF, run `hhemt import-image PATH --hpc-system-config PROFILE`, then use the printed SHA-256 in `system_config.solver_images[adapter_key][stage_name]`. A stage entry can instead identify a user-installed engine with `engine_dir`, `executable`, and `sha256`. Preflight resolves and rehashes the image or engine file and reports mismatches against the adapter and stage. The engine entry supplies a provisioning route and validation target; the adapter still owns the executable it puts in the launch chain.

Image integrity does not imply solver support for every configuration key. The coupling list, DEM-derived rims, and driven-stage outfalls are separate feature gates; the Norfolk commit `bc7936957a20` appears in each corresponding container allowlist. The driven-stage check requires the image's recorded TRITON SHA to equal the configured pin and be explicitly listed, not merely be newer. This is not approval for unrelated switches such as a per-node manhole table.

Scenario preparation checks each requested diagnostic or coupling option that would write a TRITON CFG line. For these options, a native build needs the checkout's `src/config_utils.h` to read the key; a container needs its recorded TRITON SHA to equal the system pin and belong to the option's allowlist. The lists for `swmm_node_volume_exact`, `swmm_slot_full_area_flow`, and `swmm_diagnostic_conduit_momentum` are empty, so setting any of them currently refuses the container route even when image identity passes. This is a capability check, not a numerical grade.

## Reproduction and verification limits

[Experiment reproduction](../workflows/experiment-reproduction.md) covers carried identities and bundles; [sensitivity experiments](../workflows/sensitivity-and-synthetic-experiments.md) explains why a matrix can need multiple partition images. [Testing and development](../operations/testing-and-development.md) covers permitted compile venues.

No compilation, Apptainer build/inspection, GPU run, or SLURM submission was exercised for this page. The concrete gates described above are grounded in implementation, not a live compatibility certification for a cluster or image.
