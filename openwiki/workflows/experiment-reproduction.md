---
type: workflow
title: Case studies and DOI reproduction
description: Run a portable experiment definition or reproduce a published bundle, from toolkit pins and launch preparation to input materialization, target HPC profiles, and validation limits.
tags: [reproducibility, doi, case-study, bundle, container]
verified:
  - by: openwiki/0.9.0
    at: 2027-01-02T05:35:57.396Z
sources:
  - id: openwiki-source-7a81d87b7263dea117027463
    resource: repo://docs/how-to/doi-roundtrip-e2e.md
  - id: openwiki-source-dd57620d9cc3d063f1be32a1
    resource: repo://docs/how-to/running-an-experiment-definition.md
  - id: openwiki-source-8047fbcee71830876d19eaad
    resource: repo://src/hhemt/adapters/_hecras_family.py
  - id: openwiki-source-21b9d8cf4c93042742d6c138
    resource: repo://src/hhemt/analysis.py
  - id: openwiki-source-1e6bf8fb0554c9f030b787ad
    resource: repo://src/hhemt/bundle/__init__.py
  - id: openwiki-source-a894331b70fe7231b86aa5ca
    resource: repo://src/hhemt/bundle/_archive.py
  - id: openwiki-source-ea7b56af0faf7307f82de86d
    resource: repo://src/hhemt/bundle/_emit.py
  - id: openwiki-source-8ff8b8461603e28cd76778f9
    resource: repo://src/hhemt/bundle/_path_policy.py
  - id: openwiki-source-2a8f0de7a696992562ec0be3
    resource: repo://src/hhemt/bundle/_reprex_gate.py
  - id: openwiki-source-e94703da1784a74c27edf7bb
    resource: repo://src/hhemt/bundle/_reprex.py
  - id: openwiki-source-503a9ab885e58522492ef290
    resource: repo://src/hhemt/bundle/_sheet.py
  - id: openwiki-source-84f2133a4654ea7ea78b4b50
    resource: repo://src/hhemt/config/analysis.py
  - id: openwiki-source-ec1fb0008359ece71e749910
    resource: repo://src/hhemt/config/reprex_taxonomy.py
  - id: openwiki-source-88825e64a5247cf5e2aa69d7
    resource: repo://src/hhemt/config/system.py
  - id: openwiki-source-d09e93f9eb5acb46f8a03c17
    resource: repo://src/hhemt/experiment_definition.py
  - id: openwiki-source-4acf236050b6b0f83a798bc5
    resource: repo://src/hhemt/experiments.py
  - id: openwiki-source-2ab907e5933670879507da45
    resource: repo://src/hhemt/sif/identity.py
generated: { by: "omp", at: "2027-01-02T05:35:57.396Z" }
---

# Case studies and DOI reproduction

## Run an experiment definition

`hhemt run-experiment --experiment DIR --cluster CLUSTER` reads `DIR/experiment.yaml` for the system and analysis configs, declared inputs, cluster-specific HPC profile, container declaration, and toolkit pin. It checks the pin before building the case and requires explicit confirmation for descriptor overrides; use `--yes` for a non-interactive override.

For preparation without solve, add `--prepare-launch-inputs`. With one configured adapter, the key is optional; with several, add `--prepare-launch-inputs-model KEY`. Omitting a required key, naming an unregistered or unlisted key, or passing the selector without the preparation flag is a configuration error (exit 2). The last case is rejected before loading the definition; selection against the configured adapter list follows the pin check and override gate.

Preparation runs stage 0 for the selected adapter on each non-removed scenario and records its verdict and file hashes in the analysis-level `launch_inputs_prepared.json`, without marking the scenario solved. With `--dry-run`, the command still checks the definition, overrides, and adapter selection but skips stage preparation.

## Two acquisition paths

`TRITON_SWMM_experiment.from_case_study` starts from case metadata and system/analysis templates. It resolves data paths, acquires the case's HydroShare/Zenodo payload, fills the configurations, and constructs an experiment. The caller supplies a required `hhemt_sha` for the generated analysis; case selection is not restoration of a previously rendered bundle. Existing case data can be reused unless re-download is requested.

`from_doi` instead fetches a published runnable reprex bundle, extracts it, reconstitutes its config pair and declared inputs, resolves target image requirements, and constructs an experiment. `from_bundle_zip` joins the same post-extraction path for a local archive. Ingest does not itself submit the ensemble, although missing container images can trigger a foreground build DAG.

## DOI/PID ingest sequence

The API requires a DOI or PID and explicitly accepts only `zenodo` or `hydroshare`. It uses a supplied target directory or creates a temporary one. The fetch path requires a single candidate bundle ZIP and optionally verifies `expected_sha256` before extraction.

For HydroShare, when a resource ID is available and the listing exposes exactly one ZIP with a checksum, ingest downloads that file directly rather than waiting for a BagIt archive. It verifies a listed plain MD5. If the listing instead has a multipart checksum, the direct fetch requires `--sha256`; the ZIP is verified against that pin before extraction.

HydroShare's BagIt fallback polls archive readiness for 600 seconds by default. `HHEMT_HYDROSHARE_BAG_TIMEOUT_S` accepts a positive finite number of seconds; a readiness timeout reports the resource and the last bag status and task ID. This bounds readiness polling, not the duration of an individual request or the whole ingest.

On the fallback route, ingest validates the BagIt payload before selecting the ZIP. A bare ZIP pin does not bypass full BagIt validation or make multipart MD5 entries acceptable. By contrast, case acquisition with a non-empty per-file SHA-256 manifest checks BagIt completeness, then verifies the declared payload digests.

The post-extraction gate runs in this order:

1. `Bundle.from_directory` checks the manifest, exact local bundle schema compatibility, and the member-bundle layout floor.
2. The crate must identify a runnable workflow through `mainEntity`.
3. System and analysis configurations are reconstituted with bundle-relative inputs rebased to the extracted root. Software defaults to a writable `software/` below that root unless overridden.
4. Declared input paths must materialize before model construction. Missing by-reference inputs with `contentUrl` are downloaded and hash-checked; restricted/unfetchable entries fail with citation and placement instructions rather than substituting data.
5. An explicitly supplied reproducer HPC config is resolved; it is never inferred from an environment variable.
6. Container images are resolved/rebuilt and a derived HPC config points at the resolved SIF root.
7. The experiment is constructed and, when validation is enabled, `analysis.validate().raise_if_invalid()` runs.

These are ingest guards, not a claim that every low-level archive or bundle read materializes missing inputs. A render-only bundle reader has a different responsibility.

### Nested surface inputs

The same path policy drives bundle emission, rebasing, and the ingest existence check. Alongside top-level inputs, it visits local terrain sources (`surface_preparation.sources[*].path`), the optional local footprint file (`surface_preparation.footprints.path`), adapter-keyed directories (`prebuilt_model_directories.{*}.path`), the configured initial-condition raster (`initial_condition.path`) or polygons (`initial_condition.polygons`), and HEC-RAS mesh vector inputs (`hecras_mesh.breaklines[*].path` and `hecras_mesh.refinement_regions[*].path`). Relative values become absolute under the extracted root. A descriptor-backed source has no local `.path` to materialize at ingest; its retrieval belongs to the ensemble's submission prefetch, not this gate.

A missing nested path follows the same `input_deposit` lookup as a top-level path: the rebased absolute target must match the deposit's bundle-relative location. A directly fetchable input is downloaded to that location with the manifest's digest pin when present. Otherwise ingest reports the missing path and available citation before constructing the config models. An existing shapefile without its required `.shx` or `.dbf` sidecar is rejected as unreadable.

An enabled sweep also uses the shared sheet reader during ingest. Relative Path cells resolve against the bundle root (against the analysis directory outside a bundle), not the working directory. Missing cell inputs enter the same deposit lookup with the member and column in the diagnostic; existing shapefiles receive the same sidecar check.

Operator forms, with real identifiers and local profile substituted:

```sh
hhemt ingest --doi DOI --host zenodo --target-dir TARGET --hpc-system-config YOUR_HPC.yaml
hhemt run --system-config RECONSTITUTED_SYSTEM.yaml --analysis-config RECONSTITUTED_ANALYSIS.yaml --hpc-system-config YOUR_HPC.yaml
```

For sandbox deposits, use the same `HHEMT_ZENODO_BASE_URL` on deposit and fetch. HydroShare DOI minting is a web-UI step after upload. The operator guide notes that ingest's printed run suggestion omits the HPC-config flag; carry it explicitly for batch execution.

The operator guide documents a live Zenodo sandbox deposit and ingest followed by `hhemt run --dry-run`, not a rerun of the sweep. Its separate lightweight Zenodo round trip checks fetched ZIP bytes, and the HydroShare round trip stages and fetches a ZIP; neither executes a simulation. These are documented procedures, not tests run for this update.

## Trust and extraction limits

Only ingest deposits you trust: later execution derives shell commands from fetched configurations. A matching SHA-256 pins transferred bytes, not the authority or safety of those bytes. Obtain a pin through an independent trusted channel when integrity matters.

The reprex extractor replaces an existing extraction destination, but refuses a destination containing the ZIP, the user's home, or the current working directory/its ancestors. The underlying threaded extractor uses `ZipFile.extract` sanitization, groups archive members that sanitize to the same target to preserve archive order, and propagates extraction failures. This is not a sandbox or authenticity check. Its optional missing-or-resized optimization trusts file size and preserves same-size edits; do not confuse that with digest verification.

## What travels with the experiment

| Reprex bucket | Fields and reproduction consequence |
| --- | --- |
| Experiment | Keep `hecras_mesh`, `hecras_mannings`, `hecras_equation_set`, `hecras_pipe_equation_set`, and the pipe node area, location, and inlet burial settings. Keep `hecras_pipe_surface_storage_node_area_m2`: it selects which named ponds are held on the 2D surface instead of in the pipe network. Breakline and refinement-region files travel under the nested path policy above. |
| Experiment | Keep `solver_images`: the per-adapter, per-stage declarations pin the executable or image digest. The declaration does not package the engine directory or guarantee the corresponding SIF exists on the target. |
| Experiment | Keep coupled capture switches and diagnostic links, node-volume and exchange-hold settings, conduit attribution and node tracing, hydraulic hypothesis switches including `swmm_stock_ponding` and `swmm_flood_head_cap`, coupling interval/lag, substep and flood booking, report step, solver C flags, and launch-evidence settings `require_launch_provenance` and `hecras_solve_requires_launch_manifest`. These control the run, the evidence it requires, or the outputs it produces. |
| Experiment | Keep the coupled solver's node-area, end-of-step exchange, exact node-volume, and slot flow-area switches, and its conduit momentum capture setting. `swmm_allow_ungraded_coupling_interval` is also an experiment setting: it allows SLOT with a coupling interval above 1 and labels consolidated results as ungraded. |
| HPC | `hecras_threads`, `n_omp_threads`, `prepare_runtime_min`, `hpc_time_min_per_sim`, queue and retry controls are carried settings that the reproducer can revisit for the target; the real HPC profile is external. The per-scenario consolidation memory and runtime fields are also HPC settings, unlike `toggle_consolidate_timeseries`, which is an experiment setting. |

Stage assets are separate from ingest's standard SIF matrix rebuild. Obtain the Wine preparation SIF externally and file it under the target `container.sif_root` with `hhemt import-image`. Supply the solve SIF the same way, or install the native engine where the solve entry can resolve it. Stage verification hashes the actual image or executable against the declared pin and reports the adapter and stage on mismatch. This requirement can apply even when the analysis is marked `native`, since a launch stage can name its own image.

## The reproducer owns the HPC profile

A real `hpc_system_config` is external target-local input. A scrubbed template is guidance, not the producer's allocation or a usable substitute for the target cluster's partitions. Container ingest refuses a missing profile or absent `sif_manifests` and checks that carried `(mpi_family, accel, gpu_hardware)` identities cover every required matrix partition before attempting a build.

For each carried image, ingest retains a file whose adjacent manifest records the carried digest. Otherwise it plans a rebuild at the carried identity. That rebuild requires the running checkout's commit to match the carried `hhemt_sha`, an explicit SIF build config, and no live producer sentinel for the identity. It runs the standard build DAG in the foreground, refuses nonzero exit or missing resulting manifests, and writes a derived HPC configuration without changing the user's original file.

**Presence/manifest reuse is weaker than byte verification:** the ingest reuse branch compares the manifest digest, whereas reprex's SIF check hashes the image itself. Matching image bytes still do not establish host MPI/driver/hardware equivalence or numerical identity.

## What reprex check proves

```sh
hhemt reprex check --bundle BUNDLE_DIR --reprex-config YOUR_REPREX.yaml --hpc-system-config YOUR_HPC.yaml
```

The check finds a crate SIF reference and requires its digest to match a locally resolved image. Missing or mismatched referenced images raise `ProcessingError`; no signature check runs (`sif_signature_ok` is always `None`). No reference is not sufficient to infer native execution: a manifest announcing container mode without a reference produces `sif_verified=None`; absent/unreadable container indicators can still give the vacuous `True` branch.

Next, the check reconstitutes configs, optionally redirects only output `analysis_dir` to scratch, overlays target partition selectors, and runs preflight. If full preflight raises, it falls back to isolated per-member row-cap checking. `runnable` means **no extracted sensitivity row-cap problem pairs**, not successful simulation, complete validation, or identical outputs. Partition amendments are `validated` only when a deterministic target lookup exists; resource replacements remain advisory decisions.

The consume-side producer-information scan is informational. Emit-time scanning is a hard gate using generic patterns, producer config/login values, and an optional private blocklist. Current scanner code handles text, decoded text arrays, and supported binary/container scanning; do not rely on older guide prose claiming that all binary members are outside the scan. An unusable configured private list fails the gate; an absent list means that layer was not checked. No scan establishes safety for executing a fetched workflow.

For HDF5/NetCDF4, the privacy scan distinguishes numeric data from metadata and text to reduce false positives from scientific arrays. An unreadable structure falls back to scanning the whole member. This is a producer-information diagnostic, not a guarantee that the archive is free of sensitive data.

## Related pages

- [Reporting and portable bundles](reporting-and-portable-bundles.md): emission, SWMM model-referenced files, and render-only use.
- [Solver builds and containers](../integrations/solver-builds-and-containers.md): image identity and build machinery.
- [Provenance and publication](../integrations/provenance-and-publication.md): deposit and evidence ownership.
- [Surface preparation and retrieval](../integrations/surface-preparation-and-retrieval.md): submit-side descriptor retrieval and setup-side ingestion.
- [Quickstart](../quickstart.md): task routing.

No deposit, remote acquisition, image build, reprex check, or solver execution was performed for this page.
