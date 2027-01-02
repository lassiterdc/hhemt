---
type: integration
title: Provenance, licenses, publication, and transfers
description: How consolidated analyses acquire RO-Crate provenance, how publication consumes archived licensing, and how Globus transports results.
tags: [provenance, ro-crate, publication, licensing, globus]
verified:
  - by: openwiki/0.9.0
    at: 2027-01-02T05:35:57.396Z
sources:
  - id: openwiki-source-d6a9eb56960e984a3cd0cce3
    resource: repo://CITATION.cff
  - id: openwiki-source-7a81d87b7263dea117027463
    resource: repo://docs/how-to/doi-roundtrip-e2e.md
  - id: openwiki-source-3ec2ec210b257aa5c573d15b
    resource: repo://docs/index.md
  - id: openwiki-source-a1a58a4305a84c6533b8a485
    resource: repo://src/hhemt/adapters/license.py
  - id: openwiki-source-21b9d8cf4c93042742d6c138
    resource: repo://src/hhemt/analysis.py
  - id: openwiki-source-ea7b56af0faf7307f82de86d
    resource: repo://src/hhemt/bundle/_emit.py
  - id: openwiki-source-4f89e2f29a238af7aa2648fe
    resource: repo://src/hhemt/comparison.py
  - id: openwiki-source-84f2133a4654ea7ea78b4b50
    resource: repo://src/hhemt/config/analysis.py
  - id: openwiki-source-36d65f12e05a99a16e66e8db
    resource: repo://src/hhemt/globus_transfer.py
  - id: openwiki-source-cdb06fae94a673beaa807df4
    resource: repo://src/hhemt/metadata.py
  - id: openwiki-source-307087f14bd0c7a3cde6ea8d
    resource: repo://src/hhemt/processing_analysis.py
  - id: openwiki-source-5b9f5518b8c292c67f0c089e
    resource: repo://src/hhemt/provenance.py
  - id: openwiki-source-769d371100f2111b21c29fd2
    resource: repo://src/hhemt/publishing.py
  - id: openwiki-source-76507eb2d2ecd573f79f8fd2
    resource: repo://src/hhemt/run_simulation.py
  - id: openwiki-source-2ab907e5933670879507da45
    resource: repo://src/hhemt/sif/identity.py
  - id: openwiki-source-9f5f6cd23a0768678401244b
    resource: repo://src/hhemt/surface/record.py
  - id: openwiki-source-bd45fd2d8ae7365075c468df
    resource: repo://src/hhemt/surface/runner.py
  - id: openwiki-source-e026674a4e4c40d1fa882dd1
    resource: repo://src/hhemt/system.py
  - id: openwiki-source-5fee4361564019699ffd6a76
    resource: repo://src/hhemt/validation.py
generated: { by: "omp", at: "2027-01-02T05:35:57.396Z" }
---

# Provenance, licenses, publication, and transfers

## Ownership and artifact flow

Consolidation owns provenance emission; publication consumes it rather than retroactively changing the archive. The analysis consolidation path gathers the variables and attributes actually emitted, calls `emit_provenance`, embeds its core on the DataTree, writes the summary store, and writes the full graph beside it as `ro-crate-metadata.json`. This keeps variable descriptions aligned with the stored products, rather than merely the static vocabulary. See [output data model](../concepts/output-data-model.md).

`emit_provenance` reads the analysis log without modifying it. It creates per-member/event/model `CreateAction` entities linking input objects, output results, the toolkit, and an optional SIF identity, and records the selected runoff source. Submission time and node come from persisted log fields, not a fresh emission timestamp. The function returns an allowlisted embedded core and the full sidecar graph. When no SIF spec is supplied, the emitter uses the setup digest in the system log if available; it does not invent a download URL or imply that every run used a container.

The activity ID is `#run-{member_id}-{event_iloc}-{adapter_key}`. The member segment is empty for regular analyses and uses the member's full configured analysis ID otherwise. The last segment is the enabled adapter key (`swmm`, for example), not the persisted tree family (`swmm_only`). If a scenario directory has already been cleared, the emitter recovers its output names from the retained scenario record.

Canonical JSON-LD fixes context, entity ordering, and key ordering. The core excludes volatile provenance properties. Sidecar writes compare parsed content and atomically replace only changed content, preserving bytes and mtime on an unchanged re-emission. This is deterministic serialization of recorded inputs, not a claim that different executions have identical provenance.

## Evidence for a coupled solver launch

A successful coupled-solver compile writes `build_receipt.json` beside the backend executable when the executable exists and the clone's Git `HEAD` resolves. The receipt records the full commit, executable name, and SHA-256 of the executable bytes. Reusing an existing build is not a new compilation or a way to backfill a receipt.

Set `require_launch_provenance: true` in the analysis to check actual `tritonswmm` spawns. It defaults off. Preflight requires the coupled model and a system `TRITONSWMM_branch_key`. After the completed-run reuse check and immediately before spawn, the gate resolves that pin in the clone and writes `launch_record.json` in the scenario log directory. Reused runs do not write a new record.

- **Host:** Records the executable's resolved path and SHA-256 and includes its adjacent build receipt. A missing executable or receipt, a digest mismatch, or a receipt commit that differs from the resolved pin refuses the spawn. An absent or unresolvable pin also refuses it. The record holds the refusal reasons.
- **Container:** Records the resolved SIF path and SHA-256 and the executable path inside it. A missing image or unresolvable pin refuses the spawn. The gate does not hash the executable inside the image, compare it with a host receipt, or verify that the image was built from the pinned commit.

The build receipt and launch record document the local executable build and attempted spawn, not solver completion. They are not inputs to the normal RO-Crate emitter and are not selected by the default data deposit. For archive and deposit evidence, consult the crate and the published record, respectively.

## License is an archived contract

`publish_analysis` requires a recognizable license already declared by the crate. It normalizes configured and archived licenses to records, including SPDX vocabulary licenses and custom details-file licenses, and refuses mismatches before depositing. `override_dataset_license` asserts the expected archived SPDX identifier; it is not a rewrite operation.

If the configuration was accidentally edited, restore the terms the archive already carries. For an intentional license change, set the new terms and regenerate consolidation with `reprocess(start_with='consolidate', regenerate_existing=True)` before publishing. The failure message explicitly requires regeneration rather than assuming that a normal consolidation revisit rewrites an existing store.

Solver terms are separate from the deposited dataset license. Preflight derives each enabled adapter's configured stage routes: source build, container image, or explicitly configured engine. Every declared program must permit at least one of those routes; where required, the recorded acceptance must match the exact terms version. A configured stage image or engine is rehashed during preflight.

The crate records program declarations and each run's configuration-derived routes in stage order (a scalar for one stage). This does not by itself archive the resolved stage image or engine digests. A separate `emit_provenance(user_supplied_binaries=...)` argument emits the SHA-256 of an explicitly passed executable, not its path or bytes; normal consolidation does not pass it. The optional system-log SIF digest is separate from those stage routes. None of these records grants redistribution rights.

For prebuilt model directories, the crate records declared contents and per-dataset licenses without the directory's local path. A successful publication reports each `unknown` prebuilt dataset license as a finding, not a refusal. It also reports user-supplied surface layers with no license set; descriptor-backed layers and explicitly stated `unknown` layer licenses are excluded from that finding. The archived license check for the deposit still applies.

Surface preparation keeps a separate system record. Each stage records checksummed inputs and outputs and the operations between them; the record can also hold PROJ-grid digests, missing-value audits, footprint coverage, and the observed, acknowledged and unknown input data years. Each stage is validated before atomic replacement. See [surface preparation and retrieval](surface-preparation-and-retrieval.md).

For [surface comparisons](../integrations/hec-ras-adapters.md), the separate analysis record `adapter_inputs/<key>/terrain.json` names and hashes the effective DEM against which that adapter's depths are interpreted. The reader refuses an absent record, a missing or changed raster, or a raster off the prepared grid. This identifies the terrain used for comparison; it does not attest a solver launch, grade the numerical result, or identify the deposited archive.

## Deposit units and target boundaries

Three identifiers serve different purposes:

| Identifier | What it identifies |
|---|---|
| Software DOI | `CITATION.cff` carries the Zenodo concept DOI; the [release DOI table](../../docs/index.md) lists version DOIs for pinning a specific toolkit release. |
| Data DOI | The default deposit: consolidated output, crate sidecar, and configs. |
| Runnable DOI | The emitted reprex ZIP in a deposit intended for `hhemt ingest`, not a re-zipped report directory. |

`publish_analysis` selects the analysis-directory deposit set by default. It also accepts a freshly emitted reprex-bundle ZIP or an explicit artifact `Path`. Staging lives under `TMPDIR` when supplied, otherwise under the analysis directory. Size validation reports documented platform limits and warns without blocking; a subsequent storage-related `PublishError` can be reframed using the measured size. These are documented limits, not a live quota query.

For the default data deposit, `_deposit_set` emits the config pair in temporary upload staging using the render bundle's relative-path writer. Paths are analysis-relative, system-relative or under `external/`; forced-dot fields become `.` and software directories become null. The live working configs remain untouched. If two distinct files map to the same config path, publication refuses before uploading.

| Target | Implemented sequence | Result and limits |
|---|---|---|
| Zenodo | Create draft → set native InvenioRDM metadata → initialize/upload/commit each file → publish → read minted DOI | Uses `HHEMT_ZENODO_TOKEN`; `HHEMT_ZENODO_BASE_URL` selects another host such as the sandbox. Directories are zipped for upload. |
| HydroShare | Create resource → upload → set rights and optional software relation → save → make public | Uses `HHEMT_HYDROSHARE_USERNAME` and `HHEMT_HYDROSHARE_PASSWORD`; returns `data_doi: null` and instructions to mint a DOI in the web UI. |

Zenodo records the data-to-software relation when given a software DOI. It reads the minted data DOI from the publish response, falling back to the published record if the response omits it. For a Zenodo software DOI it then attempts the reciprocal `IsSourceOf` update. That update is best-effort, not a condition for the already-published data record.

HydroShare records the data-to-software relation only if the creating call supplies `software_doi`. Use **Publish** on the returned resource page to mint the DOI; calling toolkit publication again would create a different resource. Zenodo applies supplied creators, whereas HydroShare warns that it uses the account's author metadata and leaves author edits to the operator.

Fetching a runnable deposit and verifying it are separate from running the experiment. `hhemt ingest --sha256` rejects a byte mismatch against an independently obtained ZIP digest; it neither authenticates the record nor makes fetched configuration safe to execute. The lightweight Zenodo sandbox round trip tests deposit and fetch by comparing ZIP bytes without a simulation.

These are implementation contracts, not live-service verification. No remote deposit, authentication, DOI registration, or solver execution was exercised while preparing this page. Consult the maintained [publishing guide](../../docs/how-to/publishing.md) for operator command forms and [experiment reproduction](../workflows/experiment-reproduction.md) for runnable deposits.

## Globus is transport, not publication

`GlobusTransferManager.transfer` puts all configured source/destination items into one task, with optional file and directory exclusions. A policy-related authorization error triggers one forced reauthentication using the domains required by the endpoint, then one resubmission. Other transfer API errors propagate.

`wait` polls until success; failed or cancelled tasks raise `GlobusTransferError`, and an optional local timeout raises `TimeoutError`. OAuth tokens are stored in `~/.globus_tokens.json`, with refresh-token support and mapped-collection data-access scopes. Initial authentication prints an authorize URL and requests the returned code. Transport completion does not mint a DOI or establish scientific reproducibility.

For the archive transported or deposited, see [reporting and portable bundles](../workflows/reporting-and-portable-bundles.md).

## Source map

- `src/hhemt/processing_analysis.py`: consolidation emission and persistence boundary.
- `src/hhemt/provenance.py`, `src/hhemt/metadata.py`: graph construction, partitioning, canonicalization, and sidecar writes.
- `src/hhemt/publishing.py`: license refusal, deposit selection, target adapters, and size reporting.
- `src/hhemt/globus_transfer.py`, `src/hhemt/config/globus.py`: transfer task lifecycle and configuration.
