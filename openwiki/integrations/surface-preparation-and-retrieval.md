---
type: integration
title: Surface preparation and source retrieval
description: How terrain and footprints enter through local files or a submit-side cache and become offline, solver-neutral products with recorded lineage.
tags: [surface, geospatial, retrieval, footprints, provenance]
verified:
  - by: openwiki/0.9.0
    at: 2026-12-06T05:10:44.247Z
sources:
  - id: openwiki-source-a6e64a9e870fd90853fbe3e5
    resource: repo://src/hhemt/adapters/_triton_family.py
  - id: openwiki-source-21b9d8cf4c93042742d6c138
    resource: repo://src/hhemt/analysis.py
  - id: openwiki-source-4299f1bb81aa9ed1bcd29e14
    resource: repo://src/hhemt/report_renderers/system_overview.py
  - id: openwiki-source-c68df29fd37ac765cd09065e
    resource: repo://src/hhemt/retrieval/fetcher.py
  - id: openwiki-source-c1fb33f86ef1e59c8344efb2
    resource: repo://src/hhemt/surface/aggregate.py
  - id: openwiki-source-b51a8bc30a6bc6410c75a4e0
    resource: repo://src/hhemt/surface/config.py
  - id: openwiki-source-37cdeaa6af1f79bff4553809
    resource: repo://src/hhemt/surface/footprints.py
  - id: openwiki-source-be1c654ceee953221555e535
    resource: repo://src/hhemt/surface/ingest.py
  - id: openwiki-source-27172e4c40cd8a4fbc8244a4
    resource: repo://src/hhemt/surface/locator.py
  - id: openwiki-source-e00d99ce090a80d2b12d082a
    resource: repo://src/hhemt/surface/merge.py
  - id: openwiki-source-25f26cde601e9bd32dbfea9e
    resource: repo://src/hhemt/surface/missing.py
  - id: openwiki-source-b090a203c3c25f86b5dfde63
    resource: repo://src/hhemt/surface/outside_watershed.py
  - id: openwiki-source-9f5f6cd23a0768678401244b
    resource: repo://src/hhemt/surface/record.py
  - id: openwiki-source-d5d0a6039ae6ccd56796a8c7
    resource: repo://src/hhemt/surface/roughness.py
  - id: openwiki-source-bd45fd2d8ae7365075c468df
    resource: repo://src/hhemt/surface/runner.py
  - id: openwiki-source-e683aca44951029a8d9163e4
    resource: repo://src/hhemt/surface/vertical.py
  - id: openwiki-source-e026674a4e4c40d1fa882dd1
    resource: repo://src/hhemt/system.py
generated: { by: "omp", at: "2026-12-06T05:10:44.247Z" }
---

# Surface preparation and source retrieval

## Submit-side retrieval, offline setup

`surface_preparation` is a system-level stanza. Each terrain entry is one precedence rank, even when it resolves to several files. An input names exactly one local path or catalog descriptor. Local terrain requires explicit horizontal and vertical EPSG codes. For a descriptor, explicit values win over catalog or variant defaults; where horizontal CRS is per-file, it comes from the retrieval manifest. A descriptor that leaves the vertical EPSG unknown needs an explicit value.

`Analysis.run` prefetches before writing the workflow, for each system it will run: terrain and footprint descriptors first, then the open-license PROJ grids needed by the resolved terrain references. The retrieval extent is the anchored target grid or the watershed bounds expanded by `fetch_buffer_m`, transformed to EPSG:4326. A request outside declared coverage is refused rather than falling back to another source. Retrieval also checks license declarations and the CRS of downloaded files before publishing them.

The cache is `surface/retrieved/{descriptor}/` under the system directory. The fetcher stages downloads, streams SHA-256 while publishing each file, and publishes `manifest.json` last with per-file digests and CRS references. Submit-side reuse checks the descriptor, request options, bounding-box coverage, and file digests. Setup does not fetch: it requires a nonempty matching manifest, checks that listed paths stay inside the cache, and verifies each digest on ingest. A setup job cannot recover missing or damaged retrieval inputs by redownloading them.

## Terrain: preserve the native lattice before averaging

1. Ingest checks each raster's stored CRS against its declaration. Horizontal reprojection, when needed, uses nearest-neighbor sampling at the native projected size. Vertical reconciliation then transforms valid cell centers with PROJ networking disabled. An explicit offset is used only when the best operation is unavailable; without an offset that case is refused.
2. Merge extends the finest file's lattice over the source and prepared-grid extents. The first valid source in stanza order supplies each cell, and `supplying_source.tif` records its one-based rank. The finest source must omit merge resampling; all other ranks must specify it. The prepared grid uses complete explicit anchors when supplied, otherwise it derives the extent from the finest materialized file at the configured target resolution.
3. The native missing-cell audit distinguishes cells inside the union of source footprints, between footprints but inside their convex hull, and outside the hull. Each cause selects refusal, constant fill, interpolation, or masking. Only the outside class can defer filling until after aggregation. Fills do not become source contributions: their rank stays zero. A `mask` policy requires every selected surface-consuming adapter to support masked cells.
4. Average the masked native terrain onto the prepared grid. Any deferred fill applies only to remaining outside-source gaps. Then apply the watershed policy: `open` leaves the terrain unchanged; `bathtub` writes `wall_elevation` outside the watershed by target-cell center. The result is `surface/dem.tif`.

## Roughness and building footprints

Constant Manning's skips raster roughness. Otherwise the pipeline maps land-cover classes to Manning's n, with configured overrides taking precedence over the lookup table, then averages the mapped values to the native and prepared grids. Unmapped classes are errors. A target cell with no land-cover support is a separate case: `roughness_unsupported` must choose refusal or a positive constant, with no default.

Optional footprint polygons are rasterized by cell center onto the merge lattice and averaged to `surface/footprint_fraction.tif` on the prepared grid. These system products are threshold-free and do not modify the DEM. Each analysis applies its own coverage threshold and writes `adapter_inputs/footprint_coverage.json` with the covered-cell count and largest eight-connected covered area. See [scenario inputs](scenario-inputs-and-swmm.md) for prebuilt surfaces and [configuration and validation](../concepts/configuration-and-validation.md) for capability checks.

## Handoff, reuse, and evidence

System setup prepares the solver-neutral products first. Enabled TRITON-family adapters format them as solver grids, and supported analysis footprint treatments can write a separate adapter-owned DEM. The shared surface runner reuses an existing valid record and present required products unless overwrite is requested; the reuse gate does not compare all input digests for freshness.

Even when no TRITON-family adapter is enabled, setup writes the processed ASCII DEM for SWMM node and boundary placement. Existing ASCII DEMs are retained only when they pass integrity checks (unless overwrite is requested). The system overview reads and displays the processed Manning's raster only if an enabled TRITON-family model uses nonconstant roughness; this display gate is distinct from surface-product preparation, which checks the constant-Manning's switch.

The system log carries processing flags, shapes and CRS codes. `surface/record.json` instead carries ordered stage evidence: input and output digests, operations, and extra records such as missing-cell audits and footprint measurements. Submit-side PROJ prefetch also writes its grid digests into the record at that time; a surface rebuild starts a new record. Record updates validate the payload and replace it atomically, not as a transaction over every raster. See [provenance and publication](provenance-and-publication.md).
