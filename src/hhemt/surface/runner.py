"""Typed input references and atomic preparation-stage provenance publication.

These stage primitives preserve prior stages, grid checksums and missing-value
figures. Every checksum is computed from the actual file; configured, metadata-
read, explicitly unknown and absent data years remain distinguishable.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from hhemt.surface.record import (
    SurfaceInput,
    SurfaceOperation,
    SurfaceOutput,
    SurfaceRecord,
    SurfaceStage,
)
from hhemt.surface.years import YEAR_TRACKED_ROLES, check_data_years

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

    from hhemt.surface.locator import SurfaceProducts


def checksum(path: Path | str) -> str:
    """Hash an existing input or published output without loading it in memory."""
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def input_record(
    name: str,
    path: Path | str,
    role: str,
    *,
    horizontal_epsg: int | None = None,
    vertical_epsg: int | None = None,
    data_year: str | None = None,
    data_year_origin: Literal["read", "supplied", "unknown", "absent"] | None = None,
    horizontal_epsg_origin: Literal["read", "supplied"] | None = None,
    vertical_epsg_origin: Literal["read", "supplied"] | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> SurfaceInput:
    """Build one file reference, preferring configured years over read metadata."""
    if data_year_origin is None:
        if data_year is not None:
            data_year_origin = "unknown" if data_year == "unknown" else "supplied"
        elif metadata is not None and metadata.get("data_year") is not None:
            data_year = str(metadata["data_year"])
            data_year_origin = "read"
        else:
            data_year_origin = "absent"
    return SurfaceInput(
        name=name,
        path=Path(path),
        sha256=checksum(path),
        role=role,
        horizontal_epsg=horizontal_epsg,
        vertical_epsg=vertical_epsg,
        horizontal_epsg_origin=horizontal_epsg_origin,
        vertical_epsg_origin=vertical_epsg_origin,
        data_year=data_year,
        data_year_origin=data_year_origin,
    )


def record_stage(
    products: SurfaceProducts,
    stage: str,
    *,
    inputs: Sequence[SurfaceInput],
    operations: Sequence[dict[str, Any]],
    outputs: Mapping[str, Path | str],
) -> SurfaceRecord:
    """Append exactly one fully validated stage to the existing atomic record."""
    record = SurfaceRecord.read(products.record) if products.record.exists() else SurfaceRecord()
    record.append_stage(
        products.record,
        SurfaceStage(
            stage=stage,
            inputs=list(inputs),
            operations=[SurfaceOperation.model_validate(operation) for operation in operations],
            outputs=[
                SurfaceOutput(product=product, path=Path(path), sha256=checksum(path))
                for product, path in outputs.items()
            ],
        ),
    )
    return record


def _file_inputs(loaded, role: str) -> list[SurfaceInput]:
    """One input row per file, stating which reference fields a descriptor filled (origin ``read``).

    An own non-null value is ``supplied``. A filled ``unknown`` data year keeps ``input_record``'s own ``unknown``.
    """
    return _entry_inputs(loaded.entry, [source.path for source in loaded.files], role)


def _entry_inputs(entry: Any, paths: Sequence[Path], role: str) -> list[SurfaceInput]:
    """One input row per path of a filled source entry, stating which reference fields a descriptor filled."""
    origins = entry.origins

    def origin(field: str) -> Literal["read", "supplied"] | None:
        if getattr(entry, field) is None:
            return None
        return origins.get(field, "supplied")

    return [
        input_record(
            entry.name,
            path,
            role,
            horizontal_epsg=entry.horizontal_epsg,
            vertical_epsg=entry.vertical_epsg,
            data_year=entry.data_year,
            data_year_origin="read" if origins.get("data_year") and entry.data_year != "unknown" else None,
            horizontal_epsg_origin=origin("horizontal_epsg"),
            vertical_epsg_origin=origin("vertical_epsg"),
        )
        for path in paths
    ]


def year_inputs(stanza: Any, cfg_system: Any) -> list[SurfaceInput]:
    """The year-tracked rows of the stanza's inputs, built from the files alone and before any raster is loaded.

    Elevation rows come from the ingest sources, the footprints row from the footprint reference, and the
    land cover and lookup rows from the two land-use fields when Manning's n is not constant. No BC series,
    initial-condition raster or polygon layer is a row.
    """
    from hhemt.surface import footprints
    from hhemt.surface.ingest import _manifest_files, fill_from_descriptor

    rows: list[SurfaceInput] = []
    for declared in stanza.sources:
        entry = fill_from_descriptor(declared)
        paths = [entry.path] if entry.path is not None else [path for path, _ in _manifest_files(entry, cfg_system)]
        rows.extend(_entry_inputs(entry, paths, "elevation"))
    if stanza.footprints is not None:
        rows.extend(footprints.footprint_inputs(stanza.footprints, cfg_system))
    if not cfg_system.toggle_use_constant_mannings:
        # An unset land-use path is no row: the config's own required-input checks and the roughness stage refuse
        # it, and the data-year check has no file whose year it could judge.
        # The data-year fields are read by name, which the setup-read census of the sensitivity builder matches.
        for name, path, role, year in (
            ("landuse", cfg_system.landuse_raster, "land_cover", getattr(cfg_system, "landuse_raster_data_year", None)),
            (
                "lookup",
                cfg_system.landuse_lookup_file,
                "lookup",
                getattr(cfg_system, "landuse_lookup_data_year", None),
            ),
        ):
            if path is not None:
                rows.append(input_record(name, path, role, data_year=year))
    return rows


def _identities(rows: Iterable[SurfaceInput]) -> set[tuple[str, Path, str]]:
    """The (name, path, sha256) identity of each year-tracked row: what makes a cached product an input's."""
    return {(row.name, row.path, row.sha256) for row in rows if row.role in YEAR_TRACKED_ROLES}


def prepare_surface_from(stanza: Any, cfg_system: Any, products: SurfaceProducts, *, overwrite: bool) -> SurfaceRecord:
    """Build and record the prepared surface, or reuse its complete cached products.

    The supplied stanza can differ from the system's configured stanza. Storage filling
    publishes a separate DEM after the unfilled terrain has been written.
    """
    from hhemt.surface import aggregate, footprints, outside_watershed, roughness
    from hhemt.surface.ingest import load_source
    from hhemt.surface.merge import merge_sources
    from hhemt.surface.missing import treat_missing

    needs_roughness = not cfg_system.toggle_use_constant_mannings
    needs_footprints = stanza.footprints is not None
    storage_config = stanza.storage
    rows = year_inputs(stanza, cfg_system)
    years = check_data_years(rows, stanza)
    complete = (
        products.record.exists()
        and products.dem.exists()
        and (products.roughness.exists() or not needs_roughness)
        and (products.footprint_fraction.exists() or not needs_footprints)
        and (storage_config is None or products.dem_storage_filled.exists())
    )
    if complete and not overwrite:
        record = SurfaceRecord.read(products.record)
        if (storage_config is None or any(stage.stage == "storage_fill" for stage in record.stages)) and (
            _identities(row for stage in record.stages for row in stage.inputs) == _identities(rows)
        ):
            if record.data_years != years:
                record.data_years = years
                record.write(products.record)
            return record
    # EXEMPT-DU: system-dir
    products.record.unlink(missing_ok=True)

    loaded = [load_source(entry, cfg_system) for entry in stanza.sources]
    ingest_inputs = [row for row in rows if row.role == "elevation"]
    record_stage(
        products,
        "ingest",
        inputs=ingest_inputs,
        operations=[{"op": "load_and_reconcile", "params": {"sources": [entry.name for entry in stanza.sources]}}],
        outputs={},
    )
    merged = merge_sources(loaded, products)
    treat_missing(merged, stanza.missing_values, record=SurfaceRecord.read(products.record))
    record_stage(
        products,
        "merge",
        inputs=ingest_inputs,
        operations=[{"op": "merge_first_valid", "params": {}}, {"op": "treat_missing", "params": {}}],
        outputs={"merged_native": products.merged_native, "supplying_source": products.supplying_source},
    )
    terrain = outside_watershed.apply(aggregate.to_prepared_grid(merged, products, stanza), cfg_system, stanza)
    aggregate.write_product(terrain, products.dem)
    record_stage(
        products,
        "aggregate",
        inputs=[],
        operations=[
            {"op": "average", "params": {}},
            {"op": "outside_watershed", "params": {"treatment": stanza.outside_watershed.treatment}},
        ],
        outputs={"dem": products.dem},
    )
    if storage_config is not None:
        from hhemt.surface.storage import fill_dem

        fill_dem(
            terrain, products, storage_config, cfg_system.SWMM_model, horizontal_epsg=cfg_system.crs.horizontal_epsg
        )
    if needs_footprints:
        footprints.build(stanza, cfg_system, products)
    manning = roughness.build(cfg_system, merged, products)
    if manning is not None:
        aggregate.write_product(manning, products.roughness)
        record_stage(
            products,
            "roughness",
            inputs=[row for row in rows if row.role in {"land_cover", "lookup"}],
            operations=[{"op": "lookup_then_average", "params": {}}],
            outputs={"roughness": products.roughness},
        )
    record = SurfaceRecord.read(products.record)
    record.data_years = years
    record.write(products.record)
    return record


def prepare_surface(system: Any, overwrite: bool = False) -> SurfaceRecord:
    """Prepare the system's surface products from its own configured stanza and set the log's status flags.

    The log keeps only status flags (``dem_processed``, ``mannings_processed``, shapes, the CRS codes);
    the inputs, operations and outputs live in the surface record.
    """
    import rasterio

    from hhemt.surface.locator import SurfaceProducts

    cfg = system.cfg_system
    products = SurfaceProducts.for_system(cfg)
    record = prepare_surface_from(cfg.surface_preparation, cfg, products, overwrite=overwrite)
    log = system.log
    with rasterio.open(products.dem) as dem:
        log.dem_shape.set((dem.height, dem.width))
    log.dem_processed.set(True)
    log.dem_crs_epsg.set(cfg.crs.horizontal_epsg)
    log.vertical_crs_epsg.set(cfg.crs.vertical_epsg)
    if not cfg.toggle_use_constant_mannings:
        with rasterio.open(products.roughness) as roughness:
            log.mannings_shape.set((roughness.height, roughness.width))
        log.mannings_processed.set(True)
    log.write()
    return record


def prepare_in_memory(cfg_system: Any, *, native: bool = False):
    """The target-grid terrain the stanza would produce, built in memory with nothing written under the system.

    One aggregation implementation serves this and `prepare_surface_from`; the native merge goes to a
    temporary directory that is discarded. The preflight and the provisional readers use it before setup
    has published ``dem.tif``. ``native=True`` returns the merged native lattice, the in-memory form of
    ``merged_native.tif``, instead of the aggregated terrain.
    """
    import dataclasses
    import tempfile

    from hhemt.surface import aggregate, outside_watershed
    from hhemt.surface.ingest import load_source
    from hhemt.surface.locator import SurfaceProducts
    from hhemt.surface.merge import merge_sources
    from hhemt.surface.missing import treat_missing

    stanza = cfg_system.surface_preparation
    with tempfile.TemporaryDirectory() as temporary:
        staged = dataclasses.replace(
            SurfaceProducts.for_system(cfg_system),
            merged_native=Path(temporary) / "merged_native.tif",
            supplying_source=Path(temporary) / "supplying_source.tif",
        )
        merged = merge_sources([load_source(entry, cfg_system) for entry in stanza.sources], staged)
        treat_missing(merged, stanza.missing_values)
        if native:
            return aggregate.read_product(staged.merged_native)
        return outside_watershed.apply(aggregate.to_prepared_grid(merged, staged, stanza), cfg_system, stanza)
