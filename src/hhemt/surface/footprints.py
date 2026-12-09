"""The optional building-footprint layer: threshold-free system products and per-analysis coverage.

``build`` is system-tier and knows no threshold. It rasterizes the polygons onto the merge domain
(``all_touched=False``) into ``footprint_mask.tif`` and aggregates the mask with the same single
average call the terrain uses into ``footprint_fraction.tif``, the area fraction per target cell. The
system record keeps only the mask's cell count and the fraction raster's checksum, and the processed
DEM is never modified. ``coverage`` belongs to one analysis: every figure that depends on the
analysis's threshold is computed and written there, so two analyses sharing one system each keep
their own figures.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from hhemt.exceptions import ConfigurationError
from hhemt.surface.record import FootprintCoverage
from hhemt.surface.runner import checksum, input_record, record_stage

if TYPE_CHECKING:
    from hhemt.surface.config import FootprintTreatment, InputReference, SurfacePreparation
    from hhemt.surface.locator import SurfaceProducts
    from hhemt.surface.record import SurfaceInput, SurfaceRecord

COVERAGE_FILENAME = "footprint_coverage.json"


def require_treatment(stanza: SurfacePreparation, treatment: FootprintTreatment | None) -> None:
    """Refuse a treatment without a footprints source, and a footprints source without a treatment."""
    if stanza.footprints is None and treatment is not None:
        raise ConfigurationError(
            field="footprint_treatment",
            message="footprint_treatment is set but surface_preparation.footprints names no footprint source",
            fix_hint="Remove footprint_treatment from the analysis config, or add surface_preparation.footprints",
        )
    if stanza.footprints is not None and treatment is None:
        raise ConfigurationError(
            field="footprint_treatment",
            message="surface_preparation.footprints is set, so the analysis config requires footprint_treatment",
            fix_hint="Set analysis footprint_treatment to raise_by_height, raise_to_elevation or remove",
        )


def footprint_files(reference: InputReference, cfg_system: Any) -> list[Path]:
    """The local footprint files: the configured path, or a retrieved descriptor's checksum-verified files."""
    if reference.path is not None:
        return [Path(reference.path)]
    from hhemt.surface.config import SurfaceSource
    from hhemt.surface.ingest import _manifest_files

    entry = SurfaceSource(name="footprints", descriptor=reference.descriptor)
    return [path for path, _ in _manifest_files(entry, cfg_system)]


def footprint_inputs(
    reference: InputReference,
    cfg_system: Any,
    files: list[Path] | None = None,
    epsg_codes: list[int | None] | None = None,
) -> list[SurfaceInput]:
    """One year-tracked row per footprint file, before anything is built.

    The data year is the reference's own (``supplied``, or ``unknown`` when it says so). A descriptor
    reference with none takes the descriptor's, with origin ``read``. ``epsg_codes`` are the files'
    declared EPSG codes when the polygons have been read; the rows built before the build leave them unset.
    """
    files = footprint_files(reference, cfg_system) if files is None else files
    data_year = reference.data_year
    origin = None
    if data_year is None and reference.descriptor is not None:
        from hhemt.surface.config import SurfaceSource
        from hhemt.surface.ingest import fill_from_descriptor

        data_year = fill_from_descriptor(SurfaceSource(name="footprints", descriptor=reference.descriptor)).data_year
        origin = "read" if data_year not in (None, "unknown") else None
    codes = epsg_codes if epsg_codes is not None else [None] * len(files)
    return [
        input_record(
            "footprints", path, "footprints", horizontal_epsg=epsg, data_year=data_year, data_year_origin=origin
        )
        for path, epsg in zip(files, codes, strict=True)
    ]


def _polygons(files: list[Path], crs: Any) -> tuple[list[Any], list[int | None]]:
    """Every non-empty footprint geometry reprojected to ``crs``, with each file's declared EPSG."""
    import geopandas as gpd

    geometries: list[Any] = []
    epsg_codes: list[int | None] = []
    for path in files:
        frame = gpd.read_file(path)
        if frame.crs is None:
            raise ConfigurationError(
                field="surface_preparation.footprints",
                message=f"Footprint file {path} declares no CRS",
            )
        epsg_codes.append(frame.crs.to_epsg())
        geometry = frame.to_crs(crs).geometry
        geometries.extend(geometry[~(geometry.isna() | geometry.is_empty)])
    return geometries, epsg_codes


def _write_mask(path: Path, values: np.ndarray, crs: Any, transform: Any) -> None:
    import rasterio

    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.Env(GDAL_TIFF_INTERNAL_MASK=True):
        with rasterio.open(
            path,
            "w",
            driver="GTiff",
            count=1,
            height=values.shape[0],
            width=values.shape[1],
            dtype="uint8",
            crs=crs,
            transform=transform,
            tiled=True,
            blockxsize=256,
            blockysize=256,
        ) as target:
            target.write(values, 1)
            target.write_mask(np.full(values.shape, 255, dtype="uint8"))


def build(stanza: SurfacePreparation, cfg_system: Any, products: SurfaceProducts) -> SurfaceRecord:
    """Publish the mask and area-fraction rasters and record the threshold-free figures.

    Runs after ``dem.tif`` and ``merged_native.tif`` exist: the mask lives on the merge domain and
    the fraction on the prepared grid read from ``dem.tif``. Neither product touches the DEM.
    """
    import rasterio
    from rasterio.features import rasterize

    from hhemt.surface import aggregate

    if stanza.footprints is None:
        raise ConfigurationError(
            field="surface_preparation.footprints", message="Footprint products require a footprints source"
        )
    files = footprint_files(stanza.footprints, cfg_system)
    with rasterio.open(products.merged_native) as native:
        crs, transform, shape = native.crs, native.transform, (native.height, native.width)
    geometries, epsg_codes = _polygons(files, crs)
    if geometries:
        mask = rasterize(
            ((geometry, 1) for geometry in geometries),
            out_shape=shape,
            transform=transform,
            fill=0,
            all_touched=False,
            dtype="uint8",
        )
    else:
        mask = np.zeros(shape, dtype="uint8")
    _write_mask(products.footprint_mask, mask, crs, transform)

    with rasterio.open(products.dem) as dem:
        grid = (dem.crs, dem.transform, (dem.height, dem.width))
    fraction = aggregate.average_to_grid(aggregate.read_product(products.footprint_mask).astype("float64"), grid)
    aggregate.write_product(fraction, products.footprint_fraction)

    record = record_stage(
        products,
        "footprints",
        inputs=footprint_inputs(stanza.footprints, cfg_system, files, epsg_codes),
        operations=[
            {"op": "rasterize", "params": {"all_touched": False}},
            {"op": "average", "params": {}},
        ],
        outputs={"footprint_mask": products.footprint_mask, "footprint_fraction": products.footprint_fraction},
    )
    record.footprint_coverage = FootprintCoverage(
        mask_cell_count=int(mask.sum(dtype="int64")), fraction_sha256=checksum(products.footprint_fraction)
    )
    record.write(products.record)
    return record


def coverage(products: SurfaceProducts, footprint_treatment: FootprintTreatment, analysis_dir: Path | str) -> dict:
    """This analysis's covered-cell figures at its own threshold, printed and written beside its adapter inputs.

    A target cell is covered when its footprint area fraction is at or above the threshold. The
    largest area is the largest 8-connected covered component, in m². Writes
    ``{analysis_dir}/adapter_inputs/footprint_coverage.json`` and returns its content.
    """
    import rasterio
    from scipy.ndimage import label

    require_treatment(products._system.surface_preparation, footprint_treatment)
    if not products.footprint_fraction.exists():
        raise ConfigurationError(
            field="surface_preparation.footprints",
            message=f"The footprint fraction raster is not prepared: {products.footprint_fraction}",
            fix_hint="Run the system-level setup so the footprint stage publishes its products",
        )
    with rasterio.open(products.footprint_fraction) as raster:
        fraction = raster.read(1, masked=True).filled(0.0)
        cell_area = abs(raster.transform.determinant)
    covered = fraction >= footprint_treatment.area_fraction_threshold
    components, count = label(covered, structure=np.ones((3, 3), dtype="uint8"))
    largest = int(np.bincount(components.ravel())[1:].max()) if count else 0
    figures = {
        "area_fraction_threshold": footprint_treatment.area_fraction_threshold,
        "covered_cell_count": int(covered.sum()),
        "largest_connected_area_m2": largest * cell_area,
    }
    print(
        f"[Surface footprints] threshold={figures['area_fraction_threshold']:g}, "
        f"covered_cells={figures['covered_cell_count']}, "
        f"largest_connected_area_m2={figures['largest_connected_area_m2']:g}",
        flush=True,
    )
    target = Path(analysis_dir) / "adapter_inputs" / COVERAGE_FILENAME
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(figures, indent=2) + "\n")
    return figures
