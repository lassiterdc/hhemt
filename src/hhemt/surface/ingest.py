"""Validate and prepare every terrain file under one source precedence rank.

Path sources carry explicit references. Retrieved sources use the checksum
manifest's per-file horizontal references unless the entry states an override.
No tile is mosaicked or assigned a separate precedence rank during ingestion.

``prefetch_surface_inputs`` is the only code that fetches (DR-11): it runs in the submitting process at the
entry of ``Analysis.run``. ``load_source`` runs in the setup rule, never fetches, and refuses a
descriptor-keyed source whose manifest is absent or whose file checksum differs.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from hhemt.exceptions import ConfigurationError
from hhemt.surface.config import SurfaceSource

if TYPE_CHECKING:
    from collections.abc import Iterator

    from affine import Affine
    from rasterio import CRS
    from shapely.geometry.base import BaseGeometry


@dataclass(frozen=True)
class SourceRaster:
    """One file's masked elevations and current horizontal grid."""

    entry: SurfaceSource
    array: np.ma.MaskedArray
    transform: Affine
    crs: CRS
    path: Path

    @property
    def extent(self) -> BaseGeometry:
        from shapely.geometry import Polygon

        rows, cols = self.array.shape
        return Polygon([self.transform * point for point in ((0, 0), (cols, 0), (cols, rows), (0, rows))])


@dataclass(frozen=True)
class LoadedSource:
    """All files of one source, sharing its single merge precedence rank.

    ``extent`` is the actual polygon union, not its bounding rectangle: gaps
    between disjoint files are not incorrectly claimed as source coverage.
    """

    entry: SurfaceSource
    files: tuple[SourceRaster, ...]

    @property
    def extent(self) -> BaseGeometry:
        from shapely.ops import unary_union

        return unary_union([file.extent for file in self.files])


def _manifest_files(entry: SurfaceSource, cfg: Any) -> Iterator[tuple[Path, int]]:
    """Read the retrieval writer's single per-file checksum/reference contract."""
    assert entry.descriptor is not None  # a source has exactly one of path and descriptor
    directory = Path(cfg.system_directory) / "surface" / "retrieved" / entry.descriptor
    manifest_path = directory / "manifest.json"
    if not manifest_path.is_file():
        raise ConfigurationError(
            field="surface_preparation.sources",
            message=f"Source {entry.name!r}: retrieval manifest is absent: {manifest_path}",
        )
    manifest = json.loads(manifest_path.read_text())
    if manifest["descriptor_key"] != entry.descriptor or not manifest["files"]:
        raise ConfigurationError(
            field="surface_preparation.sources",
            message=f"Source {entry.name!r}: manifest {manifest_path} has a different descriptor or no files",
        )
    for relative, metadata in manifest["files"].items():
        path = directory / relative
        if not path.resolve().is_relative_to(directory.resolve()):
            raise ConfigurationError(
                field="surface_preparation.sources",
                message=f"Source {entry.name!r}: manifest file lies outside the retrieval cache: {path}",
            )
        with path.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != metadata["sha256"]:
            raise ConfigurationError(
                field="surface_preparation.sources",
                message=f"Source {entry.name!r}: checksum differs for {path}",
            )
        horizontal = entry.horizontal_epsg if entry.horizontal_epsg is not None else metadata["horizontal_epsg"]
        if type(horizontal) is not int or horizontal <= 0:
            raise ConfigurationError(
                field="surface_preparation.sources",
                message=f"Source {entry.name!r}: {path} requires an integer declared horizontal_epsg",
            )
        yield path, horizontal


def fill_from_descriptor(entry: SurfaceSource) -> SurfaceSource:
    """Fill the entry's omitted ``horizontal_epsg``, ``vertical_epsg`` and ``data_year`` from its descriptor.

    The chosen variant's fields replace the descriptor's own. An entry's own value always wins, and a
    ``per_file`` descriptor fills no ``horizontal_epsg`` (the manifest's per-file values stand in its place).
    Each filled field has origin ``read`` in ``origins``. A path entry, or an entry already filled, is returned as is.
    """
    if entry.descriptor is None:
        return entry
    from hhemt.retrieval.base import select_variant
    from hhemt.retrieval.registry import get_descriptor

    try:
        descriptor = select_variant(get_descriptor(entry.descriptor), entry.descriptor_options)
    except ValueError as exc:
        raise ConfigurationError(field="surface_preparation.sources", message=f"Source {entry.name!r}: {exc}") from exc
    declared = {
        "horizontal_epsg": descriptor.horizontal_epsg,
        "vertical_epsg": descriptor.vertical_epsg,
        "data_year": descriptor.data_year,
    }
    filled = {
        field: value
        for field, value in declared.items()
        if getattr(entry, field) is None and value is not None and value != "per_file"
    }
    if not filled:
        return entry
    result = entry.model_copy(update=filled)
    result._origins = {**entry.origins, **dict.fromkeys(filled, "read")}
    return result


def unset_vertical_message(entry: SurfaceSource) -> str:
    """DR-3's refusal of a descriptor entry whose ``vertical_epsg`` is still unset after the fill."""
    return f"Source {entry.name!r}: descriptor {entry.descriptor!r} supplies no vertical_epsg and the entry states none"


def fetch_area_4326(cfg_system: Any) -> tuple[float, float, float, float]:
    """The EPSG:4326 box (west, south, east, north) a retrieval requests, fixed before any source exists (DR-11).

    With the four grid anchors set it is the prepared grid's extent. Otherwise it is the bounds of
    ``watershed_gis_polygon`` in the system CRS grown by ``surface_preparation.fetch_buffer_m``.
    """
    from pyproj import Transformer

    from hhemt.surface.locator import SurfaceProducts

    epsg = cfg_system.crs.horizontal_epsg
    anchors = (cfg_system.processed_xllcorner, cfg_system.processed_yllcorner, cfg_system.nrows, cfg_system.ncols)
    if all(value is not None for value in anchors):
        _, transform, (rows, cols) = SurfaceProducts.for_system(cfg_system).prepared_grid()
        west, north = transform * (0, 0)
        east, south = transform * (cols, rows)
    else:
        import geopandas as gpd

        buffer = cfg_system.surface_preparation.fetch_buffer_m
        if buffer is None:
            raise ConfigurationError(
                field="surface_preparation.fetch_buffer_m",
                message="A descriptor source with no prepared-grid anchors requires fetch_buffer_m",
            )
        watershed = gpd.read_file(cfg_system.watershed_gis_polygon)
        if watershed.crs is None or watershed.empty:
            raise ConfigurationError(
                field="watershed_gis_polygon",
                message=f"{cfg_system.watershed_gis_polygon} needs a declared CRS and polygons to fix a fetch area",
            )
        west, south, east, north = watershed.to_crs(epsg).total_bounds
        west, south, east, north = west - buffer, south - buffer, east + buffer, north + buffer
    box = Transformer.from_crs(epsg, 4326, always_xy=True).transform_bounds(west, south, east, north)
    west, south, east, north = box
    return float(west), float(south), float(east), float(north)


def _cache_is_current(directory: Path, key: str, bbox: tuple[float, ...], options: dict[str, Any]) -> bool:
    """Whether a checksum-verified cache of this descriptor, options and a box covering ``bbox`` is in place."""
    manifest_path, request_path = directory / "manifest.json", directory / "request.json"
    if not (manifest_path.is_file() and request_path.is_file()):
        return False
    manifest = json.loads(manifest_path.read_text())
    request = json.loads(request_path.read_text())
    west, south, east, north = request["bbox_4326"]
    covers = west <= bbox[0] and south <= bbox[1] and east >= bbox[2] and north >= bbox[3]
    if manifest["descriptor_key"] != key or request["options"] != options or not covers:
        return False
    for relative, metadata in manifest["files"].items():
        path = directory / relative
        if not path.is_file():
            return False
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != metadata["sha256"]:
                return False
    return True


def prefetch_surface_inputs(cfg_system: Any) -> list[Path]:
    """Fetch every descriptor-keyed source and the footprints descriptor, then fill the stanza's omitted references.

    Runs in the submitting process at the entry of ``Analysis.run``, beside the PROJ-grid prefetch, and fills
    ``{system_directory}/surface/retrieved/{key}/``. A cache already holding a checksum-verified manifest for
    the same options over a covering box is kept. Each entry then takes its omitted ``horizontal_epsg``,
    ``vertical_epsg`` and ``data_year`` from its descriptor (``fill_from_descriptor``); one whose
    ``vertical_epsg`` is still unset is refused. Returns the manifest paths.
    """
    from hhemt.retrieval.fetcher import fetch
    from hhemt.retrieval.registry import get_descriptor

    stanza = getattr(cfg_system, "surface_preparation", None)
    if stanza is None:
        return []
    requests = [
        (entry.name, entry.descriptor, entry.descriptor_options)
        for entry in stanza.sources
        if entry.descriptor is not None
    ]
    if stanza.footprints is not None and stanza.footprints.descriptor is not None:
        requests.append(("footprints", stanza.footprints.descriptor, {}))
    if not requests:
        return []
    bbox = fetch_area_4326(cfg_system)
    root = Path(cfg_system.system_directory) / "surface" / "retrieved"
    manifests: list[Path] = []
    for name, key, options in requests:
        directory = root / key
        if not _cache_is_current(directory, key, bbox, dict(options)):
            try:
                fetch(get_descriptor(key), bbox, directory, options)
            except ValueError as exc:
                raise ConfigurationError(field="surface_preparation", message=f"Source {name!r}: {exc}") from exc
            request_path = directory / "request.json"
            request_path.write_text(json.dumps({"bbox_4326": list(bbox), "options": dict(options)}) + "\n")
        manifests.append(directory / "manifest.json")
    stanza.sources[:] = [fill_from_descriptor(entry) for entry in stanza.sources]
    for entry in stanza.sources:
        if entry.descriptor is not None and entry.vertical_epsg is None:
            raise ConfigurationError(field="surface_preparation.sources", message=unset_vertical_message(entry))
    return manifests


def load_source(entry: SurfaceSource, system: Any) -> LoadedSource:
    """Check, reproject and vertically reconcile files, retaining their grouping.

    A matching horizontal CRS passes through the read array and transform without
    reprojection. Each other file uses its native projected size with nearest
    resampling, never the prepared grid or target DEM resolution. A descriptor entry's omitted
    references are filled first, so the setup rule needs no state from the submitting process.
    """
    from hhemt.surface.vertical import reconcile

    cfg = getattr(system, "cfg_system", system)
    entry = fill_from_descriptor(entry)
    if entry.vertical_epsg is None:
        raise ConfigurationError(
            field="surface_preparation.sources",
            message=f"Source {entry.name!r}: vertical_epsg must be filled before ingestion",
        )
    paths = ((entry.path, entry.horizontal_epsg),) if entry.path is not None else _manifest_files(entry, cfg)
    files = []
    for path, horizontal in paths:
        assert horizontal is not None  # a path source requires horizontal_epsg; the manifest records one per file
        files.append(reconcile(_load_file(entry, path, horizontal, cfg), cfg))
    return LoadedSource(entry, tuple(files))


def _load_file(entry: SurfaceSource, path: Path, horizontal_epsg: int, cfg: Any) -> SourceRaster:
    import rasterio
    from rasterio import CRS
    from rasterio.warp import Resampling, calculate_default_transform, reproject

    declared = CRS.from_epsg(horizontal_epsg)
    target = CRS.from_epsg(cfg.crs.horizontal_epsg)
    with rasterio.open(path) as raster:
        if raster.crs != declared:
            raise ConfigurationError(
                field="surface_preparation.sources",
                message=(
                    f"Source {entry.name!r}, file {path}: stored CRS {raster.crs} "
                    f"differs from declared EPSG:{horizontal_epsg}"
                ),
            )
        array = raster.read(1, masked=True)
        transform = raster.transform
        if declared == target:
            return SourceRaster(entry, array, transform, declared, path)
        target_transform, width, height = calculate_default_transform(
            declared, target, raster.width, raster.height, *raster.bounds
        )
        dtype = array.dtype if np.issubdtype(array.dtype, np.floating) else np.dtype("float64")
        values = np.empty((height, width), dtype=dtype)
        reproject(
            source=array.astype(dtype, copy=False).filled(np.nan),
            destination=values,
            src_transform=transform,
            src_crs=declared,
            src_nodata=np.nan,
            dst_transform=target_transform,
            dst_crs=target,
            dst_nodata=np.nan,
            resampling=Resampling.nearest,
        )
    return SourceRaster(entry, np.ma.masked_invalid(values), target_transform, target, path)
