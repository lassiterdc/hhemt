"""The sole definition of surface product locations and the prepared grid."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from affine import Affine
    from rasterio.crs import CRS


@dataclass(frozen=True)
class SurfaceProducts:
    """Paths are declarations: constructing a locator writes nothing.

    ``prepared_grid(source_paths=...)`` accepts materialized/reconciled source
    paths after ingest, including descriptor-backed inputs. Without that argument,
    local paths from the stanza are used. Raster reads are metadata-only.
    """

    _system: Any
    merged_native: Path
    supplying_source: Path
    dem: Path
    roughness: Path
    footprint_mask: Path
    footprint_fraction: Path
    record: Path
    dem_storage_filled: Path
    initial_depth: Path

    @classmethod
    def for_system(cls, cfg_system: Any) -> SurfaceProducts:
        root = Path(cfg_system.system_directory) / "surface"
        return cls(
            _system=cfg_system,
            merged_native=root / "merged_native.tif",
            supplying_source=root / "supplying_source.tif",
            dem=root / "dem.tif",
            roughness=root / "roughness.tif",
            footprint_mask=root / "footprint_mask.tif",
            footprint_fraction=root / "footprint_fraction.tif",
            record=root / "record.json",
            dem_storage_filled=root / "dem_storage_filled.tif",
            initial_depth=root / "initial_depth.tif",
        )

    def prepared_grid(self, source_paths: Iterable[Path | str] | None = None) -> tuple[CRS, Affine, tuple[int, int]]:
        """Return system CRS, north-up affine transform and (rows, columns).

        Complete anchors take priority without opening any source. Otherwise use
        rasterio's default-transform derivation (also used by rio.reproject),
        choosing the smallest native cell area, with precedence-order tie breaking.
        """
        import rasterio
        from rasterio.crs import CRS
        from rasterio.transform import from_origin
        from rasterio.warp import calculate_default_transform

        cfg = self._system
        crs = CRS.from_epsg(cfg.crs.horizontal_epsg)
        resolution = cfg.target_dem_resolution
        anchors = (cfg.processed_xllcorner, cfg.processed_yllcorner, cfg.nrows, cfg.ncols)
        if any(value is not None for value in anchors):
            if not all(value is not None for value in anchors):
                raise ValueError("Prepared-grid anchors must be provided together")
            x, y, rows, cols = anchors
            return crs, from_origin(x, y + rows * resolution, resolution, resolution), (rows, cols)

        if source_paths is None:
            entries = cfg.surface_preparation.sources
            if any(entry.path is None for entry in entries):
                raise ValueError("Descriptor inputs require materialized source_paths to derive the prepared grid")
            source_paths = [entry.path for entry in entries]
        finest = None
        for path in source_paths:
            with rasterio.open(path) as source:
                native_transform, width, height = (
                    calculate_default_transform(source.crs, crs, source.width, source.height, *source.bounds)
                    if source.crs != crs
                    else (source.transform, source.width, source.height)
                )
                area = abs(native_transform.a * native_transform.e - native_transform.b * native_transform.d)
                if finest is None or area < finest[0]:
                    bounds = rasterio.transform.array_bounds(height, width, native_transform)
                    finest = area, width, height, bounds
        if finest is None:
            raise ValueError("At least one materialized source is required to derive the prepared grid")
        _, width, height, bounds = finest
        transform, cols, rows = calculate_default_transform(crs, crs, width, height, *bounds, resolution=resolution)
        return crs, transform, (rows, cols)
