"""The sole definition of surface product locations and the prepared grid."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from struct import pack
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from affine import Affine
    from rasterio import CRS

    from hhemt.adapters.base import Descriptor


def resolution_token(resolution: float) -> str:
    """The one spelling of a target resolution in file and directory names; distinct resolutions never share one.

    A resolution that is exact to the cent keeps its two-decimal name (``10.0`` gives ``10.00``), the name every
    existing system file carries. Any other value is spelled by ``repr``, which is exact, so ``10.001`` and ``10.004``
    differ. A ``repr`` with at most two decimals round-trips as a cent value, so a non-cent token never equals a cent
    token.
    """
    resolution = float(resolution)
    cents = f"{resolution:.2f}"
    return cents if float(cents) == resolution else repr(resolution)


def grid_digest(crs: CRS, transform: Affine, shape: tuple[int, int]) -> str:
    """Identify the configured grid without inferring spacing from stored cell centres."""
    coefficients = (transform.a, transform.b, transform.c, transform.d, transform.e, transform.f)
    digest = sha256(crs.to_wkt().encode("utf-8"))
    digest.update(pack(">6d2Q", *coefficients, *shape))
    return digest.hexdigest()


def anchored_grid(
    epsg: int, resolution: float, x: float, y: float, rows: int, cols: int
) -> tuple[CRS, Affine, tuple[int, int]]:
    """Use the lower-left system anchors to construct the canonical north-up grid."""
    from rasterio import CRS
    from rasterio.transform import from_origin

    return CRS.from_epsg(epsg), from_origin(x, y + rows * resolution, resolution, resolution), (rows, cols)


def check_common_grid_id(attrs, expected: str, group: str, *, operation: str, allow_unstamped: bool = False) -> None:
    """Refuse conflicting grid provenance; only a consolidation can stamp an unstamped group."""
    from hhemt.exceptions import ProcessingError

    if "common_grid_id" not in attrs:
        if not allow_unstamped:
            raise ProcessingError(
                operation, group, "No common_grid_id: re-consolidate this analysis to stamp the surface group."
            )
    elif attrs["common_grid_id"] != expected:
        raise ProcessingError(
            operation,
            group,
            f"common_grid_id {attrs['common_grid_id']!r} differs from the prepared grid's {expected!r}.",
        )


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

    @classmethod
    def for_system(cls, cfg_system: Any) -> SurfaceProducts:
        root = Path(cfg_system.system_directory) / "surface" / f"{resolution_token(cfg_system.target_dem_resolution)}m"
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
        )

    @staticmethod
    def initial_water_surface(scenario_dir: Path) -> Path:
        """The one event's seeded initial water-surface elevation raster, written by open-water seeding."""
        return Path(scenario_dir) / "initial_water_surface.tif"

    @staticmethod
    def uses_storage_fill(cfg_system: Any, descriptor: Descriptor) -> bool:
        """Whether the adapter needs the storage-filled version of the prepared terrain."""
        stanza = getattr(cfg_system, "surface_preparation", None)
        if not descriptor.network_holds_storage or getattr(stanza, "storage", None) is None:
            return False
        moved_by = descriptor.network_storage_moved_by
        return moved_by is None or not getattr(cfg_system, moved_by, None)

    def dem_for(self, descriptor: Descriptor) -> Path:
        """The terrain product this adapter reads, regardless of its registered key."""
        return self.dem_storage_filled if self.uses_storage_fill(self._system, descriptor) else self.dem

    def common_grid_id(self) -> str:
        """Fingerprint this system's prepared CRS, transform and shape."""
        return grid_digest(*self.prepared_grid())

    def prepared_grid(self, source_paths: Iterable[Path | str] | None = None) -> tuple[CRS, Affine, tuple[int, int]]:
        """Return system CRS, north-up affine transform and (rows, columns).

        Complete anchors take priority without opening any source. Otherwise use
        rasterio's default-transform derivation (also used by rio.reproject),
        choosing the smallest native cell area, with precedence-order tie breaking.
        """
        import rasterio
        from rasterio import CRS
        from rasterio.warp import calculate_default_transform

        cfg = self._system
        resolution = cfg.target_dem_resolution
        anchors = (cfg.processed_xllcorner, cfg.processed_yllcorner, cfg.nrows, cfg.ncols)
        if any(value is not None for value in anchors):
            if not all(value is not None for value in anchors):
                raise ValueError("Prepared-grid anchors must be provided together")
            x, y, rows, cols = anchors
            return anchored_grid(cfg.crs.horizontal_epsg, resolution, x, y, rows, cols)
        crs = CRS.from_epsg(cfg.crs.horizontal_epsg)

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
