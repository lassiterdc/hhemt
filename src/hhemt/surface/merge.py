"""First-valid-source merging on an unsnapped, finest-native lattice.

merge_sources writes the locator's merged_native and supplying_source GeoTIFFs.
It keeps loaded source arrays read-only and allocates output/sampling buffers per
4096-by-4096 window, never a full merged-domain array. Files of a descriptor stay
at their source's single precedence rank. Continuous values use an internal TIFF
mask rather than a numeric sentinel; supplying_source uses 0 for no source.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from hhemt.exceptions import ConfigurationError

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    from affine import Affine
    from rasterio import CRS
    from rasterio.windows import Window

    from hhemt.surface.ingest import LoadedSource, SourceRaster
    from hhemt.surface.locator import SurfaceProducts

WINDOW_SIZE = 4096


@dataclass(frozen=True)
class MergedSurface:
    """Published native products and the source extents needed by missing policies."""

    products: SurfaceProducts
    sources: tuple[LoadedSource, ...]
    crs: CRS
    transform: Affine
    shape: tuple[int, int]
    dtype: np.dtype

    def windows(self) -> Iterator[Window]:
        return grid_windows(self.shape)


def grid_windows(shape: tuple[int, int]) -> Iterator[Window]:
    from rasterio.windows import Window

    rows, cols = shape
    for row in range(0, rows, WINDOW_SIZE):
        for col in range(0, cols, WINDOW_SIZE):
            yield Window.from_slices((row, min(row + WINDOW_SIZE, rows)), (col, min(col + WINDOW_SIZE, cols)))


def _integer_edge(value: float) -> float:
    rounded = round(value)
    return rounded if math.isclose(value, rounded, rel_tol=0, abs_tol=1e-8) else value


def _corners(transform: Affine, shape: tuple[int, int]) -> list[tuple[float, float]]:
    rows, cols = shape
    return [transform * point for point in ((0, 0), (cols, 0), (cols, rows), (0, rows))]


def validate_sources(sources: Sequence[LoadedSource]) -> tuple[int, SourceRaster]:
    """Return the finest file, enforcing the same resampling rules as preflight."""
    if not sources or len(sources) > 255 or any(not source.files for source in sources):
        raise ConfigurationError(
            field="surface_preparation.sources", message="Merge requires 1 to 255 non-empty sources"
        )
    ranked = [(index, file) for index, source in enumerate(sources) for file in source.files]
    index, finest = min(ranked, key=lambda item: abs(item[1].transform.determinant))
    for rank, source in enumerate(sources):
        if rank == index and source.entry.resampling is not None:
            raise ConfigurationError(
                field="surface_preparation.sources",
                message=f"Finest source {source.entry.name!r} refuses an unused resampling setting",
            )
        if rank != index and source.entry.resampling is None:
            raise ConfigurationError(
                field="surface_preparation.sources",
                message=f"Non-finest source {source.entry.name!r} requires resampling",
            )
    return index, finest


def merge_grid(
    sources: Sequence[LoadedSource], prepared_grid: tuple[CRS, Affine, tuple[int, int]]
) -> tuple[CRS, Affine, tuple[int, int]]:
    """Extend the native lattice by whole cells over source and prepared extents."""
    _, finest = validate_sources(sources)
    crs, prepared_transform, prepared_shape = prepared_grid
    if any(file.crs != crs for source in sources for file in source.files):
        raise ConfigurationError(field="surface_preparation.sources", message="All files must be in the system CRS")
    inverse = ~finest.transform
    points = _corners(prepared_transform, prepared_shape)
    for source in sources:
        for file in source.files:
            points.extend(_corners(file.transform, file.array.shape))
    pixel_points = [inverse * point for point in points]
    left = math.floor(_integer_edge(min(point[0] for point in pixel_points)))
    top = math.floor(_integer_edge(min(point[1] for point in pixel_points)))
    right = math.ceil(_integer_edge(max(point[0] for point in pixel_points)))
    bottom = math.ceil(_integer_edge(max(point[1] for point in pixel_points)))
    from affine import Affine

    return crs, finest.transform * Affine.translation(left, top), (bottom - top, right - left)


def _sample_file(file: SourceRaster, transform: Affine, shape: tuple[int, int], resampling: str) -> np.ma.MaskedArray:
    """Sample only the source crop needed by this output window (plus kernel halo)."""
    from affine import Affine
    from rasterio.warp import Resampling, reproject

    inverse = ~file.transform
    points = [inverse * point for point in _corners(transform, shape)]
    height, width = file.array.shape
    left = max(0, math.floor(min(point[0] for point in points)) - 3)
    right = min(width, math.ceil(max(point[0] for point in points)) + 3)
    top = max(0, math.floor(min(point[1] for point in points)) - 3)
    bottom = min(height, math.ceil(max(point[1] for point in points)) + 3)
    if left >= right or top >= bottom:
        return np.ma.masked_all(shape, dtype=file.array.dtype)
    same_basis = (transform.a, transform.b, transform.d, transform.e) == (
        file.transform.a,
        file.transform.b,
        file.transform.d,
        file.transform.e,
    )
    offset_x, offset_y = inverse * (transform.c, transform.f)
    if same_basis and _integer_edge(offset_x) == round(offset_x) and _integer_edge(offset_y) == round(offset_y):
        x, y = round(offset_x), round(offset_y)
        x0, y0 = max(0, x), max(0, y)
        x1, y1 = min(width, x + shape[1]), min(height, y + shape[0])
        result = np.ma.masked_all(shape, dtype=file.array.dtype)
        if x0 < x1 and y0 < y1:
            result[y0 - y : y1 - y, x0 - x : x1 - x] = file.array[y0:y1, x0:x1]
        return result
    dtype = np.result_type(file.array.dtype, np.float32)
    values = np.empty(shape, dtype=dtype)
    crop = file.array[top:bottom, left:right].astype(dtype, copy=False)
    reproject(
        source=crop.filled(np.nan),
        destination=values,
        src_transform=file.transform * Affine.translation(left, top),
        src_crs=file.crs,
        src_nodata=np.nan,
        dst_transform=transform,
        dst_crs=file.crs,
        dst_nodata=np.nan,
        resampling=Resampling[resampling],
    )
    return np.ma.masked_invalid(values)


def merge_sources(
    sources: Sequence[LoadedSource],
    products: SurfaceProducts,
    *,
    prepared_grid: tuple[CRS, Affine, tuple[int, int]] | None = None,
) -> MergedSurface:
    """Write first-valid values and 1-based source ranks, preserving native phase.

    A caller with already derived grid metadata can pass prepared_grid; otherwise
    the locator derives it from anchors or the materialized source file paths.
    """
    import rasterio
    from rasterio.windows import transform as window_transform

    sources = tuple(sources)
    finest_index, _ = validate_sources(sources)
    if prepared_grid is None:
        prepared_grid = products.prepared_grid([file.path for source in sources for file in source.files])
    crs, transform, shape = merge_grid(sources, prepared_grid)
    dtype = np.result_type(*(file.array.dtype for source in sources for file in source.files))
    merged = MergedSurface(products, sources, crs, transform, shape, dtype)
    profile = dict(
        driver="GTiff",
        height=shape[0],
        width=shape[1],
        count=1,
        dtype=dtype.name,
        crs=crs,
        transform=transform,
        tiled=True,
        blockxsize=256,
        blockysize=256,
    )
    products.merged_native.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.Env(GDAL_TIFF_INTERNAL_MASK=True):
        with (
            rasterio.open(products.merged_native, "w", **profile) as terrain,
            rasterio.open(products.supplying_source, "w", **{**profile, "dtype": "uint8"}) as supplying,
        ):
            for window in merged.windows():
                window_shape = (int(window.height), int(window.width))
                affine = window_transform(window, transform)
                values = np.zeros(window_shape, dtype=dtype)
                ranks = np.zeros(window_shape, dtype="uint8")
                for index, source in enumerate(sources):
                    method = "nearest" if index == finest_index else source.entry.resampling
                    for file in source.files:
                        assert method is not None  # every source but the finest is validated to name one
                        sampled = _sample_file(file, affine, window_shape, method)
                        take = (ranks == 0) & ~np.ma.getmaskarray(sampled)
                        values[take] = sampled.data[take]
                        ranks[take] = index + 1
                terrain.write(values, 1, window=window)
                terrain.write_mask((ranks != 0).astype("uint8") * 255, window=window)
                supplying.write(ranks, 1, window=window)
    return merged
