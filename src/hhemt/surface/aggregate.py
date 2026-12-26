"""One average aggregation implementation for persisted and provisional terrain.

The calculation returns a two-dimensional rioxarray DataArray. Publication writes
an internal TIFF validity mask, not an elevation sentinel. Only the explicitly
configured outside-source deferred-fill policy can realize cells left missing
by the single aggregation; no sentinel is introduced before averaging.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from pathlib import Path

    import xarray as xr
    from affine import Affine
    from rasterio import CRS

    from hhemt.surface.locator import SurfaceProducts
    from hhemt.surface.merge import MergedSurface


def read_product(path: Path) -> xr.DataArray:
    """Load product values and validity in their stored continuous dtype."""
    import rioxarray
    import xarray as xr

    opened = rioxarray.open_rasterio(path, masked=True)
    assert isinstance(opened, xr.DataArray)  # a single-file raster opens as one array
    with opened as source:
        return source.squeeze("band", drop=True).load()


def average_to_grid(array: xr.DataArray, grid: tuple[CRS, Affine, tuple[int, int]]) -> xr.DataArray:
    """Exactly one average reprojection, shared by both preparation entry points."""
    from rasterio.enums import Resampling

    crs, transform, shape = grid
    return array.rio.write_nodata(np.nan).rio.reproject(
        crs,
        transform=transform,
        shape=shape,
        resampling=Resampling.average,
        nodata=np.nan,
    )


def to_prepared_grid(merged: MergedSurface, products: SurfaceProducts, stanza: Any = None) -> xr.DataArray:
    """Aggregate masked native terrain once onto the locator's prepared grid.

    ``stanza`` is the surface-preparation stanza; it defaults to the system's own.
    """
    from hhemt.surface.missing import classify_missing

    paths = [file.path for source in merged.sources for file in source.files]
    grid = products.prepared_grid(paths)
    result = average_to_grid(read_product(products.merged_native), grid)
    stanza = stanza if stanza is not None else products._system.surface_preparation
    policy = stanza.missing_values.outside_sources
    if policy.method == "fill_after_aggregation":
        causes = classify_missing(
            np.ma.masked_invalid(result.values), grid[1], [source.extent for source in merged.sources]
        )
        result = result.where(causes != 3, policy.value)
    return result


def write_product(array: xr.DataArray, path: Path) -> None:
    """Publish a tiled, dtype-preserving continuous raster with an internal mask."""
    import rasterio

    values = np.asarray(array.values)
    valid = ~np.isnan(values)
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.Env(GDAL_TIFF_INTERNAL_MASK=True):
        with rasterio.open(
            path,
            "w",
            driver="GTiff",
            count=1,
            height=values.shape[0],
            width=values.shape[1],
            dtype=values.dtype.name,
            crs=array.rio.crs,
            transform=array.rio.transform(),
            tiled=True,
            blockxsize=256,
            blockysize=256,
        ) as target:
            target.write(np.where(valid, values, 0), 1)
            target.write_mask(valid.astype("uint8") * 255)
