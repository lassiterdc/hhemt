"""Compare a prepared surface product with a reference raster.

``compare_to_reference`` is solver-neutral and case-neutral: it takes any prepared
raster (DEM, roughness, ...) and any reference raster, brings the reference onto the
product's grid when the two differ, and writes a side-by-side figure, a difference
figure (product minus reference) and the summary statistics of the difference.

A difference is output, never failure. The function raises only when no comparison
can be made at all: an unreadable raster, a raster with no CRS, or a product and a
reference with no valid cell in common.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import matplotlib

matplotlib.use("Agg", force=False)
import matplotlib.pyplot as plt
import numpy as np

from hhemt.exceptions import ProcessingError
from hhemt.report_renderers._figure_emission import emit_plot_with_sources

if TYPE_CHECKING:
    import xarray as xr

#: Percentiles of the difference reported in the summary statistics.
DIFFERENCE_PERCENTILES: tuple[int, ...] = (1, 5, 25, 50, 75, 95, 99)


@dataclass(frozen=True)
class SurfaceComparison:
    """Where a comparison wrote its views and what the difference looked like."""

    side_by_side_path: Path
    difference_path: Path
    statistics_path: Path
    statistics: dict[str, float | int | bool | dict[str, float]]


def _read_masked(path: Path) -> xr.DataArray:
    """Read a single-band raster with its nodata as NaN, refusing one with no CRS."""
    from hhemt.surface.aggregate import read_product

    try:
        array = read_product(path)
    except Exception as exc:  # unreadable raster: name the file, keep the cause
        raise ProcessingError(
            operation="surface comparison: read raster", filepath=path, reason=f"{type(exc).__name__}: {exc}"
        ) from exc
    if array.rio.crs is None:
        raise ProcessingError(
            operation="surface comparison: read raster", filepath=path, reason="The raster declares no CRS."
        )
    return array


def _same_grid(a: xr.DataArray, b: xr.DataArray) -> bool:
    return a.rio.crs == b.rio.crs and a.rio.transform() == b.rio.transform() and a.shape == b.shape


def _statistics(
    product: np.ndarray, reference: np.ndarray, reference_native_valid: int, reprojected: bool
) -> dict[str, float | int | bool | dict[str, float]]:
    product_valid = np.isfinite(product)
    reference_valid = np.isfinite(reference)
    both = product_valid & reference_valid
    n_both = int(both.sum())
    if n_both == 0:
        raise ProcessingError(
            operation="surface comparison: compare",
            reason="The product and the reference share no valid cell, so there is no difference to report.",
        )
    diff = product[both] - reference[both]
    return {
        "mean_difference": float(diff.mean()),
        "rmse": float(np.sqrt(np.mean(diff**2))),
        "percentiles": {
            f"p{q}": float(v)
            for q, v in zip(DIFFERENCE_PERCENTILES, np.percentile(diff, DIFFERENCE_PERCENTILES), strict=True)
        },
        "product_valid_cells": int(product_valid.sum()),
        "reference_valid_cells": int(reference_valid.sum()),
        "reference_native_valid_cells": reference_native_valid,
        "compared_cells": n_both,
        "product_only_cells": int((product_valid & ~reference_valid).sum()),
        "reference_only_cells": int((reference_valid & ~product_valid).sum()),
        "reference_reprojected": reprojected,
    }


def _extent(array: xr.DataArray) -> tuple[float, float, float, float]:
    left, bottom, right, top = array.rio.bounds()
    return left, right, bottom, top


def compare_to_reference(product_path: Path, reference_path: Path, out_dir: Path) -> SurfaceComparison:
    """Write side-by-side and difference views of ``product_path`` against ``reference_path``.

    The reference is reprojected onto the product grid (bilinear) when the grids differ.
    The difference is product minus reference, over cells valid in both. The statistics are
    returned and written to ``<stem>_difference_stats.json`` beside the two figures, where
    ``<stem>`` is the product file's stem.
    """
    from rasterio.enums import Resampling

    product_path, reference_path, out_dir = Path(product_path), Path(reference_path), Path(out_dir)
    product = _read_masked(product_path)
    reference = _read_masked(reference_path)
    reference_native_valid = int(np.isfinite(reference.values).sum())
    reprojected = not _same_grid(product, reference)
    if reprojected:
        reference = reference.rio.reproject_match(product, resampling=Resampling.bilinear, nodata=np.nan)

    product_values = np.asarray(product.values, dtype=float)
    reference_values = np.asarray(reference.values, dtype=float)
    statistics = _statistics(product_values, reference_values, reference_native_valid, reprojected)
    difference = np.where(
        np.isfinite(product_values) & np.isfinite(reference_values), product_values - reference_values, np.nan
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    stem = product_path.stem
    sources = [product_path, reference_path]
    extent = _extent(product)

    both_values = np.concatenate(
        [product_values[np.isfinite(product_values)], reference_values[np.isfinite(reference_values)]]
    )
    vmin, vmax = float(both_values.min()), float(both_values.max())
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    for ax, values, title in ((axes[0], product_values, "Product"), (axes[1], reference_values, "Reference")):
        image = ax.imshow(values, extent=extent, vmin=vmin, vmax=vmax, cmap="viridis")
        ax.set_title(title)
        ax.set_xlabel("x")
    axes[0].set_ylabel("y")
    fig.colorbar(image, ax=axes, orientation="horizontal", shrink=0.6, label=stem)
    side_by_side_path = emit_plot_with_sources(
        fig,
        out_dir / f"{stem}_side_by_side.png",
        sources,
        analysis_dir=out_dir,
        dpi=150,
        manifest_data={"view": "side_by_side", "reference_reprojected": reprojected},
    )

    limit = float(np.nanmax(np.abs(difference)))
    limit = limit if limit > 0 else 1.0
    fig, ax = plt.subplots(figsize=(7, 5), constrained_layout=True)
    image = ax.imshow(difference, extent=extent, vmin=-limit, vmax=limit, cmap="RdBu_r")
    ax.set_title(f"Product minus reference (mean {statistics['mean_difference']:.4g}, RMSE {statistics['rmse']:.4g})")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    fig.colorbar(image, ax=ax, label=f"{stem} difference")
    difference_path = emit_plot_with_sources(
        fig,
        out_dir / f"{stem}_difference.png",
        sources,
        analysis_dir=out_dir,
        dpi=150,
        manifest_data={"view": "difference", "statistics": statistics},
    )

    statistics_path = out_dir / f"{stem}_difference_stats.json"
    statistics_path.write_text(json.dumps(statistics, indent=2, sort_keys=True) + "\n")
    return SurfaceComparison(side_by_side_path, difference_path, statistics_path, statistics)
