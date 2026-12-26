"""Cause-specific missing-cell audit and treatment on the native merge grid.

Classification uses raster masks and cell centres, never an elevation threshold.
Audit work arrays and connected-component counters are disk-backed. Interpolation
reads windows with a search/smoothing halo and samples the original merged raster,
so results do not depend on window order or on another cause's chosen treatment.
The original product is replaced only after every requested interpolation succeeds.
fill_after_aggregation deliberately leaves its cells masked for the aggregation
stage; a numeric sentinel never enters the native-grid average.
"""

from __future__ import annotations

import math
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from hhemt.exceptions import ConfigurationError
from hhemt.surface.record import MissingAudit

if TYPE_CHECKING:
    from collections.abc import Sequence

    from affine import Affine
    from shapely.geometry.base import BaseGeometry

    from hhemt.surface.config import MissingValues
    from hhemt.surface.merge import MergedSurface
    from hhemt.surface.record import SurfaceRecord

Cause = Literal["inside_source", "between_sources", "outside_sources"]
CAUSES: tuple[Cause, ...] = ("inside_source", "between_sources", "outside_sources")


def classify_missing(array: np.ma.MaskedArray, transform: Affine, extents: Sequence[BaseGeometry]) -> np.ndarray:
    """Return 0 for valid cells, or 1/2/3 for inside/between/outside missing cells."""
    from rasterio.features import geometry_mask
    from shapely.ops import unary_union

    union = unary_union(extents)
    inside = geometry_mask([union], out_shape=array.shape, transform=transform, invert=True)
    hull = geometry_mask([union.convex_hull], out_shape=array.shape, transform=transform, invert=True)
    missing = np.ma.getmaskarray(array)
    classes = np.zeros(array.shape, dtype="uint8")
    classes[missing] = 3
    classes[missing & hull] = 2
    classes[missing & inside] = 1
    return classes


def validate_mask_support(policies: MissingValues, descriptors: Sequence[Any]) -> None:
    """Preflight mask only against adapters that actually consume surface products."""
    if not any(getattr(policies, cause).method == "mask" for cause in CAUSES):
        return
    refusing = [
        descriptor.key
        for descriptor in descriptors
        if "surface_products" in descriptor.accepted_scenario_inputs and not descriptor.realizes_masked_cells
    ]
    if refusing:
        raise ConfigurationError(
            field="surface_preparation.missing_values",
            message=f"mask requires realizes_masked_cells for surface-consuming adapters: {', '.join(refusing)}",
        )


def audit_missing(merged: MergedSurface) -> dict[Cause, MissingAudit]:
    """Measure counts, areas and largest 8-connected component for every cause."""
    import rasterio
    from rasterio.windows import transform as window_transform
    from scipy.ndimage import label

    extents = [source.extent for source in merged.sources]
    area = abs(merged.transform.determinant)
    with tempfile.TemporaryDirectory(prefix=".missing-audit-", dir=merged.products.merged_native.parent) as temporary:
        root = Path(temporary)
        classes = np.memmap(root / "causes", mode="w+", dtype="uint8", shape=merged.shape)
        with rasterio.open(merged.products.merged_native) as raster:
            for window in merged.windows():
                classes[window.toslices()] = classify_missing(
                    raster.read(1, window=window, masked=True), window_transform(window, merged.transform), extents
                )
        mask = np.memmap(root / "mask", mode="w+", dtype="uint8", shape=merged.shape)
        labels = np.memmap(root / "labels", mode="w+", dtype="int64", shape=merged.shape)
        audit = {}
        for code, cause in enumerate(CAUSES, 1):
            total = 0
            for window in merged.windows():
                selected = classes[window.toslices()] == code
                total += int(np.count_nonzero(selected))
                mask[window.toslices()] = selected
            components = label(mask, structure=np.ones((3, 3), dtype="uint8"), output=labels)
            counts = np.memmap(root / "counts", mode="w+", dtype="int64", shape=(components + 1,))
            counts[:] = 0
            for window in merged.windows():
                ids, sizes = np.unique(labels[window.toslices()], return_counts=True)
                counts[ids] += sizes
            largest = int(np.max(counts[1:])) if components else 0
            audit[cause] = MissingAudit(
                cell_count=total, area_m2=total * area, largest_connected_area_m2=largest * area
            )
            del counts
        del classes, mask, labels
    return audit


def print_audit(audit: dict[Cause, MissingAudit]) -> None:
    """Share the same audit text between preflight and the preparing runner."""
    for cause in CAUSES:
        item = audit[cause]
        print(
            f"[Surface missing] {cause}: cells={item.cell_count}, area_m2={item.area_m2:g}, "
            f"largest_connected_area_m2={item.largest_connected_area_m2:g}",
            flush=True,
        )


def _interpolate(raster: Any, merged: MergedSurface, window: Any, policy: Any) -> np.ndarray:
    from rasterio.fill import fillnodata
    from rasterio.windows import Window

    cell_size = math.sqrt(abs(merged.transform.determinant))
    search = policy.max_search_distance_m / cell_size
    halo = math.ceil(search) + policy.smoothing_iterations + 1
    # The window plus its halo, clipped to the grid.
    rows, cols = merged.shape
    expanded = Window.from_slices(
        (max(window.row_off - halo, 0), min(window.row_off + window.height + halo, rows)),
        (max(window.col_off - halo, 0), min(window.col_off + window.width + halo, cols)),
    )
    image = raster.read(1, window=expanded, masked=True)
    dtype = np.result_type(image.dtype, np.float32)
    filled = fillnodata(
        image.astype(dtype, copy=False).filled(np.nan),
        mask=(~np.ma.getmaskarray(image)).astype("uint8"),
        max_search_distance=search,
        smoothing_iterations=policy.smoothing_iterations,
    )
    y = int(window.row_off - expanded.row_off)
    x = int(window.col_off - expanded.col_off)
    return filled[y : y + int(window.height), x : x + int(window.width)]


def treat_missing(
    merged: MergedSurface,
    policies: MissingValues,
    *,
    record: SurfaceRecord | None = None,
) -> dict[Cause, MissingAudit]:
    """Audit, print, optionally record, then atomically treat the native product.

    Artificially filled cells retain supplying_source=0 because no source supplied
    them. Masked and fill_after_aggregation cells remain invalid in merged_native.
    """
    import rasterio
    from rasterio.windows import transform as window_transform

    audit = audit_missing(merged)
    print_audit(audit)
    if record is not None:
        record.missing_value_audit = audit
        record.write(merged.products.record)
    refused = [cause for cause in CAUSES if audit[cause].cell_count and getattr(policies, cause).method == "refuse"]
    if refused:
        raise ConfigurationError(
            field="surface_preparation.missing_values", message=f"Missing cells refused for: {', '.join(refused)}"
        )
    path = merged.products.merged_native
    extents = [source.extent for source in merged.sources]
    fd, temporary_name = tempfile.mkstemp(prefix=".missing-", suffix=".tif", dir=path.parent)
    import os

    os.close(fd)
    temporary = Path(temporary_name)
    try:
        with rasterio.Env(GDAL_TIFF_INTERNAL_MASK=True):
            with rasterio.open(path) as source, rasterio.open(temporary, "w", **source.profile) as destination:
                for window in merged.windows():
                    image = source.read(1, window=window, masked=True)
                    classes = classify_missing(image, window_transform(window, merged.transform), extents)
                    values = image.data.copy()
                    valid = ~np.ma.getmaskarray(image)
                    for code, cause in enumerate(CAUSES, 1):
                        selected = classes == code
                        if not selected.any():
                            continue
                        policy = getattr(policies, cause)
                        if policy.method == "constant":
                            values[selected] = policy.value
                            valid[selected] = True
                        elif policy.method == "interpolate":
                            interpolated = _interpolate(source, merged, window, policy)
                            if np.isnan(interpolated[selected]).any():
                                raise ConfigurationError(
                                    field="surface_preparation.missing_values",
                                    message=f"interpolate could not reach every {cause} cell",
                                )
                            values[selected] = interpolated[selected]
                            valid[selected] = True
                    destination.write(values, 1, window=window)
                    destination.write_mask(valid.astype("uint8") * 255, window=window)
        temporary.replace(path)
    finally:
        # EXEMPT-DU: system-dir
        temporary.unlink(missing_ok=True)
    return audit
