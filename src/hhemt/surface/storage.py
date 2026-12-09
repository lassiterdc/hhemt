"""Read, validate and apply the system's SWMM storage dispositions."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from itertools import repeat
from math import isfinite
from typing import TYPE_CHECKING

from hhemt.exceptions import ConfigurationError
from hhemt.swmm_runnable import _fold, _node_rows, _parse
from hhemt.swmm_utils import _read_model_text

if TYPE_CHECKING:
    from pathlib import Path

    from shapely.geometry import MultiPolygon, Polygon
    from xarray import DataArray

    from hhemt.surface.config import StorageDispositions
    from hhemt.surface.locator import SurfaceProducts
    from hhemt.validation import ValidationIssue

_FIELD = "surface_preparation.storage"


@dataclass(frozen=True)
class StorageFillRecord:
    """A polygon in the system CRS and its declared node and elevation, if present."""

    node_name: str | None
    fill_elevation_m: float | None
    polygon: Polygon | MultiPolygon


def _finite_elevation(value: str | float | None) -> float | None:
    if value is None:
        return None
    try:
        elevation = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return elevation if isfinite(elevation) else None


def read_storage_dispositions(
    config: StorageDispositions, *, horizontal_epsg: int
) -> tuple[list[StorageFillRecord], list[str]]:
    """Read the fill layer in its stored order and reproject its polygons to the system CRS."""
    import geopandas as gpd
    from pandas import isna
    from pyogrio.errors import DataSourceError

    try:
        frame = gpd.read_file(config.fill_layer)
    except (DataSourceError, OSError, ValueError) as exc:
        raise ConfigurationError(field=f"{_FIELD}.fill_layer", message=str(exc)) from exc
    if frame.crs is None:
        raise ConfigurationError(field=f"{_FIELD}.fill_layer", message=f"{config.fill_layer} declares no CRS")
    if config.node_attribute not in frame.columns and not frame.empty:
        raise ConfigurationError(
            field=f"{_FIELD}.node_attribute",
            message=f"{config.fill_layer} has no node-name attribute {config.node_attribute!r}",
        )
    geometry = frame.geometry
    invalid = ~geometry.geom_type.isin(("Polygon", "MultiPolygon")) | geometry.is_empty
    if invalid.any():
        rows = ", ".join(str(i) for i, bad in enumerate(invalid, start=1) if bad)
        raise ConfigurationError(
            field=f"{_FIELD}.fill_layer", message=f"{config.fill_layer} needs a non-empty polygon at record(s) {rows}"
        )
    polygons = geometry.to_crs(epsg=horizontal_epsg)
    records = [
        StorageFillRecord(None if isna(name) else str(name), _finite_elevation(elevation), polygon)
        for polygon, name, elevation in zip(
            polygons,
            frame.get(config.node_attribute, repeat(None)),
            frame.get(config.fill_elevation_attribute, repeat(None)),
            strict=False,
        )
    ]
    return records, config.bypass


def storage_disposition_issues(
    model: Path, config: StorageDispositions | None, *, horizontal_epsg: int
) -> list[ValidationIssue]:
    """One preflight issue per refusal, naming every offending node or layer record."""
    from hhemt.validation import IssueLevel, ValidationIssue

    sections = _parse(_read_model_text(model))
    storage = {_fold(row[0]): row[0] for row in _node_rows(sections, "STORAGE") if row}
    if not storage:
        return []
    records, bypass_names = read_storage_dispositions(config, horizontal_epsg=horizontal_epsg) if config else ([], [])
    ponded = {
        _fold(row[0]): row[0] for section in ("JUNCTIONS", "DIVIDERS") for row in _node_rows(sections, section) if row
    }
    bypass = {_fold(name) for name in bypass_names}
    matched: Counter[str] = Counter()
    unmatched: list[str] = []
    missing_elevation: list[str] = []
    ponded_names = bypass.intersection(ponded)
    for index, record in enumerate(records, start=1):
        name = record.node_name
        key = _fold(name) if name is not None else None
        label = f"{name!r} (record {index})" if name else f"record {index} (no node name)"
        if key is not None and key in ponded:
            ponded_names.add(key)
        elif key is not None and key in storage:
            matched[key] += 1
        else:
            unmatched.append(label)
        if record.fill_elevation_m is None:
            missing_elevation.append(label)

    def names(keys: set[str]) -> list[str]:
        return sorted(storage[key] for key in keys)

    issues: list[ValidationIssue] = []
    for field, problem, offenders, fix in (
        (
            "",
            "Storage nodes have no disposition",
            names(storage.keys() - matched.keys() - bypass),
            "Give each node one fill record or list it in bypass",
        ),
        (
            "",
            "Storage nodes are both matched and bypassed",
            names(matched.keys() & bypass),
            "Keep only one disposition for each node",
        ),
        (
            ".fill_layer",
            "Fill records name no [STORAGE] node",
            unmatched,
            "Name an existing [STORAGE] node on each record",
        ),
        (
            ".fill_layer",
            "Storage nodes have more than one fill record",
            sorted(storage[key] for key, count in matched.items() if count > 1),
            "Keep one fill record for each node",
        ),
        (
            ".fill_elevation_attribute",
            "Fill records have a missing or non-finite fill elevation",
            missing_elevation,
            "Set a finite fill elevation in meters on each record",
        ),
        (
            "",
            "Storage dispositions name [JUNCTIONS] or [DIVIDERS] nodes (ponded area)",
            sorted(ponded[key] for key in ponded_names),
            "Remove ponded-area nodes from the fill layer and bypass list",
        ),
    ):
        if offenders:
            issues.append(
                ValidationIssue(
                    IssueLevel.ERROR, f"system.{_FIELD}{field}", f"{problem}: {', '.join(offenders)}", fix_hint=fix
                )
            )
    return issues


def fill_dem(
    terrain: DataArray,
    products: SurfaceProducts,
    config: StorageDispositions,
    model: Path,
    *,
    horizontal_epsg: int,
) -> None:
    """Fill the already-published terrain in memory, leaving the original DEM file untouched."""
    import numpy as np
    from rasterio.features import rasterize

    from hhemt.surface.aggregate import write_product
    from hhemt.surface.runner import input_record, record_stage

    records, _ = read_storage_dispositions(config, horizontal_epsg=horizontal_epsg)
    inputs = [
        input_record("dem", products.dem, "elevation"),
        input_record("storage_fill_layer", config.fill_layer, "storage_disposition"),
    ]
    operations = []
    shapes = []
    if records:
        sections = _parse(_read_model_text(model))
        nodes = {_fold(row[0]): row for row in _node_rows(sections, "STORAGE") if row}
        inputs.append(input_record("swmm_model", model, "swmm_network"))
        for record in records:
            node = nodes.get(_fold(record.node_name)) if record.node_name is not None else None
            if node is None:
                raise ConfigurationError(
                    field=f"{_FIELD}.fill_layer",
                    message=f"Fill record names no [STORAGE] node: {record.node_name!r}",
                )
            elevation = record.fill_elevation_m
            if elevation is None:
                raise ConfigurationError(
                    field=f"{_FIELD}.fill_elevation_attribute",
                    message=f"Fill record for {node[0]!r} needs a finite fill elevation in meters",
                )
            operations.append(
                {
                    "op": "raise_to_storage_fill",
                    "params": {
                        "node": node[0],
                        "fill_elevation_m": elevation,
                        "top_of_storage_elevation": float(node[1]) + float(node[2]),
                    },
                }
            )
            shapes.append((record.polygon, elevation))
        # Rasterize low to high so overlapping fills choose the maximum regardless of layer order.
        shapes.sort(key=lambda shape: shape[1])
        values = terrain.values
        levels = rasterize(
            shapes, out_shape=values.shape, transform=terrain.rio.transform(), fill=-np.inf, dtype=values.dtype
        )
        np.maximum(values, levels, out=values)
    write_product(terrain, products.dem_storage_filled)
    record_stage(
        products,
        "storage_fill",
        inputs=inputs,
        operations=operations,
        outputs={"dem_storage_filled": products.dem_storage_filled},
    )
