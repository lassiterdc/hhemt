"""The cross-solver comparison reader (DR-9, ADR-5).

Surface fields of every adapter are compared on the prepared DEM grid, on ``max_water_surface_elevation`` and
``max_flood_depth``. :func:`surface_fields` is the one reader. It reads whichever form the adapter stored its results
in, and returns the two fields on the prepared grid:

* an adapter whose native geometry is the prepared grid, or a regular grid its consolidate act already regridded with
  :func:`hhemt.regrid.regrid_regular`, stores them in its ``surface`` group, which the reader reads as stored;
* an adapter on an irregular mesh stores only its native mesh (:mod:`hhemt.regrid` defines the layout), and the reader
  rasterizes it through :func:`hhemt.regrid.rasterize_mesh`.

In every case a group whose ``common_grid_id`` differs from the prepared grid's is refused.

Depth is never taken against a terrain the adapter did not read. At input building each adapter writes
``{analysis_dir}/adapter_inputs/{key}/terrain.json`` naming the path and the sha256 of its effective DEM (bare,
storage-filled or footprint-treated), through :func:`write_terrain_record`. The reader re-hashes that file and refuses
when the record is absent or the hash differs; a matching ``common_grid_id`` is not a substitute, because two
adapters on one grid can have read different terrain.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import xarray as xr

from hhemt import cf_conventions
from hhemt.adapters import registry
from hhemt.exceptions import ProcessingError
from hhemt.processing_analysis import TRITONSWMM_analysis_post_processing, is_surface_group
from hhemt.regrid import (
    DEFAULT_MIN_VALID_FRACTION,
    MESH_FACE_DIM,
    cell_centres,
    check_mesh_store,
    is_mesh_group,
    rasterize_mesh,
)
from hhemt.surface.locator import SurfaceProducts, check_common_grid_id, grid_digest
from hhemt.utils import zarr_store_has_index

if TYPE_CHECKING:
    from affine import Affine
    from rasterio import CRS

WATER_SURFACE_ELEVATION = "max_water_surface_elevation"
FLOOD_DEPTH = "max_flood_depth"
TERRAIN_RECORD_FILENAME = "terrain.json"

_READ = "read the surface fields of an adapter"


def terrain_record_path(analysis_dir: Path | str, key: str) -> Path:
    """Where adapter ``key`` records the effective DEM it read, under ``analysis_dir``."""
    return Path(analysis_dir) / "adapter_inputs" / key / TERRAIN_RECORD_FILENAME


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_terrain_record(analysis_dir: Path | str, key: str, terrain: Path | str) -> Path:
    """Write ``terrain.json`` for adapter ``key``: the path and sha256 of the DEM file its solver reads."""
    terrain = Path(terrain)
    target = terrain_record_path(analysis_dir, key)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps({"path": str(terrain), "sha256": _sha256(terrain)}, indent=2) + "\n")
    return target


def _terrain(analysis_dir: Path, key: str, transform: Affine, shape: tuple[int, int]) -> xr.DataArray:
    """The terrain ``key`` read on the prepared grid, after its record has been checked against the file."""
    import rasterio

    record = terrain_record_path(analysis_dir, key)
    if not record.is_file():
        raise ProcessingError(
            _READ,
            record,
            f"adapter {key!r} wrote no terrain record, so the terrain its depth is taken against is unknown; "
            "rebuild its inputs",
        )
    entry = json.loads(record.read_text())
    path = Path(entry["path"])
    if not path.is_file():
        raise ProcessingError(_READ, record, f"the terrain file {path} that adapter {key!r} read no longer exists")
    actual = _sha256(path)
    if actual != entry["sha256"]:
        raise ProcessingError(
            _READ,
            record,
            f"the terrain file {path} hashes to {actual}, not the {entry['sha256']} adapter {key!r} recorded; the "
            "surface was re-prepared after the adapter's inputs were built, so rebuild them",
        )
    with rasterio.open(path) as source:
        same_grid = source.shape == shape and all(
            np.isclose(a, b, rtol=0, atol=1e-9 * abs(transform.a))
            for a, b in zip(source.transform[:6], transform[:6], strict=True)
        )
        if not same_grid:
            raise ProcessingError(
                _READ,
                record,
                f"the terrain file {path} is not on the prepared grid (shape {source.shape}, transform "
                f"{tuple(source.transform)[:6]}), so depth cannot be taken against it",
            )
        values = source.read(1, masked=True).astype("float64").filled(np.nan)
    xs, ys = cell_centres(transform, shape)
    return xr.DataArray(values, dims=("y", "x"), coords={"y": ys, "x": xs})


def _group_of(key: str) -> str:
    """The group of the analysis store that holds adapter ``key``'s surface fields: its surface group, else its mesh."""
    groups = list(registry.descriptor(key).consolidated_groups.values())
    for found in (is_surface_group, is_mesh_group):
        matches = [group for group in groups if found(group) and group.endswith("/summary")]
        if matches:
            return matches[0]
    raise ProcessingError(_READ, None, f"adapter {key!r} declares no surface or native-mesh summary group")


def _on_prepared_grid(ds: xr.Dataset, group: str, transform: Affine, shape: tuple[int, int]) -> xr.Dataset:
    xs, ys = cell_centres(transform, shape)
    if {"x", "y"} - set(ds.dims) or ds.sizes["x"] != shape[1] or ds.sizes["y"] != shape[0]:
        raise ProcessingError(_READ, group, f"{group} is not on the prepared grid of shape {shape}")
    ds = ds.sortby("y", ascending=False).sortby("x")
    if not (np.allclose(ds["x"].values, xs) and np.allclose(ds["y"].values, ys)):
        raise ProcessingError(_READ, group, f"{group} has cell centres other than the prepared grid's")
    return ds.assign_coords(x=xs, y=ys).transpose(..., "y", "x")


def _mesh_fields(
    ds: xr.Dataset, group: str, crs: CRS, transform: Affine, shape: tuple[int, int], min_valid_fraction: float
) -> xr.Dataset:
    check_mesh_store(ds, group)
    xs, ys = cell_centres(transform, shape)
    fields = {}
    for name in (WATER_SURFACE_ELEVATION, FLOOD_DEPTH):
        if name not in ds:
            continue
        field = ds[name].transpose(..., MESH_FACE_DIM)
        raster = rasterize_mesh(
            ds,
            field,
            dst_crs=crs,
            dst_transform=transform,
            dst_shape=shape,
            min_valid_fraction=min_valid_fraction,
        )
        leading = {dim: field.coords[dim] for dim in field.dims[:-1] if dim in field.coords}
        fields[name] = xr.DataArray(raster, dims=[*field.dims[:-1], "y", "x"], coords={**leading, "y": ys, "x": xs})
    return xr.Dataset(fields, attrs={k: v for k, v in ds.attrs.items() if k == "common_grid_id"})


def surface_fields(analysis, key: str, *, min_valid_fraction: float = DEFAULT_MIN_VALID_FRACTION) -> xr.Dataset:
    """``max_water_surface_elevation`` and ``max_flood_depth`` of adapter ``key`` on the prepared DEM grid.

    A field the adapter writes is returned as written. For an adapter that writes only one of the two, the other is
    derived against the terrain that adapter read: depth is elevation minus terrain, clipped at zero, and elevation is
    depth plus terrain. That terrain is checked against the adapter's terrain record (see the module docstring).

    Raises ``ProcessingError`` for a group whose ``common_grid_id`` differs from the prepared grid's, a mesh store
    that fails ``check_mesh_store``, a terrain record that is absent or stale, and a regrid the kernel refuses.
    """
    cfg = analysis._system.cfg_system
    crs, transform, shape = SurfaceProducts.for_system(cfg).prepared_grid()
    expected = grid_digest(crs, transform, shape)
    group = _group_of(key)
    store = Path(analysis.analysis_paths.analysis_datatree_zarr)
    ds = xr.open_zarr(store, group=group.lstrip("/"), consolidated=zarr_store_has_index(store), chunks=None)
    check_common_grid_id(ds.attrs, expected, group, operation=_READ, allow_unstamped=is_mesh_group(group))
    if is_mesh_group(group):
        fields = _mesh_fields(ds, group, crs, transform, shape, min_valid_fraction)
    else:
        grid_ds = _on_prepared_grid(ds, group, transform, shape)
        fields = grid_ds[[name for name in (WATER_SURFACE_ELEVATION, FLOOD_DEPTH) if name in grid_ds]]
    if not fields.data_vars:
        raise ProcessingError(_READ, group, f"{group} holds neither {WATER_SURFACE_ELEVATION} nor {FLOOD_DEPTH}")
    if len(fields.data_vars) < 2:
        terrain = _terrain(Path(analysis.analysis_paths.analysis_dir), key, transform, shape)
        if WATER_SURFACE_ELEVATION in fields:
            fields[FLOOD_DEPTH] = (fields[WATER_SURFACE_ELEVATION] - terrain).clip(min=0)
        else:
            fields[WATER_SURFACE_ELEVATION] = fields[FLOOD_DEPTH] + terrain
    fields = xr.Dataset({name: fields[name] for name in (WATER_SURFACE_ELEVATION, FLOOD_DEPTH)}).load()
    fields.attrs = {"common_grid_id": expected, "adapter_key": key}
    return fields


def _modes_of(key: str) -> list[str]:
    """The consolidation modes whose group adapter ``key`` declares."""
    groups = {group.lstrip("/") for group in registry.descriptor(key).consolidated_groups.values()}
    modes = TRITONSWMM_analysis_post_processing._MODE_TO_TREE_PATH
    return sorted(mode for mode, tree in modes.items() if tree in groups)


def _meaning(name: str, key: str) -> frozenset:
    """What ``name`` means for adapter ``key``: its table entry under each mode the adapter writes.

    ``variable_entry`` is the lookup consolidation stamps from, a mode's override first and the base entry otherwise,
    so an override that equals the base entry reads the same as no override.
    """
    entries = set()
    for mode in _modes_of(key) or [""]:
        entry = cf_conventions.variable_entry(name, mode)
        entries.add(None if entry is None else repr(sorted((str(k), str(v)) for k, v in entry.items())))
    return frozenset(entries)


def comparable(name: str, key_a: str, key_b: str) -> bool:
    """Whether ``name`` may be compared between two adapters: true only where their mode overrides of it are equal.

    A name no mode overrides for either adapter has one meaning, the base table's, so it is comparable.
    """
    return _meaning(name, key_a) == _meaning(name, key_b)


def pond_mask(analysis, key_a: str, key_b: str) -> xr.DataArray:
    """The prepared-grid cells a comparison of two adapters reports as not comparable, as a boolean ``(y, x)`` array.

    Exactly one of two adapters that read the storage-filled terrain has water ponded in the storage-fill records, so
    when exactly one of the two uses it, every cell inside a record is marked; otherwise nothing is.
    """
    from rasterio.features import rasterize

    from hhemt.surface.storage import read_storage_dispositions

    cfg = analysis._system.cfg_system
    _, transform, shape = SurfaceProducts.for_system(cfg).prepared_grid()
    uses = [SurfaceProducts.uses_storage_fill(cfg, registry.descriptor(key)) for key in (key_a, key_b)]
    mask = np.zeros(shape, dtype=bool)
    if uses[0] != uses[1]:
        records, _ = read_storage_dispositions(cfg.surface_preparation.storage, horizontal_epsg=cfg.crs.horizontal_epsg)
        if records:
            shapes = [(record.polygon, 1) for record in records]
            mask = rasterize(shapes, out_shape=shape, transform=transform, fill=0, dtype="uint8").astype(bool)
    xs, ys = cell_centres(transform, shape)
    return xr.DataArray(mask, dims=("y", "x"), coords={"y": ys, "x": xs}, name="pond_mask")


STORM_KEY_COLUMNS = ("year", "event_type", "event_id")
_COMPARE = "compare analyses"


@dataclass(frozen=True)
class ResamplingRecord:
    """A recorded resampling of one analysis's surface fields onto the other analysis's prepared grid.

    ``source_digest`` is the prepared-grid digest of the analysis whose fields were resampled. ``fields`` holds the
    resampled fields on the destination grid: an ``xarray.Dataset`` (or a path to a Zarr/NetCDF store) carrying the
    surface variables along ``event_iloc`` (the source analysis's event index), cell-centre ``x``/``y`` coordinates,
    and the destination CRS in a ``crs_wkt`` attribute or a ``spatial_ref`` coordinate. ``destination_digest`` and
    ``field_digest`` are the digests the record states; :func:`compare_analyses` never trusts them, and computes the
    resampled field's actual grid digest from ``fields`` itself.
    """

    source_digest: str
    fields: xr.Dataset
    destination_digest: str | None = None
    field_digest: str | None = None


def _record_value(record, *names):
    """The first named entry of a resampling record, read as a mapping key or an object attribute."""
    for name in names:
        if isinstance(record, Mapping):
            if name in record:
                return record[name]
        elif hasattr(record, name):
            return getattr(record, name)
    return None


def _plain(value):
    return value.item() if isinstance(value, np.generic) else value


def _prepared_grid(analysis) -> tuple[Affine, tuple[int, int], str]:
    crs, transform, shape = SurfaceProducts.for_system(analysis._system.cfg_system).prepared_grid()
    return transform, shape, grid_digest(crs, transform, shape)


def _storm_key_columns(analysis, label: str) -> tuple[str, ...]:
    df = getattr(analysis, "df_sims", None)
    if df is None:
        raise ProcessingError(_COMPARE, None, f"{label} has no storm table (df_sims), so storms cannot be joined")
    if all(column in df.columns for column in STORM_KEY_COLUMNS):
        return STORM_KEY_COLUMNS
    cfg = getattr(analysis, "cfg_analysis", None)
    configured = tuple(getattr(cfg, "weather_event_indices", ()) or ())
    if configured and all(column in df.columns for column in configured):
        return configured
    missing = [column for column in STORM_KEY_COLUMNS if column not in df.columns]
    raise ProcessingError(
        _COMPARE, None, f"{label}'s storm table has no {missing}, so storms cannot be joined on {STORM_KEY_COLUMNS}"
    )


def _storm_label(columns: tuple[str, ...], key: tuple) -> str:
    return "(" + ", ".join(f"{column}={value!r}" for column, value in zip(columns, key, strict=True)) + ")"


def _storm_table(analysis, label: str) -> tuple[tuple[str, ...], dict[tuple, int]]:
    """Storm key columns and storm key to ``event_iloc``, refusing a duplicate storm."""
    columns = _storm_key_columns(analysis, label)
    df = analysis.df_sims
    by_key: dict[tuple, int] = {}
    for event_iloc, row in df[list(columns)].iterrows():
        key = tuple(_plain(value) for value in row.tolist())
        event = int(_plain(event_iloc))
        if key in by_key:
            raise ProcessingError(
                _COMPARE,
                None,
                f"duplicate storm {_storm_label(columns, key)} in {label}: event_iloc {by_key[key]} and {event}",
            )
        by_key[key] = event
    return columns, by_key


def _field_crs(fields: xr.Dataset):
    from rasterio import CRS

    attrs = fields.attrs
    if isinstance(attrs.get("crs_wkt"), str):
        return CRS.from_wkt(attrs["crs_wkt"])
    if attrs.get("crs") is not None:
        value = attrs["crs"]
        if isinstance(value, (int, np.integer)):
            return CRS.from_epsg(int(value))
        return CRS.from_user_input(str(value))
    if "spatial_ref" in fields.coords:
        spatial = fields.coords["spatial_ref"].attrs
        if isinstance(spatial.get("crs_wkt"), str):
            return CRS.from_wkt(spatial["crs_wkt"])
        if spatial.get("epsg") is not None:
            return CRS.from_epsg(int(spatial["epsg"]))
    return None


def _field_grid_digest(fields: xr.Dataset) -> str:
    """The prepared-grid digest of the grid the resampled ``fields`` actually lie on, read from them."""
    from affine import Affine

    if not isinstance(fields, xr.Dataset):
        raise ProcessingError(
            _COMPARE, None, f"the resampled field is a {type(fields).__name__}, not an xarray.Dataset"
        )
    if not {"y", "x"} <= set(fields.dims):
        raise ProcessingError(
            _COMPARE, None, f"the resampled field carries dims {fields.dims}; it must carry 'y' and 'x'"
        )
    fields = fields.sortby("y", ascending=False).sortby("x")
    xs = np.asarray(fields["x"].values, dtype="float64")
    ys = np.asarray(fields["y"].values, dtype="float64")
    if xs.size < 2 or ys.size < 2:
        raise ProcessingError(_COMPARE, None, "the resampled field has fewer than two cells along x or y")
    dx = float(xs[1] - xs[0])
    dy = float(ys[1] - ys[0])
    if dx <= 0 or dy >= 0:
        raise ProcessingError(
            _COMPARE, None, f"the resampled field's cell centres are not north-up (spacing dx={dx}, dy={dy})"
        )
    if not np.allclose(np.diff(xs), dx, rtol=0, atol=1e-9 * abs(dx)) or not np.allclose(
        np.diff(ys), dy, rtol=0, atol=1e-9 * abs(dy)
    ):
        raise ProcessingError(_COMPARE, None, "the resampled field's cell centres are not evenly spaced")
    crs = _field_crs(fields)
    if crs is None:
        raise ProcessingError(_COMPARE, None, "the resampled field states no CRS")
    transform = Affine(dx, 0.0, float(xs[0]) - 0.5 * dx, 0.0, dy, float(ys[0]) - 0.5 * dy)
    return grid_digest(crs, transform, (int(ys.size), int(xs.size)))


def _open_resampled_fields(record) -> xr.Dataset:
    fields = _record_value(record, "fields", "field", "resampled", "resampled_fields", "resampled_field")
    if fields is None:
        fields = _record_value(record, "fields_path", "field_path")
    if fields is None:
        raise ProcessingError(_COMPARE, None, "the resampling record carries no resampled field")
    if isinstance(fields, (str, Path)):
        path = Path(fields)
        if not path.exists():
            raise ProcessingError(_COMPARE, path, "the resampled field named by the resampling record does not exist")
        if path.is_dir() or path.suffix == ".zarr":
            fields = xr.open_zarr(path, consolidated=zarr_store_has_index(path), chunks=None)
        else:
            fields = xr.open_dataset(path, chunks=None)
    return fields


def _one_storm_fields(fields: xr.Dataset, event_iloc: int, storm: str, label: str) -> dict[str, np.ndarray]:
    """The two surface fields of one storm from a dataset indexed by the source analysis's ``event_iloc``."""
    if "event_iloc" not in fields.dims:
        raise ProcessingError(_COMPARE, None, f"{label} carries no event_iloc dimension")
    values = list(fields["event_iloc"].values)
    matches = [position for position, value in enumerate(values) if _plain(value) == event_iloc]
    if not matches:
        raise ProcessingError(_COMPARE, None, f"{label} is missing storm {storm} (event_iloc={event_iloc})")
    if len(matches) > 1:
        raise ProcessingError(_COMPARE, None, f"{label} holds storm {storm} (event_iloc={event_iloc}) more than once")
    selected = fields.isel(event_iloc=matches[0])
    arrays = {}
    for name in (WATER_SURFACE_ELEVATION, FLOOD_DEPTH):
        if name not in selected:
            raise ProcessingError(_COMPARE, None, f"{label} has no {name} for storm {storm}")
        array = selected[name]
        on_grid = (
            set(array.dims) == {"y", "x"}
            and array.sizes["y"] == fields.sizes["y"]
            and array.sizes["x"] == fields.sizes["x"]
        )
        if not on_grid:
            raise ProcessingError(_COMPARE, None, f"{label}'s {name} for storm {storm} is not on the (y, x) grid")
        arrays[name] = np.asarray(array.transpose("y", "x").values)
    return arrays


def _above_threshold(depth: np.ndarray, finite: np.ndarray, wet_threshold_m: float) -> np.ndarray:
    """``finite`` cells whose stored depth is above ``wet_threshold_m``, compared in the stored dtype.

    A solver's float32 depth stored at the threshold (0.1 is 0.10000000149 in float32) only equals it, so widening
    the depth before comparing against a float64 threshold would count that cell wet.
    """
    threshold = depth.dtype.type(wet_threshold_m) if np.issubdtype(depth.dtype, np.floating) else wet_threshold_m
    return finite & (depth > threshold)


def _storm_statistics(
    elevation_a: np.ndarray,
    depth_a: np.ndarray,
    elevation_b: np.ndarray,
    depth_b: np.ndarray,
    *,
    wet_threshold_m: float,
    cell_area_m2: float,
) -> dict[str, float | int | None]:
    finite_both = np.isfinite(elevation_a) & np.isfinite(depth_a) & np.isfinite(elevation_b) & np.isfinite(depth_b)
    wet_a = _above_threshold(depth_a, finite_both, wet_threshold_m)
    wet_b = _above_threshold(depth_b, finite_both, wet_threshold_m)
    mask = wet_a | wet_b
    count = int(mask.sum())
    elevation_a = np.asarray(elevation_a, dtype="float64")
    elevation_b = np.asarray(elevation_b, dtype="float64")
    depth_a = np.asarray(depth_a, dtype="float64")
    depth_b = np.asarray(depth_b, dtype="float64")
    statistics: dict[str, float | int | None] = {
        "cells_compared": count,
        "wet_cells_a": int(wet_a.sum()),
        "wet_cells_b": int(wet_b.sum()),
        "wet_cells_both": int((wet_a & wet_b).sum()),
        "flood_area_a_m2": float(wet_a.sum() * cell_area_m2),
        "flood_area_b_m2": float(wet_b.sum() * cell_area_m2),
        "elevation_bias_m": None,
        "elevation_rmse_m": None,
        "depth_bias_m": None,
        "depth_rmse_m": None,
        "depth_max_abs_difference_m": None,
    }
    if count:
        elevation_difference = elevation_a[mask] - elevation_b[mask]
        depth_difference = depth_a[mask] - depth_b[mask]
        statistics.update(
            {
                "elevation_bias_m": float(elevation_difference.mean()),
                "elevation_rmse_m": float(np.sqrt(np.mean(elevation_difference**2))),
                "depth_bias_m": float(depth_difference.mean()),
                "depth_rmse_m": float(np.sqrt(np.mean(depth_difference**2))),
                "depth_max_abs_difference_m": float(np.max(np.abs(depth_difference))),
            }
        )
    return statistics


def compare_analyses(
    analysis_a,
    key_a: str,
    analysis_b,
    key_b: str,
    *,
    resampling=None,
    wet_threshold_m: float = 0.10,
) -> dict[tuple, dict[str, float | int | None]]:
    """Compare two analyses' surface fields per storm, joined on ``(year, event_type, event_id)``.

    Each analysis's actual prepared-grid digest is computed from its own system config. When the digests differ a
    ``resampling`` record must be passed (see :class:`ResamplingRecord`); it is refused unless the record's resampled
    field is actually on the other analysis's prepared grid, the digest stated in the record being ignored. Storms
    are joined by their key columns; a storm missing from either analysis, or present twice in one analysis, is
    refused. For each storm the statistics are taken over the cells finite in both analyses and wet above
    ``wet_threshold_m`` (flood depth greater than the threshold) in at least one, so padding with jointly dry cells
    changes nothing. Differences are ``analysis_a`` minus ``analysis_b``.

    Returns a dict keyed by the storm key tuple; each value holds ``cells_compared``, the wet cell counts and flood
    areas, and the elevation and flood-depth bias, RMSE and maximum absolute difference (``None`` when no cell is
    compared).
    """
    if not np.isfinite(wet_threshold_m) or wet_threshold_m < 0:
        raise ProcessingError(
            _COMPARE, None, f"wet_threshold_m must be finite and non-negative; got {wet_threshold_m!r}"
        )
    transform_a, shape_a, digest_a = _prepared_grid(analysis_a)
    transform_b, shape_b, digest_b = _prepared_grid(analysis_b)
    columns_a, keys_a = _storm_table(analysis_a, "analysis_a")
    columns_b, keys_b = _storm_table(analysis_b, "analysis_b")
    if columns_a != columns_b:
        raise ProcessingError(
            _COMPARE,
            None,
            f"the analyses join storms on different columns: analysis_a on {columns_a}, analysis_b on {columns_b}",
        )
    missing_from_b = sorted(set(keys_a) - set(keys_b), key=repr)
    if missing_from_b:
        labels = ", ".join(_storm_label(columns_a, key) for key in missing_from_b)
        raise ProcessingError(_COMPARE, None, f"storm(s) missing from analysis_b: {labels}")
    missing_from_a = sorted(set(keys_b) - set(keys_a), key=repr)
    if missing_from_a:
        labels = ", ".join(_storm_label(columns_a, key) for key in missing_from_a)
        raise ProcessingError(_COMPARE, None, f"storm(s) missing from analysis_a: {labels}")

    resampled_side = None
    record_fields = None
    target_transform = transform_a
    comparison_transform = transform_a
    if digest_a == digest_b:
        fields_a_all = surface_fields(analysis_a, key_a)
        fields_b_all = surface_fields(analysis_b, key_b)
    else:
        if resampling is None:
            raise ProcessingError(
                _COMPARE,
                None,
                f"prepared grid digest {digest_a} of analysis_a differs from {digest_b} of analysis_b; "
                "pass a resampling record",
            )
        source_digest = _record_value(resampling, "source_digest", "from_digest", "source_grid_digest", "source")
        if source_digest is None:
            raise ProcessingError(_COMPARE, None, "the resampling record names no source digest")
        if source_digest == digest_b:
            resampled_side = "b"
            target_transform, target_shape, target_digest = transform_a, shape_a, digest_a
            other_label = "analysis_a"
        elif source_digest == digest_a:
            resampled_side = "a"
            target_transform, target_shape, target_digest = transform_b, shape_b, digest_b
            other_label = "analysis_b"
        else:
            raise ProcessingError(
                _COMPARE,
                None,
                f"the resampling record's source digest {source_digest!r} is neither analysis_a's {digest_a!r} "
                f"nor analysis_b's {digest_b!r}",
            )
        record_fields = _open_resampled_fields(resampling)
        actual_digest = _field_grid_digest(record_fields)
        if actual_digest != target_digest:
            raise ProcessingError(
                _COMPARE,
                None,
                f"the resampled field's actual digest {actual_digest} differs from {other_label}'s actual digest "
                f"{target_digest}; the digest stated in the record is not trusted",
            )
        record_fields = _on_prepared_grid(record_fields, "the resampled field", target_transform, target_shape)
        comparison_transform = target_transform
        if resampled_side == "a":
            fields_a_all = record_fields
            fields_b_all = surface_fields(analysis_b, key_b)
        else:
            fields_a_all = surface_fields(analysis_a, key_a)
            fields_b_all = record_fields
    cell_area_m2 = float(abs(comparison_transform.a * comparison_transform.e))

    results: dict[tuple, dict[str, float | int | None]] = {}
    for key in sorted(set(keys_a) & set(keys_b), key=repr):
        storm = _storm_label(columns_a, key)
        if resampled_side == "a":
            storm_a = _one_storm_fields(fields_a_all, keys_a[key], storm, "the resampled field")
        else:
            storm_a = _one_storm_fields(fields_a_all, keys_a[key], storm, "analysis_a")
        if resampled_side == "b":
            storm_b = _one_storm_fields(fields_b_all, keys_b[key], storm, "the resampled field")
        else:
            storm_b = _one_storm_fields(fields_b_all, keys_b[key], storm, "analysis_b")
        results[key] = _storm_statistics(
            storm_a[WATER_SURFACE_ELEVATION],
            storm_a[FLOOD_DEPTH],
            storm_b[WATER_SURFACE_ELEVATION],
            storm_b[FLOOD_DEPTH],
            wet_threshold_m=wet_threshold_m,
            cell_area_m2=cell_area_m2,
        )
    return results
