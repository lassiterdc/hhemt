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
    from rasterio.crs import CRS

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
    fields = fields[[WATER_SURFACE_ELEVATION, FLOOD_DEPTH]].load()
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
