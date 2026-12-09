"""V0037: rename only registered families' consolidated surface branches."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import xarray as xr
import yaml
import zarr
from rasterio.crs import CRS
from rasterio.errors import CRSError

from hhemt.adapters import registry
from hhemt.scenario_records import MEMBER_RECORDS_SUBDIR, SCENARIO_RECORDS_SUBDIR, _atomic_write_json
from hhemt.surface.locator import anchored_grid, grid_digest
from hhemt.utils import (
    CONSOLIDATION_STAMP_ATTRS,
    consolidate_zarr_store,
    deferred_consolidation,
    open_store,
    update_zarr_root_attrs,
)
from hhemt.version_migration.context import MigrationContext, PlannedOp

version_from: int = 36
version_to: int = 37
description: str = "Rename the consolidated triton group kind to surface and identify verified prepared grids"

_BRANCHES = ("summary", "timeseries")
_CLEARING_FIELD = "consolidated_summaries_cleared"
_GRID_FIELDS = ("target_dem_resolution", "processed_xllcorner", "processed_yllcorner", "nrows", "ncols")


def _is_group_dir(path: Path) -> bool:
    metadata = path / "zarr.json"
    if metadata.is_file():
        return json.loads(metadata.read_text())["node_type"] == "group"
    return (path / ".zgroup").is_file()


def _configured_grid(*directories: Path):
    """Use cached anchors only; migration must not open DEM sources or rebuild a transform from a group."""
    for directory in directories:
        for rel in ("cached_configs/system.yaml", "cfg_system.yaml"):
            config_path = directory / rel
            if not config_path.is_file():
                continue
            cfg = yaml.safe_load(config_path.read_text()) or {}
            epsg = (cfg.get("crs") or {}).get("horizontal_epsg")
            values = tuple(cfg.get(name) for name in _GRID_FIELDS)
            if epsg is None or any(value is None for value in values):
                return None
            return anchored_grid(epsg, *values)
    return None


def _matches_grid(ds: xr.Dataset, grid) -> bool:
    crs, transform, (rows, cols) = grid
    mappings = {name for name in ("crs", "spatial_ref") if name in ds.variables}
    for variable in ds.data_vars.values():
        name = variable.attrs.get("grid_mapping")
        if isinstance(name, str) and name in ds.variables:
            mappings.add(name)
    declarations = [ds.attrs]
    declarations.extend(ds[name].attrs for name in sorted(mappings))
    declared = False
    try:
        for attrs in declarations:
            for key in ("crs_wkt", "spatial_ref", "crs", "horizontal_epsg"):
                if key in attrs:
                    if CRS.from_user_input(attrs[key]) != crs:
                        return False
                    declared = True
    except CRSError:
        return False
    if not declared:
        return False
    for axis, size, step, origin in (("x", cols, transform.a, transform.c), ("y", rows, transform.e, transform.f)):
        if axis not in ds.coords or ds[axis].dims != (axis,) or ds.sizes[axis] != size:
            return False
        expected = origin + (np.arange(size) + 0.5) * step
        if not np.issubdtype(ds[axis].dtype, np.number) or not np.allclose(
            ds[axis].values, expected, rtol=0, atol=abs(step) * 1e-6
        ):
            return False
    return True


def _analysis_dirs(root: Path) -> Iterator[Path]:
    yield root
    for parent in (root, *sorted(root.glob("_test*"))):
        if not parent.is_dir():
            continue
        if parent != root:
            yield parent
        yield from sorted(p for p in (parent / "members").glob("member_*") if p.is_dir())


def _tree_nodes(directory: Path) -> Iterator[tuple[Path, Path, tuple[Path, ...]]]:
    analysis = directory / "analysis_datatree.zarr"
    if _is_group_dir(analysis):
        yield analysis, analysis, (directory,)
    experiment = directory / "experiment_datatree.zarr"
    if _is_group_dir(experiment):
        for node in sorted(experiment.glob("member_*")):
            if _is_group_dir(node):
                configs = (directory / "members" / node.name, directory / MEMBER_RECORDS_SUBDIR / node.name, directory)
                yield experiment, node, configs


def _rewrite_tree(store: str, moves: dict[str, dict[str, str | None]], unstamped: list[str]) -> None:
    store = Path(store)
    v2_index = store / ".zmetadata"
    had_v2_index = v2_index.is_file()
    v2_index.unlink(missing_ok=True)  # EXEMPT-DU: migration-primitive
    with deferred_consolidation(store):
        root = zarr.open_group(store, mode="r+", use_consolidated=False)
        for kind, branches in moves.items():
            old = store / kind
            new_kind = str(Path(kind).with_name("surface"))
            new = store / new_kind
            for branch, digest in branches.items():
                attrs = root[f"{kind}/{branch}"].attrs
                if digest is not None:
                    attrs["common_grid_id"] = digest
                elif "common_grid_id" in attrs:
                    del attrs["common_grid_id"]
            if all(
                child.name in branches or child.name in {"zarr.json", ".zgroup", ".zattrs"} for child in old.iterdir()
            ):
                old.rename(new)
            else:
                root.create_group(new_kind, attributes=dict(root[kind].attrs))
                for branch in branches:
                    (old / branch).rename(new / branch)
        if unstamped:
            if root.metadata.zarr_format == 3:
                update_zarr_root_attrs(store, remove=CONSOLIDATION_STAMP_ATTRS)
            else:
                root.attrs.put(
                    {key: value for key, value in root.attrs.items() if key not in CONSOLIDATION_STAMP_ATTRS}
                )
    if had_v2_index:
        consolidate_zarr_store(store)


def _rewrite_stems(payload: dict, renames: dict[str, str]) -> bool:
    clearing = payload.get(_CLEARING_FIELD)
    if not isinstance(clearing, dict):
        return False
    changed = False
    for groups in clearing.get("stems", {}).values():
        for old in groups.keys() & renames.keys():
            new = renames[old]
            if new in groups and groups[new] != groups[old]:
                raise ValueError(f"Clearing record names both {old} and {new} with different variables")
            groups[new] = groups.pop(old)
            changed = True
    return changed


def _log_updates(directory: Path, renames: dict[str, str]) -> Iterator[tuple[Path, dict]]:
    for path in sorted((directory / "sims").glob("*/log_*.json")):
        payload = json.loads(path.read_text())
        if _rewrite_stems(payload, renames):
            yield path, payload
    for path in sorted((directory / SCENARIO_RECORDS_SUBDIR).glob("*.json")):
        payload = json.loads(path.read_text())
        changed = False
        for log in (payload.get("model_logs") or {}).values():
            changed |= _rewrite_stems(log, renames)
        if changed:
            yield path, payload


def upgrade(ctx: MigrationContext) -> None:
    families = sorted({registry.family_for(key) for key in registry.keys()})
    directories = list(_analysis_dirs(Path(ctx.target_dir)))
    stores = {}
    for directory in directories:
        for store, node, config_dirs in _tree_nodes(directory):
            for family in families:
                kind = node / family / "triton"
                if not _is_group_dir(kind):
                    continue
                if kind.with_name("surface").exists():
                    raise ValueError(f"V0037 refuses {kind}: sibling surface group already exists")
                branches = [branch for branch in _BRANCHES if _is_group_dir(kind / branch)]
                if not branches:
                    continue
                grid = _configured_grid(*config_dirs)
                digest = None if grid is None else grid_digest(*grid)
                stamps = {}
                for branch in branches:
                    group = (kind / branch).relative_to(store).as_posix()
                    stamp = None
                    if grid is not None:
                        with open_store(store, group=group, kind="zarr", chunks=None, prefer_index=False) as ds:
                            if _matches_grid(ds, grid):
                                stamp = digest
                    stamps[branch] = stamp
                stores.setdefault(store, {})[kind.relative_to(store).as_posix()] = stamps

    # The runner prints the unstamped destinations as part of each store's migration report.
    ctx._apply_surface_group_kind = _rewrite_tree  # type: ignore[attr-defined]
    for store, moves in stores.items():
        unstamped = [
            f"{Path(kind).with_name('surface').as_posix()}/{branch}"
            for kind, branches in moves.items()
            for branch, stamp in branches.items()
            if stamp is None
        ]
        args = {"store": str(store), "moves": moves, "unstamped": unstamped}
        ctx.plan.append(PlannedOp("surface_group_kind", args))  # type: ignore[arg-type]

    # Also repair records on a retry after the store move succeeded but writing its logs was interrupted.
    renames = {f"{family}/triton/{branch}": f"{family}/surface/{branch}" for family in families for branch in _BRANCHES}
    updates = {}

    def apply_record(path: Path) -> None:
        _atomic_write_json(path, updates.pop(path))

    ctx._apply_surface_clearing_record = apply_record  # type: ignore[attr-defined]
    for directory in directories:
        record_dirs = (directory, *sorted((directory / MEMBER_RECORDS_SUBDIR).glob("member_*")))
        for records in record_dirs:
            for path, payload in _log_updates(records, renames):
                updates[path] = payload
                ctx.plan.append(PlannedOp("surface_clearing_record", {"path": path}))  # type: ignore[arg-type]
