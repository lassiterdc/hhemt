"""Offline vertical transformations and submit-side open-license grid prefetch.

All transformation checks use the system-local grid directory before PROJ's
installed data directories. Temporary changes to PROJ's process-wide settings are
restored on both success and refusal. Prefetch alone downloads grid files; neither
reconcile nor check_availability can turn on network access.
"""

from __future__ import annotations

import hashlib
import os
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from hhemt.exceptions import ConfigurationError
from hhemt.surface.locator import SurfaceProducts
from hhemt.surface.record import ProjGrid, SurfaceRecord

if TYPE_CHECKING:
    from collections.abc import Iterator

    from pyproj.transformer import TransformerGroup

    from hhemt.surface.config import SurfaceSource
    from hhemt.surface.ingest import SourceRaster


@contextmanager
def _proj_environment(cfg_system: Any) -> Iterator[Path]:
    from pyproj import datadir, network

    grids = Path(cfg_system.system_directory) / "surface" / "proj_grids"
    previous_data = datadir.get_data_dir()
    previous_network = network.is_network_enabled()
    # pyproj opens proj.db from the FIRST data directory, not the first one
    # containing it. Link the installed database so the local grid search path
    # can genuinely precede the installed directories without breaking lookup.
    grids.mkdir(parents=True, exist_ok=True)
    database = grids / "proj.db"
    if not database.exists():
        installed = next(
            Path(path) / "proj.db" for path in previous_data.split(os.pathsep) if (Path(path) / "proj.db").is_file()
        )
        try:
            database.symlink_to(installed)
        except FileExistsError:
            pass  # Another preparation process installed the same link.
    try:
        datadir.set_data_dir(str(grids) + os.pathsep + previous_data)
        network.set_network_enabled(False)
        yield grids
    finally:
        datadir.set_data_dir(previous_data)
        network.set_network_enabled(previous_network)


def _group(entry: SurfaceSource, cfg_system: Any, horizontal_epsg: int) -> TransformerGroup:
    from pyproj.transformer import TransformerGroup

    if entry.vertical_epsg is None:
        raise ConfigurationError(
            field="surface_preparation.sources",
            message=f"Source {entry.name!r}: vertical_epsg must be filled before preparation",
        )

    return TransformerGroup(
        f"EPSG:{horizontal_epsg}+{entry.vertical_epsg}",
        f"EPSG:{cfg_system.crs.horizontal_epsg}+{cfg_system.crs.vertical_epsg}",
        always_xy=True,
    )


def _require_available(entry: SurfaceSource, cfg_system: Any, group: TransformerGroup) -> None:
    if group.best_available and group.transformers:
        return
    if entry.vertical_offset_m is not None:
        return
    missing = sorted(
        {
            grid.short_name
            for operation in group.unavailable_operations
            for grid in operation.grids
            if not grid.available
        }
    )
    grids = ", ".join(missing) if missing else "no available transformation"
    raise ConfigurationError(
        field="surface_preparation.sources",
        message=(
            f"Source {entry.name!r}: vertical EPSG:{entry.vertical_epsg} -> "
            f"EPSG:{cfg_system.crs.vertical_epsg} requires unavailable PROJ grids: {grids}. "
            f"Prefetch grids into {Path(cfg_system.system_directory) / 'surface' / 'proj_grids'} "
            "or supply vertical_offset_m. PROJ network access is disabled."
        ),
    )


def check_availability(entry: SurfaceSource, cfg_system: Any) -> None:
    """Preflight the same offline transformation/fallback policy as reconcile."""
    if entry.vertical_epsg == cfg_system.crs.vertical_epsg:
        return
    with _proj_environment(cfg_system):
        group = _group(entry, cfg_system, cfg_system.crs.horizontal_epsg)
        _require_available(entry, cfg_system, group)


def reconcile(source: SourceRaster, cfg_system: Any) -> SourceRaster:
    """Reconcile valid cell elevations; preserve masks and no-op array identity.

    Ingest has already placed the horizontal grid in the system CRS. Transform
    cell centres in that grid; only transformed z values enter the returned raster.
    A configured offset is used only when the best PROJ operation is unavailable.
    """
    entry = source.entry
    if entry.vertical_epsg == cfg_system.crs.vertical_epsg:
        return source
    with _proj_environment(cfg_system):
        horizontal = source.crs.to_epsg()
        if horizontal is None:
            raise ConfigurationError(
                field="surface_preparation.sources",
                message=f"Source {entry.name!r} has no EPSG horizontal CRS after ingestion",
            )
        group = _group(entry, cfg_system, horizontal)
        _require_available(entry, cfg_system, group)
        if not group.best_available or not group.transformers:
            array = source.array + entry.vertical_offset_m
        else:
            rows, cols = np.nonzero(~np.ma.getmaskarray(source.array))
            transform = source.transform
            xs = transform.a * (cols + 0.5) + transform.b * (rows + 0.5) + transform.c
            ys = transform.d * (cols + 0.5) + transform.e * (rows + 0.5) + transform.f
            _, _, elevations = group.transformers[0].transform(
                xs, ys, np.asarray(source.array)[rows, cols], errcheck=True
            )
            dtype = source.array.dtype if np.issubdtype(source.array.dtype, np.floating) else np.dtype("float64")
            array = source.array.astype(dtype, copy=True)
            array[rows, cols] = elevations
    return replace(source, array=array, entry=entry.model_copy(update={"vertical_epsg": cfg_system.crs.vertical_epsg}))


def prefetch_grids(cfg_system: Any) -> list[ProjGrid]:
    """Download needed open-license grids and atomically record their checksums.

    This submit-side operation is invoked before Snakemake. An unresolved grid is
    not silently replaced with an inferior operation: preflight/reconcile apply
    the refusal or explicit-offset policy after prefetch.
    """
    sources = [
        entry for entry in cfg_system.surface_preparation.sources if entry.vertical_epsg != cfg_system.crs.vertical_epsg
    ]
    if not sources:
        return []
    with _proj_environment(cfg_system) as directory:
        directory.mkdir(parents=True, exist_ok=True)
        for entry in sources:
            group = _group(entry, cfg_system, cfg_system.crs.horizontal_epsg)
            group.download_grids(directory=str(directory), open_license=True)
        grids = []
        for path in sorted(directory.iterdir()):
            if path.is_file() and path.name != "proj.db":
                with path.open("rb") as stream:
                    checksum = hashlib.file_digest(stream, "sha256").hexdigest()
                grids.append(ProjGrid(path=path, sha256=checksum))
    products = SurfaceProducts.for_system(cfg_system)
    record = SurfaceRecord.read(products.record) if products.record.exists() else SurfaceRecord()
    record.proj_grids = grids
    record.write(products.record)
    return grids
