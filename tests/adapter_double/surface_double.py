"""Seam doubles that write ``max_water_surface_elevation`` only, on each geometry the comparison reader meets (DR-9).

ADR-1 adds no mesh solver, so the regrid kernel, the native-mesh store and the comparison reader are exercised against
these. :class:`SurfaceDoubleAdapter` is the base double with one more behaviour: its consolidate act writes the
elevation of an analytic field into an analysis store, in the form its geometry calls for.

``prepared``  the prepared grid itself: stored as written in the ``surface`` group.
``regular``   a regular grid other than the prepared one: regridded through the kernel, then stored in the
              ``surface`` group, as DR-9 asks of a regular-grid adapter.
``mesh``      an irregular mesh: only the native mesh is stored, with unique ``mesh_face_id`` and ``mesh_node_id``.

An instance is not registered on import (the conformance suite enumerates the registry); a test registers it.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import xarray as xr
from affine import Affine
from rasterio.crs import CRS

from hhemt import regrid
from hhemt.adapters import base
from hhemt.comparison import WATER_SURFACE_ELEVATION
from hhemt.surface.locator import grid_digest
from tests.adapter_double.double_adapter import DoubleAdapter, DoubleScenario

#: ``(x, y) -> elevation``, vectorized: the analytic field a double writes.
Elevation = Callable[[np.ndarray, np.ndarray], np.ndarray]

Grid = tuple[CRS, Affine, tuple[int, int]]

_ELEVATION_ATTRS = {"units": "m", "long_name": "Maximum water surface elevation"}


@dataclass(frozen=True, slots=True)
class SurfaceDoubleScenario(DoubleScenario):
    """A double scenario that consolidates into the analysis store at ``store``."""

    store: Path | None = None


@dataclass(frozen=True)
class TriangleMesh:
    """A triangular mesh: node coordinates and zero-based node positions of each face."""

    crs: CRS
    node_x: np.ndarray
    node_y: np.ndarray
    face_nodes: np.ndarray


def triangulated_grid(crs: CRS, transform: Affine, shape: tuple[int, int]) -> TriangleMesh:
    """Two triangles per cell of the north-up grid ``transform`` and ``shape`` describe, on its lattice of corners."""
    rows, cols = shape
    node_col, node_row = np.meshgrid(np.arange(cols + 1), np.arange(rows + 1))
    node_x = (transform.c + node_col * transform.a).ravel()
    node_y = (transform.f + node_row * transform.e).ravel()
    faces = []
    for row in range(rows):
        for col in range(cols):
            nw = row * (cols + 1) + col
            ne, sw, se = nw + 1, nw + cols + 1, nw + cols + 2
            faces += [(nw, sw, se), (nw, se, ne)]
    return TriangleMesh(crs, node_x, node_y, np.asarray(faces, dtype="int64"))


class SurfaceDoubleAdapter(DoubleAdapter):
    """The double, writing an analytic elevation field in the form its geometry calls for."""

    def __init__(
        self,
        key: str,
        elevation: Elevation,
        prepared: Grid,
        *,
        native: Grid | TriangleMesh | None = None,
        coupled: bool = False,
        common_grid_id: str | None = None,
        face_ids: np.ndarray | None = None,
    ) -> None:
        """``native`` is ``None`` for the prepared grid, a ``(crs, transform, shape)`` grid, or a mesh."""
        self.key = key
        self.elevation = elevation
        self.prepared = prepared
        self.native = native
        self.coupled = coupled
        self.common_grid_id = common_grid_id
        self.face_ids = face_ids

    @property
    def group(self) -> str:
        kind = "mesh" if isinstance(self.native, TriangleMesh) else "surface"
        return f"/{self.key}/{kind}/summary"

    def declare(self) -> base.Descriptor:
        inputs = {base.ScenarioInput.SWMM_NETWORK.value, base.ScenarioInput.SURFACE_PRODUCTS.value}
        return replace(
            super().declare(),
            key=self.key,
            consolidated_groups={"peak_flood_depth": self.group},
            accepted_scenario_inputs=frozenset(inputs if self.coupled else ()),
            vocabulary_extension={WATER_SURFACE_ELEVATION: _ELEVATION_ATTRS},
        )

    def consolidate(self, scenario: SurfaceDoubleScenario) -> None:
        ds = self._mesh_dataset(self.native) if isinstance(self.native, TriangleMesh) else self._grid_dataset()
        scenario.store.parent.mkdir(parents=True, exist_ok=True)
        ds.to_zarr(scenario.store, group=self.group.lstrip("/"), mode="a", consolidated=False)

    def _grid_dataset(self) -> xr.Dataset:
        crs, transform, shape = self.prepared
        xs, ys = regrid.cell_centres(transform, shape)
        if self.native is None:
            values = self.elevation(*np.meshgrid(xs, ys))
        else:
            native_crs, native_transform, native_shape = self.native
            values = regrid.regrid_regular(
                self.elevation(*np.meshgrid(*regrid.cell_centres(native_transform, native_shape))),
                src_crs=native_crs,
                src_transform=native_transform,
                dst_crs=crs,
                dst_transform=transform,
                dst_shape=shape,
            )
        return xr.Dataset(
            {WATER_SURFACE_ELEVATION: (("event_iloc", "y", "x"), values[None])},
            coords={"event_iloc": [0], "y": ys, "x": xs},
            attrs={"common_grid_id": self.common_grid_id or grid_digest(crs, transform, shape)},
        )

    def _mesh_dataset(self, mesh: TriangleMesh) -> xr.Dataset:
        faces = mesh.face_nodes
        elevation = self.elevation(mesh.node_x[faces].mean(axis=1), mesh.node_y[faces].mean(axis=1))
        face_ids = np.arange(len(faces)) if self.face_ids is None else self.face_ids
        attrs = {regrid.MESH_CRS_ATTR: mesh.crs.to_wkt()}
        if self.common_grid_id is not None:
            attrs["common_grid_id"] = self.common_grid_id
        return xr.Dataset(
            {WATER_SURFACE_ELEVATION: (("event_iloc", regrid.MESH_FACE_DIM), elevation[None])},
            coords={
                "event_iloc": [0],
                regrid.MESH_FACE_ID: (regrid.MESH_FACE_DIM, face_ids),
                regrid.MESH_NODE_ID: (regrid.MESH_NODE_DIM, np.arange(len(mesh.node_x))),
                regrid.MESH_NODE_X: (regrid.MESH_NODE_DIM, mesh.node_x),
                regrid.MESH_NODE_Y: (regrid.MESH_NODE_DIM, mesh.node_y),
                regrid.MESH_FACE_NODES: ((regrid.MESH_FACE_DIM, regrid.MESH_VERTEX_DIM), faces),
            },
            attrs=attrs,
        )
