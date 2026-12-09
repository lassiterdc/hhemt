"""The one regrid kernel and the native-mesh store layout (DR-9, ADR-5).

Cross-solver comparison of surface fields happens on the prepared DEM grid. This module is the single place a field
reaches that grid from somewhere else:

* ``regrid_regular`` restates a field on a north-up regular grid other than the prepared grid, by bilinear
  interpolation between source cell centres. An adapter on such a grid calls it when its results are consolidated.
* ``rasterize_mesh`` restates a face-valued field of an irregular mesh on the prepared grid: each prepared cell takes
  the value of the face that contains its centre. The comparison reader calls it when a comparison reads a mesh
  adapter, because the consolidated store holds only the native mesh.

Both refuse, rather than return a field that would compare as agreement by accident: a CRS other than the target's
(there is no reprojection here), a grid that is not north-up, an extent that does not overlap the target, and a result
whose fraction of valid target cells is below ``min_valid_fraction``. The threshold is the caller's: this module
carries a default only so a caller with no opinion has a number to start from.

The native-mesh layout is also defined here, so the consolidation gate and the comparison reader read one definition.
A mesh store is a Dataset on the dimensions ``mesh_face``, ``mesh_node`` and ``mesh_vertex`` whose ``mesh_face_id``
and ``mesh_node_id`` coordinates are required and unique, so that the mesh can be mapped directly.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from hhemt.exceptions import ProcessingError

if TYPE_CHECKING:
    import xarray as xr
    from affine import Affine
    from rasterio.crs import CRS

#: A starting value for ``min_valid_fraction``; a caller configures its own.
DEFAULT_MIN_VALID_FRACTION = 0.5

MESH_FACE_DIM = "mesh_face"
MESH_NODE_DIM = "mesh_node"
MESH_VERTEX_DIM = "mesh_vertex"
#: The identifier variables DR-9 names. Both are required in a mesh store and each is unique.
MESH_FACE_ID = "mesh_face_id"
MESH_NODE_ID = "mesh_node_id"
MESH_NODE_X = "mesh_node_x"
MESH_NODE_Y = "mesh_node_y"
#: ``(mesh_face, mesh_vertex)`` zero-based positions along ``mesh_node``; ``-1`` pads a face with fewer vertices.
MESH_FACE_NODES = "mesh_face_nodes"
#: The attribute of a mesh store that names the CRS its node coordinates are in, as WKT.
MESH_CRS_ATTR = "crs_wkt"

_OPERATION = "regrid a surface field to the prepared grid"
_MESH_OPERATION = "validate a native-mesh store"
_MESH_VARIABLES = (MESH_FACE_ID, MESH_NODE_ID, MESH_NODE_X, MESH_NODE_Y, MESH_FACE_NODES)


def _north_up(transform: Affine) -> bool:
    return transform.a > 0 and transform.e < 0 and transform.b == 0 and transform.d == 0


def _bounds(transform: Affine, shape: tuple[int, int]) -> tuple[float, float, float, float]:
    rows, cols = shape
    return transform.c, transform.f + rows * transform.e, transform.c + cols * transform.a, transform.f


def cell_centres(transform: Affine, shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    rows, cols = shape
    xs = transform.c + (np.arange(cols) + 0.5) * transform.a
    ys = transform.f + (np.arange(rows) + 0.5) * transform.e
    return xs, ys


def _refuse(reason: str) -> ProcessingError:
    return ProcessingError(_OPERATION, None, reason)


def _guard_target(dst_crs: CRS, dst_transform: Affine) -> None:
    if not _north_up(dst_transform):
        raise _refuse(f"the target grid is not north-up (transform {tuple(dst_transform)[:6]})")
    if dst_crs is None:
        raise _refuse("the target grid declares no CRS")


def _guard_extent(source: tuple[float, float, float, float], target: tuple[float, float, float, float]) -> None:
    """Refuse a source whose ``(west, south, east, north)`` bounds do not overlap the target's."""
    sw, ss, se, sn = source
    tw, ts, te, tn = target
    if not (sw < te and se > tw and ss < tn and sn > ts):
        raise _refuse(f"the source extent {source} does not overlap the target extent {target}")


def _guard_valid_fraction(result: np.ndarray, min_valid_fraction: float) -> None:
    if not 0.0 < min_valid_fraction <= 1.0:
        raise _refuse(f"min_valid_fraction must lie in (0, 1]; got {min_valid_fraction!r}")
    spatial = result.reshape(-1, *result.shape[-2:])
    fractions = np.isfinite(spatial).mean(axis=(1, 2))
    worst = float(fractions.min())
    if worst < min_valid_fraction:
        raise _refuse(
            f"only {worst:.4f} of the target cells hold a valid value, below the configured minimum "
            f"{min_valid_fraction:.4f}"
        )


def regrid_regular(
    values: np.ndarray,
    *,
    src_crs: CRS,
    src_transform: Affine,
    dst_crs: CRS,
    dst_transform: Affine,
    dst_shape: tuple[int, int],
    min_valid_fraction: float = DEFAULT_MIN_VALID_FRACTION,
) -> np.ndarray:
    """Bilinear restatement of ``values`` (``(..., rows, cols)``, north-up) on the target grid.

    A target cell centre outside the hull of the source cell centres, or touching a source cell with no value, has no
    value. Leading axes (events) are carried through unchanged.
    """
    values = np.asarray(values, dtype="float64")
    if values.ndim < 2:
        raise _refuse(f"a field needs at least two spatial dimensions; got shape {values.shape}")
    _guard_target(dst_crs, dst_transform)
    if src_crs != dst_crs:
        raise _refuse(f"CRS mismatch: the source is in {src_crs} and the target in {dst_crs}; no reprojection is done")
    if not _north_up(src_transform):
        raise _refuse(f"the source grid is not north-up (transform {tuple(src_transform)[:6]})")
    src_shape = values.shape[-2:]
    _guard_extent(_bounds(src_transform, src_shape), _bounds(dst_transform, dst_shape))

    xs, ys = cell_centres(dst_transform, dst_shape)
    col = (xs - src_transform.c) / src_transform.a - 0.5
    row = (ys - src_transform.f) / src_transform.e - 0.5
    tolerance = 1e-9
    col_ok = (col >= -tolerance) & (col <= src_shape[1] - 1 + tolerance)
    row_ok = (row >= -tolerance) & (row <= src_shape[0] - 1 + tolerance)
    col = np.clip(col, 0, src_shape[1] - 1)
    row = np.clip(row, 0, src_shape[0] - 1)
    c0 = np.minimum(np.floor(col).astype(int), max(src_shape[1] - 2, 0))
    r0 = np.minimum(np.floor(row).astype(int), max(src_shape[0] - 2, 0))
    c1 = np.minimum(c0 + 1, src_shape[1] - 1)
    r1 = np.minimum(r0 + 1, src_shape[0] - 1)
    wc = (col - c0)[None, :]
    wr = (row - r0)[:, None]

    result = np.zeros((*values.shape[:-2], *dst_shape), dtype="float64")
    invalid = np.zeros(result.shape, dtype=bool)
    for rows_, cols_, weight in (
        (r0, c0, (1 - wr) * (1 - wc)),
        (r0, c1, (1 - wr) * wc),
        (r1, c0, wr * (1 - wc)),
        (r1, c1, wr * wc),
    ):
        neighbour = values[..., rows_[:, None], cols_[None, :]]
        used = weight > 0
        invalid |= used & np.isnan(neighbour)
        result += np.where(used, weight * np.nan_to_num(neighbour), 0.0)
    inside = row_ok[:, None] & col_ok[None, :]
    result[invalid | ~inside] = np.nan
    _guard_valid_fraction(result, min_valid_fraction)
    return result


def check_mesh_store(ds: xr.Dataset, group: str) -> None:
    """Refuse a dataset that is not a well-formed native-mesh store.

    Required: the ``mesh_face_id`` and ``mesh_node_id`` variables, each unique, on ``mesh_face`` and ``mesh_node``;
    the node coordinates, the face connectivity and the CRS attribute the rasterizer reads; and connectivity that
    names only nodes the store holds.
    """

    def refuse(reason: str) -> ProcessingError:
        return ProcessingError(_MESH_OPERATION, group, reason)

    for name in _MESH_VARIABLES:
        if name not in ds.variables:
            raise refuse(
                f"{group} has no {name}; a mesh store carries {list(_MESH_VARIABLES)} and every face and node id"
            )
    for name, dim in ((MESH_FACE_ID, MESH_FACE_DIM), (MESH_NODE_ID, MESH_NODE_DIM)):
        ids = ds[name]
        if ids.dims != (dim,):
            raise refuse(f"{name} must be one-dimensional on {dim}; it has dimensions {ids.dims}")
        values = ids.values
        if values.dtype.kind == "f" and np.isnan(values).any():
            raise refuse(f"{name} holds a missing identifier")
        unique, counts = np.unique(values, return_counts=True)
        if unique.size != values.size:
            raise refuse(f"{name} is not unique: {unique[counts > 1][:5].tolist()} occur more than once")
    n_nodes = ds.sizes[MESH_NODE_DIM]
    for name in (MESH_NODE_X, MESH_NODE_Y):
        if ds[name].dims != (MESH_NODE_DIM,):
            raise refuse(f"{name} must be one-dimensional on {MESH_NODE_DIM}; it has dimensions {ds[name].dims}")
    faces = ds[MESH_FACE_NODES]
    if faces.dims != (MESH_FACE_DIM, MESH_VERTEX_DIM):
        raise refuse(f"{MESH_FACE_NODES} must have dimensions ({MESH_FACE_DIM}, {MESH_VERTEX_DIM}); has {faces.dims}")
    connectivity = faces.values
    if connectivity.dtype.kind not in "iu":
        raise refuse(f"{MESH_FACE_NODES} must hold integer node positions; it holds {connectivity.dtype}")
    if (connectivity >= n_nodes).any() or (connectivity < -1).any():
        raise refuse(f"{MESH_FACE_NODES} names a node position outside 0..{n_nodes - 1}")
    if ((connectivity >= 0).sum(axis=1) < 3).any():
        raise refuse(f"{MESH_FACE_NODES} holds a face with fewer than three nodes")
    if MESH_CRS_ATTR not in ds.attrs:
        raise refuse(f"{group} has no {MESH_CRS_ATTR} attribute naming the CRS of its node coordinates")


def is_mesh_dataset(ds: xr.Dataset) -> bool:
    """Whether ``ds`` uses any part of the native-mesh layout, so that it must pass ``check_mesh_store``."""
    return any(dim in ds.dims for dim in (MESH_FACE_DIM, MESH_NODE_DIM)) or any(
        name in ds.variables for name in (MESH_FACE_ID, MESH_NODE_ID)
    )


def is_mesh_group(group: str) -> bool:
    """Whether ``group`` is a ``{family}/mesh/summary`` group, read from its path alone."""
    parts = group.strip("/").rsplit("/", 2)
    return len(parts) == 3 and parts[1] == "mesh" and parts[2] == "summary"


def rasterize_mesh(
    mesh: xr.Dataset,
    field: xr.DataArray,
    *,
    dst_crs: CRS,
    dst_transform: Affine,
    dst_shape: tuple[int, int],
    min_valid_fraction: float = DEFAULT_MIN_VALID_FRACTION,
) -> np.ndarray:
    """Restate the face-valued ``field`` (``(..., mesh_face)``) of ``mesh`` on the target grid.

    A target cell takes the value of the face that contains its centre; a cell no face contains has no value.
    ``mesh`` must already satisfy ``check_mesh_store``.
    """
    from rasterio.crs import CRS
    from rasterio.features import rasterize

    if field.dims[-1] != MESH_FACE_DIM or field.sizes[MESH_FACE_DIM] != mesh.sizes[MESH_FACE_DIM]:
        raise _refuse(f"{field.name} is not a face-valued field of the mesh (dimensions {field.dims})")
    _guard_target(dst_crs, dst_transform)
    mesh_crs = CRS.from_wkt(mesh.attrs[MESH_CRS_ATTR])
    if mesh_crs != dst_crs:
        raise _refuse(f"CRS mismatch: the mesh is in {mesh_crs} and the target in {dst_crs}; no reprojection is done")
    x, y = mesh[MESH_NODE_X].values, mesh[MESH_NODE_Y].values
    connectivity = mesh[MESH_FACE_NODES].values
    _guard_extent((x.min(), y.min(), x.max(), y.max()), _bounds(dst_transform, dst_shape))

    def shapes():
        for index, nodes in enumerate(connectivity):
            nodes = nodes[nodes >= 0]
            ring = [(float(x[n]), float(y[n])) for n in nodes]
            yield {"type": "Polygon", "coordinates": [[*ring, ring[0]]]}, index

    face_at_cell = rasterize(shapes(), out_shape=dst_shape, transform=dst_transform, fill=-1, dtype="int32")
    found = face_at_cell >= 0
    values = np.asarray(field.values, dtype="float64")
    result = np.full((*values.shape[:-1], *dst_shape), np.nan)
    result[..., found] = values[..., face_at_cell[found]]
    _guard_valid_fraction(result, min_valid_fraction)
    return result
