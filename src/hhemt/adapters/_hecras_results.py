"""The HEC-RAS plan-HDF reader: a solved plan's results as a native-mesh store (DR-16).

The reader opens the plan HDF with h5py (no ``ras-commander``) and returns one ``xarray.Dataset`` in the layout
:mod:`hhemt.regrid` defines: dimensions ``mesh_face`` (one face per REAL computation cell), ``mesh_node`` (the
facepoints those cells use) and ``mesh_vertex``. HEC-RAS appends ghost cells along the perimeter (the measured 7.0.2
file holds 400 real cells and 80 ghost cells in every cell-valued dataset); they have no ground height and fewer than
three facepoints, so the reader drops them, and a ghost cell is never a face of the store.

Measured layout of a 7.0.2 plan HDF (``tests/fixtures/hecras/measurement_record.json``, ``hecras_7_0_2``), with
``A`` = ``Geometry/2D Flow Areas/{area}`` and ``T`` = ``Results/Unsteady/Output/Output Blocks/Base Output``::

    {A}/Cells Center Coordinate            (n_cells, 2)  real cells first, ghost cells after
    {A}/Cells FacePoint Indexes            (n_cells, 4)  -1 pads a cell with fewer facepoints
    {A}/Cells Minimum Elevation            (n_cells,)    NaN in ghost cells
    {A}/FacePoints Coordinate, Elevation   (n_fp, 2), (n_fp,)
    Geometry/2D Flow Areas/Cell Info       (n_areas, 2)  first cell index and real-cell count of each area
    T/Unsteady Time Series/Time            (n_t,)        days since the start of the run
    T/Unsteady Time Series/2D Flow Areas/{area}/Water Surface              (n_t, n_cells)
    .../Cell Velocity - Velocity X, Velocity Y                             (n_t, n_cells)
    T/Summary Output/2D Flow Areas/{area}/Maximum Water Surface            (2, n_cells)  value row, time row

HEC-RAS 7.0.2 writes no depth dataset: depth is the water surface minus the cell's ground height
(``Cells Minimum Elevation``). That ground height is the minimum of the elevations of the cell's own facepoints, which
is not the DEM value at the cell centre that TRITON measures depth from, so the reader records both heights and the
residual between them (see :func:`read_plan_hdf`).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path

import h5py
import numpy as np
import xarray as xr

from hhemt.exceptions import ProcessingError
from hhemt.regrid import (
    MESH_CRS_ATTR,
    MESH_FACE_DIM,
    MESH_FACE_ID,
    MESH_FACE_NODES,
    MESH_NODE_DIM,
    MESH_NODE_ID,
    MESH_NODE_X,
    MESH_NODE_Y,
    MESH_VERTEX_DIM,
)

_OPERATION = "read a HEC-RAS plan HDF"

#: The depth (m) at or below which a flood velocity is undefined: the TRITON threshold of the same name
#: (``config.analysis.DEFAULT_FLOOD_VELOCITY_MIN_DEPTH_M``), repeated here so this module imports no config model.
#: The consolidation act passes the analysis's configured value.
FLOOD_VELOCITY_MIN_DEPTH_M = 0.001

#: The time dimension of the series, as TRITON's series stores name it; its coordinate is minutes since the run start.
TIME_DIM = "timestep"

_GEOMETRY = "Geometry/2D Flow Areas"
_BASE_OUTPUT = "Results/Unsteady/Output/Output Blocks/Base Output"
_SERIES = f"{_BASE_OUTPUT}/Unsteady Time Series"
_SUMMARY = f"{_BASE_OUTPUT}/Summary Output/2D Flow Areas"
_DAYS_TO_MINUTES = 1440.0

#: Variables the reader writes beyond hhemt's CF tables, in the shape of a ``cf_conventions`` table entry. The adapter
#: declares this mapping as its ``Descriptor.vocabulary_extension``; every other variable the reader writes is a name
#: the CF tables already carry (``flood_depth``, ``max_flood_depth``, ``water_surface_elevation``,
#: ``max_water_surface_elevation`` and the TRITON flood-velocity names).
VOCABULARY_EXTENSION: Mapping[str, Mapping[str, str | None]] = {
    "ground_elevation": {
        "standard_name": None,
        "long_name": (
            "Ground height of the computation cell as HEC-RAS holds it (Cells Minimum Elevation); "
            "flood depth is measured from it"
        ),
        "units": "m",
        "cell_methods": None,
    },
    "terrain_elevation": {
        "standard_name": None,
        "long_name": (
            "Terrain height of the computation cell the surface residual is checked against "
            "(see the variable's terrain_source attribute)"
        ),
        "units": "m",
        "cell_methods": None,
    },
    "x_flood_velocity": {
        "standard_name": None,
        "long_name": "Cell velocity x-component the solver wrote (depth-averaged, grid x axis)",
        "units": "m s-1",
        "cell_methods": None,
    },
    "y_flood_velocity": {
        "standard_name": None,
        "long_name": "Cell velocity y-component the solver wrote (depth-averaged, grid y axis)",
        "units": "m s-1",
        "cell_methods": None,
    },
    "max_abs_water_surface_residual": {
        "standard_name": None,
        "long_name": (
            "Largest absolute difference over real cells and output prints between the solver's water-surface "
            "elevation and terrain plus flood depth"
        ),
        "units": "m",
        "cell_methods": None,
    },
}


def _refuse(path: Path, reason: str) -> ProcessingError:
    return ProcessingError(_OPERATION, path, reason)


def _text(value) -> str:
    return value.decode("utf-8", "replace") if isinstance(value, bytes) else str(value)


def _dataset(hdf: h5py.File, path: Path, name: str):
    try:
        return hdf[name]
    except KeyError:
        raise _refuse(path, f"the plan HDF has no dataset {name!r}; it is not a solved HEC-RAS 2D plan") from None


def _area(hdf: h5py.File, path: Path, area: str | None) -> tuple[str, int, int]:
    """The 2D flow area to read, and its first real-cell index and real-cell count."""
    attributes = _dataset(hdf, path, f"{_GEOMETRY}/Attributes")[:]
    names = [_text(n).strip() for n in attributes["Name"]]
    info = _dataset(hdf, path, f"{_GEOMETRY}/Cell Info")[:]
    if area is None:
        if len(names) != 1:
            raise _refuse(
                path,
                f"the plan HDF holds {len(names)} 2D flow areas {names}; the native-mesh store holds one, so name "
                "the area to read",
            )
        area = names[0]
    if area not in names:
        raise _refuse(path, f"the plan HDF has no 2D flow area {area!r}; it holds {names}")
    start, count = (int(v) for v in info[names.index(area)])
    return area, start, count


def read_plan_hdf(
    path: str | Path,
    *,
    area: str | None = None,
    terrain_m: np.ndarray | Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
    terrain_source: str | None = None,
    terrain_bounds_m: Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]] | None = None,
    flood_velocity_min_depth_m: float = FLOOD_VELOCITY_MIN_DEPTH_M,
) -> xr.Dataset:
    """The solved plan at ``path`` as a native-mesh store (no ghost cell), with every output a comparison needs.

    ``terrain_m`` is the terrain height of each REAL cell, in cell order (or a function of the cell-centre ``x`` and
    ``y`` arrays returning it), from a source independent of the plan's own ground height (the consolidation act
    samples the prepared DEM at the cell centres). With none given, the
    independent source is the plan HDF's own facepoint elevations: the minimum over each cell's facepoints. The
    ``terrain_source`` attribute of ``terrain_elevation`` names which, and ``terrain_source`` overrides the wording.

    Variables, on ``mesh_face`` unless noted (``timestep`` is minutes since the run start):

    * ``water_surface_elevation`` (``timestep``): the solver's own water surface; ``max_water_surface_elevation``: its
      running maximum (the Summary Output block, which sees computation steps between prints).
    * ``ground_elevation``: the plan's cell ground height; ``flood_depth`` (``timestep``): water surface minus ground
      height; ``max_flood_depth``: maximum water surface minus ground height.
    * ``terrain_elevation`` and ``max_abs_water_surface_residual`` (a scalar): the largest absolute difference over
      cells and prints between the stored water surface and the stored terrain plus the stored depth. A nonzero value
      is the plan's ground height differing from the terrain given; it is recorded, never corrected. HEC-RAS's cell
      ground height is the minimum of the terrain surface over the whole cell, which a single point sample at the cell
      centre does not reproduce where the terrain jumps within a cell (building pixels, the masked border of the
      DEM). ``terrain_bounds_m(x, y)`` therefore may return the lowest and highest terrain value a cell can see
      (arrays, cell order); the residual is then the distance of the plan's ground height outside that range, zero for a
      ground height inside it, and ``terrain_elevation`` stays the centre sample.
    * ``x_flood_velocity`` and ``y_flood_velocity`` (``timestep``): the solver's cell velocity components (needs the
      plan's ``HDF Additional Output Variable=Cell Velocity``); ``max_flood_velocity`` and
      ``time_of_max_flood_velocity`` (minutes), ``x_`` and ``y_flood_velocity_at_time_of_max_flood_velocity``: the
      TRITON summary names, the maximum over output prints of the speed where the depth exceeds
      ``flood_velocity_min_depth_m``, NaN where it never does.

    A plan with no cell-velocity output is refused: HEC-RAS 7.0.2 writes it only when asked, and a store without
    velocities would not support the comparison with TRITON that DR-16 requires.
    """
    path = Path(path)
    try:
        hdf = h5py.File(path, "r")
    except OSError as exc:
        raise _refuse(path, f"the file does not open as an HDF5 plan file: {exc}") from exc
    with hdf:
        area, first, count = _area(hdf, path, area)
        base = f"{_GEOMETRY}/{area}"
        cells = slice(first, first + count)
        centres = _dataset(hdf, path, f"{base}/Cells Center Coordinate")[cells].astype("float64")
        corners = _dataset(hdf, path, f"{base}/Cells FacePoint Indexes")[cells].astype("int64")
        ground = _dataset(hdf, path, f"{base}/Cells Minimum Elevation")[cells].astype("float64")
        fp_xy = _dataset(hdf, path, f"{base}/FacePoints Coordinate")[:].astype("float64")
        fp_elevation = _dataset(hdf, path, f"{base}/FacePoints Elevation")[:].astype("float64")
        time_days = _dataset(hdf, path, f"{_SERIES}/Time")[:].astype("float64")
        series = f"{_SERIES}/2D Flow Areas/{area}"
        surface = _dataset(hdf, path, f"{series}/Water Surface")[:, cells].astype("float64")
        velocity_names = (f"{series}/Cell Velocity - Velocity X", f"{series}/Cell Velocity - Velocity Y")
        if not all(name in hdf for name in velocity_names):
            raise _refuse(
                path,
                "the plan HDF holds no cell velocity output; HEC-RAS 7.0.2 writes it only when the plan carries "
                "'HDF Additional Output Variable=Cell Velocity'",
            )
        velocity_x, velocity_y = (hdf[name] for name in velocity_names)
        vx = velocity_x[:, cells].astype("float64")
        vy = velocity_y[:, cells].astype("float64")
        peak = _dataset(hdf, path, f"{_SUMMARY}/{area}/Maximum Water Surface")[0, cells].astype("float64")
        projection = hdf.attrs.get("Projection")
        version = hdf.attrs.get("File Version")

    if projection is None:
        raise _refuse(path, "the plan HDF carries no Projection attribute, so the node coordinates have no CRS")
    if np.isnan(ground).any() or np.isnan(centres).any():
        raise _refuse(
            path, f"{int(np.isnan(ground).sum())} of the {count} real cells of {area!r} have no ground height"
        )
    if (corners < -1).any() or (corners >= len(fp_xy)).any() or ((corners >= 0).sum(axis=1) < 3).any():
        raise _refuse(path, f"the facepoint indexes of the real cells of {area!r} are not a polygon connectivity")

    used = np.unique(corners[corners >= 0])
    position = np.full(len(fp_xy), -1, dtype="int64")
    position[used] = np.arange(used.size)
    face_nodes = np.where(corners >= 0, position[np.where(corners >= 0, corners, 0)], -1)

    depth = surface - ground[None, :]
    peak_depth = peak - ground
    minutes = time_days * _DAYS_TO_MINUTES

    if terrain_m is None:
        terrain = np.where(corners >= 0, fp_elevation[np.where(corners >= 0, corners, 0)], np.inf).min(axis=1)
        source = terrain_source or "minimum of the plan HDF's facepoint elevations of the cell"
    else:
        terrain = np.asarray(
            terrain_m if isinstance(terrain_m, np.ndarray) else terrain_m(centres[:, 0], centres[:, 1]), dtype="float64"
        )
        if terrain.shape != (count,):
            raise _refuse(path, f"{terrain.size} terrain heights were given for {count} real cells")
        source = terrain_source or "terrain given for the cell"

    ds = xr.Dataset(
        coords={
            TIME_DIM: (TIME_DIM, minutes, {"units": "min", "long_name": "minutes since the start of the run"}),
            MESH_FACE_ID: (MESH_FACE_DIM, np.arange(first, first + count, dtype="int64")),
            MESH_NODE_ID: (MESH_NODE_DIM, used.astype("int64")),
            MESH_NODE_X: (MESH_NODE_DIM, fp_xy[used, 0]),
            MESH_NODE_Y: (MESH_NODE_DIM, fp_xy[used, 1]),
            MESH_FACE_NODES: ((MESH_FACE_DIM, MESH_VERTEX_DIM), face_nodes),
            "mesh_face_x": (MESH_FACE_DIM, centres[:, 0]),
            "mesh_face_y": (MESH_FACE_DIM, centres[:, 1]),
        },
        attrs={MESH_CRS_ATTR: _text(projection), "source_solver": _text(version) if version is not None else ""},
    )
    # Stored as float32, the precision the solver writes; the residual below reads the STORED values.
    series_dims = (TIME_DIM, MESH_FACE_DIM)
    ds["water_surface_elevation"] = (series_dims, surface.astype("float32"))
    ds["max_water_surface_elevation"] = (
        (MESH_FACE_DIM,),
        peak.astype("float32"),
        {"comment": "the solver's running maximum (Summary Output), which sees computation steps between prints"},
    )
    ds["ground_elevation"] = (
        (MESH_FACE_DIM,),
        ground.astype("float32"),
        {"comment": "Cells Minimum Elevation of the plan HDF"},
    )
    ds["flood_depth"] = (
        series_dims,
        depth.astype("float32"),
        {"comment": "water_surface_elevation minus ground_elevation; HEC-RAS 7.0.2 writes no depth dataset"},
    )
    ds["max_flood_depth"] = (
        (MESH_FACE_DIM,),
        peak_depth.astype("float32"),
        {"comment": "max_water_surface_elevation minus ground_elevation"},
    )
    ds["terrain_elevation"] = ((MESH_FACE_DIM,), terrain.astype("float32"), {"terrain_source": source})

    if terrain_bounds_m is None:
        residual = np.abs(
            ds["water_surface_elevation"].values.astype("float64")
            - (ds["terrain_elevation"].values.astype("float64")[None, :] + ds["flood_depth"].values.astype("float64"))
        )
        residual_max = float(np.nanmax(residual)) if residual.size else float("nan")
        residual_comment = (
            "max |water_surface_elevation - (terrain_elevation + flood_depth)| over real cells and prints; "
            "equals the largest |ground_elevation - terrain_elevation| because depth is derived from the "
            "plan's ground height"
        )
    else:
        low, high = (np.asarray(v, dtype="float64") for v in terrain_bounds_m(centres[:, 0], centres[:, 1]))
        if low.shape != (count,) or high.shape != (count,):
            raise _refuse(path, f"terrain bounds of shape {low.shape} and {high.shape} were given for {count} cells")
        stored_ground = ds["ground_elevation"].values.astype("float64")
        outside = np.maximum(np.maximum(low - stored_ground, stored_ground - high), 0.0)
        residual_max = float(np.nanmax(outside)) if outside.size else float("nan")
        residual_comment = (
            "largest distance of ground_elevation (the plan's minimum terrain height over the cell) outside the "
            "lowest-to-highest terrain value the cell can see (the 3 x 3 block of terrain pixels about its centre); "
            "0 means every cell's ground height lies inside the terrain it was built from. Cell ground height is "
            "a minimum over the cell, so it is not compared with the single centre sample."
        )
    ds["max_abs_water_surface_residual"] = (
        (),
        residual_max,
        {"terrain_source": source, "comment": residual_comment},
    )

    ds["x_flood_velocity"] = (series_dims, vx.astype("float32"), {"source": "Cell Velocity - Velocity X"})
    ds["y_flood_velocity"] = (series_dims, vy.astype("float32"), {"source": "Cell Velocity - Velocity Y"})
    _add_velocity_maxima(ds, vx, vy, depth, minutes, flood_velocity_min_depth_m)
    return ds


def _add_velocity_maxima(
    ds: xr.Dataset, vx: np.ndarray, vy: np.ndarray, depth: np.ndarray, minutes: np.ndarray, min_depth_m: float
) -> None:
    """TRITON's four flood-velocity summaries from the solver's own cell velocity: the print of greatest speed."""
    wet = depth > min_depth_m
    speed = np.where(wet, np.hypot(vx, vy), np.nan)
    ever_wet = wet.any(axis=0)
    # nan -> -inf so argmax picks a defined print; a cell with none is NaN throughout, as TRITON's reduction leaves it
    at = np.argmax(np.where(wet, speed, -np.inf), axis=0)
    cells = np.arange(speed.shape[1])
    note = (
        f"maximum over output prints of the solver's cell speed where the depth of the same print exceeds "
        f"{min_depth_m} m; NaN where it never does. A maximum over output prints only: a peak between "
        f"prints is not seen."
    )
    ds["max_flood_velocity"] = ((MESH_FACE_DIM,), np.where(ever_wet, speed[at, cells], np.nan), {"comment": note})
    ds["time_of_max_flood_velocity"] = ((MESH_FACE_DIM,), np.where(ever_wet, minutes[at], np.nan))
    ds["x_flood_velocity_at_time_of_max_flood_velocity"] = (
        (MESH_FACE_DIM,),
        np.where(ever_wet, vx[at, cells], np.nan),
    )
    ds["y_flood_velocity_at_time_of_max_flood_velocity"] = (
        (MESH_FACE_DIM,),
        np.where(ever_wet, vy[at, cells], np.nan),
    )
