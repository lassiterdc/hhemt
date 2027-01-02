"""The HEC-RAS project writer: text and small files the HEC-RAS 2D preparation stage reads.

DR-1 puts every HEC-RAS line inside this package, and SR-2 forbids an adapter module importing
``ras_commander``: this module therefore writes only text, JSON, one NetCDF, one results HDF and one land-cover layer
(a classification raster and its HDF), and every call
into HEC's own tools happens in ``hecras_prepare.py.in`` (DR-2), under Wine, inside the preparation image.

What it writes, per DR-13's list:

``write_geometry_text``   the ``.g##`` text: the 2D area perimeter, the computation points (DR-3: one per prepared cell
                          for ``grid_matched``; for ``variable`` the lattice, refinement and breakline points
                          :func:`variable_mesh_points` places, DR-7), the boundary lines of the external-boundary
                          layer and the inflow lines (DR-7).
``write_unsteady_text``   the ``.u##`` text: one hydrograph per inflow line (zero where the event sends no water),
                          one stage hydrograph or normal depth per external boundary (DR-8), the initial-water
                          route (DR-10) and the gridded-rain route (DR-11).
``write_plan_text``       the ``.p##`` text, with the cell-velocity output switched on (DR-16).
``write_project_text``    the ``.prj`` text.
``write_initial_condition_hdf``   the one-step results file a plan starts from (DR-10).
``write_gridded_precipitation_netcdf``   the gridded rain file (DR-11).
``write_land_cover_layer``   the Manning's n land-cover layer, ``Land Classification/LandCover.tif`` and ``.hdf``
                          (the ``land_cover_raster`` roughness route); no geometry HDF is written (ADR-22).
``stage_preparation_script``   copies the one static script byte for byte and writes its JSON parameters (DR-2).

A refusal is a :class:`~hhemt.exceptions.ConfigurationError`; nothing here starts a process or reads a raster.

Text forms (OI-2). Every record key and fixed-width layout below was checked against HEC's own example project, the
HEC-RAS 6.6 ``Example_Projects_6_6.zip`` (hec-downloads release 1.0.33, archive sha256 in
``tests/fixtures/hecras/hec_example_forms.json``), member ``2D Unsteady Flow Hydraulics/BaldEagleCrkMulti2D/``:

* ``BaldEagleDamBrk.g11`` lines 5-7 (``Storage Area=``, ``Surface Line``), 502-507 (``Is2D``, ``Point Generation Data``,
  ``2D Points`` and their 16-character rows), 2189 (``Mannings``), 3060-3066 (``BC Line`` block), 2860-2865
  (``BreakLine`` block);
* ``BaldEagleDamBrk.u13`` lines 4-10 (``Boundary Location=`` with its eight fields of widths 16, 16, 8, 8, 16, 16, 16
  and the BC-line name; ``Friction Slope=``) and ``.u09`` lines 22-23 (``Flow Hydrograph=`` and its 8-character
  rows), ``Chippewa_2D.u04`` line 52 (``Stage Hydrograph=``);
* ``BaldEagleDamBrk.p13`` lines 4-6, 29-32, 41-46 (plan keys), the ``.prj`` of ``Dam Breaching`` (project keys),
  ``BaldEagleDamBrk.rasmap`` lines 1-3, 505, 532, 540, 585 and ``Weise.rasmap`` line 237 (``SI Units``).

``tests/test_hecras_project_writer.py`` asserts the spelling and widths against those verbatim excerpts. Two
differences from the example are deliberate and unmeasured: area and BC-line names are not padded to 16 characters,
and ``Run UNet= -1`` is written where the example holds ``1`` (both are the GUI's truthy spellings); the measurement
(OI-2) shows whether HEC-RAS reads them. The ``HDF Additional Output Variable``, ``Prior WS Filename`` and gridded
precipitation keys are not in the example and come from ras-commander 0.126.0, so they stay unverified until measured.
"""

from __future__ import annotations

import hashlib
import json
import math
import numbers
import shutil
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from importlib import resources
from pathlib import Path
from typing import Any, Literal, Protocol

from hhemt.exceptions import ConfigurationError

#: DR-3: the two mesh modes of the system configuration's ``hecras_mesh`` stanza. There is no default.
MESH_MODES: tuple[str, ...] = ("grid_matched", "variable")

#: DR-7: the version of :func:`variable_mesh_points`' placement rule; it is part of a variable build's directory stamp,
#: so a change of the rule never reuses a geometry built by the old one.
VARIABLE_POINTS_VERSION = 1

#: The most lattice points :func:`variable_mesh_points` holds in memory in one block while it classifies them.
_BLOCK_POINTS = 2_000_000

#: DR-8: the boundary kinds a HEC-RAS adapter translates, written as a stage hydrograph and as normal depth.
TRANSLATED_BOUNDARY_KINDS: frozenset[str] = frozenset({"water_level", "normal_slope"})

#: The name of the static preparation script, as packaged (DR-2: a non-``.py`` suffix so no import guard reads it).
PREPARATION_SCRIPT_RESOURCE = "hecras_prepare.py.in"

#: The 2D area's result groups of a HEC-RAS plan HDF, which the initial-condition file mirrors (DR-10).
_HDF_BASE_OUTPUT = "Results/Unsteady/Output/Output Blocks/Base Output/Unsteady Time Series"

_PERIMETER_NAME = "Perimeter 1"

#: How far inside a cell an inflow line is kept from the cell's edges, as a fraction of the cell size.
_EDGE_MARGIN = 1e-3

#: How far outside the perimeter an external boundary line is written, as a fraction of the cell size. HEC-RAS 7.0.2
#: refuses an external BC line that touches or enters the perimeter ("it must be entirely outside the 2D Area
#: Perimeter") and snaps a line within about 6% of a cell of the perimeter to its faces (measured: an offset of
#: 0.218 m was accepted at 3.5 m cells and refused at 1.10 m, where it is 20% of a cell), so the line is written a
#: small fraction of a cell outside, well inside that snapping distance at every cell size.
_BC_LINE_OUTSET = 0.01


class _BoundaryRecordLike(Protocol):
    """What the writer reads of an external-boundary record: ``water_level_boundary.BoundaryRecord`` has all four."""

    index: int
    kind: str
    value: float | None
    vertices: tuple[tuple[float, float], ...]


@dataclass(frozen=True)
class PreparedGrid:
    """The prepared DEM's grid: north-up, ``ncols`` by ``nrows`` square cells of ``cell_size_m``.

    ``x_min`` and ``y_max`` are the outer west and north edges, in the system CRS's meter units.
    """

    ncols: int
    nrows: int
    cell_size_m: float
    x_min: float
    y_max: float

    def __post_init__(self) -> None:
        if self.ncols < 1 or self.nrows < 1:
            raise ConfigurationError("prepared_grid", f"the grid must hold a cell; got {self.ncols} x {self.nrows}")
        if not (math.isfinite(self.cell_size_m) and self.cell_size_m > 0):
            raise ConfigurationError("prepared_grid", f"cell_size_m must be above 0; got {self.cell_size_m!r}")

    @property
    def x_max(self) -> float:
        return self.x_min + self.ncols * self.cell_size_m

    @property
    def y_min(self) -> float:
        return self.y_max - self.nrows * self.cell_size_m

    def cell_centre(self, row: int, col: int) -> tuple[float, float]:
        """The centre of the cell in ``row`` (0 at the north edge) and ``col`` (0 at the west edge)."""
        return (self.x_min + (col + 0.5) * self.cell_size_m, self.y_max - (row + 0.5) * self.cell_size_m)

    def cell_of(self, x: float, y: float) -> tuple[int, int]:
        """The ``(row, col)`` of the cell holding ``(x, y)``; a point on an edge belongs to the cell east or south."""
        col = math.floor((x - self.x_min) / self.cell_size_m)
        row = math.floor((self.y_max - y) / self.cell_size_m)
        if not (0 <= col < self.ncols and 0 <= row < self.nrows):
            raise ConfigurationError(
                "prepared_grid",
                f"the point ({x}, {y}) lies outside the grid extent "
                f"x [{self.x_min}, {self.x_max}], y [{self.y_min}, {self.y_max}]",
            )
        return row, col

    def perimeter(self) -> tuple[tuple[float, float], ...]:
        """The domain polygon, counter-clockwise from the south-west corner, without a closing vertex."""
        return ((self.x_min, self.y_min), (self.x_max, self.y_min), (self.x_max, self.y_max), (self.x_min, self.y_max))


@dataclass(frozen=True)
class RefinementSpec:
    """One refinement-region GIS layer and the cell size hhemt's point placer gives it (DR-7)."""

    path: Path
    cell_size_m: float

    def __post_init__(self) -> None:
        if not (math.isfinite(self.cell_size_m) and self.cell_size_m > 0):
            raise ConfigurationError(
                "hecras_mesh.refinement_regions", f"cell_size_m must be finite and above 0; got {self.cell_size_m!r}"
            )


@dataclass(frozen=True)
class BreaklineSpec:
    """One breakline GIS layer: the point spacing along each line and the sizes its geometry-text block carries.

    ``far_cell_size_m`` ``None`` means the near size on both sides.
    """

    path: Path
    near_cell_size_m: float
    far_cell_size_m: float | None = None

    def __post_init__(self) -> None:
        for name in ("near_cell_size_m", "far_cell_size_m"):
            value = getattr(self, name)
            if value is None and name == "far_cell_size_m":
                continue
            if value is None or not (math.isfinite(value) and value > 0):
                raise ConfigurationError("hecras_mesh.breaklines", f"{name} must be finite and above 0; got {value!r}")


@dataclass(frozen=True)
class Breakline:
    """One breakline of the variable mesh as the geometry text carries it: a name, its vertices and its spacings."""

    name: str
    vertices: tuple[tuple[float, float], ...]
    near_cell_size_m: float
    far_cell_size_m: float


@dataclass(frozen=True)
class RefinementRegion:
    """One refinement-region layer as the point placer reads it: its polygons, merged, and their cell size (DR-7).

    ``polygons`` is a shapely (multi)polygon in the system CRS.
    """

    name: str
    polygons: Any
    cell_size_m: float


@dataclass(frozen=True)
class MeshSettings:
    """The ``hecras_mesh`` stanza (DR-3): a mode with no default, and for ``variable`` the placer's inputs (DR-7)."""

    mode: Literal["grid_matched", "variable"]
    nominal_cell_size_m: float | None = None
    breaklines: tuple[BreaklineSpec, ...] = ()
    refinement_regions: tuple[RefinementSpec, ...] = ()

    def __post_init__(self) -> None:
        if self.mode not in MESH_MODES:
            raise ConfigurationError(
                "hecras_mesh.mode", f"{self.mode!r} is not a mesh mode", fix_hint=f"set it to one of {MESH_MODES}"
            )
        if self.mode == "grid_matched" and (self.nominal_cell_size_m or self.breaklines or self.refinement_regions):
            raise ConfigurationError(
                "hecras_mesh",
                "grid_matched takes the prepared DEM's cell size and no mesher input",
                fix_hint="drop nominal_cell_size_m, breaklines and refinement_regions, or choose mode variable",
            )
        if self.mode == "variable" and not (
            self.nominal_cell_size_m and math.isfinite(self.nominal_cell_size_m) and self.nominal_cell_size_m > 0
        ):
            raise ConfigurationError(
                "hecras_mesh.nominal_cell_size_m",
                "mode variable needs a nominal cell size above 0",
                fix_hint="set hecras_mesh.nominal_cell_size_m",
            )


@dataclass(frozen=True)
class InflowPoint:
    """One cell that can receive runoff: ``name`` keys the hydrograph, ``(x, y)`` is the outlet's position (DR-7)."""

    name: str
    x: float
    y: float


@dataclass(frozen=True)
class UnsteadySettings:
    """Numbers of the unsteady-flow text that are choices of the model, not of HEC-RAS."""

    hydrograph_interval_s: int
    computation_interval_s: int
    output_interval_s: int | None = None  # None: the computation interval
    energy_slope: float = 0.001


# ----------------------------------------------------------------------------------------------------------------
# Number and record formatting
# ----------------------------------------------------------------------------------------------------------------


def _fixed(value: float, width: int) -> str:
    """``value`` right-justified in ``width`` characters, with the most digits that fit (HEC-RAS's fixed fields)."""
    for decimals in range(10, -1, -1):
        text = f"{value:.{decimals}f}"
        if len(text) <= width:
            return text.rjust(width)
    text = f"{value:.{max(width - 7, 1)}E}"
    if len(text) > width:
        raise ConfigurationError("hecras_writer", f"{value!r} does not fit a {width}-character field")
    return text.rjust(width)


def _rows(values: Sequence[float], width: int, per_row: int) -> list[str]:
    return ["".join(_fixed(v, width) for v in values[i : i + per_row]) for i in range(0, len(values), per_row)]


def _require_finite(what: str, series: Sequence[float]) -> None:
    if len(series) == 0 or not all(
        isinstance(v, numbers.Real) and not isinstance(v, bool) and math.isfinite(v) for v in series
    ):
        raise ConfigurationError("hecras_writer", f"{what} must be a non-empty series of finite numbers")


def _refuse_duplicate_indexes(records: Sequence[_BoundaryRecordLike]) -> None:
    seen = [r.index for r in records]
    duplicates = sorted({i for i in seen if seen.count(i) > 1})
    if duplicates:
        raise ConfigurationError(
            "analysis.external_boundary_gis", f"boundary record index(es) {duplicates} occur more than once"
        )


def _interval_text(seconds: int) -> str:
    if isinstance(seconds, bool) or not isinstance(seconds, int) or seconds < 1:
        raise ConfigurationError("hecras_writer", f"an interval must be a whole number of seconds; got {seconds!r}")
    if seconds % 3600 == 0:
        return f"{seconds // 3600}HOUR"
    if seconds % 60 == 0:
        return f"{seconds // 60}MIN"
    return f"{seconds}SEC"


_MONTHS = ("JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC")


def _date_text(when: datetime) -> str:
    """HEC-RAS's ``ddMONyyyy,HHMM``, with the month from a fixed table so the process locale cannot change it."""
    return f"{when.day:02d}{_MONTHS[when.month - 1]}{when.year:04d},{when:%H%M}"


# ----------------------------------------------------------------------------------------------------------------
# DR-8: boundary kinds
# ----------------------------------------------------------------------------------------------------------------


def refuse_untranslated_boundaries(records: Sequence[_BoundaryRecordLike]) -> None:
    """Refuse a record whose kind HEC-RAS is not given (DR-8), naming the record and the kind.

    Preflight (a later chunk) refuses the same analysis before any run is queued; the writer's own refusal is the
    last line, so a writer called with such a record never writes a boundary it cannot give.
    """
    for record in records:
        if record.kind not in TRANSLATED_BOUNDARY_KINDS:
            raise ConfigurationError(
                "analysis.external_boundary_gis",
                f"record {record.index} is {record.kind!r}, which a HEC-RAS adapter does not translate",
                fix_hint=f"use a record of kind {sorted(TRANSLATED_BOUNDARY_KINDS)}",
            )


# ----------------------------------------------------------------------------------------------------------------
# DR-3 and DR-7: computation points and inflow lines
# ----------------------------------------------------------------------------------------------------------------


def grid_matched_points(grid: PreparedGrid) -> list[tuple[float, float]]:
    """One computation point on the centre of every prepared-DEM cell, north row first (DR-3 ``grid_matched``)."""
    return [grid.cell_centre(row, col) for row in range(grid.nrows) for col in range(grid.ncols)]


def _lattice_count(extent: float, size: float) -> int:
    """How many cells of ``size`` span ``extent``: the nearest whole number, at least one."""
    return max(1, math.floor(extent / size + 0.5))


def local_cell_size(mesh: MeshSettings, refinement_regions: Sequence[RefinementRegion], x: float, y: float) -> float:
    """The cell size of the variable mesh at ``(x, y)``: the finest region holding it, else the nominal size (DR-7)."""
    import shapely

    sizes = [r.cell_size_m for r in refinement_regions if shapely.contains_xy(r.polygons, x, y)]
    if sizes:
        return min(sizes)
    assert mesh.nominal_cell_size_m is not None  # __post_init__ refuses a variable mesh without one
    return float(mesh.nominal_cell_size_m)


def variable_mesh_points(
    grid: PreparedGrid,
    mesh: MeshSettings,
    refinement_regions: Sequence[RefinementRegion] = (),
    breaklines: Sequence[Breakline] = (),
) -> list[tuple[float, float]]:
    """The computation points of a ``variable`` mesh, placed by hhemt and not by HEC-RAS's mesher (DR-7).

    HEC-RAS's mesher cannot be driven under Wine (pythonnet), so hhemt writes the points itself, in the same
    geometry-text block the ``grid_matched`` writer uses. Each point is the centre of a cell of a square lattice
    anchored at the grid's north-west corner:

    * outside every refinement polygon the lattice has the nominal spacing;
    * inside a polygon it has that polygon's ``cell_size_m``, and where polygons overlap the finest one wins;
    * along each breakline a row of points at the breakline's ``near_cell_size_m``, evenly spaced from its first
      vertex to its last, with the line's own vertices dropped between them.

    A lattice point closer than half of the finer spacing to a finer polygon, or to a breakline, is dropped, so a
    transition never puts two points a sliver apart; a retained lattice point is therefore always on the lattice of
    the level that holds it. Points lie within the grid extent and the result is north row first, as
    :func:`grid_matched_points` is.
    """
    import numpy as np
    import shapely

    if mesh.mode != "variable":
        raise ConfigurationError("hecras_mesh.mode", "variable_mesh_points places the points of mode variable only")
    assert mesh.nominal_cell_size_m is not None  # __post_init__ refuses a variable mesh without one
    nominal = float(mesh.nominal_cell_size_m)
    x0, x1, y0, y1 = grid.x_min, grid.x_max, grid.y_min, grid.y_max
    region_sizes = sorted({float(r.cell_size_m) for r in refinement_regions}, reverse=True)
    union = {
        c: shapely.unary_union([r.polygons for r in refinement_regions if r.cell_size_m == c]) for c in region_sizes
    }
    line_sizes = sorted({float(b.near_cell_size_m) for b in breaklines})
    line_union = {
        c: shapely.unary_union([shapely.LineString(b.vertices) for b in breaklines if b.near_cell_size_m == c])
        for c in line_sizes
    }
    chunks: list[Any] = []
    for c in sorted({nominal, *region_sizes}, reverse=True):
        # The guards of this level: ground a finer level or a breakline row already covers.
        guards = [union[r].buffer(r / 2.0) for r in region_sizes if r < c]
        guards += [line_union[cb].buffer(min(c, cb) / 2.0) for cb in line_sizes]
        if c == nominal:
            bx0, by0, bx1, by1 = x0, y0, x1, y1
        else:
            bx0, by0, bx1, by1 = union[c].bounds
        ncols, nrows = _lattice_count(x1 - x0, c), _lattice_count(y1 - y0, c)
        i_lo = max(0, math.ceil((bx0 - (x0 + c / 2.0)) / c))
        i_hi = min(ncols - 1, math.floor((bx1 - (x0 + c / 2.0)) / c))
        j_lo = max(0, math.ceil(((y1 - c / 2.0) - by1) / c))
        j_hi = min(nrows - 1, math.floor(((y1 - c / 2.0) - by0) / c))
        if i_hi < i_lo or j_hi < j_lo:
            continue
        xs = x0 + c / 2.0 + np.arange(i_lo, i_hi + 1) * c
        rows_per_block = max(1, _BLOCK_POINTS // xs.size)
        for j_start in range(j_lo, j_hi + 1, rows_per_block):
            ys = y1 - c / 2.0 - np.arange(j_start, min(j_hi, j_start + rows_per_block - 1) + 1) * c
            gx, gy = (a.ravel() for a in np.meshgrid(xs, ys))
            level = np.full(gx.size, nominal)
            for r in region_sizes:  # coarse to fine, so the finest region holding a point sets its level
                level[shapely.contains_xy(union[r], gx, gy)] = r
            keep = level == c
            gx, gy = gx[keep], gy[keep]
            for guard in guards:
                if gx.size:
                    free = ~shapely.contains_xy(guard, gx, gy)
                    gx, gy = gx[free], gy[free]
            chunks.append(np.column_stack([gx, gy]))
    for line in breaklines:
        path = shapely.LineString(line.vertices)
        count = max(1, math.ceil(path.length / line.near_cell_size_m))
        along = shapely.line_interpolate_point(path, np.linspace(0.0, path.length, count + 1))
        row = np.column_stack([shapely.get_x(along), shapely.get_y(along)])
        inside = (row[:, 0] >= x0) & (row[:, 0] <= x1) & (row[:, 1] >= y0) & (row[:, 1] <= y1)
        chunks.append(row[inside])
    xy = np.round(np.concatenate(chunks) if chunks else np.empty((0, 2)), 6)
    xy = np.unique(xy, axis=0)
    if not len(xy):
        raise ConfigurationError("hecras_mesh", "the variable mesh placed no computation point")
    xy = xy[np.lexsort((xy[:, 0], -xy[:, 1]))]
    return [(x, y) for x, y in xy.tolist()]


def inflow_line(
    grid: PreparedGrid, x: float, y: float, *, line_cell_size_m: float | None = None
) -> tuple[tuple[float, float], tuple[float, float]]:
    """The inflow line of an outlet at ``(x, y)``: one east-west segment inside the cell holding it (DR-7).

    The segment is centred on the outlet with length half the mesh cell size (``line_cell_size_m``, the DEM cell when
    omitted), and is shortened toward the outlet so that
    it ends no closer to the cell's west or east edge than half the outlet's own distance to it, so the whole hydrograph
    enters the one cell TRITON's point source writes to.
    """
    row, col = grid.cell_of(x, y)
    size = grid.cell_size_m
    line_size = line_cell_size_m or size
    west = grid.x_min + col * size
    south = grid.y_max - (row + 1) * size
    margin = line_size * _EDGE_MARGIN
    # An outlet on or within a margin of an edge is moved into the cell, so the whole segment is strictly inside it
    # (an outlet on a row boundary belongs to the cell south of it and its line is drawn just inside that cell).
    cx = min(max(x, west + margin), west + size - margin)
    cy = min(max(y, south + margin), south + size - margin)
    half = min(line_size / 4.0, (cx - west) / 2.0, (west + size - cx) / 2.0)
    return (cx - half, cy), (cx + half, cy)


def external_boundary_line(
    grid: PreparedGrid, vertices: Sequence[tuple[float, float]], *, cell_size_m: float
) -> tuple[tuple[float, float], ...]:
    """An external boundary line as HEC-RAS accepts it: along the perimeter edge it was drawn along, just outside it.

    A layer line is drawn by hand along the DEM's edge, so it is slightly skewed and its vertices sit on or inside the
    perimeter by a distance that does not depend on the cell size. HEC-RAS refuses an external line that touches or
    enters the perimeter and snaps only one within a fraction of a cell of it, so a line copied as drawn built at a
    coarse cell size and was refused at a fine one. Each vertex is moved to the nearest perimeter edge, to
    ``_BC_LINE_OUTSET`` of a cell beyond it, which keeps the line's run along the edge (a vertex past a corner is held
    at the corner).
    """
    west, east, south, north = grid.x_min, grid.x_max, grid.y_min, grid.y_max
    outset = cell_size_m * _BC_LINE_OUTSET
    snapped = []
    for x, y in vertices:
        cx, cy = min(max(x, west), east), min(max(y, south), north)
        # the nearest point of each perimeter edge, with that edge's outward direction
        edges = (
            ((cx, south), (0.0, -1.0)),
            ((cx, north), (0.0, 1.0)),
            ((west, cy), (-1.0, 0.0)),
            ((east, cy), (1.0, 0.0)),
        )
        (px, py), (nx, ny) = min(edges, key=lambda edge: math.hypot(x - edge[0][0], y - edge[0][1]))
        snapped.append((px + nx * outset, py + ny * outset))
    return tuple(snapped)


# ----------------------------------------------------------------------------------------------------------------
# Geometry
# ----------------------------------------------------------------------------------------------------------------


def read_breaklines(mesh: MeshSettings, horizontal_epsg: int) -> list[Breakline]:
    """Read the breakline layers of ``mesh`` into :class:`Breakline` records in the system CRS (DR-3, DR-1).

    The writer owns the geometry text (DR-1), so it reads the layers itself; every line feature, and every part of
    a multi-line feature, is one breakline named ``{layer stem} {n}``. A layer with no line feature is refused.
    """
    import geopandas as gpd

    found: list[Breakline] = []
    for spec in mesh.breaklines:
        gdf = gpd.read_file(spec.path)
        if gdf.crs is None:
            raise ConfigurationError("hecras_mesh.breaklines", f"the layer {spec.path} has no CRS")
        gdf = gdf.to_crs(epsg=horizontal_epsg).explode(index_parts=False)
        lines = [g for g in gdf.geometry if g is not None and g.geom_type == "LineString" and len(g.coords) >= 2]
        if not lines:
            raise ConfigurationError("hecras_mesh.breaklines", f"the layer {spec.path} holds no line feature")
        far = spec.far_cell_size_m or spec.near_cell_size_m
        for n, line in enumerate(lines, start=1):
            vertices = tuple((float(x), float(y)) for x, y, *_ in line.coords)
            found.append(Breakline(f"{Path(spec.path).stem} {n}", vertices, spec.near_cell_size_m, far))
    return found


def read_refinement_regions(mesh: MeshSettings, horizontal_epsg: int) -> list[RefinementRegion]:
    """Read the refinement-region layers of ``mesh`` into :class:`RefinementRegion` records in the system CRS (DR-7).

    One record per layer, merging every polygon of it; a layer with no polygon feature is refused.
    """
    import geopandas as gpd
    import shapely

    found: list[RefinementRegion] = []
    for spec in mesh.refinement_regions:
        gdf = gpd.read_file(spec.path)
        if gdf.crs is None:
            raise ConfigurationError("hecras_mesh.refinement_regions", f"the layer {spec.path} has no CRS")
        gdf = gdf.to_crs(epsg=horizontal_epsg).explode(index_parts=False)
        polygons = [g for g in gdf.geometry if g is not None and g.geom_type == "Polygon" and not g.is_empty]
        if not polygons:
            raise ConfigurationError(
                "hecras_mesh.refinement_regions", f"the layer {spec.path} holds no polygon feature"
            )
        found.append(RefinementRegion(Path(spec.path).stem, shapely.unary_union(polygons), float(spec.cell_size_m)))
    return found


def _breakline_block(line: Breakline) -> list[str]:
    """The ``BreakLine`` block as HEC-RAS 6.6's example geometry spells it (module docstring, OI-2)."""
    flat = [coordinate for vertex in line.vertices for coordinate in vertex]
    return [
        f"BreakLine Name={line.name}",
        f"BreakLine CellSize Min={line.near_cell_size_m:g}",
        f"BreakLine CellSize Max={line.far_cell_size_m:g}",
        f"BreakLine Polyline= {len(line.vertices)} ",
        *_rows(flat, 16, 4),
    ]


def _bc_line_name(prefix: str, key: object) -> str:
    return f"{prefix} {key}"


def inflow_line_name(name: str) -> str:
    """The BC line name of an inflow point; the unsteady text and the geometry text both key on it."""
    return _bc_line_name("Inflow", name)


def boundary_line_name(record: _BoundaryRecordLike) -> str:
    """The BC line name of an external-boundary record."""
    return _bc_line_name("Boundary", record.index)


def _bc_line_block(name: str, area: str, vertices: Sequence[tuple[float, float]]) -> list[str]:
    start, end = vertices[0], vertices[-1]
    middle = (
        ((start[0] + end[0]) / 2.0, (start[1] + end[1]) / 2.0) if len(vertices) == 2 else vertices[len(vertices) // 2]
    )
    flat = [coordinate for vertex in vertices for coordinate in vertex]
    return [
        f"BC Line Name={name}",
        f"BC Line Storage Area={area}",
        f"BC Line Start Position= {start[0]:.6f} , {start[1]:.6f}",
        f"BC Line Middle Position= {middle[0]:.6f} , {middle[1]:.6f}",
        f"BC Line End Position= {end[0]:.6f} , {end[1]:.6f}",
        f"BC Line Arc= {len(vertices)} ",
        *_rows(flat, 16, 4),
        "BC Line Text Position= 0 , 0",
    ]


def write_geometry_text(
    grid: PreparedGrid,
    mesh: MeshSettings,
    inflow_points: Sequence[InflowPoint],
    boundaries: Sequence[_BoundaryRecordLike],
    *,
    mannings_n: float,
    area_name: str = _PERIMETER_NAME,
    title: str = "hhemt",
    breaklines: Sequence[Breakline] = (),
    refinement_regions: Sequence[RefinementRegion] = (),
) -> str:
    """The ``.g##`` geometry text.

    Both modes write the ``Storage Area 2D Points`` block: ``grid_matched`` from :func:`grid_matched_points`,
    ``variable`` from :func:`variable_mesh_points` over ``refinement_regions`` (read by
    :func:`read_refinement_regions`) and ``breaklines`` (read by :func:`read_breaklines`), which are inputs of mode
    ``variable`` only (DR-7). ``variable`` also writes the breaklines as ``BreakLine`` blocks. Every inflow point of
    ``inflow_points`` gets its line (DR-7), built once for every cell that can receive inflow so the geometry is the
    same for every event, and sized by the mesh cell at the point; every record of ``boundaries`` gets its own line
    along the perimeter edge the layer's vertices run along, just outside it (DR-8, :func:`external_boundary_line`).
    """
    refuse_untranslated_boundaries(boundaries)
    _refuse_duplicate_indexes(boundaries)
    if breaklines and mesh.mode != "variable":
        raise ConfigurationError("hecras_mesh", "breaklines are an input of mode variable only")
    if refinement_regions and mesh.mode != "variable":
        raise ConfigurationError("hecras_mesh", "refinement regions are an input of mode variable only")
    if mesh.breaklines and not breaklines:
        raise ConfigurationError(
            "hecras_mesh.breaklines",
            "the mesh names breakline layers but no breakline was read",
            fix_hint="call read_breaklines",
        )
    if mesh.refinement_regions and not refinement_regions:
        raise ConfigurationError(
            "hecras_mesh.refinement_regions",
            "the mesh names refinement-region layers but none was read",
            fix_hint="call read_refinement_regions",
        )
    names = [point.name for point in inflow_points]
    duplicates = sorted({n for n in names if names.count(n) > 1})
    if duplicates:
        raise ConfigurationError("hecras_writer", f"inflow point name(s) {duplicates} occur more than once")
    # HEC's own example geometry closes the polygon (last vertex = first) and writes one vertex per row. HEC-RAS 7.0.2
    # refused an open polygon and a two-vertices-per-row one ("Polygon error - please inspect your perimeter for
    # duplicate points", measured: variants V1 to V3 of the first run); the closed one-per-row form builds the mesh.
    perimeter = (*grid.perimeter(), grid.perimeter()[0])
    flat_perimeter = [coordinate for vertex in perimeter for coordinate in vertex]
    cell = mesh.nominal_cell_size_m if mesh.mode == "variable" else grid.cell_size_m
    assert cell is not None  # __post_init__ refuses a variable mesh without a nominal size
    if mesh.mode == "variable":
        points = variable_mesh_points(grid, mesh, refinement_regions, breaklines)
    else:
        points = grid_matched_points(grid)
    lines = [
        f"Geom Title={title}",
        "Program Version=6.60",
        f"Viewing Rectangle= {grid.x_min:.6f} , {grid.x_max:.6f} , {grid.y_max:.6f} , {grid.y_min:.6f} ",
        "",
        f"Storage Area={area_name},{(grid.x_min + grid.x_max) / 2:.6f},{(grid.y_min + grid.y_max) / 2:.6f}",
        f"Storage Area Surface Line= {len(perimeter)} ",
        *_rows(flat_perimeter, 16, 2),
        "Storage Area Type= 0 ",
        "Storage Area Area=",
        "Storage Area Min Elev=",
        "Storage Area Is2D=-1",
        f"Storage Area Point Generation Data=,,{cell:g},{cell:g}",
        f"Storage Area 2D Points= {len(points)} ",
        *_rows([c for p in points for c in p], 16, 4),
        f"Storage Area Mannings={mannings_n:g}",
        "2D Cell Volume Filter Tolerance=0.003",
        "2D Face Profile Filter Tolerance=0.003",
        "",
    ]
    for breakline in breaklines:
        lines += _breakline_block(breakline)
    for point in inflow_points:
        line_cell = local_cell_size(mesh, refinement_regions, point.x, point.y) if mesh.mode == "variable" else cell
        lines += _bc_line_block(
            inflow_line_name(point.name), area_name, inflow_line(grid, point.x, point.y, line_cell_size_m=line_cell)
        )
    for record in boundaries:
        lines += _bc_line_block(
            boundary_line_name(record), area_name, external_boundary_line(grid, record.vertices, cell_size_m=cell)
        )
    return "\n".join(lines) + "\n"


# ----------------------------------------------------------------------------------------------------------------
# Unsteady flow, plan and project
# ----------------------------------------------------------------------------------------------------------------


def _location(area: str, bc_line: str) -> str:
    # HEC-RAS 6.6's 2D BC-line record: river, reach, station, node, storage area, 2D flow area, connection, BC line.
    return f"Boundary Location={'':16},{'':16},{'':8},{'':8},{'':16},{area:16},{'':16},{bc_line}"


def refuse_inflow_mismatch(inflow_points: Sequence[InflowPoint], inflow_series: Mapping[str, Sequence[float]]) -> None:
    """Refuse an event whose hydrographs and the shared geometry's inflow lines are not the same set (DR-7)."""
    lines = {point.name for point in inflow_points}
    missing, unknown = sorted(lines - set(inflow_series)), sorted(set(inflow_series) - lines)
    if missing or unknown:
        raise ConfigurationError(
            "hecras_writer",
            f"inflow series and inflow lines differ: no series for {missing}, no line for {unknown}",
            fix_hint="write a series for every inflow point of the shared geometry, zeros where no water enters",
        )


def write_unsteady_text(
    settings: UnsteadySettings,
    inflow_series: Mapping[str, Sequence[float]],
    inflow_points: Sequence[InflowPoint],
    boundaries: Sequence[_BoundaryRecordLike],
    boundary_series: Mapping[int, Sequence[float]],
    *,
    area_name: str = _PERIMETER_NAME,
    title: str = "hhemt",
    initial_results_file: str | None = None,
    initial_results_profile: str = "1",
    precipitation_file: str | None = None,
    precipitation_dataset: str = "precipitation",
) -> str:
    """The ``.u##`` unsteady-flow text.

    ``inflow_series`` maps each :class:`InflowPoint` name to its discharge series (m3/s) on
    ``settings.hydrograph_interval_s``,
    one series for every line of the shared geometry, zeros where the event sends no water (DR-7). A ``water_level``
    boundary takes its stage series from ``boundary_series[record.index]``; a ``normal_slope`` boundary writes the
    record's slope as normal depth (DR-8).

    ``initial_results_file`` is the DR-10 exact route: the one-step results file the plan starts from.
    ``precipitation_file`` is the DR-11 route: gridded NetCDF rain.
    """
    refuse_untranslated_boundaries(boundaries)
    _refuse_duplicate_indexes(boundaries)
    refuse_inflow_mismatch(inflow_points, inflow_series)
    lines = [f"Flow Title={title}", "Program Version=6.60", "Use Restart= 0"]
    if initial_results_file is not None:
        lines += [f"Prior WS Filename={initial_results_file}", f"Prior WS Profile={initial_results_profile}"]
    interval = _interval_text(settings.hydrograph_interval_s)
    for name, series in inflow_series.items():
        _require_finite(f"inflow series {name!r}", series)
        lines += [
            _location(area_name, inflow_line_name(name)),
            f"Interval={interval}",
            f"Flow Hydrograph= {len(series)} ",
            *_rows(series, 8, 10),
            "Stage Hydrograph TW Check=0",
            f"Flow Hydrograph Slope= {settings.energy_slope:g}",
            "DSS Path=",
            "Use DSS=False",
            "Use Fixed Start Time=False",
        ]
    for record in boundaries:
        lines.append(_location(area_name, boundary_line_name(record)))
        if record.kind == "water_level":
            if record.index not in boundary_series:
                raise ConfigurationError(
                    "analysis.external_boundary_gis",
                    f"record {record.index} is a water_level boundary and has no stage series",
                    fix_hint="supply a series for every water_level record",
                )
            series = boundary_series[record.index]
            _require_finite(f"stage series of record {record.index}", series)
            lines += [f"Interval={interval}", f"Stage Hydrograph= {len(series)} ", *_rows(series, 8, 10)]
        else:
            value = record.value
            if not (isinstance(value, numbers.Real) and math.isfinite(value) and value > 0):
                raise ConfigurationError(
                    "analysis.external_boundary_gis",
                    f"record {record.index} is normal_slope and holds {value!r}, not a slope above 0",
                    fix_hint="set the record's value column to the slope",
                )
            lines.append(f"Friction Slope={value:g},0")
        lines += ["DSS Path=", "Use DSS=False", "Use Fixed Start Time=False"]
    if precipitation_file is not None:
        lines += [
            "Precipitation Mode=Enable",
            "Met BC=Precipitation|Mode=Gridded",
            "Met BC=Precipitation|Gridded Source=GDAL Raster File(s)",
            # Nearest, so a zone's rate is not smoothed across the zone's edge.
            "Met BC=Precipitation|Gridded Interpolation=Nearest",
            f"Met BC=Precipitation|Gridded GDAL Filename={precipitation_file}",
            f"Met BC=Precipitation|Gridded GDAL Datasetname={precipitation_dataset}",
        ]
    return "\n".join(lines) + "\n"


#: DR-7: per analysis field, the code each configured value is written as in the plan text.
EQUATION_CODES: Mapping[str, Mapping[str, int]] = {
    "hecras_equation_set": {"diffusion_wave": 0, "swe_elm": 1, "swe_em": 2},
    "hecras_pipe_equation_set": {"diffusion_wave": 0, "shallow_water": 1},
}
#: The compiled plan's attribute (``Plan Data/Plan Parameters``) that records each field's setting.
EQUATION_ATTRIBUTES: Mapping[str, str] = {
    "hecras_equation_set": "2D Equation Set",
    "hecras_pipe_equation_set": "PS Equation Set",
}
#: The text HEC-RAS 7.0.2 records for each value, measured on HEC's Davis example (``equation_sets`` of
#: ``tests/fixtures/hecras/pipe_measurement_record.json``). A value with no entry is refused at preflight.
EQUATION_SET_TEXTS: Mapping[str, Mapping[str, str]] = {
    "hecras_equation_set": {"diffusion_wave": "Diffusion Wave", "swe_elm": "SWE-ELM", "swe_em": "SWE-EM"},
    "hecras_pipe_equation_set": {"diffusion_wave": "Diffusion Wave", "shallow_water": "SWE-ELM"},
}


def write_plan_text(
    start: datetime,
    end: datetime,
    settings: UnsteadySettings,
    *,
    area_name: str = _PERIMETER_NAME,
    title: str = "hhemt",
    geometry: str = "g01",
    unsteady: str = "u01",
    mapping_interval_s: int | None = None,
    equation_set: str | None = None,
    pipe_systems: Sequence[str] = (),
    pipe_equation_set: str | None = None,
) -> str:
    """The ``.p##`` plan text, with the unsteady computation and post-processing on.

    The preparation stage's ``RasPreprocess.preprocess_plan`` runs HEC-RAS until the solver starts and then stops it,
    so the plan it preprocesses has ``Run UNet`` on; geometry-only preprocessing is ``GeomPreprocessor``'s own and sets
    its own flags for the run it makes.

    The plan requests ``Cell Velocity`` output (DR-16) through ``HDF Additional Output Variable``;
    whether this key makes HEC-RAS write its own cell velocity is open item OI-7 until the measurement closes it.

    ``equation_set`` is a value of ``hecras_equation_set``; ``None`` writes no key, and HEC-RAS then solves the
    diffusion wave (the measurement drivers' plans; every adapter plan names a set). Each of ``pipe_systems`` is
    written with ``pipe_equation_set``.
    """
    if end <= start:
        raise ConfigurationError("hecras_plan", f"the plan ends at {end} which is not after its start {start}")
    computation = _interval_text(settings.computation_interval_s)
    output = _interval_text(settings.output_interval_s or settings.computation_interval_s)
    # HEC-RAS refuses an instantaneous (detailed) output interval below the hydrograph output interval ("The interval
    # for detailed output is less than the hydrograph output interval", measured), so it is never below the output one.
    instantaneous = _interval_text(
        max(settings.output_interval_s or settings.computation_interval_s, settings.computation_interval_s)
    )
    mapping = _interval_text(mapping_interval_s or settings.output_interval_s or settings.computation_interval_s)
    lines = [
        f"Plan Title={title}",
        "Program Version=6.60",
        f"Short Identifier={title}",
        f"Simulation Date={_date_text(start)},{_date_text(end)}",
        f"Geom File={geometry}",
        f"Flow File={unsteady}",
        f"Computation Interval={computation}",
        f"Output Interval={output}",
        f"Instantaneous Interval={instantaneous}",
        f"Mapping Interval={mapping}",
        "Run HTab= 1",
        "Run UNet= -1",
        "Run PostProcess= -1",
        "Run RASMapper= 0",
        f"UNET D2 Name={area_name}",
    ]
    if equation_set is not None:
        lines.append(f"UNET D2 Equation= {EQUATION_CODES['hecras_equation_set'][equation_set]}")
    lines.append("HDF Additional Output Variable=Cell Velocity")
    for system_name in pipe_systems:
        code = EQUATION_CODES["hecras_pipe_equation_set"][pipe_equation_set]
        lines += [f"PS Name={system_name}", f"PS Equation= {code}"]
    return "\n".join(lines) + "\n"


def write_rasmap_text(projection_prj: str, *, si_units: bool = True) -> str:
    """The ``.rasmap`` skeleton the terrain step registers its terrain in (a layer-free RAS Mapper project).

    The elements and their order are those of HEC's example ``BaldEagleDamBrk.rasmap`` (module docstring); the
    ``Terrains`` element is left empty because ``RasMap.add_terrain_layer`` writes the layer.
    """
    units = "SI Units" if si_units else "US Customary"
    return (
        "\n".join(
            [
                "<RASMapper>",
                "  <Version>2.0.0</Version>",
                f'  <RASProjectionFilename Filename="{projection_prj}" />',
                '  <Geometries Checked="True" Expanded="True" />',
                '  <Results Checked="True" Expanded="True" />',
                '  <Terrains Checked="True" Expanded="True">',
                "  </Terrains>",
                f"  <Units>{units}</Units>",
                "</RASMapper>",
            ]
        )
        + "\n"
    )


def write_text_file(path: Path, text: str) -> Path:
    """Write one HEC-RAS text file (``.prj``, ``.g##``, ``.u##``, ``.p##``, ``.rasmap``) with CRLF line endings.

    HEC-RAS is a Windows program that reads these files line by line with CR LF terminators; a file with bare LF
    endings is not recognised (measured, OI-2: Ras.exe ignored an LF-only plan and geometry and made default ones).
    The ``write_*_text`` functions return LF text so a caller may inspect it; every file on disk goes through here.
    """
    Path(path).write_bytes(text.replace("\r\n", "\n").replace("\n", "\r\n").encode("utf-8"))
    return Path(path)


def write_project_text(title: str = "hhemt", *, geometry: str = "g01", unsteady: str = "u01", plan: str = "p01") -> str:
    """The ``.prj`` text, SI units."""
    return (
        "\n".join(
            [
                f"Proj Title={title}",
                f"Current Plan={plan}",
                "Default Exp/Contr=0.3,0.1",
                "SI Units",
                f"Geom File={geometry}",
                f"Unsteady File={unsteady}",
                f"Plan File={plan}",
            ]
        )
        + "\n"
    )


# ----------------------------------------------------------------------------------------------------------------
# Binary files: the initial-condition results HDF and the gridded rain NetCDF
# ----------------------------------------------------------------------------------------------------------------


def write_initial_condition_hdf(
    path: Path,
    water_surface_elevation_m: Sequence[float],
    cell_centres: Sequence[tuple[float, float]],
    when: datetime,
    *,
    area_name: str = _PERIMETER_NAME,
) -> Path:
    """Write the one-step results HDF a plan starts from (DR-10): one water level per HEC-RAS cell.

    The layout is the plan HDF's own: one time stamp and, per 2D area, a ``Water Surface`` dataset of shape
    ``(1, ncells)`` beside the geometry's cell-centre coordinates. The file holds no geometry beyond those centres
    (ADR-22: hhemt writes this one HDF and no geometry HDF).
    """
    import h5py
    import numpy as np

    if len(water_surface_elevation_m) != len(cell_centres):
        raise ConfigurationError(
            "initial_condition", f"{len(water_surface_elevation_m)} water levels for {len(cell_centres)} cells"
        )
    path = Path(path)
    stamp = f"{_date_text(when).split(',')[0]} {when:%H:%M:%S}".encode("ascii")
    with h5py.File(path, "w") as hdf:
        hdf.attrs["File Type"] = np.bytes_(b"HEC-RAS Results")
        hdf.attrs["File Version"] = np.bytes_(b"HEC-RAS 6.6")
        series = hdf.create_group(_HDF_BASE_OUTPUT)
        series.create_dataset("Time Date Stamp", data=np.array([stamp], dtype="S22"))
        series.create_dataset("Time", data=np.zeros(1, dtype="f8"))
        area = series.create_group(f"2D Flow Areas/{area_name}")
        area.create_dataset("Water Surface", data=np.asarray(water_surface_elevation_m, dtype="f4")[None, :])
        geometry = hdf.create_group(f"Geometry/2D Flow Areas/{area_name}")
        geometry.create_dataset("Cells Center Coordinate", data=np.asarray(cell_centres, dtype="f8"))
    return path


# ----------------------------------------------------------------------------------------------------------------
# The land-cover (Manning's n) layer
# ----------------------------------------------------------------------------------------------------------------

#: The folder, under the project folder, and the stem of the one land-cover layer (RAS Mapper's own default location).
LAND_COVER_DIR = "Land Classification"
LAND_COVER_STEM = "LandCover"

#: The width of one Manning's n class. Cells whose roughness falls in the same ``[k * step, (k + 1) * step)`` share a
#: class, and the class value is the mean of its members, so the domain mean of n is kept exactly and no cell is off
#: by more than the step.
LAND_COVER_N_STEP = 0.005

#: The classification raster is one byte per cell (class 0 is HEC-RAS's NoData class), so 255 classes at most.
LAND_COVER_MAX_CLASSES = 255


@dataclass(frozen=True)
class LandCoverLayer:
    """The two files of one land-cover layer and the classes they carry."""

    hdf: Path
    raster: Path
    class_ids: tuple[int, ...]
    class_names: tuple[str, ...]
    mannings_n: tuple[float, ...]
    max_abs_error: float


def bin_mannings(roughness: Any, n_step: float = LAND_COVER_N_STEP) -> tuple[Any, tuple[float, ...]]:
    """Class a roughness array: the ``uint8`` class raster (0 where n is not finite and positive) and each class's n.

    Class ``k`` (1-based) holds the cells of the ``k``-th occupied step-wide bin, in ascending n; its n is the mean of
    those cells. More than :data:`LAND_COVER_MAX_CLASSES` occupied bins is refused, because the raster holds one byte.
    """
    import numpy as np

    if not (math.isfinite(n_step) and n_step > 0):
        raise ConfigurationError("hecras_mannings", f"the land-cover n step must be above 0; got {n_step!r}")
    values = np.asarray(roughness, dtype="f8")
    valid = np.isfinite(values) & (values > 0)
    if not valid.any():
        raise ConfigurationError("hecras_mannings", "no cell of the roughness raster has a positive Manning's n")
    bins, inverse = np.unique(np.floor(values[valid] / n_step).astype(np.int64), return_inverse=True)
    if len(bins) > LAND_COVER_MAX_CLASSES:
        raise ConfigurationError(
            "hecras_mannings",
            f"the roughness raster fills {len(bins)} classes of width {n_step:g}; the layer holds at most "
            f"{LAND_COVER_MAX_CLASSES}",
            fix_hint="raise the land-cover n step",
        )
    means = np.bincount(inverse, weights=values[valid]) / np.bincount(inverse)
    classes = np.zeros(values.shape, dtype="u1")
    classes[valid] = inverse + 1
    return classes, tuple(float(m) for m in means)


def write_land_cover_layer(
    folder: Path, roughness: Any, grid: PreparedGrid, *, epsg: int, pad: int, n_step: float = LAND_COVER_N_STEP
) -> LandCoverLayer:
    """Write ``Land Classification/LandCover.tif`` and ``LandCover.hdf`` from the roughness array of ``grid``.

    The raster covers the terrain's extent (``grid`` padded by ``pad`` cells on every side, edge classes repeated),
    in the grid's CRS and cell size, as one-byte tiled DEFLATE classes without a GDAL NoData value (HEC-RAS reads
    class 0 as its NoData class: a cell of class 0 takes the geometry's own base n). The HDF is the layer's older
    layout, the one HEC-RAS 7.0.2 reads beside its modern one: ``IDs``, ``Names`` and ``ManningsN`` arrays, one row
    per class. HEC-RAS finds the layer through the association the preparation stage makes in the geometry HDF; the
    ``.rasmap`` needs no entry (measured, HEC-RAS 7.0.2 under Wine).
    """
    import h5py
    import numpy as np
    import rasterio
    from rasterio.transform import from_origin

    values = np.asarray(roughness)
    if values.shape != (grid.nrows, grid.ncols):
        raise ConfigurationError(
            "hecras_mannings", f"roughness raster is {values.shape}; the prepared grid is {(grid.nrows, grid.ncols)}"
        )
    classes, class_n = bin_mannings(values, n_step)
    layer_dir = Path(folder) / LAND_COVER_DIR
    layer_dir.mkdir(parents=True, exist_ok=True)
    raster = layer_dir / f"{LAND_COVER_STEM}.tif"
    padded = np.pad(classes, pad, mode="edge")
    with rasterio.open(
        raster,
        "w",
        driver="GTiff",
        height=padded.shape[0],
        width=padded.shape[1],
        count=1,
        dtype="uint8",
        crs=f"EPSG:{epsg}",
        transform=from_origin(
            grid.x_min - pad * grid.cell_size_m, grid.y_max + pad * grid.cell_size_m, grid.cell_size_m, grid.cell_size_m
        ),
        tiled=True,
        blockxsize=256,
        blockysize=256,
        compress="deflate",
    ) as dst:
        dst.write(padded, 1)
    ids = tuple(range(1, len(class_n) + 1))
    names = tuple(f"{i:03d}_n{n:.4f}" for i, n in zip(ids, class_n, strict=True))
    hdf = layer_dir / f"{LAND_COVER_STEM}.hdf"
    with h5py.File(hdf, "w") as handle:
        handle.create_dataset("IDs", data=np.asarray(ids, dtype="i4"))
        handle.create_dataset("Names", data=np.asarray(names, dtype="S32"))
        handle.create_dataset("ManningsN", data=np.asarray(class_n, dtype="f4"))
    valid = classes > 0
    error = np.abs(np.asarray(class_n)[classes[valid].astype(int) - 1] - values[valid].astype("f8")).max()
    return LandCoverLayer(hdf, raster, ids, names, class_n, float(error))


def write_gridded_precipitation_netcdf(
    path: Path,
    zone_ids: Any,
    rates_mm_per_hr: Mapping[int, Sequence[float]],
    times: Sequence[datetime],
    x: Sequence[float],
    y: Sequence[float],
    *,
    dataset: str = "precipitation",
) -> Path:
    """Write gridded rain as NetCDF from hhemt's rain-zone raster and the per-zone rates (DR-11).

    ``zone_ids`` is the zone raster, shape ``(len(y), len(x))``, with ``-1`` where no zone holds the cell; every
    other id keys ``rates_mm_per_hr``, a rate series of ``len(times)`` values per zone. Cells outside every zone get 0.
    """
    import numpy as np
    import xarray as xr

    zones = np.asarray(zone_ids)
    if zones.shape != (len(y), len(x)):
        raise ConfigurationError("rain_zones", f"zone raster {zones.shape} does not match grid {(len(y), len(x))}")
    unknown = sorted(set(np.unique(zones).tolist()) - set(rates_mm_per_hr) - {-1})
    if unknown:
        raise ConfigurationError("rain_zones", f"zone(s) {unknown} of the zone raster have no rate series")
    field_ = np.zeros((len(times), len(y), len(x)), dtype="f4")
    for zone, rates in rates_mm_per_hr.items():
        if len(rates) != len(times):
            raise ConfigurationError("rain_zones", f"zone {zone} has {len(rates)} rates for {len(times)} times")
        field_[:, zones == zone] = np.asarray(rates, dtype="f4")[:, None]
    ds = xr.Dataset(
        {dataset: (("time", "y", "x"), field_, {"units": "mm/hr", "long_name": "precipitation rate"})},
        coords={"time": list(times), "y": np.asarray(y, dtype="f8"), "x": np.asarray(x, dtype="f8")},
    )
    ds.to_netcdf(Path(path))
    return Path(path)


# ----------------------------------------------------------------------------------------------------------------
# DR-2: the one static script and its parameters
# ----------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class StagedScript:
    """The script copied into a run directory and the checksum recorded with the run."""

    script: Path
    parameters: Path
    sha256: str


def preparation_script_bytes() -> bytes:
    """The shipped script's bytes, read from the package data."""
    return resources.files("hhemt.adapters").joinpath(PREPARATION_SCRIPT_RESOURCE).read_bytes()


def preparation_script_sha256() -> str:
    return hashlib.sha256(preparation_script_bytes()).hexdigest()


def stage_preparation_script(
    run_dir: Path, parameters: Mapping[str, Any], *, stem: str = "hecras_prepare"
) -> StagedScript:
    """Copy the script byte for byte into ``run_dir`` and write its JSON parameters beside it (DR-2).

    The copy keeps the ``.py`` suffix the image's Windows Python needs; the shipped file carries ``.py.in`` so the
    adapter import guard never reads its ``ras_commander`` import. The returned checksum is that of the copied bytes.
    """
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    script = run_dir / f"{stem}.py"
    source = resources.files("hhemt.adapters").joinpath(PREPARATION_SCRIPT_RESOURCE)
    with resources.as_file(source) as source_path:
        shutil.copyfile(source_path, script)
    params = run_dir / f"{stem}.json"
    params.write_text(json.dumps(parameters, indent=2, sort_keys=True) + "\n")
    return StagedScript(script=script, parameters=params, sha256=hashlib.sha256(script.read_bytes()).hexdigest())


__all__ = [
    "EQUATION_ATTRIBUTES",
    "EQUATION_CODES",
    "EQUATION_SET_TEXTS",
    "LAND_COVER_DIR",
    "LAND_COVER_MAX_CLASSES",
    "LAND_COVER_N_STEP",
    "LAND_COVER_STEM",
    "MESH_MODES",
    "PREPARATION_SCRIPT_RESOURCE",
    "TRANSLATED_BOUNDARY_KINDS",
    "VARIABLE_POINTS_VERSION",
    "Breakline",
    "BreaklineSpec",
    "InflowPoint",
    "LandCoverLayer",
    "MeshSettings",
    "PreparedGrid",
    "RefinementRegion",
    "RefinementSpec",
    "StagedScript",
    "UnsteadySettings",
    "bin_mannings",
    "boundary_line_name",
    "external_boundary_line",
    "grid_matched_points",
    "inflow_line",
    "inflow_line_name",
    "local_cell_size",
    "preparation_script_bytes",
    "preparation_script_sha256",
    "read_breaklines",
    "read_refinement_regions",
    "refuse_inflow_mismatch",
    "refuse_untranslated_boundaries",
    "stage_preparation_script",
    "variable_mesh_points",
    "write_geometry_text",
    "write_gridded_precipitation_netcdf",
    "write_initial_condition_hdf",
    "write_land_cover_layer",
    "write_plan_text",
    "write_project_text",
    "write_rasmap_text",
    "write_text_file",
    "write_unsteady_text",
]
