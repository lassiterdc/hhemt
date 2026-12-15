"""The external boundary line the geometry writer emits must follow HEC-RAS's rule at every cell size.

HEC-RAS 7.0.2's ``CompleteGeometry`` refused the Norfolk 1.10 m grid-matched mesh (2,995,873 cells) after 54 minutes
with "BC Line 'Boundary 0' intersects the perimeter of 2D Flow Area 'Perimeter 1'. ... if this is an external BC
Line, then it must be entirely outside the 2D Area Perimeter." The layer's line starts on the west perimeter edge and
ends 0.218 m inside it (the layer was drawn by hand along the DEM edge, so it is slightly skewed). The same line built
at 3.5 m and 7.0 m, where 0.218 m is 6% and 3% of a cell, was accepted: HEC-RAS snaps a line that close to the
perimeter, and at 1.10 m the offset is 20% of a cell and is not snapped. The writer used to copy the layer's vertices
as drawn, so whether a build passed depended on the cell size. It now places the line along the perimeter edge it was
drawn along, just outside it, whatever the cell size.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import pytest

from hhemt.adapters import _hecras_project as hp

#: The largest offset from the perimeter measured to be snapped: 0.218 m at 3.5 m cells (6.2% of a cell), accepted.
_MEASURED_SNAPPED_FRACTION = 0.062


@dataclass(frozen=True)
class _Record:
    index: int
    kind: str
    value: float | None
    vertices: tuple[tuple[float, float], ...]


def _boundary_vertices(text: str, name: str = "Boundary 0") -> list[tuple[float, float]]:
    """The vertices of the named BC line as the geometry text carries them (the ``BC Line Arc`` rows)."""
    lines = text.splitlines()
    start = lines.index(f"BC Line Name={name}")
    arc = next(i for i in range(start, len(lines)) if lines[i].startswith("BC Line Arc="))
    count = int(lines[arc].split("=")[1])
    rows = []
    for row in lines[arc + 1 :]:
        if row.startswith("BC Line Text Position"):
            break
        rows.append(row)
    values = [float(row[i : i + 16]) for row in rows for i in range(0, len(row), 16)]
    assert len(values) == 2 * count
    return list(zip(values[0::2], values[1::2], strict=True))


def _geometry(grid: hp.PreparedGrid, vertices, mesh: hp.MeshSettings | None = None) -> str:
    mesh = mesh or hp.MeshSettings(mode="grid_matched")
    return hp.write_geometry_text(grid, mesh, [], [_Record(0, "water_level", None, vertices)], mannings_n=0.035)


def _outward_distance(grid: hp.PreparedGrid, edge: str, vertex: tuple[float, float]) -> float:
    """How far ``vertex`` lies beyond the perimeter edge ``edge`` (negative: inside the domain)."""
    x, y = vertex
    return {
        "west": grid.x_min - x,
        "east": x - grid.x_max,
        "south": grid.y_min - y,
        "north": y - grid.y_max,
    }[edge]


def _skewed_line(grid: hp.PreparedGrid, edge: str, skew_m: float, length_m: float):
    """A hand-drawn line along ``edge``: it starts on the edge and ends ``skew_m`` inside it."""
    if edge in ("west", "east"):
        x0 = grid.x_min if edge == "west" else grid.x_max
        inward = 1.0 if edge == "west" else -1.0
        y0 = grid.y_max - 0.4 * (grid.y_max - grid.y_min)
        return ((x0, y0), (x0 + inward * skew_m, y0 - length_m))
    y0 = grid.y_max if edge == "north" else grid.y_min
    inward = -1.0 if edge == "north" else 1.0
    x0 = grid.x_min + 0.4 * (grid.x_max - grid.x_min)
    return ((x0, y0), (x0 + length_m, y0 + inward * skew_m))


@pytest.mark.parametrize("cell_size_m", [1.1, 3.5, 7.0])
@pytest.mark.parametrize("edge", ["west", "east", "south", "north"])
def test_a_skewed_boundary_line_is_written_entirely_outside_the_perimeter_at_every_cell_size(cell_size_m, edge):
    grid = hp.PreparedGrid(ncols=60, nrows=40, cell_size_m=cell_size_m, x_min=3696703.8336, y_max=1061756.4668)
    drawn = _skewed_line(grid, edge, skew_m=0.218, length_m=20 * cell_size_m)
    assert _outward_distance(grid, edge, drawn[1]) == pytest.approx(-0.218)  # the layer is inside at one end
    written = _boundary_vertices(_geometry(grid, drawn))
    for vertex in written:
        outward = _outward_distance(grid, edge, vertex)
        assert outward > 0, f"{vertex} is on or inside the perimeter; HEC-RAS refuses an external line that is"
        # close enough that HEC-RAS snaps it to the perimeter faces, by the largest fraction measured to snap
        assert outward <= _MEASURED_SNAPPED_FRACTION * cell_size_m


@pytest.mark.parametrize("cell_size_m", [1.1, 7.0])
def test_the_line_keeps_its_run_along_the_edge(cell_size_m):
    grid = hp.PreparedGrid(ncols=60, nrows=40, cell_size_m=cell_size_m, x_min=1000.0, y_max=5000.0)
    drawn = _skewed_line(grid, "west", skew_m=0.218, length_m=15 * cell_size_m)
    written = _boundary_vertices(_geometry(grid, drawn))
    assert [y for _, y in written] == pytest.approx([y for _, y in drawn])


def test_the_norfolk_line_that_failed_at_1_10_m_is_written_outside_the_perimeter():
    """The measured case: the vertices of ``Boundary 0`` in the failed Rivanna geometry text, on its 1.10 m grid."""
    grid = hp.PreparedGrid(ncols=10, nrows=1707, cell_size_m=1.1, x_min=3696703.8336, y_max=1061756.4668)
    drawn = ((3696703.8336, 1060295.069778), (3696704.051512, 1060248.124152))
    written = _boundary_vertices(_geometry(grid, drawn))
    assert all(x < grid.x_min for x, _ in written)
    assert all(grid.x_min - x <= _MEASURED_SNAPPED_FRACTION * 1.1 for x, _ in written)


def test_the_middle_position_of_a_two_vertex_line_is_the_midpoint_of_the_written_line():
    grid = hp.PreparedGrid(ncols=60, nrows=40, cell_size_m=1.1, x_min=1000.0, y_max=5000.0)
    drawn = _skewed_line(grid, "west", skew_m=0.218, length_m=22.0)
    text = _geometry(grid, drawn)
    written = _boundary_vertices(text)
    middle = re.search(r"BC Line Middle Position= (\S+) , (\S+)", text)
    assert (float(middle[1]), float(middle[2])) == pytest.approx(
        ((written[0][0] + written[1][0]) / 2, (written[0][1] + written[1][1]) / 2)
    )


def test_the_variable_mesh_places_the_line_by_its_own_nominal_cell_size():
    grid = hp.PreparedGrid(ncols=60, nrows=40, cell_size_m=1.1, x_min=1000.0, y_max=5000.0)
    mesh = hp.MeshSettings(mode="variable", nominal_cell_size_m=10.0)
    drawn = _skewed_line(grid, "west", skew_m=0.218, length_m=22.0)
    outward = [grid.x_min - x for x, _ in _boundary_vertices(_geometry(grid, drawn, mesh))]
    assert all(0 < d <= _MEASURED_SNAPPED_FRACTION * 10.0 for d in outward)
