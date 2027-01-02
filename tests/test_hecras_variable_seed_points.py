"""AC-H4-1: hhemt places the computation points of a ``variable`` HEC-RAS mesh itself (DR-7).

No HEC-RAS, Wine or image runs. Each test names a consumer-visible failure: a refinement polygon that keeps the
nominal spacing, a transition that leaves two points a sliver apart, a breakline row that is not evenly spaced from
end to end, a geometry text whose point count disagrees with its points, a build directory reused after the layers it
was built from changed, or a preparation script still asked to call the mesher that cannot run under Wine.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace

import geopandas as gpd
import numpy as np
import pytest
import shapely

from hhemt.adapters import _hecras_family as family
from hhemt.adapters import _hecras_names as names
from hhemt.adapters import _hecras_project as hp
from hhemt.adapters import registry
from hhemt.exceptions import ConfigurationError

EPSG = 32618
# 6 x 4 cells of 10 m: x in [0, 60], y in [0, 40]. A nominal-10 lattice anchored at the north-west corner has its
# centres at x = 5 + 10 i and y = 35 - 10 j; a refined-2.5 lattice at x = 1.25 + 2.5 i and y = 38.75 - 2.5 j.
GRID = hp.PreparedGrid(ncols=6, nrows=4, cell_size_m=10.0, x_min=0.0, y_max=40.0)
NOMINAL = 10.0
FINE = 2.5
EPS = 1e-6


def _mesh(**kwargs) -> hp.MeshSettings:
    return hp.MeshSettings(mode="variable", nominal_cell_size_m=NOMINAL, **kwargs)


def _region(x0, y0, x1, y1, size, name="r") -> hp.RefinementRegion:
    return hp.RefinementRegion(name, shapely.box(x0, y0, x1, y1), size)


def _on_lattice(value: float, origin: float, size: float) -> bool:
    return abs((value - origin) / size - round((value - origin) / size)) < 1e-6


def _lattice_point(x: float, y: float, size: float) -> bool:
    """Whether ``(x, y)`` is a centre of the ``size`` lattice anchored at the grid's north-west corner."""
    return _on_lattice(x, GRID.x_min + size / 2.0, size) and _on_lattice(y, GRID.y_max - size / 2.0, size)


def _nearest_neighbour_distances(points) -> np.ndarray:
    xy = np.asarray(points)
    d = np.hypot(xy[:, None, 0] - xy[None, :, 0], xy[:, None, 1] - xy[None, :, 1])
    np.fill_diagonal(d, np.inf)
    return d.min(axis=1)


# ---- the placement rule ---------------------------------------------------------------------------------------


def test_a_variable_mesh_without_layers_is_the_nominal_lattice_anchored_at_the_north_west_corner():
    points = hp.variable_mesh_points(GRID, _mesh())
    assert set(points) == {(5.0 + 10.0 * i, 35.0 - 10.0 * j) for i in range(6) for j in range(4)}
    assert len(points) == len(set(points))


def test_points_are_listed_north_row_first_west_to_east():
    points = hp.variable_mesh_points(GRID, _mesh(), [_region(20, 10, 40, 30, FINE)])
    assert points == sorted(points, key=lambda p: (-p[1], p[0]))


def test_a_refinement_polygon_holds_the_refined_lattice_and_the_rest_keeps_the_nominal_one():
    points = hp.variable_mesh_points(GRID, _mesh(), [_region(20, 10, 40, 30, FINE)])
    inside = [p for p in points if 20 < p[0] < 40 and 10 < p[1] < 30]
    outside = [p for p in points if p not in inside]
    lattice = {(1.25 + 2.5 * i, 38.75 - 2.5 * j) for i in range(24) for j in range(16)}
    expected_inside = {p for p in lattice if 20 < p[0] < 40 and 10 < p[1] < 30}
    assert len(expected_inside) == 64
    assert set(inside) == expected_inside
    # Outside the polygon every point is a nominal centre; the four nominal centres the polygon holds are gone.
    assert all(_lattice_point(x, y, NOMINAL) for x, y in outside)
    assert (25.0, 25.0) not in points and (35.0, 15.0) not in points
    assert len(outside) == 24 - 4


def test_no_two_points_lie_a_sliver_apart_across_a_transition():
    # The polygon's west edge is 1 m from the nominal centres at x = 15: a coarse centre closer than half the finer
    # spacing (1.25 m) to the finer polygon is dropped, so no pair of points is closer than that.
    points = hp.variable_mesh_points(GRID, _mesh(), [_region(16.0, 11.0, 39.0, 29.0, FINE)])
    assert (15.0, 25.0) not in points and (15.0, 15.0) not in points
    spacing = _nearest_neighbour_distances(points)
    assert spacing.min() >= FINE / 2.0 - EPS


def test_a_coarse_centre_beyond_half_the_finer_spacing_from_the_polygon_is_kept():
    points = hp.variable_mesh_points(GRID, _mesh(), [_region(20, 10, 40, 30, FINE)])
    assert (15.0, 25.0) in points and (45.0, 15.0) in points  # 5 m from the edge


def test_where_polygons_overlap_the_finest_size_wins():
    points = hp.variable_mesh_points(GRID, _mesh(), [_region(10, 0, 50, 40, 5.0, "c"), _region(20, 10, 40, 30, FINE)])
    in_fine = [p for p in points if 20 < p[0] < 40 and 10 < p[1] < 30]
    assert in_fine and all(_lattice_point(*p, FINE) for p in in_fine)
    # The 5 m and 2.5 m lattices never share a centre, so a 5 m point inside the fine polygon would be a defect.
    assert not any(_lattice_point(*p, 5.0) for p in in_fine)
    in_coarse_only = [p for p in points if 10 < p[0] < 50 and not (18 < p[0] < 42 and 8 < p[1] < 32)]
    assert in_coarse_only and all(_lattice_point(*p, 5.0) for p in in_coarse_only)
    assert _nearest_neighbour_distances(points).min() >= FINE / 2.0 - EPS


def test_a_layer_of_several_polygons_refines_all_of_them():
    both = hp.RefinementRegion("two", shapely.union(shapely.box(0, 0, 10, 10), shapely.box(50, 30, 60, 40)), FINE)
    points = hp.variable_mesh_points(GRID, _mesh(), [both])
    for x0, y0 in ((0, 0), (50, 30)):
        patch = [p for p in points if x0 < p[0] < x0 + 10 and y0 < p[1] < y0 + 10]
        assert len(patch) == 16 and all(_lattice_point(*p, FINE) for p in patch)


def test_all_points_lie_within_the_grid_extent_even_when_a_size_does_not_divide_the_extent():
    awkward = hp.PreparedGrid(ncols=7, nrows=5, cell_size_m=3.7, x_min=100.0, y_max=500.0)
    mesh = hp.MeshSettings(mode="variable", nominal_cell_size_m=6.1)
    region = hp.RefinementRegion("r", shapely.box(105, 485, 115, 495), 1.3)
    points = hp.variable_mesh_points(awkward, mesh, [region])
    xs, ys = np.array([p[0] for p in points]), np.array([p[1] for p in points])
    assert xs.min() >= awkward.x_min and xs.max() <= awkward.x_max
    assert ys.min() >= awkward.y_min and ys.max() <= awkward.y_max
    assert len(points) == len(set(points))


def test_a_breakline_is_a_row_of_evenly_spaced_points_from_its_first_vertex_to_its_last():
    # A bent line of length 20 + 22.36; at near size 7 its interior vertex (30, 20) is not a spacing point.
    line = hp.Breakline("b", ((10.0, 20.0), (30.0, 20.0), (50.0, 30.0)), 7.0, 7.0)
    points = hp.variable_mesh_points(GRID, _mesh(), breaklines=[line])
    path = shapely.LineString(line.vertices)
    count = math.ceil(path.length / 7.0)
    along = shapely.line_interpolate_point(path, np.linspace(0.0, path.length, count + 1))
    expected = {(round(p.x, 6), round(p.y, 6)) for p in along}
    assert len(expected) == count + 1 == 8
    assert expected <= set(points)
    assert (10.0, 20.0) in points and (50.0, 30.0) in points
    assert (30.0, 20.0) not in points
    assert {p for p in points if path.distance(shapely.Point(p)) < EPS} == expected


def test_a_nominal_centre_next_to_a_breakline_row_is_dropped_and_a_distant_one_kept():
    line = hp.Breakline("b", ((0.0, 16.0), (60.0, 16.0)), 5.0, 5.0)
    points = hp.variable_mesh_points(GRID, _mesh(), breaklines=[line])
    assert (5.0, 15.0) not in points and (35.0, 15.0) not in points  # 1 m from the row
    assert (5.0, 25.0) in points and (5.0, 5.0) in points
    assert _nearest_neighbour_distances(points).min() >= 2.5 - EPS


def test_breakline_points_outside_the_grid_extent_are_not_written():
    line = hp.Breakline("b", ((50.0, 20.0), (90.0, 20.0)), 5.0, 5.0)
    points = hp.variable_mesh_points(GRID, _mesh(), breaklines=[line])
    assert max(p[0] for p in points) <= GRID.x_max
    assert (50.0, 20.0) in points and (55.0, 20.0) in points


def test_the_result_does_not_depend_on_how_many_lattice_points_are_classified_at_once(monkeypatch):
    region = _region(20, 10, 40, 30, FINE)
    line = hp.Breakline("b", ((0.0, 16.0), (60.0, 16.0)), 5.0, 5.0)
    whole = hp.variable_mesh_points(GRID, _mesh(), [region], [line])
    monkeypatch.setattr(hp, "_BLOCK_POINTS", 5)  # a few lattice rows per block, one row where a row is wider
    assert hp.variable_mesh_points(GRID, _mesh(), [region], [line]) == whole


def test_the_placer_refuses_a_grid_matched_mesh():
    with pytest.raises(ConfigurationError):
        hp.variable_mesh_points(GRID, hp.MeshSettings(mode="grid_matched"))


def test_local_cell_size_is_the_finest_region_holding_the_point_else_the_nominal_size():
    regions = [_region(10, 0, 50, 40, 5.0, "coarse"), _region(20, 10, 40, 30, FINE, "fine")]
    mesh = _mesh()
    assert hp.local_cell_size(mesh, regions, 25.0, 25.0) == FINE
    assert hp.local_cell_size(mesh, regions, 12.0, 5.0) == 5.0
    assert hp.local_cell_size(mesh, regions, 2.0, 2.0) == NOMINAL


# ---- the geometry text ----------------------------------------------------------------------------------------


def _points_in_text(text: str) -> tuple[int, list[tuple[float, float]]]:
    lines = text.splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith("Storage Area 2D Points="))
    declared = int(lines[start].split("=")[1])
    numbers: list[float] = []
    for line in lines[start + 1 :]:
        if "=" in line:
            break
        numbers += [float(line[i : i + 16]) for i in range(0, len(line.rstrip()), 16)]
    return declared, list(zip(numbers[0::2], numbers[1::2], strict=True))


def test_the_geometry_text_carries_the_placed_points_under_the_count_its_header_declares():
    region = _region(20, 10, 40, 30, FINE)
    line = hp.Breakline("b", ((0.0, 16.0), (60.0, 16.0)), 5.0, 5.0)
    expected = hp.variable_mesh_points(GRID, _mesh(), [region], [line])
    text = hp.write_geometry_text(
        GRID, _mesh(), [], [], mannings_n=0.035, breaklines=[line], refinement_regions=[region]
    )
    declared, written = _points_in_text(text)
    assert declared == len(expected) == len(written)
    assert written == pytest.approx(expected, abs=1e-5)
    assert f"Storage Area Point Generation Data=,,{NOMINAL:g},{NOMINAL:g}" in text
    assert "BreakLine Name=" in text  # the breaklines stay in the text as BreakLine blocks as well


def test_a_variable_geometry_has_the_record_keys_the_grid_matched_writer_writes():
    matched = hp.write_geometry_text(GRID, hp.MeshSettings(mode="grid_matched"), [], [], mannings_n=0.035)
    variable = hp.write_geometry_text(GRID, _mesh(), [], [], mannings_n=0.035)

    def keys(text):
        return [ln.split("=")[0] for ln in text.splitlines() if "=" in ln]

    assert keys(matched) == keys(variable)
    declared, written = _points_in_text(variable)
    assert declared == len(written) == 24


def test_inflow_lines_are_sized_by_the_mesh_cell_at_the_outlet():
    inside, outside = hp.InflowPoint("in", 25.0, 25.0), hp.InflowPoint("out", 5.0, 35.0)
    text = hp.write_geometry_text(
        GRID, _mesh(), [inside, outside], [], mannings_n=0.035, refinement_regions=[_region(20, 10, 40, 30, FINE)]
    )
    for point, size in ((inside, FINE), (outside, NOMINAL)):
        vertices = hp.inflow_line(GRID, point.x, point.y, line_cell_size_m=size)
        block = hp._bc_line_block(hp.inflow_line_name(point.name), hp._PERIMETER_NAME, vertices)
        assert "\n".join(block) in text
    assert hp.inflow_line(GRID, 25.0, 25.0, line_cell_size_m=FINE) != hp.inflow_line(
        GRID, 25.0, 25.0, line_cell_size_m=NOMINAL
    )


def test_refinement_regions_are_an_input_of_the_variable_mode_only():
    with pytest.raises(ConfigurationError):
        hp.write_geometry_text(
            GRID,
            hp.MeshSettings(mode="grid_matched"),
            [],
            [],
            mannings_n=0.035,
            refinement_regions=[_region(20, 10, 40, 30, FINE)],
        )


def test_a_mesh_naming_refinement_layers_is_refused_when_none_was_read(tmp_path):
    mesh = _mesh(refinement_regions=(hp.RefinementSpec(tmp_path / "r.gpkg", FINE),))
    with pytest.raises(ConfigurationError, match="read_refinement_regions"):
        hp.write_geometry_text(GRID, mesh, [], [], mannings_n=0.035)


# ---- reading the refinement layers ---------------------------------------------------------------------------


def _write_layer(path: Path, geometries, crs=f"EPSG:{EPSG}") -> Path:
    gpd.GeoDataFrame(geometry=list(geometries), crs=crs).to_file(path, driver="GPKG")
    return path


def test_a_refinement_layer_is_read_into_one_merged_region_in_the_system_crs(tmp_path):
    layer = _write_layer(tmp_path / "fine.gpkg", [shapely.box(0, 0, 10, 10), shapely.box(50, 30, 60, 40)])
    (region,) = hp.read_refinement_regions(_mesh(refinement_regions=(hp.RefinementSpec(layer, FINE),)), EPSG)
    assert (region.name, region.cell_size_m) == ("fine", FINE)
    assert region.polygons.area == pytest.approx(200.0)
    assert shapely.contains_xy(region.polygons, 5.0, 5.0) and shapely.contains_xy(region.polygons, 55.0, 35.0)
    assert not shapely.contains_xy(region.polygons, 30.0, 20.0)


def test_a_refinement_layer_in_another_crs_is_reprojected_before_it_places_points(tmp_path):
    projected = gpd.GeoDataFrame(geometry=[shapely.box(300000, 4100000, 300020, 4100020)], crs=f"EPSG:{EPSG}")
    layer = _write_layer(tmp_path / "geo.gpkg", projected.to_crs(4326).geometry, crs="EPSG:4326")
    (region,) = hp.read_refinement_regions(_mesh(refinement_regions=(hp.RefinementSpec(layer, FINE),)), EPSG)
    assert region.polygons.bounds == pytest.approx((300000, 4100000, 300020, 4100020), abs=0.01)


def test_a_refinement_layer_with_no_polygon_is_refused(tmp_path):
    lines = _write_layer(tmp_path / "lines.gpkg", [shapely.LineString([(0, 0), (1, 1)])])
    with pytest.raises(ConfigurationError, match="no polygon"):
        hp.read_refinement_regions(_mesh(refinement_regions=(hp.RefinementSpec(lines, FINE),)), EPSG)


def test_a_refinement_layer_with_no_crs_is_refused(tmp_path, monkeypatch):
    layer = _write_layer(tmp_path / "fine.gpkg", [shapely.box(0, 0, 1, 1)])
    read = gpd.read_file

    def read_without_crs(path, *args, **kwargs):
        frame = read(path, *args, **kwargs)
        frame = frame.set_crs(None, allow_override=True)
        return frame

    monkeypatch.setattr(gpd, "read_file", read_without_crs)
    with pytest.raises(ConfigurationError, match="no CRS"):
        hp.read_refinement_regions(_mesh(refinement_regions=(hp.RefinementSpec(layer, FINE),)), EPSG)


# ---- the adapter: descriptors, mesh settings, build stamp, preparation parameters ------------------------------


@pytest.mark.parametrize("key", ["hecras2d", "hecras2dloose", "hecras2dpipe"])
def test_every_hecras_descriptor_admits_the_variable_mesh_and_still_the_grid_matched_one(key):
    assert registry.descriptor(key).mesh_modes == frozenset({"grid_matched", "variable"})


def test_the_system_stanza_becomes_mesh_settings_with_each_files_size_as_its_spacing(tmp_path):
    stanza = SimpleNamespace(
        mode="variable",
        nominal_cell_size_m=NOMINAL,
        breaklines=[SimpleNamespace(path=tmp_path / "b.gpkg", cell_size_m=4.0)],
        refinement_regions=[SimpleNamespace(path=tmp_path / "r.gpkg", cell_size_m=FINE)],
    )
    mesh = family._mesh_settings(SimpleNamespace(hecras_mesh=stanza))
    assert mesh.mode == "variable" and mesh.nominal_cell_size_m == NOMINAL
    assert [(s.path, s.near_cell_size_m, s.far_cell_size_m) for s in mesh.breaklines] == [
        (tmp_path / "b.gpkg", 4.0, None)
    ]
    assert [(s.path, s.cell_size_m) for s in mesh.refinement_regions] == [(tmp_path / "r.gpkg", FINE)]
    grid_matched = family._mesh_settings(SimpleNamespace(hecras_mesh=SimpleNamespace(mode="grid_matched")))
    assert grid_matched.mode == "grid_matched"


def _stamped_dir(tmp_path: Path, mesh: hp.MeshSettings) -> Path:
    system = SimpleNamespace(
        cfg_system=SimpleNamespace(
            system_directory=tmp_path / "sys", toggle_use_constant_mannings=True, constant_mannings=0.03
        )
    )
    return family.shared_build_dir(system, mesh, GRID)


def test_a_variable_build_directory_moves_with_the_sizes_and_the_bytes_of_every_layer(tmp_path):
    layer = _write_layer(tmp_path / "r.gpkg", [shapely.box(20, 10, 40, 30)])
    other = _write_layer(tmp_path / "other.gpkg", [shapely.box(0, 0, 10, 10)])
    line = _write_layer(tmp_path / "b.gpkg", [shapely.LineString([(0, 16), (60, 16)])])

    def stamp(nominal=NOMINAL, size=FINE, region=layer, near=5.0):
        mesh = hp.MeshSettings(
            mode="variable",
            nominal_cell_size_m=nominal,
            breaklines=(hp.BreaklineSpec(line, near),),
            refinement_regions=(hp.RefinementSpec(region, size),),
        )
        return _stamped_dir(tmp_path, mesh)

    base = stamp()
    assert stamp() == base
    assert stamp(nominal=8.0) != base
    assert stamp(size=2.0) != base
    assert stamp(near=4.0) != base
    assert stamp(region=other) != base
    # The same path with different bytes is a different build: the stamp reads the layer, not its name.
    _write_layer(layer, [shapely.box(20, 10, 41, 30)])
    assert stamp() != base


def test_the_two_mesh_modes_never_share_a_build_directory(tmp_path):
    assert _stamped_dir(tmp_path, hp.MeshSettings(mode="grid_matched")) != _stamped_dir(tmp_path, _mesh())


def test_a_change_of_the_placement_rule_never_reuses_a_geometry_built_by_the_old_one(tmp_path, monkeypatch):
    mesh = _mesh()
    before = _stamped_dir(tmp_path, mesh)
    monkeypatch.setattr(hp, "VARIABLE_POINTS_VERSION", hp.VARIABLE_POINTS_VERSION + 1)
    assert _stamped_dir(tmp_path, mesh) != before


@pytest.mark.contract("hecras-published-result")
def test_the_shared_build_writes_the_points_and_asks_the_script_not_to_mesh(tmp_path, monkeypatch):
    dem = tmp_path / "dem.asc"
    header = "ncols 6\nnrows 4\nxllcorner 0.0\nyllcorner 0.0\ncellsize 10.0\nNODATA_value -9999\n"
    dem.write_text(header + ("1 " * 6 + "\n") * 4)
    layer = _write_layer(tmp_path / "fine.gpkg", [shapely.box(20, 10, 40, 30)])

    def entry(sha):
        return SimpleNamespace(sha256=sha, engine_dir=None)

    cfg = SimpleNamespace(
        hecras_mesh=SimpleNamespace(
            mode="variable",
            nominal_cell_size_m=NOMINAL,
            breaklines=[],
            refinement_regions=[SimpleNamespace(path=layer, cell_size_m=FINE)],
        ),
        system_directory=tmp_path / "sys",
        solver_images={"hecras2d": {"prepare": entry("a" * 64), "solve": entry("b" * 64)}},
        crs=SimpleNamespace(horizontal_epsg=EPSG),
        toggle_use_constant_mannings=True,
        constant_mannings=0.03,
    )
    system = SimpleNamespace(
        cfg_system=cfg,
        sys_paths=SimpleNamespace(dem_processed=dem),
        _analysis=SimpleNamespace(cfg_analysis=SimpleNamespace(hecras_equation_set="swe_elm")),
    )
    monkeypatch.setattr(family, "shared_geometry_inputs", lambda _system, _source: ([], []))
    mesh, grid = family._mesh_settings(cfg), family.prepared_grid(system)
    folder = tmp_path / "build"
    seen = {}

    def run_stage(_system, _key, _stage, *, image, executable, arguments, logfile, workdir):
        seen["params"] = json.loads((Path(workdir) / "hecras_prepare.json").read_text())
        (Path(workdir) / "shared_result.json").write_text(json.dumps({"steps": [{"step": "mesh", "ok": True}]}))
        (Path(workdir) / f"{names.PROJECT_STEM}.g{names.GEOMETRY_NUMBER}.hdf").write_bytes(b"")
        return 0

    family.build_shared(system, "hecras2d", mesh, grid, folder, run_stage=run_stage, recompile=False)
    # The script receives the value that means "points already written", so it never calls the mesher.
    assert seen["params"]["mesh_mode"] == "grid_matched"
    text = names.project_file(folder, f"g{names.GEOMETRY_NUMBER}").read_text()
    declared, written = _points_in_text(text)
    expected = hp.variable_mesh_points(grid, mesh, hp.read_refinement_regions(mesh, EPSG))
    assert declared == len(expected)
    assert written == pytest.approx(expected, abs=1e-5)
