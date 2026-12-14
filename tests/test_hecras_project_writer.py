"""AC-C1-1: the HEC-RAS project writer's offline contract (DR-2, DR-3, DR-7, DR-8, DR-10, DR-11).

Each test names a consumer-visible failure: a point set that is not the DEM's cell centres, an inflow line that
leaves its cell, a boundary kind the writer must never write, a preparation script that is not the shipped bytes.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import pytest

from hhemt.adapters import _hecras_project as hp
from hhemt.exceptions import ConfigurationError

_SCRIPT = Path(hp.__file__).with_name(hp.PREPARATION_SCRIPT_RESOURCE)


@dataclass(frozen=True)
class _Record:
    index: int
    kind: str
    value: float | None
    vertices: tuple[tuple[float, float], ...]


GRID_2X2 = hp.PreparedGrid(ncols=2, nrows=2, cell_size_m=10.0, x_min=1000.0, y_max=5000.0)
GRID_MATCHED = hp.MeshSettings(mode="grid_matched")
_A = [hp.InflowPoint("a", 1005.0, 4995.0)]
_VERTS = ((1000.0, 4980.0), (1000.0, 5000.0))


def _block(text: str, header: str) -> list[str]:
    """The lines following ``header`` up to the next blank line or the next ``Key=`` record line."""
    lines = text.splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith(header))
    out = []
    for line in lines[start + 1 :]:
        if not line or re.match(r"^[A-Za-z][A-Za-z0-9 /]*=", line):
            break
        out.append(line)
    return out


def _numbers(rows: list[str], width: int = 16) -> list[float]:
    return [float(row[i : i + width]) for row in rows for i in range(0, len(row), width)]


# ---- DR-3: grid_matched points -------------------------------------------------------------------------------


def test_two_by_two_grid_matched_writes_four_points_at_cell_centres():
    text = hp.write_geometry_text(GRID_2X2, GRID_MATCHED, [], [], mannings_n=0.035)
    header = next(line for line in text.splitlines() if line.startswith("Storage Area 2D Points="))
    assert int(header.split("=")[1]) == 4
    values = _numbers(_block(text, "Storage Area 2D Points="))
    points = list(zip(values[0::2], values[1::2], strict=True))
    assert points == [(1005.0, 4995.0), (1015.0, 4995.0), (1005.0, 4985.0), (1015.0, 4985.0)]


def test_points_are_one_distinct_point_per_cell_for_a_non_square_grid():
    grid = hp.PreparedGrid(ncols=3, nrows=2, cell_size_m=2.5, x_min=0.0, y_max=5.0)
    points = hp.grid_matched_points(grid)
    assert len(points) == 6 and len(set(points)) == 6
    assert {grid.cell_of(*p) for p in points} == {(r, c) for r in range(2) for c in range(3)}


def test_variable_mode_writes_hhemt_placed_points_at_the_nominal_spacing():
    mesh = hp.MeshSettings(mode="variable", nominal_cell_size_m=5.0)
    text = hp.write_geometry_text(GRID_2X2, mesh, [], [], mannings_n=0.035)
    header = next(line for line in text.splitlines() if line.startswith("Storage Area 2D Points="))
    assert int(header.split("=")[1]) == 16
    values = _numbers(_block(text, "Storage Area 2D Points="))
    points = list(zip(values[0::2], values[1::2], strict=True))
    assert points[0] == (1002.5, 4997.5) and points[-1] == (1017.5, 4982.5)
    assert "Storage Area Point Generation Data=,,5,5" in text


def test_mesh_stanza_has_no_default_and_refuses_inconsistent_inputs():
    with pytest.raises(ConfigurationError):
        hp.MeshSettings(mode="unset")  # type: ignore[arg-type]
    with pytest.raises(ConfigurationError):
        hp.MeshSettings(mode="variable")
    with pytest.raises(ConfigurationError):
        hp.MeshSettings(mode="grid_matched", nominal_cell_size_m=5.0)


# ---- DR-7: inflow lines --------------------------------------------------------------------------------------


def _inside(grid: hp.PreparedGrid, outlet, line, *, strict: bool) -> bool:
    row, col = grid.cell_of(*outlet)
    west = grid.x_min + col * grid.cell_size_m
    north = grid.y_max - row * grid.cell_size_m
    east, south = west + grid.cell_size_m, north - grid.cell_size_m
    lt = (lambda a, b: a < b) if strict else (lambda a, b: a <= b)
    return all(lt(west, x) and lt(x, east) and lt(south, y) and lt(y, north) for x, y in line)


@pytest.mark.parametrize(
    "outlet",
    [(1005.0, 4995.0), (1012.0, 4993.0), (1018.0, 4981.0), (1010.5, 4990.5), (1002.0, 4996.0), (1019.0, 4984.0)],
)
def test_each_inflow_line_lies_in_the_one_cell_holding_its_outlet_and_contains_it(outlet):
    line = hp.inflow_line(GRID_2X2, *outlet)
    (x0, y0), (x1, y1) = line
    assert _inside(GRID_2X2, outlet, line, strict=False)
    assert y0 == y1 == outlet[1] and x0 <= outlet[0] <= x1 and x1 > x0


def test_interior_outlet_gets_a_line_of_half_the_cell_size_centred_on_it():
    (x0, _), (x1, _) = hp.inflow_line(GRID_2X2, 1005.0, 4995.0)
    assert (x0, x1) == (1002.5, 1007.5)


def test_an_outlet_outside_the_grid_is_refused_not_clamped():
    with pytest.raises(ConfigurationError):
        hp.inflow_line(GRID_2X2, 999.0, 4995.0)
    with pytest.raises(ConfigurationError):
        hp.inflow_line(GRID_2X2, 1005.0, 4979.0)


@pytest.mark.parametrize("outlet", [(1001.0, 4995.0), (1019.0, 4995.0), (1005.0, 4990.0)])
def test_inflow_line_stays_strictly_inside_its_cell_near_an_edge(outlet):
    assert _inside(GRID_2X2, outlet, hp.inflow_line(GRID_2X2, *outlet), strict=True)


def test_geometry_holds_one_line_per_inflow_point_and_unsteady_keys_on_the_same_names():
    points = [hp.InflowPoint("a", 1005.0, 4995.0), hp.InflowPoint("b", 1015.0, 4985.0)]
    geometry = hp.write_geometry_text(GRID_2X2, GRID_MATCHED, points, [], mannings_n=0.035)
    unsteady = hp.write_unsteady_text(
        hp.UnsteadySettings(hydrograph_interval_s=60, computation_interval_s=60),
        {"a": [0.0, 1.0], "b": [0.0, 0.0]},
        points,
        [],
        {},
    )
    for point in points:
        name = hp.inflow_line_name(point.name)
        assert geometry.count(f"BC Line Name={name}\n") == 1
        assert unsteady.count(f",{name}\n") == 1


# ---- DR-8: boundary kinds ------------------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["free_outflow", "froude_number"])
def test_a_boundary_kind_the_writer_is_not_given_is_refused_everywhere(kind):
    record = _Record(3, kind, 0.01, _VERTS)
    with pytest.raises(ConfigurationError, match=rf"record 3.*{kind}"):
        hp.refuse_untranslated_boundaries([record])
    with pytest.raises(ConfigurationError, match=kind):
        hp.write_geometry_text(GRID_2X2, GRID_MATCHED, [], [record], mannings_n=0.035)
    with pytest.raises(ConfigurationError, match=kind):
        hp.write_unsteady_text(
            hp.UnsteadySettings(hydrograph_interval_s=60, computation_interval_s=60), {}, [], [record], {3: [1.0]}
        )


def test_water_level_is_a_stage_hydrograph_and_normal_slope_is_a_friction_slope():
    stage = _Record(1, "water_level", None, _VERTS)
    slope = _Record(2, "normal_slope", 0.002, _VERTS)
    text = hp.write_unsteady_text(
        hp.UnsteadySettings(hydrograph_interval_s=300, computation_interval_s=300),
        {},
        [],
        [stage, slope],
        {1: [1.5, 2.5, 3.5]},
    )
    assert "Stage Hydrograph= 3 " in text
    assert "Interval=5MIN" in text
    assert "Friction Slope=0.002,0" in text
    geometry = hp.write_geometry_text(GRID_2X2, GRID_MATCHED, [], [stage, slope], mannings_n=0.035)
    assert "BC Line Name=Boundary 1" in geometry and "BC Line Name=Boundary 2" in geometry


# ---- DR-10 / DR-11: files hhemt writes -----------------------------------------------------------------------


def test_initial_condition_hdf_carries_one_level_per_cell_and_the_centres(tmp_path):
    import h5py

    centres = hp.grid_matched_points(GRID_2X2)
    out = hp.write_initial_condition_hdf(tmp_path / "ic.hdf", [1.0, 2.0, 3.0, 4.0], centres, datetime(2020, 1, 2, 3))
    with h5py.File(out) as hdf:
        ws = hdf[f"{hp._HDF_BASE_OUTPUT}/2D Flow Areas/Perimeter 1/Water Surface"][:]
        xy = hdf["Geometry/2D Flow Areas/Perimeter 1/Cells Center Coordinate"][:]
    assert ws.shape == (1, 4) and ws[0].tolist() == [1.0, 2.0, 3.0, 4.0]
    assert xy.tolist() == [list(c) for c in centres]


def test_initial_condition_hdf_refuses_a_level_count_that_is_not_the_cell_count(tmp_path):
    with pytest.raises(ConfigurationError):
        hp.write_initial_condition_hdf(
            tmp_path / "ic.hdf", [1.0], hp.grid_matched_points(GRID_2X2), datetime(2020, 1, 1)
        )


def test_gridded_rain_places_each_zone_rate_on_its_cells_and_zero_elsewhere(tmp_path):
    import numpy as np
    import xarray as xr

    zones = np.array([[0, 1], [-1, 0]])
    times = [datetime(2020, 1, 1, 0), datetime(2020, 1, 1, 1)]
    out = hp.write_gridded_precipitation_netcdf(
        tmp_path / "rain.nc", zones, {0: [5.0, 6.0], 1: [10.0, 20.0]}, times, [0.0, 1.0], [1.0, 0.0]
    )
    with xr.open_dataset(out) as ds:
        rain = ds["precipitation"].values
    assert rain[0].tolist() == [[5.0, 10.0], [0.0, 5.0]]
    assert rain[1].tolist() == [[6.0, 20.0], [0.0, 6.0]]


def test_gridded_rain_refuses_a_zone_without_a_rate_series(tmp_path):
    import numpy as np

    with pytest.raises(ConfigurationError, match="no rate series"):
        hp.write_gridded_precipitation_netcdf(
            tmp_path / "r.nc", np.array([[0, 7]]), {0: [1.0]}, [datetime(2020, 1, 1)], [0.0, 1.0], [0.0]
        )


# ---- plan and project text -----------------------------------------------------------------------------------


def test_plan_refuses_an_end_not_after_the_start_and_the_preprocessed_plan_has_the_solver_on():
    settings = hp.UnsteadySettings(hydrograph_interval_s=60, computation_interval_s=60)
    start = datetime(2020, 1, 1)
    with pytest.raises(ConfigurationError):
        hp.write_plan_text(start, start, settings)
    solve = hp.write_plan_text(start, datetime(2020, 1, 2), settings)
    # RasPreprocess.preprocess_plan stops HEC-RAS when the solver starts, so the plan it preprocesses runs the solver.
    assert "Run UNet= -1" in solve and "Run PostProcess= -1" in solve
    with pytest.raises(TypeError):
        hp.write_plan_text(start, datetime(2020, 1, 2), settings, run_solver=False)  # type: ignore[call-arg]
    assert "Simulation Date=01JAN2020,0000,02JAN2020,0000" in solve


def test_project_text_names_the_files_of_the_plan():
    text = hp.write_project_text("t", geometry="g02", unsteady="u03", plan="p04")
    assert {"Geom File=g02", "Unsteady File=u03", "Plan File=p04", "Current Plan=p04"} <= set(text.splitlines())


# ---- DR-2: the one static script -----------------------------------------------------------------------------


def test_script_is_copied_byte_for_byte_with_its_json_parameters(tmp_path):
    params = {"stage": "event_prepare", "plan": "01", "nested": {"b": 2, "a": [1, 2]}}
    staged = hp.stage_preparation_script(tmp_path / "run", params)
    assert staged.script.read_bytes() == _SCRIPT.read_bytes()
    assert staged.sha256 == hashlib.sha256(_SCRIPT.read_bytes()).hexdigest() == hp.preparation_script_sha256()
    assert json.loads(staged.parameters.read_text()) == params
    assert staged.script.suffix == ".py" and staged.parameters.parent == staged.script.parent


def test_two_stagings_of_different_parameters_share_the_script_checksum(tmp_path):
    a = hp.stage_preparation_script(tmp_path / "a", {"stage": "shared_build"})
    b = hp.stage_preparation_script(tmp_path / "b", {"stage": "event_prepare"})
    assert a.sha256 == b.sha256
    assert a.parameters.read_text() != b.parameters.read_text()


def test_script_ships_without_a_py_suffix_so_the_adapter_import_guard_never_reads_it():
    assert not list(Path(hp.__file__).parent.glob("hecras_prepare*.py"))
    assert "ras_commander" in _SCRIPT.read_text()


# ---- refusals of unusable unsteady inputs and duplicate names (review F2, A2) ---------------------------------


def test_a_water_level_record_without_a_series_is_refused_by_name():
    record = _Record(3, "water_level", None, _VERTS)
    with pytest.raises(ConfigurationError, match="record 3"):
        hp.write_unsteady_text(
            hp.UnsteadySettings(hydrograph_interval_s=60, computation_interval_s=60), {}, [], [record], {}
        )


@pytest.mark.parametrize("value", [None, float("nan"), 0.0, -0.1])
def test_a_normal_slope_record_without_a_usable_slope_is_refused(value):
    record = _Record(2, "normal_slope", value, _VERTS)
    with pytest.raises(ConfigurationError, match="record 2"):
        hp.write_unsteady_text(
            hp.UnsteadySettings(hydrograph_interval_s=60, computation_interval_s=60), {}, [], [record], {}
        )


@pytest.mark.parametrize("interval", [0, -5, 1.5, None, float("nan"), "60"])
def test_a_bad_interval_is_refused(interval):
    with pytest.raises(ConfigurationError):
        hp.write_unsteady_text(
            hp.UnsteadySettings(hydrograph_interval_s=interval, computation_interval_s=60), {"a": [1.0]}, _A, [], {}
        )  # type: ignore[arg-type]


def test_a_non_finite_series_is_refused():
    with pytest.raises(ConfigurationError):
        hp.write_unsteady_text(
            hp.UnsteadySettings(hydrograph_interval_s=60, computation_interval_s=60),
            {"a": [1.0, float("nan")]},
            _A,
            [],
            {},
        )


def test_duplicate_inflow_names_and_boundary_indexes_are_refused():
    twin = [hp.InflowPoint("a", 1005.0, 4995.0), hp.InflowPoint("a", 1015.0, 4985.0)]
    with pytest.raises(ConfigurationError, match="'a'"):
        hp.write_geometry_text(GRID_2X2, GRID_MATCHED, twin, [], mannings_n=0.035)
    records = [_Record(1, "water_level", None, _VERTS), _Record(1, "normal_slope", 0.01, _VERTS)]
    with pytest.raises(ConfigurationError, match=r"\[1\]"):
        hp.write_geometry_text(GRID_2X2, GRID_MATCHED, [], records, mannings_n=0.035)
    with pytest.raises(ConfigurationError, match=r"\[1\]"):
        hp.write_unsteady_text(
            hp.UnsteadySettings(hydrograph_interval_s=60, computation_interval_s=60), {}, [], records, {1: [1.0]}
        )


def test_variable_mode_sizes_the_inflow_line_by_the_mesh_cell_not_the_dem_cell():
    mesh = hp.MeshSettings(mode="variable", nominal_cell_size_m=2.0)
    text = hp.write_geometry_text(GRID_2X2, mesh, [hp.InflowPoint("a", 1005.0, 4995.0)], [], mannings_n=0.035)
    lines = text.splitlines()
    start = lines.index("BC Line Name=Inflow a")
    x0 = float(
        next(line for line in lines[start:] if line.startswith("BC Line Start Position=")).split("=")[1].split(",")[0]
    )
    x1 = float(
        next(line for line in lines[start:] if line.startswith("BC Line End Position=")).split("=")[1].split(",")[0]
    )
    assert 0 < x1 - x0 <= 2.0 / 2


def test_hydrograph_interval_and_solver_time_step_are_independent():
    settings = hp.UnsteadySettings(hydrograph_interval_s=3600, computation_interval_s=10)
    unsteady = hp.write_unsteady_text(settings, {"a": [0.0, 1.0]}, _A, [], {})
    plan = hp.write_plan_text(datetime(2020, 1, 1), datetime(2020, 1, 2), settings)
    assert "Interval=1HOUR" in unsteady
    assert "Computation Interval=10SEC" in plan and "Output Interval=10SEC" in plan
    assert "Computation Interval=1HOUR" not in plan


def test_output_interval_defaults_to_the_computation_interval_and_bad_steps_are_refused():
    settings = hp.UnsteadySettings(hydrograph_interval_s=60, computation_interval_s=5, output_interval_s=300)
    plan = hp.write_plan_text(datetime(2020, 1, 1), datetime(2020, 1, 2), settings)
    assert "Computation Interval=5SEC" in plan and "Output Interval=5MIN" in plan
    for bad in (
        hp.UnsteadySettings(hydrograph_interval_s=60, computation_interval_s=0),
        hp.UnsteadySettings(hydrograph_interval_s=60, computation_interval_s=5, output_interval_s=-1),
    ):
        with pytest.raises(ConfigurationError):
            hp.write_plan_text(datetime(2020, 1, 1), datetime(2020, 1, 2), bad)


def test_dates_do_not_follow_the_process_locale():
    plan = hp.write_plan_text(datetime(2020, 3, 1), datetime(2020, 12, 2), hp.UnsteadySettings(60, 60))
    assert "Simulation Date=01MAR2020,0000,02DEC2020,0000" in plan


def test_mesh_sizes_must_be_finite_and_positive():
    with pytest.raises(ConfigurationError):
        hp.MeshSettings(mode="variable", nominal_cell_size_m=float("inf"))
    for size in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ConfigurationError):
            hp.RefinementSpec(Path("region.gpkg"), size)


def test_unsteady_series_and_geometry_lines_must_be_the_same_set():
    settings = hp.UnsteadySettings(hydrograph_interval_s=60, computation_interval_s=60)
    with pytest.raises(ConfigurationError, match="ghost"):
        hp.write_unsteady_text(settings, {"ghost": [1.0]}, _A, [], {})
    with pytest.raises(ConfigurationError, match="'a'"):
        hp.write_unsteady_text(settings, {}, _A, [], {})
    assert "Inflow a" in hp.write_unsteady_text(settings, {"a": [0.0, 1.0]}, _A, [], {})


def test_numpy_numbers_are_finite_numbers_and_a_two_vertex_line_has_its_midpoint():
    np = pytest.importorskip("numpy")
    settings = hp.UnsteadySettings(hydrograph_interval_s=60, computation_interval_s=60)
    assert "Flow Hydrograph= 2" in hp.write_unsteady_text(settings, {"a": np.array([0.5, 1.5], dtype="f4")}, _A, [], {})
    text = hp.write_geometry_text(
        GRID_2X2, GRID_MATCHED, [], [_Record(1, "water_level", None, _VERTS)], mannings_n=0.03
    )
    start = text.splitlines().index("BC Line Name=Boundary 1")
    assert text.splitlines()[start + 3] == "BC Line Middle Position= 1000.000000 , 4990.000000"


def test_variable_mode_writes_the_breakline_block_the_example_geometry_spells(tmp_path):
    line = hp.Breakline("levee 1", ((1000.0, 4990.0), (1010.0, 4990.0), (1020.0, 4990.0)), 2.0, 5.0)
    mesh = hp.MeshSettings(
        mode="variable", nominal_cell_size_m=10.0, breaklines=(hp.BreaklineSpec(tmp_path / "bl.gpkg", 2.0, 5.0),)
    )
    text = hp.write_geometry_text(GRID_2X2, mesh, [], [], mannings_n=0.035, breaklines=[line])
    lines = text.splitlines()
    i = lines.index("BreakLine Name=levee 1")
    assert lines[i + 1 : i + 4] == ["BreakLine CellSize Min=2", "BreakLine CellSize Max=5", "BreakLine Polyline= 3 "]
    assert _numbers(lines[i + 4 : i + 6]) == [1000.0, 4990.0, 1010.0, 4990.0, 1020.0, 4990.0]
    with pytest.raises(ConfigurationError):  # the mesh names a layer and none was read
        hp.write_geometry_text(GRID_2X2, mesh, [], [], mannings_n=0.035)
    with pytest.raises(ConfigurationError):  # breaklines are a variable-mode input
        hp.write_geometry_text(GRID_2X2, GRID_MATCHED, [], [], mannings_n=0.035, breaklines=[line])


def test_read_breaklines_reads_every_line_part_in_the_system_crs(tmp_path):
    gpd = pytest.importorskip("geopandas")
    from shapely.geometry import LineString, MultiLineString

    path = tmp_path / "bl.gpkg"
    gpd.GeoDataFrame(
        geometry=[
            LineString([(1000, 4990), (1020, 4990)]),
            MultiLineString([[(1000, 4995), (1005, 4995)], [(1010, 4995), (1015, 4995)]]),
        ],
        crs="EPSG:32618",
    ).to_file(path, driver="GPKG")
    mesh = hp.MeshSettings(mode="variable", nominal_cell_size_m=10.0, breaklines=(hp.BreaklineSpec(path, 2.0),))
    found = hp.read_breaklines(mesh, 32618)
    assert [b.name for b in found] == ["bl 1", "bl 2", "bl 3"]
    assert all(b.near_cell_size_m == 2.0 and b.far_cell_size_m == 2.0 for b in found)
    assert found[0].vertices == ((1000.0, 4990.0), (1020.0, 4990.0))


# ---- OI-2: the text forms are those of HEC's own example project (tests/fixtures/hecras/hec_example_forms.json) ----

_EXAMPLE = json.loads((Path(__file__).parent / "fixtures" / "hecras" / "hec_example_forms.json").read_text())


def _written_texts() -> dict[str, str]:
    settings = hp.UnsteadySettings(hydrograph_interval_s=3600, computation_interval_s=30)
    mesh = hp.MeshSettings(mode="variable", nominal_cell_size_m=10.0)
    line = hp.Breakline("bl 1", ((1000.0, 4990.0), (1020.0, 4990.0)), 2.0, 5.0)
    geometry = hp.write_geometry_text(
        GRID_2X2, GRID_MATCHED, _A, [_Record(1, "water_level", None, _VERTS)], mannings_n=0.04
    ) + hp.write_geometry_text(GRID_2X2, mesh, [], [], mannings_n=0.04, breaklines=[line])
    slope = _Record(2, "normal_slope", 0.0003, _VERTS)
    unsteady = hp.write_unsteady_text(
        settings, {"a": [1.0] * 12}, _A, [_Record(1, "water_level", None, _VERTS), slope], {1: [1.0] * 12}
    )
    plan = hp.write_plan_text(datetime(1999, 1, 1), datetime(1999, 1, 4), settings)
    return {"geometry": geometry, "unsteady": unsteady, "plan": plan, "project": hp.write_project_text()}


def _key(text: str) -> str:
    return text.split("=", 1)[0]


def test_every_record_key_of_HECs_example_that_the_writer_emits_is_spelled_as_in_the_example():
    written = _written_texts()
    keys = {_key(line) for text in written.values() for line in text.splitlines() if "=" in line}
    example_keys = {
        _key(e["text"]) for e in _EXAMPLE["excerpts"] if e["form"] in ("header", "storage_area", "boundary_location")
    }
    # keys the writer does not emit (a dam-break example's own settings) are not required
    required = {
        "Storage Area",
        "Storage Area Surface Line",
        "Storage Area Is2D",
        "Storage Area Point Generation Data",
        "Storage Area 2D Points",
        "Storage Area Mannings",
        "BC Line Name",
        "BC Line Storage Area",
        "BC Line Start Position",
        "BC Line Middle Position",
        "BC Line End Position",
        "BC Line Arc",
        "BreakLine Name",
        "BreakLine CellSize Min",
        "BreakLine CellSize Max",
        "BreakLine Polyline",
        "Boundary Location",
        "Friction Slope",
        "Flow Hydrograph",
        "Flow Hydrograph Slope",
        "Stage Hydrograph",
        "Plan Title",
        "Short Identifier",
        "Simulation Date",
        "Geom File",
        "Flow File",
        "Computation Interval",
        "Output Interval",
        "Instantaneous Interval",
        "Mapping Interval",
        "Run HTab",
        "Run UNet",
        "Run PostProcess",
        "Run RASMapper",
        "UNET D2 Name",
        "Proj Title",
        "Current Plan",
        "Plan File",
    }
    assert required <= example_keys, "the example no longer holds a key this test requires"
    assert required <= keys, sorted(required - keys)


def test_fixed_width_rows_and_boundary_location_fields_have_the_examples_widths():
    written = _written_texts()
    assert all(len(e["text"]) % 16 == 0 and len(e["text"]) <= 64 for e in _EXAMPLE["excerpts"] if e["form"] == "row16")
    (loc_example,) = [e["text"] for e in _EXAMPLE["excerpts"] if e["form"] == "boundary_location"][:1]
    widths = [len(field) for field in loc_example.split("=", 1)[1].split(",")][:7]
    mine = next(line for line in written["unsteady"].splitlines() if line.startswith("Boundary Location="))
    assert [len(field) for field in mine.split("=", 1)[1].split(",")][:7] == widths
    for line in written["geometry"].splitlines():
        if re.fullmatch(r"[ \d.\-E+]+", line) and line.strip():
            assert len(line) % 16 == 0 and len(line) <= 64
    # the example's hydrograph rows are 8-character fields, ten to a row
    row8 = next(e["text"] for e in _EXAMPLE["excerpts"] if e["form"] == "row8")
    assert len(row8) == 80
    hydro = written["unsteady"].splitlines()
    first = hydro.index(next(line for line in hydro if line.startswith("Flow Hydrograph= ")))
    assert len(hydro[first + 1]) == 80


def test_gridded_rain_names_the_source_as_ras_commander_spells_it():
    settings = hp.UnsteadySettings(hydrograph_interval_s=60, computation_interval_s=60)
    text = hp.write_unsteady_text(settings, {}, [], [], {}, precipitation_file="rain.nc")
    assert "Met BC=Precipitation|Gridded Source=GDAL Raster File(s)" in text
    assert "Met BC=Precipitation|Gridded Interpolation=Nearest" in text
    assert "Met BC=Precipitation|Gridded GDAL Filename=rain.nc" in text


def test_rasmap_text_has_the_elements_of_the_example_in_order_and_si_units():
    text = hp.write_rasmap_text(".\\Terrain\\Projection.prj")
    lines = text.splitlines()
    wanted = [e["text"] for e in _EXAMPLE["excerpts"] if e["form"] == "rasmap" and "Units" not in e["text"]]
    positions = [lines.index(w) for w in wanted]
    assert positions == sorted(positions)
    assert "  <Units>SI Units</Units>" in lines
    assert "US Customary" in hp.write_rasmap_text("p.prj", si_units=False)


def test_files_on_disk_have_crlf_line_endings_and_the_text_functions_return_lf(tmp_path):
    text = hp.write_project_text("t")
    assert "\r" not in text
    path = hp.write_text_file(tmp_path / "t.prj", text)
    raw = path.read_bytes()
    assert raw.count(b"\r\n") == text.count("\n") and raw.replace(b"\r\n", b"").count(b"\n") == 0
    assert hp.write_text_file(tmp_path / "again.prj", raw.decode()).read_bytes() == raw  # idempotent on CRLF input


def test_instantaneous_interval_is_never_below_the_output_interval():
    """HEC-RAS reports "The interval for detailed output is less than the hydrograph output interval" (measured)."""
    settings = hp.UnsteadySettings(hydrograph_interval_s=600, computation_interval_s=5, output_interval_s=300)
    plan = hp.write_plan_text(datetime(2020, 1, 1), datetime(2020, 1, 2), settings)
    assert "Output Interval=5MIN" in plan and "Instantaneous Interval=5MIN" in plan
    fine = hp.write_plan_text(datetime(2020, 1, 1), datetime(2020, 1, 2), hp.UnsteadySettings(600, 5))
    assert "Output Interval=5SEC" in fine and "Instantaneous Interval=5SEC" in fine


def test_perimeter_polygon_is_closed_as_HECs_example_closes_it():
    text = hp.write_geometry_text(GRID_2X2, GRID_MATCHED, [], [], mannings_n=0.035)
    header = next(line for line in text.splitlines() if line.startswith("Storage Area Surface Line="))
    assert int(header.split("=")[1]) == 5
    values = _numbers(_block(text, "Storage Area Surface Line="))
    points = list(zip(values[0::2], values[1::2], strict=True))
    assert len(points) == 5 and points[0] == points[-1] and len(set(points)) == 4
