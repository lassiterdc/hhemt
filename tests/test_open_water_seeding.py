"""AC-D2-1: open-water seeding builds each event's initial water-surface raster, and each adapter converts it.

D2 (DR-7, DR-5) writes ``initial_water_surface.tif`` from open-water polygons and the first level of the
water-level BC each polygon names. The TRITON-family cfg step then subtracts the DEM its adapter reads and prints
the volume it loaded.

Tiny rasters and layers in ``tmp_path``. No solver, no Snakemake, no compile.
"""

from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import rasterio
import xarray as xr
from rasterio.transform import from_origin
from shapely.geometry import LineString, box

# Imported at collection so the lazy import inside `triton_input_settings` costs no test time.
import hhemt.system  # noqa: F401
from hhemt.config.analysis import SeedFromOpenWater
from hhemt.exceptions import ConfigurationError
from hhemt.surface.locator import SurfaceProducts
from hhemt.surface.seeding import SEEDED_NODATA, seeding_problems, write_initial_water_surface
from hhemt.triton_cfg import triton_input_settings
from hhemt.validation import ValidationResult, _validate_open_water_seeding

# A 3-row, 4-column grid, cell size 10, lower-left corner (1000, 2000), EPSG:3857. Row 0 is the NORTH row.
EPSG = 3857
TRANSFORM = from_origin(1000.0, 2030.0, 10.0, 10.0)
SEEDED_CELL = (2, 1)  # south row, second column: x 1010..1020, y 2000..2010
_VOLUME_LINE = re.compile(r"initial water volume loaded: (\S+) m\^3")


def _surface_grid(tmp_path: Path, name: str, ground_at_cell: float) -> Path:
    """A processed-DEM GeoTIFF of the surface locator: 20 m everywhere except the seeded cell."""
    values = np.full((3, 4), 20.0)
    values[SEEDED_CELL] = ground_at_cell
    path = tmp_path / "surface" / "10.00m" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=3,
        width=4,
        count=1,
        dtype="float64",
        crs=f"EPSG:{EPSG}",
        transform=TRANSFORM,
    ) as raster:
        raster.write(values, 1)
    return path


def _ascii_dem(tmp_path: Path, name: str, ground_at_cell: float) -> Path:
    """The ASCII DEM a TRITON-family adapter reads, with the seeded cell at ``ground_at_cell``."""
    rows = np.full((3, 4), 20.0)
    rows[SEEDED_CELL] = ground_at_cell
    header = "ncols 4\nnrows 3\nxllcorner 1000.0\nyllcorner 2000.0\ncellsize 10.0\nNODATA_value -9999\n"
    path = tmp_path / name
    path.write_text(header + "".join(" ".join(f"{v:.5f}" for v in row) + "\n" for row in rows))
    return path


def _polygon_layer(tmp_path: Path, names: list[str], boxes: list | None = None) -> Path:
    """One polygon per name; the default polygon sits inside the seeded cell and well clear of its edges."""
    geometries = boxes or [box(1011, 2001, 1019, 2009)] * len(names)
    path = tmp_path / "water.gpkg"
    gpd.GeoDataFrame({"outfall": names}, geometry=geometries, crs=f"EPSG:{EPSG}").to_file(path, driver="GPKG")
    return path


def _boundary_layer(tmp_path: Path, rows: list[tuple[str, str]]) -> Path:
    """One boundary line per ``(type, outfall)`` row."""
    path = tmp_path / "boundary.gpkg"
    lines = [LineString([(1000, 2000 + 5 * k), (1040, 2000 + 5 * k)]) for k in range(len(rows))]
    frame = gpd.GeoDataFrame(
        {"type": [kind for kind, _ in rows], "outfall": [name for _, name in rows]},
        geometry=lines,
        crs=f"EPSG:{EPSG}",
    )
    frame.to_file(path, driver="GPKG")
    return path


def _cfgs(tmp_path: Path, polygons: Path, boundary: Path, outfall_variables: dict[str, str]):
    cfg_system = SimpleNamespace(
        system_directory=tmp_path, target_dem_resolution=10.0, crs=SimpleNamespace(horizontal_epsg=EPSG)
    )
    cfg_analysis = SimpleNamespace(
        initial_condition=SeedFromOpenWater(
            source="seed_from_open_water", polygons=polygons, outfall_attribute="outfall"
        ),
        toggle_external_boundaries=True,
        external_boundary_gis=boundary,
        external_boundary_type_attribute="type",
        external_boundary_value_attribute=None,
        water_level_boundary_outfall_attribute="outfall",
        water_level_boundary_series_source="weather_time_series",
        water_level_boundary_outfall_variables=outfall_variables,
        water_level_boundary_variable_units={"tide": "m"},
        water_level_boundary_variable_datum_offsets={"tide": 0.0},
        TRITON_observation_interval_s=None,
        TRITON_initial_qx_raster=None,
        TRITON_initial_qy_raster=None,
    )
    return cfg_system, cfg_analysis


def _scenario(tmp_path: Path, cfgs, first_level: float, event: str = "event_0"):
    """A scenario stand-in whose tide series starts at ``first_level`` and rises 3 m after it."""
    cfg_system, cfg_analysis = cfgs
    times = pd.date_range("2020-01-01", periods=2, freq="h")
    series = xr.Dataset({"tide": ("time", [first_level, first_level + 3.0])}, coords={"time": times})
    return SimpleNamespace(
        _system=SimpleNamespace(cfg_system=cfg_system),
        _analysis=SimpleNamespace(cfg_analysis=cfg_analysis),
        scen_paths=SimpleNamespace(sim_folder=tmp_path / event),
        ds_event_ts=series,
    )


def _setup(tmp_path: Path, polygon_names=("of1",), record_rows=(("water_level", "OF1"),), boxes=None):
    _surface_grid(tmp_path, "dem.tif", 8.0)
    polygons = _polygon_layer(tmp_path, list(polygon_names), boxes)
    boundary = _boundary_layer(tmp_path, list(record_rows))
    return _cfgs(tmp_path, polygons, boundary, {"OF1": "tide"})


def _read(path: Path) -> np.ndarray:
    with rasterio.open(path) as raster:
        return raster.read(1)


def _adapter_depth(tmp_path: Path, seeded: Path, ground: float, capsys) -> tuple[float, float]:
    """The depth of the seeded cell and the volume line one adapter's cfg step produces over its own DEM."""
    cfg_system = SimpleNamespace(observation_points=None, dem_outside_watershed_height=90.0, dem_building_height=80.0)
    cfg_analysis = SimpleNamespace(
        TRITON_observation_interval_s=None,
        initial_condition=SeedFromOpenWater(source="seed_from_open_water", polygons=seeded, outfall_attribute="x"),
        TRITON_initial_qx_raster=None,
        TRITON_initial_qy_raster=None,
    )
    dem = _ascii_dem(tmp_path, f"dem_{ground:g}.dem", ground)
    settings = triton_input_settings(
        cfg_system,
        cfg_analysis,
        dem_path=dem,
        observation_file=tmp_path / f"sim_{ground:g}" / "obs.csv",
        initial_water_surface=seeded,
    )
    rows = [[float(t) for t in line.split(" ")] for line in Path(settings["H_INFILE"]).read_text().split("\n") if line]
    assert sum(1 for row in rows for value in row if value != 0) == 1, "only the seeded cell holds water"
    (match,) = _VOLUME_LINE.findall(capsys.readouterr().out)
    return rows[SEEDED_CELL[0]][SEEDED_CELL[1]], float(match)


def test_a_seeded_polygon_holds_the_first_level_and_each_adapter_converts_it_against_its_own_dem(tmp_path, capsys):
    """Class: DR-7's raster and DR-5's per-adapter conversion and volume line, end to end over one cell.

    Why: one shared elevation file must give a coupled adapter on the storage-filled DEM (10 m) a 2 m depth and an
    uncoupled adapter on the bare DEM (8 m) a 4 m depth. What kills it: writing a depth instead of an elevation,
    reading a later level than the first, or leaving cells outside the polygon at 0 m instead of no data. A second
    correct implementation: one raster per adapter, which would give the same depths and break the shared product.
    """
    cfgs = _setup(tmp_path)
    scenario = _scenario(tmp_path, cfgs, first_level=12.0)

    written = write_initial_water_surface(scenario)

    assert written == SurfaceProducts.initial_water_surface(tmp_path / "event_0")
    values = _read(written)
    assert values[SEEDED_CELL] == 12.0
    assert (np.delete(values.ravel(), SEEDED_CELL[0] * 4 + SEEDED_CELL[1]) == SEEDED_NODATA).all()
    with rasterio.open(written) as raster:
        assert raster.nodata == SEEDED_NODATA and raster.transform == TRANSFORM and raster.crs.to_epsg() == EPSG
    assert _adapter_depth(tmp_path, written, 8.0, capsys) == pytest.approx((4.0, 400.0))
    assert _adapter_depth(tmp_path, written, 10.0, capsys) == pytest.approx((2.0, 200.0))


def test_two_events_with_different_first_levels_get_different_rasters(tmp_path):
    """Class: the raster is per event. What kills it: a seed cached across scenarios or read from a shared series."""
    cfgs = _setup(tmp_path)
    one = write_initial_water_surface(_scenario(tmp_path, cfgs, first_level=12.0, event="event_0"))
    two = write_initial_water_surface(_scenario(tmp_path, cfgs, first_level=14.5, event="event_1"))
    assert one != two
    assert _read(one)[SEEDED_CELL] == 12.0
    assert _read(two)[SEEDED_CELL] == 14.5


def test_a_polygon_naming_an_unknown_outfall_is_refused_with_every_offender_named(tmp_path):
    """Class: DR-7's preflight refusal and the build-time refusal share one finding.

    What kills it: matching a name against a record that is not water_level, or naming only the first offender.
    """
    cfgs = _setup(
        tmp_path,
        polygon_names=("of1", "ghost", "phantom"),
        boxes=[box(1011, 2001, 1019, 2009), box(1021, 2001, 1029, 2009), box(1031, 2001, 1039, 2009)],
        record_rows=(("water_level", "OF1"), ("normal_slope", "")),
    )
    cfg_system, cfg_analysis = cfgs
    (problem,) = seeding_problems(cfg_system, cfg_analysis)
    assert "'ghost'" in problem and "'phantom'" in problem and "'of1'" not in problem

    result = ValidationResult()
    _validate_open_water_seeding(cfg_system, cfg_analysis, result)
    assert [error.field for error in result.errors] == ["analysis.initial_condition"]
    assert "'ghost'" in result.errors[0].message

    with pytest.raises(ConfigurationError, match="'phantom'"):
        write_initial_water_surface(_scenario(tmp_path, cfgs, first_level=12.0))


def test_overlapping_polygons_are_refused(tmp_path):
    """Class: DR-7's overlap refusal. Two polygons on one cell would otherwise take whichever level was drawn last."""
    cfgs = _setup(
        tmp_path,
        polygon_names=("of1", "OF1"),
        boxes=[box(1011, 2001, 1019, 2009), box(1015, 2005, 1018, 2008)],
    )
    cfg_system, cfg_analysis = cfgs
    (problem,) = seeding_problems(cfg_system, cfg_analysis)
    assert "polygons 0 and 1 overlap" in problem
    with pytest.raises(ConfigurationError, match="overlap"):
        write_initial_water_surface(_scenario(tmp_path, cfgs, first_level=12.0))


def test_an_outfall_listed_by_two_water_level_records_is_refused_as_ambiguous(tmp_path):
    """Class: the one-record rule. A name two records list has no single first level to seed."""
    cfgs = _setup(tmp_path, record_rows=(("water_level", "OF1"), ("water_level", "OF1")))
    cfg_system, cfg_analysis = cfgs
    (problem,) = seeding_problems(cfg_system, cfg_analysis)
    assert "'of1'" in problem and "ambiguous" in problem


def test_an_analysis_that_seeds_nothing_writes_no_raster_and_refuses_nothing(tmp_path):
    cfgs = _setup(tmp_path)
    cfg_system, cfg_analysis = cfgs
    cfg_analysis.initial_condition = None
    assert seeding_problems(cfg_system, cfg_analysis) == []
    assert write_initial_water_surface(_scenario(tmp_path, cfgs, first_level=12.0)) is None
    assert not (tmp_path / "event_0").exists()
