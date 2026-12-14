"""The HEC-RAS surface residual compares a cell's ground height with the terrain range the cell can see (chunk 1o.1).

HEC-RAS stores a cell's ground height as the minimum of the terrain over the whole cell, so a centre-pixel sample
flags a cell whose centre is on a masked 9999 m border pixel while its ground is the low neighbour.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from hhemt.adapters import _hecras_family, _hecras_results
from hhemt.exceptions import ProcessingError

PLAN = Path(__file__).parent / "fixtures" / "hecras" / "hecras_7_0_2_event_C.p01.hdf"


@pytest.fixture(scope="module")
def dem(tmp_path_factory):
    """A 6 x 6 grid of 10 m pixels, origin (0, 60): a 9999 m border, a nodata pixel, a 5 m pit at row 3 col 3."""
    band = np.full((6, 6), 20.0)
    band[0, :] = band[-1, :] = band[:, 0] = band[:, -1] = 9999.0
    band[3, 3] = 5.0
    band[2, 2] = -9999.0
    path = tmp_path_factory.mktemp("dem") / "dem.tif"
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=6,
        width=6,
        count=1,
        dtype="float64",
        transform=from_origin(0.0, 60.0, 10.0, 10.0),
        nodata=-9999.0,
    ) as dst:
        dst.write(band, 1)
    return path


def _bounds(dem, x, y):
    low, high = _hecras_family.sample_dem_bounds(dem, x, y)
    return float(low[0]), float(high[0])


def test_a_cell_inside_the_grid_reads_the_extremes_of_its_3x3_block_ignoring_nodata(dem):
    # centre of pixel (row 3, col 3) is x=35, y=25: block rows 2-4, cols 2-4 holds 20s, the 5 m pit, and one nodata
    assert _bounds(dem, [35.0], [25.0]) == (5.0, 20.0)
    # centre of pixel (row 2, col 2) is nodata itself: the block still reads its neighbours
    assert _bounds(dem, [25.0], [35.0]) == (5.0, 20.0)


def test_a_cell_on_the_masked_border_sees_the_interior_low_value_not_only_the_border_pixel(dem):
    # centre of border pixel (row 0, col 2): block rows -1..1 clamp to 0..1, so it holds 9999 and the interior 20
    assert _bounds(dem, [25.0], [55.0]) == (20.0, 9999.0)


def test_a_point_off_the_grid_reads_the_nearest_edge_pixels(dem):
    assert _bounds(dem, [-50.0], [25.0]) == (9999.0, 9999.0)
    assert _bounds(dem, [500.0], [500.0]) == (9999.0, 9999.0)


def test_a_block_of_only_nodata_is_nan(tmp_path):
    path = tmp_path / "nodata.tif"
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=3,
        width=3,
        count=1,
        dtype="float64",
        transform=from_origin(0.0, 30.0, 10.0, 10.0),
        nodata=-9999.0,
    ) as dst:
        dst.write(np.full((3, 3), -9999.0), 1)
    low, high = _hecras_family.sample_dem_bounds(path, [15.0], [15.0])
    assert np.isnan(low).all()
    assert np.isnan(high).all()


@pytest.fixture(scope="module")
def ground():
    return _hecras_results.read_plan_hdf(PLAN)["ground_elevation"].values.astype("float64")


def test_the_residual_is_the_largest_distance_of_ground_outside_the_terrain_range(ground):
    low = ground - 0.5
    high = ground + 0.5
    low[3] = ground[3] + 2.0  # ground 2.0 below the lowest terrain value the cell sees
    high[11] = ground[11] - 0.75  # ground 0.75 above the highest
    ds = _hecras_results.read_plan_hdf(PLAN, terrain_bounds_m=lambda x, y: (low, high))
    assert float(ds["max_abs_water_surface_residual"]) == pytest.approx(2.0, abs=1e-4)


def test_a_ground_height_inside_its_range_is_zero_even_when_the_centre_sample_is_far_off(ground):
    far = ground + 7000.0  # the centre sample alone would give 7000, as the masked 9999 border did
    ds = _hecras_results.read_plan_hdf(
        PLAN,
        terrain_m=lambda x, y: far,
        terrain_bounds_m=lambda x, y: (ground - 1.0, far),
    )
    assert float(ds["max_abs_water_surface_residual"]) == 0.0
    assert float(ds["terrain_elevation"].values[0]) == pytest.approx(far[0], abs=1e-2)
    assert "3 x 3" in ds["max_abs_water_surface_residual"].attrs["comment"]


def test_terrain_bounds_of_the_wrong_length_are_refused():
    with pytest.raises(ProcessingError, match="terrain bounds"):
        _hecras_results.read_plan_hdf(PLAN, terrain_bounds_m=lambda x, y: (np.zeros(3), np.zeros(3)))
