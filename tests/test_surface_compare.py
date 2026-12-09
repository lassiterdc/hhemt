"""Behavioral tests for the prepared-versus-reference surface comparison (DR-13, AC-G1-1)."""

from __future__ import annotations

import json
import os

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from hhemt.exceptions import ProcessingError
from hhemt.surface.compare import compare_to_reference

EPSG = 32618


def _write(path, values, *, resolution=10.0, x0=500000.0, y_top=4100000.0, epsg=EPSG):
    values = np.asarray(values, dtype="float32")
    profile = {
        "driver": "GTiff",
        "height": values.shape[0],
        "width": values.shape[1],
        "count": 1,
        "dtype": "float32",
        "nodata": -9999.0,
        "transform": from_origin(x0, y_top, resolution, resolution),
    }
    if epsg is not None:
        profile["crs"] = f"EPSG:{epsg}"
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(np.where(np.isnan(values), -9999.0, values), 1)
    return path


def test_same_grid_statistics_and_views(tmp_path):
    reference = np.arange(100, dtype="float32").reshape(10, 10)
    product = reference + 2.0
    product[0, 0] = np.nan
    reference[9, 9] = np.nan
    p = _write(tmp_path / "dem.tif", product)
    r = _write(tmp_path / "hand_made.tif", reference)
    out = tmp_path / "out"

    result = compare_to_reference(p, r, out)

    s = result.statistics
    assert s["compared_cells"] == 98
    assert s["product_only_cells"] == 1
    assert s["reference_only_cells"] == 1
    assert s["product_valid_cells"] == 99
    assert s["reference_valid_cells"] == 99
    assert s["reference_reprojected"] is False
    assert s["mean_difference"] == pytest.approx(2.0)
    assert s["rmse"] == pytest.approx(2.0)
    assert s["percentiles"]["p50"] == pytest.approx(2.0)
    assert json.loads(result.statistics_path.read_text()) == s
    expected_sources = sorted([os.path.relpath(p, out), os.path.relpath(r, out)])
    for view in (result.side_by_side_path, result.difference_path):
        assert view.stat().st_size > 0
        manifest = json.loads(view.with_suffix(".manifest.json").read_text())
        assert sorted(manifest["source_paths_relative"]) == expected_sources


def test_difference_is_product_minus_reference(tmp_path):
    p = _write(tmp_path / "p.tif", np.full((4, 4), 1.0))
    r = _write(tmp_path / "r.tif", np.full((4, 4), 4.0))
    result = compare_to_reference(p, r, tmp_path / "out")
    assert result.statistics["mean_difference"] == pytest.approx(-3.0)
    assert result.statistics["rmse"] == pytest.approx(3.0)


def test_identical_surfaces_are_a_valid_comparison(tmp_path):
    values = np.arange(16, dtype="float32").reshape(4, 4)
    p = _write(tmp_path / "p.tif", values)
    r = _write(tmp_path / "r.tif", values)
    result = compare_to_reference(p, r, tmp_path / "out")
    assert result.statistics["rmse"] == 0.0
    assert result.difference_path.exists()


def test_reference_on_other_grid_is_reprojected_onto_product(tmp_path):
    # Product: 8x8 cells of 10 m. Reference: constant 5.0 on a finer 5 m grid covering a larger extent.
    p = _write(tmp_path / "p.tif", np.full((8, 8), 7.0), resolution=10.0)
    r = _write(tmp_path / "r.tif", np.full((24, 24), 5.0), resolution=5.0, x0=500000.0 - 20.0, y_top=4100000.0 + 20.0)
    result = compare_to_reference(p, r, tmp_path / "out")
    s = result.statistics
    assert s["reference_reprojected"] is True
    assert s["compared_cells"] == 64
    assert s["mean_difference"] == pytest.approx(2.0)
    assert s["reference_native_valid_cells"] == 24 * 24


def test_partial_overlap_counts_cells_outside_reference_as_product_only(tmp_path):
    p = _write(tmp_path / "p.tif", np.full((8, 8), 3.0), resolution=10.0)
    # The reference covers only the upper half of the product's extent, on a finer grid.
    r = _write(tmp_path / "r.tif", np.full((8, 16), 1.0), resolution=5.0)
    result = compare_to_reference(p, r, tmp_path / "out")
    s = result.statistics
    assert s["reference_reprojected"] is True
    assert 0 < s["compared_cells"] < 64
    assert s["product_only_cells"] == 64 - s["compared_cells"]
    assert s["mean_difference"] == pytest.approx(2.0)


def test_no_shared_valid_cell_is_refused(tmp_path):
    p = _write(tmp_path / "p.tif", np.full((4, 4), 1.0))
    r = _write(tmp_path / "r.tif", np.full((4, 4), 1.0), x0=900000.0)
    with pytest.raises(ProcessingError, match="share no valid cell"):
        compare_to_reference(p, r, tmp_path / "out")


def test_raster_without_crs_is_refused_naming_the_file(tmp_path):
    p = _write(tmp_path / "p.tif", np.full((4, 4), 1.0))
    r = _write(tmp_path / "bare.tif", np.full((4, 4), 1.0), epsg=None)
    with pytest.raises(ProcessingError, match="bare.tif"):
        compare_to_reference(p, r, tmp_path / "out")


def test_missing_file_is_refused_naming_the_file(tmp_path):
    p = _write(tmp_path / "p.tif", np.full((4, 4), 1.0))
    with pytest.raises(ProcessingError, match="absent.tif"):
        compare_to_reference(p, tmp_path / "absent.tif", tmp_path / "out")
