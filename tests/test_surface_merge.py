"""Unsnapped merge extent, precedence, dtype, masks and window contracts."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import rasterio
from rasterio.crs import CRS
from rasterio.transform import from_origin

from hhemt.exceptions import ConfigurationError
from hhemt.surface import merge
from hhemt.surface.config import SurfaceSource
from hhemt.surface.ingest import LoadedSource, SourceRaster
from hhemt.surface.locator import SurfaceProducts

CRS_UTM = CRS.from_epsg(26918)


def source(name, values, transform, resampling=None, mask=False):
    entry = SurfaceSource(
        name=name,
        path=f"{name}.tif",
        horizontal_epsg=26918,
        vertical_epsg=5703,
        resampling=resampling,
    )
    file = SourceRaster(entry, np.ma.array(values, mask=mask), transform, CRS_UTM, Path(entry.path))
    return LoadedSource(entry, (file,))


def products(tmp_path):
    return SurfaceProducts.for_system(SimpleNamespace(system_directory=tmp_path, target_dem_resolution=2.0))


def read(result):
    with rasterio.open(result.products.merged_native) as raster:
        terrain = raster.read(1, masked=True)
    with rasterio.open(result.products.supplying_source) as raster:
        supplying = raster.read(1)
    return terrain, supplying


def test_offset_origin_keeps_native_values_and_phase(tmp_path, monkeypatch):
    values = np.arange(16, dtype="float64").reshape(4, 4) + 1234.123456
    original = source("fine", values, from_origin(0.25, 4, 1, 1))
    array = original.files[0].array
    affine = original.files[0].transform

    def forbidden(*args, **kwargs):
        raise AssertionError("native lattice cells must not be reprojected")

    monkeypatch.setattr(rasterio.warp, "reproject", forbidden)
    result = merge.merge_sources(
        [original],
        products(tmp_path),
        prepared_grid=(CRS_UTM, from_origin(0, 4, 2, 2), (2, 2)),
    )
    terrain, supplying = read(result)
    assert result.shape == (4, 5)
    assert result.transform == from_origin(-0.75, 4, 1, 1)
    assert original.files[0].array is array
    assert original.files[0].transform is affine
    assert terrain[:, 1:].data.tobytes() == values.tobytes()
    assert np.ma.getmaskarray(terrain)[:, 0].all()
    np.testing.assert_array_equal(supplying[:, 1:], 1)
    np.testing.assert_array_equal(supplying[:, 0], 0)


def test_one_covering_source_is_byte_equal_with_same_transform(tmp_path):
    values = np.array([[1234.123456, -1000.0], [0, 7]], dtype="float64")
    original = source("fine", values, from_origin(0.25, 2, 1, 1))
    result = merge.merge_sources(
        [original],
        products(tmp_path),
        prepared_grid=(CRS_UTM, original.files[0].transform, values.shape),
    )
    terrain, supplying = read(result)
    assert result.transform == original.files[0].transform
    assert terrain.data.tobytes() == values.tobytes()
    assert not np.ma.getmaskarray(terrain).any()
    np.testing.assert_array_equal(supplying, 1)
    with rasterio.open(result.products.merged_native) as raster:
        assert raster.is_tiled
        assert raster.nodata is None
        assert raster.dtypes == ("float64",)
    assert not result.products.merged_native.with_suffix(".tif.msk").exists()


def test_first_valid_source_wins_overlap_and_records_rank(tmp_path):
    first = source(
        "first",
        np.full((2, 3), 4.0),
        from_origin(0, 2, 1, 1),
        mask=[[False, True, False], [False, False, False]],
    )
    second = source("second", np.full((2, 3), 9.0), from_origin(1, 2, 1, 1), resampling="nearest")
    result = merge.merge_sources(
        [first, second],
        products(tmp_path),
        prepared_grid=(CRS_UTM, first.files[0].transform, (2, 3)),
    )
    terrain, ranks = read(result)
    np.testing.assert_array_equal(terrain, [[4, 9, 4, 9], [4, 4, 4, 9]])
    np.testing.assert_array_equal(ranks, [[1, 2, 1, 2], [1, 1, 1, 2]])


def test_coarse_source_beyond_finest_extent_is_not_clipped(tmp_path):
    fine = source("fine", np.ones((2, 2), dtype="float32"), from_origin(0, 2, 1, 1))
    coarse = source("coarse", np.full((1, 2), 9.0, dtype="float64"), from_origin(2, 2, 2, 2), "nearest")
    result = merge.merge_sources(
        [fine, coarse],
        products(tmp_path),
        prepared_grid=(CRS_UTM, fine.files[0].transform, (2, 2)),
    )
    terrain, ranks = read(result)
    assert result.shape == (2, 6)
    assert result.dtype == np.dtype("float64")
    np.testing.assert_array_equal(terrain, [[1, 1, 9, 9, 9, 9]] * 2)
    np.testing.assert_array_equal(ranks, [[1, 1, 2, 2, 2, 2]] * 2)


def test_resolution_choice_does_not_change_source_precedence(tmp_path):
    coarse = source("first", np.full((1, 1), 8.0), from_origin(0, 2, 2, 2), "average")
    fine = source("second", np.ones((2, 2)), from_origin(0, 2, 1, 1))
    result = merge.merge_sources(
        [coarse, fine],
        products(tmp_path),
        prepared_grid=(CRS_UTM, fine.files[0].transform, (2, 2)),
    )
    terrain, ranks = read(result)
    assert result.transform == fine.files[0].transform
    np.testing.assert_array_equal(terrain, 8)
    np.testing.assert_array_equal(ranks, 1)


def test_descriptor_files_share_one_rank_and_do_not_cover_the_gap(tmp_path):
    first = source("tiles", np.ones((2, 2)), from_origin(0, 2, 1, 1))
    other = source("tiles", np.full((2, 2), 5.0), from_origin(4, 2, 1, 1))
    tiles = LoadedSource(first.entry, (first.files[0], other.files[0]))
    gap = source("fallback", np.full((2, 6), 7.0), from_origin(0, 2, 1, 1), "nearest")
    result = merge.merge_sources(
        [tiles, gap],
        products(tmp_path),
        prepared_grid=(CRS_UTM, first.files[0].transform, (2, 6)),
    )
    terrain, ranks = read(result)
    np.testing.assert_array_equal(terrain, [[1, 1, 7, 7, 5, 5]] * 2)
    np.testing.assert_array_equal(ranks, [[1, 1, 2, 2, 1, 1]] * 2)


@pytest.mark.parametrize("bad", ["finest", "other"])
def test_resampling_presence_is_checked_by_preflight_and_merge(tmp_path, bad):
    fine = source("fine", np.ones((2, 2)), from_origin(0, 2, 1, 1), "nearest" if bad == "finest" else None)
    coarse = source("coarse", np.ones((1, 1)), from_origin(0, 2, 2, 2), None if bad == "other" else "nearest")
    with pytest.raises(ConfigurationError, match="resampling"):
        merge.validate_sources([fine, coarse])
    with pytest.raises(ConfigurationError, match="resampling"):
        merge.merge_sources(
            [fine, coarse],
            products(tmp_path),
            prepared_grid=(CRS_UTM, fine.files[0].transform, (2, 2)),
        )


def test_merge_visits_only_bounded_windows(tmp_path, monkeypatch):
    monkeypatch.setattr(merge, "WINDOW_SIZE", 2)
    calls = []
    original_sample = merge._sample_file

    def spy(file, transform, shape, resampling):
        calls.append(shape)
        assert max(shape) <= 2
        return original_sample(file, transform, shape, resampling)

    monkeypatch.setattr(merge, "_sample_file", spy)
    original = source("fine", np.arange(15, dtype="float64").reshape(3, 5), from_origin(0, 3, 1, 1))
    result = merge.merge_sources(
        [original],
        products(tmp_path),
        prepared_grid=(CRS_UTM, original.files[0].transform, (3, 5)),
    )
    assert len(calls) == 6
    np.testing.assert_array_equal(read(result)[0], original.files[0].array)
