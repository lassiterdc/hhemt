"""A half-built surface cache is rebuilt, and overlapping storage fills take the maximum fill elevation."""

import shutil

import geopandas as gpd
import numpy as np
from shapely.geometry import box

from hhemt.surface.aggregate import read_product
from hhemt.surface.config import StorageDispositions
from hhemt.surface.locator import SurfaceProducts
from tests.test_surface_storage_fill import _filled, _prepare, terrain  # noqa: F401


def test_cache_with_filled_file_but_no_storage_fill_stage_is_rebuilt(terrain):  # noqa: F811
    cfg, storage, data = terrain
    products = SurfaceProducts.for_system(cfg)
    _prepare(cfg)
    # A filled file that passes the existence check but was never produced by the storage-fill stage.
    shutil.copy(products.dem, products.dem_storage_filled)
    cfg.surface_preparation.storage = storage
    record = _prepare(cfg)
    assert [stage.stage for stage in record.stages].count("storage_fill") == 1
    np.testing.assert_array_equal(read_product(products.dem_storage_filled).values, _filled(data))


def test_overlapping_fill_polygons_take_the_maximum_in_either_layer_order(terrain, tmp_path):  # noqa: F811
    cfg, _, data = terrain
    cfg.SWMM_model.write_text(
        "[OPTIONS]\nFLOW_UNITS CMS\n[STORAGE]\nPond 6 7 0 FUNCTIONAL 20 0 0 0\nPond2 6 7 0 FUNCTIONAL 20 0 0 0\n"
    )
    layer = tmp_path / "overlap.gpkg"
    gpd.GeoDataFrame(
        {"node": ["Pond2", "Pond"], "level_m": [12.0, 10.0]}, geometry=[box(1, 4, 3, 5), box(0, 4, 2, 5)], crs=3857
    ).to_file(layer)
    cfg.surface_preparation.storage = StorageDispositions(
        fill_layer=layer, node_attribute="node", fill_elevation_attribute="level_m"
    )
    _prepare(cfg)
    expected = data.copy()
    expected[0, :3] = np.maximum(expected[0, :3], [10, 12, 12])
    np.testing.assert_array_equal(read_product(SurfaceProducts.for_system(cfg).dem_storage_filled).values, expected)
