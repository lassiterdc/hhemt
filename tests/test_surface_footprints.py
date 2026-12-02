"""AC-F1-1: the footprint layer's system products, threshold-free record and per-analysis coverage."""

from __future__ import annotations

import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pytest
import rasterio
from pydantic import TypeAdapter, ValidationError
from shapely.geometry import box

from hhemt.exceptions import ConfigurationError
from hhemt.surface import footprints
from hhemt.surface.config import FootprintTreatment, SurfacePreparation
from hhemt.surface.locator import SurfaceProducts
from hhemt.surface.record import SurfaceRecord
from hhemt.surface.runner import checksum, prepare_surface_from
from tests.test_surface_runner import config as runner_config


def _cfg(tmp_path, *, with_footprints=True, polygons=None):
    """A 4x2 native DEM at 1 m aggregated to 2 m cells: two target cells, 2x2 native cells each."""
    cfg = runner_config(tmp_path, [[1, 3, 5, 7], [1, 3, 5, 7]], cols=2, rows=1)
    stanza = cfg.surface_preparation.model_dump(mode="json")
    if with_footprints:
        gdf = gpd.GeoDataFrame(geometry=polygons or [box(0, 1, 2, 2)], crs="EPSG:3857")
        gdf.to_file(tmp_path / "buildings.gpkg")
        stanza["footprints"] = {"path": str(tmp_path / "buildings.gpkg"), "data_year": "2020"}
    cfg.surface_preparation = SurfacePreparation.model_validate(stanza)
    return cfg


def _prepare(cfg):
    products = SurfaceProducts.for_system(cfg)
    prepare_surface_from(cfg.surface_preparation, cfg, products, overwrite=True)
    return products


def _read(path):
    with rasterio.open(path) as raster:
        return raster.read(1), raster.dtypes[0], raster.profile["tiled"]


def _treatment(threshold, kind="raise_by_height"):
    value = {"kind": kind, "area_fraction_threshold": threshold}
    if kind == "raise_by_height":
        value["height_m"] = 3
    return TypeAdapter(FootprintTreatment).validate_python(value)


def test_mask_and_fraction_rasters_hold_the_expected_cells(tmp_path):
    products = _prepare(_cfg(tmp_path))
    mask, mask_dtype, mask_tiled = _read(products.footprint_mask)
    fraction, fraction_dtype, fraction_tiled = _read(products.footprint_fraction)
    # The merge domain is the 4x2 native lattice; the two top-left native cells are covered.
    np.testing.assert_array_equal(mask, [[1, 1, 0, 0], [0, 0, 0, 0]])
    assert mask_dtype == "uint8"
    assert fraction_dtype == "float64"
    assert mask_tiled and fraction_tiled
    np.testing.assert_allclose(fraction, [[0.5, 0.0]])


def test_record_carries_only_threshold_free_figures(tmp_path):
    products = _prepare(_cfg(tmp_path))
    record = SurfaceRecord.read(products.record)
    assert record.footprint_coverage.mask_cell_count == 2
    assert record.footprint_coverage.fraction_sha256 == checksum(products.footprint_fraction)
    assert set(record.footprint_coverage.model_dump()) == {"mask_cell_count", "fraction_sha256"}
    stage = next(item for item in record.stages if item.stage == "footprints")
    assert [item.data_year for item in stage.inputs] == ["2020"]
    assert {item.product for item in stage.outputs} == {"footprint_mask", "footprint_fraction"}


def test_dem_is_byte_equal_with_and_without_the_footprints_source(tmp_path):
    with_layer = _prepare(_cfg(tmp_path / "with"))
    without_layer = _prepare(_cfg(tmp_path / "without", with_footprints=False))
    assert with_layer.dem.read_bytes() == without_layer.dem.read_bytes()
    assert not without_layer.footprint_mask.exists()
    assert not without_layer.footprint_fraction.exists()


def test_footprint_stage_adds_exactly_one_average_call(tmp_path, monkeypatch):
    import rioxarray.raster_array

    original = rioxarray.raster_array.RasterArray.reproject
    calls = []

    def spy(self, *args, **kwargs):
        calls.append(kwargs["resampling"])
        return original(self, *args, **kwargs)

    monkeypatch.setattr(rioxarray.raster_array.RasterArray, "reproject", spy)
    _prepare(_cfg(tmp_path / "without", with_footprints=False))
    terrain_only = len(calls)
    _prepare(_cfg(tmp_path / "with"))
    assert len(calls) - terrain_only == terrain_only + 1


def test_two_analyses_sharing_one_system_keep_their_own_coverage(tmp_path):
    # Fractions [0.25, 0.75]: one native cell of target 0 and three of target 1.
    cfg = _cfg(tmp_path, polygons=[box(0, 1, 1, 2), box(2, 0, 4, 2).difference(box(3, 0, 4, 1))])
    products = _prepare(cfg)
    fraction, _, _ = _read(products.footprint_fraction)
    np.testing.assert_allclose(fraction, [[0.25, 0.75]])
    record_before = Path(products.record).read_text()
    assert set(json.loads(record_before)["footprint_coverage"]) == {"mask_cell_count", "fraction_sha256"}

    low = footprints.coverage(products, _treatment(0.2), tmp_path / "analysis_low")
    high = footprints.coverage(products, _treatment(0.8), tmp_path / "analysis_high")

    assert low["covered_cell_count"] == 2
    assert high["covered_cell_count"] == 0
    for name, expected in (("analysis_low", 2), ("analysis_high", 0)):
        written = json.loads((tmp_path / name / "adapter_inputs" / "footprint_coverage.json").read_text())
        assert written["covered_cell_count"] == expected
    # Neither analysis touches the system record, which holds no threshold-dependent figure.
    assert Path(products.record).read_text() == record_before
    assert "covered" not in record_before


def test_coverage_reports_the_largest_connected_area(tmp_path):
    products = _prepare(_cfg(tmp_path, polygons=[box(0, 0, 4, 2)]))
    figures = footprints.coverage(products, _treatment(1.0), tmp_path / "analysis")
    assert figures["covered_cell_count"] == 2
    assert figures["largest_connected_area_m2"] == 8.0


def test_treatment_presence_rule(tmp_path):
    with_layer = _cfg(tmp_path / "with").surface_preparation
    without_layer = _cfg(tmp_path / "without", with_footprints=False).surface_preparation
    footprints.require_treatment(with_layer, _treatment(0.5))
    footprints.require_treatment(without_layer, None)
    with pytest.raises(ConfigurationError, match="requires footprint_treatment"):
        footprints.require_treatment(with_layer, None)
    with pytest.raises(ConfigurationError, match="names no footprint source"):
        footprints.require_treatment(without_layer, _treatment(0.5))


def test_coverage_refuses_a_missing_treatment(tmp_path):
    products = _prepare(_cfg(tmp_path))
    with pytest.raises(ConfigurationError, match="requires footprint_treatment"):
        footprints.coverage(products, None, tmp_path / "analysis")


@pytest.mark.parametrize(
    "value",
    [
        {"kind": "raise_by_height", "area_fraction_threshold": 0.5},
        {"kind": "raise_to_elevation", "area_fraction_threshold": 0.5},
        {"kind": "raise_by_height", "height_m": 3, "area_fraction_threshold": 0},
        {"kind": "raise_by_height", "height_m": 3, "area_fraction_threshold": 1.5},
        {"kind": "raise_by_height", "height_m": 3},
        {"kind": "remove", "area_fraction_threshold": 0.5, "height_m": 3},
        {"kind": "raise_to_elevation", "elevation_m": 4, "height_m": 3, "area_fraction_threshold": 0.5},
        {"kind": "shrink", "area_fraction_threshold": 0.5},
    ],
)
def test_treatment_shape_is_refused(value):
    with pytest.raises(ValidationError):
        TypeAdapter(FootprintTreatment).validate_python(value)


def test_threshold_of_one_and_each_kind_are_accepted():
    for value in (
        {"kind": "raise_by_height", "height_m": 3, "area_fraction_threshold": 1},
        {"kind": "raise_to_elevation", "elevation_m": 4, "area_fraction_threshold": 0.01},
        {"kind": "remove", "area_fraction_threshold": 1},
    ):
        assert TypeAdapter(FootprintTreatment).validate_python(value).kind == value["kind"]


def test_analysis_config_declares_an_optional_treatment():
    from hhemt.config.analysis import analysis_config

    field = analysis_config.model_fields["footprint_treatment"]
    assert not field.is_required()
    assert field.default is None
