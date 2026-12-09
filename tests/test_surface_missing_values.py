"""Centre-based causes, eight-connected audits and explicit missing treatments."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import rasterio
from rasterio.crs import CRS
from rasterio.transform import from_origin
from shapely.geometry import box

from hhemt.exceptions import ConfigurationError
from hhemt.surface import merge
from hhemt.surface.config import MissingValues, SurfaceSource
from hhemt.surface.ingest import LoadedSource, SourceRaster
from hhemt.surface.locator import SurfaceProducts
from hhemt.surface.missing import audit_missing, classify_missing, treat_missing, validate_mask_support
from hhemt.surface.record import SurfaceRecord

CRS_UTM = CRS.from_epsg(26918)


def source(name, values, transform, *, mask=False, resampling=None):
    entry = SurfaceSource(
        name=name,
        path=f"{name}.tif",
        horizontal_epsg=26918,
        vertical_epsg=5703,
        resampling=resampling,
    )
    return LoadedSource(
        entry,
        (
            SourceRaster(
                entry,
                np.ma.array(values, mask=mask),
                transform,
                CRS_UTM,
                Path(entry.path),
            ),
        ),
    )


def merged(tmp_path, sources, transform=None, shape=None):
    first = sources[0].files[0]
    products = SurfaceProducts.for_system(SimpleNamespace(system_directory=tmp_path, target_dem_resolution=2.0))
    return merge.merge_sources(
        sources,
        products,
        prepared_grid=(CRS_UTM, transform or first.transform, shape or first.array.shape),
    )


def read(result):
    with rasterio.open(result.products.merged_native) as raster:
        return raster.read(1, masked=True)


def policies(inside=None, between=None, outside=None):
    return MissingValues(
        inside_source=inside or {"method": "mask"},
        between_sources=between or {"method": "mask"},
        outside_sources=outside or {"method": "mask"},
    )


def all_causes(tmp_path):
    first = source("first", np.ones((2, 2)), from_origin(0, 2, 1, 1), mask=[[False, True], [False, False]])
    last = source("last", np.full((2, 2), 9.0), from_origin(4, 2, 1, 1), resampling="nearest")
    return merged(tmp_path, [first, last], from_origin(-2, 2, 1, 1), (2, 10))


def test_missing_causes_use_centres_extents_and_mask_only():
    image = np.ma.array([[-1000, 0, 0, 0, 0, 0]], mask=[[False, True, True, True, True, True]])
    classes = classify_missing(image, from_origin(-1, 1, 1, 1), [box(0, 0, 1, 1), box(3, 0, 4, 1)])
    np.testing.assert_array_equal(classes, [[0, 1, 2, 2, 1, 3]])


def test_audit_measures_all_causes_and_eight_connected_areas(tmp_path, monkeypatch):
    monkeypatch.setattr(merge, "WINDOW_SIZE", 2)
    result = all_causes(tmp_path)
    audit = audit_missing(result)
    assert audit["inside_source"].cell_count == 1
    assert audit["inside_source"].area_m2 == 1
    assert audit["between_sources"].cell_count == 4
    assert audit["between_sources"].largest_connected_area_m2 == 4
    assert audit["outside_sources"].cell_count == 8
    assert audit["outside_sources"].largest_connected_area_m2 == 4


def test_diagonal_components_connect_across_windows(tmp_path, monkeypatch):
    monkeypatch.setattr(merge, "WINDOW_SIZE", 2)
    mask = np.eye(3, dtype=bool)
    original = source("diagonal", np.ones((3, 3)), from_origin(0, 6, 2, 2), mask=mask)
    audit = audit_missing(merged(tmp_path, [original]))
    assert audit["inside_source"].cell_count == 3
    assert audit["inside_source"].area_m2 == 12
    assert audit["inside_source"].largest_connected_area_m2 == 12


def test_constant_policy_is_cause_specific_and_recorded(tmp_path, capsys):
    result = all_causes(tmp_path)
    record = SurfaceRecord()
    audit = treat_missing(
        result,
        policies(
            inside={"method": "constant", "value": 10},
            between={"method": "constant", "value": 20},
            outside={"method": "constant", "value": 30},
        ),
        record=record,
    )
    np.testing.assert_array_equal(
        read(result), [[30, 30, 1, 10, 20, 20, 9, 9, 30, 30], [30, 30, 1, 1, 20, 20, 9, 9, 30, 30]]
    )
    assert not np.ma.getmaskarray(read(result)).any()
    assert SurfaceRecord.read(result.products.record).missing_value_audit == audit
    printed = capsys.readouterr().out
    assert "inside_source: cells=1" in printed
    assert "between_sources: cells=4" in printed
    assert "outside_sources: cells=8" in printed
    with rasterio.open(result.products.supplying_source) as supplying:
        assert supplying.read(1)[0, 3] == 0


def test_refuse_prints_complete_audit_before_error_without_changing_product(tmp_path, capsys):
    result = all_causes(tmp_path)
    before = result.products.merged_native.read_bytes()
    with pytest.raises(ConfigurationError, match="inside_source"):
        treat_missing(result, policies(inside={"method": "refuse"}))
    assert result.products.merged_native.read_bytes() == before
    printed = capsys.readouterr().out
    assert all(cause in printed for cause in ("inside_source", "between_sources", "outside_sources"))
    assert "area_m2=" in printed and "largest_connected_area_m2=" in printed


def test_mask_keeps_native_missing_cells_and_values(tmp_path):
    result = all_causes(tmp_path)
    before = read(result)
    treat_missing(result, policies())
    after = read(result)
    np.testing.assert_array_equal(np.ma.getmaskarray(after), np.ma.getmaskarray(before))
    np.testing.assert_array_equal(after.compressed(), before.compressed())


def test_interpolate_fills_reachable_hole_without_changing_valid_cells(tmp_path):
    original = source(
        "one",
        np.full((3, 3), 7.0),
        from_origin(0, 3, 1, 1),
        mask=[[False, False, False], [False, True, False], [False, False, False]],
    )
    result = merged(tmp_path, [original])
    treat_missing(
        result, policies(inside={"method": "interpolate", "max_search_distance_m": 2, "smoothing_iterations": 0})
    )
    np.testing.assert_array_equal(read(result), 7)
    assert not np.ma.getmaskarray(read(result)).any()
    assert original.files[0].array.mask[1, 1]


def test_interpolate_refuses_unreachable_cells_atomically(tmp_path):
    original = source("one", np.ones((2, 2)), from_origin(0, 2, 1, 1))
    result = merged(tmp_path, [original], from_origin(0, 2, 1, 1), (2, 10))
    before = result.products.merged_native.read_bytes()
    with pytest.raises(ConfigurationError, match="could not reach every outside_sources"):
        treat_missing(
            result, policies(outside={"method": "interpolate", "max_search_distance_m": 1, "smoothing_iterations": 0})
        )
    assert result.products.merged_native.read_bytes() == before
    assert not list(result.products.merged_native.parent.glob(".missing-*.tif"))


def test_interpolation_does_not_depend_on_window_edges(tmp_path, monkeypatch):
    values = np.arange(49, dtype="float64").reshape(7, 7)
    mask = np.zeros((7, 7), dtype=bool)
    mask[2:5, 2:5] = True
    original = source("one", values, from_origin(0, 7, 1, 1), mask=mask)
    first = merged(tmp_path / "whole", [original])
    policy = policies(inside={"method": "interpolate", "max_search_distance_m": 5, "smoothing_iterations": 1})
    treat_missing(first, policy)
    monkeypatch.setattr(merge, "WINDOW_SIZE", 2)
    windowed = merged(tmp_path / "windowed", [original])
    treat_missing(windowed, policy)
    np.testing.assert_array_equal(read(windowed), read(first))


def test_deferred_outside_fill_never_enters_native_average(tmp_path):
    original = source("one", np.full((2, 2), 10.0), from_origin(0.25, 2, 1, 1))
    result = merged(tmp_path, [original], from_origin(0, 2, 2, 2), (1, 2))
    before = read(result)
    treat_missing(result, policies(outside={"method": "fill_after_aggregation", "value": -9999}))
    after = read(result)
    np.testing.assert_array_equal(np.ma.getmaskarray(after), np.ma.getmaskarray(before))
    np.testing.assert_array_equal(after.compressed(), 10)
    assert not (after.data == -9999).any()


def test_descriptor_gap_is_between_sources_not_inside_source(tmp_path):
    first = source("tiles", np.ones((2, 2)), from_origin(0, 2, 1, 1))
    last = source("tiles", np.ones((2, 2)), from_origin(4, 2, 1, 1))
    tiles = LoadedSource(first.entry, (first.files[0], last.files[0]))
    audit = audit_missing(merged(tmp_path, [tiles]))
    assert audit["inside_source"].cell_count == 0
    assert audit["between_sources"].cell_count == 4


def test_mask_support_is_refused_only_for_surface_consumers():
    unsupported = SimpleNamespace(
        key="triton", accepted_scenario_inputs={"surface_products"}, realizes_masked_cells=False
    )
    with pytest.raises(ConfigurationError, match="triton"):
        validate_mask_support(policies(), [unsupported])
    supported = SimpleNamespace(
        key="capable", accepted_scenario_inputs={"surface_products"}, realizes_masked_cells=True
    )
    unrelated = SimpleNamespace(key="network", accepted_scenario_inputs={"swmm_network"}, realizes_masked_cells=False)
    validate_mask_support(policies(), [supported, unrelated])
    validate_mask_support(
        policies(inside={"method": "refuse"}, between={"method": "refuse"}, outside={"method": "refuse"}), [unsupported]
    )
