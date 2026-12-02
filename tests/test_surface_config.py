"""Schema refusals, centralized grid/path contracts, and atomic provenance."""

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import rasterio
from pydantic import ValidationError
from rasterio.crs import CRS
from rasterio.transform import from_origin
from rasterio.warp import calculate_default_transform

from hhemt.surface.config import SurfacePreparation
from hhemt.surface.locator import SurfaceProducts
from hhemt.surface.record import SurfaceRecord, SurfaceStage


def stanza():
    return {
        "sources": [{"name": "dem", "path": "dem.tif", "horizontal_epsg": 26918, "vertical_epsg": 5703}],
        "missing_values": {
            cause: {"method": "refuse"} for cause in ("inside_source", "between_sources", "outside_sources")
        },
        "outside_watershed": {"treatment": "open"},
    }


def test_open_stanza_roundtrip():
    model = SurfacePreparation.model_validate(stanza())
    assert SurfacePreparation.model_validate_json(model.model_dump_json()) == model


@pytest.mark.parametrize(
    "change",
    [
        "empty_sources",
        "both_locations",
        "neither_location",
        "horizontal_epsg",
        "vertical_epsg",
        "inside_source",
        "between_sources",
        "outside_sources",
        "duplicate_name",
        "invalid_name",
        "bathtub_without_wall",
        "open_with_wall",
    ],
)
def test_stanza_refuses_incomplete_or_conflicting_settings(change):
    data = stanza()
    if change == "empty_sources":
        data["sources"] = []
    elif change == "both_locations":
        data["sources"][0]["descriptor"] = "us_3dep_1m"
    elif change == "neither_location":
        del data["sources"][0]["path"]
    elif change in {"horizontal_epsg", "vertical_epsg"}:
        del data["sources"][0][change]
    elif change in data["missing_values"]:
        del data["missing_values"][change]
    elif change == "duplicate_name":
        data["sources"].append(deepcopy(data["sources"][0]))
    elif change == "invalid_name":
        data["sources"][0]["name"] = "bad/name"
    elif change == "bathtub_without_wall":
        data["outside_watershed"] = {"treatment": "bathtub"}
    else:
        data["outside_watershed"]["wall_elevation"] = 10
    with pytest.raises(ValidationError):
        SurfacePreparation.model_validate(data)


@pytest.mark.parametrize(
    "method,params",
    [
        ("refuse", {}),
        ("mask", {}),
        ("constant", {"value": -9999}),
        ("interpolate", {"max_search_distance_m": 20, "smoothing_iterations": 2}),
        ("fill_after_aggregation", {"value": -9999}),
    ],
)
def test_missing_methods_require_exact_parameters(method, params):
    data = stanza()
    data["missing_values"]["outside_sources"] = {"method": method, **params}
    assert SurfacePreparation.model_validate(data).missing_values.outside_sources.method == method
    for parameter in params:
        broken = deepcopy(data)
        del broken["missing_values"]["outside_sources"][parameter]
        with pytest.raises(ValidationError):
            SurfacePreparation.model_validate(broken)
    data["missing_values"]["outside_sources"]["unused"] = 1
    with pytest.raises(ValidationError):
        SurfacePreparation.model_validate(data)


@pytest.mark.parametrize("cause", ["inside_source", "between_sources"])
def test_post_aggregation_fill_is_outside_only(cause):
    data = stanza()
    data["missing_values"][cause] = {"method": "fill_after_aggregation", "value": -9999}
    with pytest.raises(ValidationError):
        SurfacePreparation.model_validate(data)


def test_optional_input_fields_and_bathtub_roundtrip():
    data = stanza()
    source = data["sources"][0]
    del source["path"]
    source.update(
        descriptor="us_3dep_1m",
        descriptor_options={"project": "survey"},
        vertical_offset_m=0.5,
        data_year="2020/2021",
        resampling="average",
    )
    data["footprints"] = {"path": "buildings.gpkg", "data_year": "unknown"}
    data["outside_watershed"] = {"treatment": "bathtub", "wall_elevation": 123.5}
    model = SurfacePreparation.model_validate(data)
    assert model.sources[0].descriptor_options == {"project": "survey"}
    assert model.footprints.path == Path("buildings.gpkg")
    assert model.outside_watershed.wall_elevation == 123.5
    assert SurfacePreparation.model_validate_json(model.model_dump_json()) == model


@pytest.mark.parametrize("locations", [{}, {"path": "a.gpkg", "descriptor": "buildings"}])
def test_footprints_require_one_location(locations):
    data = stanza()
    data["footprints"] = locations
    with pytest.raises(ValidationError):
        SurfacePreparation.model_validate(data)


def config(tmp_path, **changes):
    values = dict(
        system_directory=tmp_path,
        crs=SimpleNamespace(horizontal_epsg=26918),
        target_dem_resolution=2.0,
        processed_xllcorner=None,
        processed_yllcorner=None,
        nrows=None,
        ncols=None,
        surface_preparation=SurfacePreparation.model_validate(stanza()),
    )
    values.update(changes)
    return SimpleNamespace(**values)


def test_product_locations_and_anchored_grid(tmp_path):
    cfg = config(tmp_path, processed_xllcorner=100.25, processed_yllcorner=200.75, nrows=3, ncols=5)
    products = SurfaceProducts.for_system(cfg)
    for name in (
        "merged_native",
        "supplying_source",
        "dem",
        "roughness",
        "footprint_mask",
        "footprint_fraction",
        "dem_storage_filled",
        "initial_depth",
    ):
        assert getattr(products, name) == tmp_path / "surface" / f"{name}.tif"
    assert products.record == tmp_path / "surface" / "record.json"
    assert products.prepared_grid() == (CRS.from_epsg(26918), from_origin(100.25, 206.75, 2, 2), (3, 5))
    assert not products.dem.parent.exists()


def write_raster(path, transform, shape):
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=shape[1],
        height=shape[0],
        count=1,
        dtype="float64",
        crs="EPSG:26918",
        transform=transform,
    ) as dst:
        dst.write(np.full(shape, 1234.123456), 1)


def test_unanchored_grid_uses_finest_source_bounds(tmp_path):
    coarse, fine = tmp_path / "coarse.tif", tmp_path / "fine.tif"
    write_raster(coarse, from_origin(0, 12, 3, 3), (4, 4))
    write_raster(fine, from_origin(0.25, 5.25, 1, 1), (5, 5))
    cfg = config(tmp_path)
    cfg.surface_preparation.sources[0].path = coarse
    fine_entry = cfg.surface_preparation.sources[0].model_copy(update={"name": "fine", "path": fine})
    cfg.surface_preparation.sources.append(fine_entry)
    crs, transform, shape = SurfaceProducts.for_system(cfg).prepared_grid()
    expected, cols, rows = calculate_default_transform(crs, crs, 5, 5, 0.25, 0.25, 5.25, 5.25, resolution=2)
    assert crs == CRS.from_epsg(26918)
    assert transform == expected
    assert shape == (rows, cols)


def test_grid_tie_preserves_precedence(tmp_path):
    first, second = tmp_path / "first.tif", tmp_path / "second.tif"
    write_raster(first, from_origin(0, 4, 1, 1), (4, 4))
    write_raster(second, from_origin(20, 24, 1, 1), (4, 4))
    products = SurfaceProducts.for_system(config(tmp_path))
    assert products.prepared_grid([first, second])[1:] == (from_origin(0, 4, 2, 2), (2, 2))
    assert products.prepared_grid([second, first])[1:] == (from_origin(20, 24, 2, 2), (2, 2))


def test_partial_anchors_are_refused(tmp_path):
    with pytest.raises(ValueError, match="anchors"):
        SurfaceProducts.for_system(config(tmp_path, ncols=3)).prepared_grid()


def stage(name):
    return SurfaceStage.model_validate(
        {
            "stage": name,
            "inputs": [
                {
                    "name": "dem",
                    "path": "dem.tif",
                    "sha256": "a" * 64,
                    "role": "elevation",
                    "horizontal_epsg": 26918,
                    "vertical_epsg": 5703,
                    "data_year_origin": "absent",
                }
            ],
            "operations": [{"op": name, "params": {"method": "average"}}],
            "outputs": [{"product": "dem", "path": "surface/dem.tif", "sha256": "b" * 64}],
        }
    )


def test_record_appends_validated_stages_atomically(tmp_path, monkeypatch):
    path = tmp_path / "surface" / "record.json"
    record = SurfaceRecord(proj_grids=[{"path": "proj/grid.tif", "sha256": "c" * 64}])
    record.append_stage(path, stage("ingest"))
    record.append_stage(path, stage("aggregate"))
    loaded = SurfaceRecord.read(path)
    assert loaded == record
    assert [entry.stage for entry in loaded.stages] == ["ingest", "aggregate"]
    assert loaded.proj_grids[0].sha256 == "c" * 64
    original = path.read_bytes()

    def fail_replace(self, target):
        assert Path(target) == path
        assert path.read_bytes() == original
        assert SurfaceRecord.read(self).stages[-1].stage == "roughness"
        raise OSError("rename failed")

    monkeypatch.setattr(Path, "replace", fail_replace)
    with pytest.raises(OSError, match="rename failed"):
        record.append_stage(path, stage("roughness"))
    assert path.read_bytes() == original
    assert len(record.stages) == 2
    assert set(path.parent.iterdir()) == {path}


def test_invalid_record_stage_never_changes_disk(tmp_path):
    path = tmp_path / "record.json"
    record = SurfaceRecord()
    record.append_stage(path, stage("ingest"))
    before = path.read_bytes()
    invalid = stage("aggregate").model_dump()
    invalid["outputs"][0]["sha256"] = "not-a-sha"
    with pytest.raises(ValidationError):
        record.append_stage(path, invalid)
    assert path.read_bytes() == before
    assert len(record.stages) == 1


def test_record_audit_and_threshold_free_footprints(tmp_path):
    record = SurfaceRecord(
        missing_value_audit={"inside_source": {"cell_count": 2, "area_m2": 8, "largest_connected_area_m2": 8}},
        footprint_coverage={"mask_cell_count": 3, "fraction_sha256": "d" * 64},
    )
    path = tmp_path / "record.json"
    record.write(path)
    assert SurfaceRecord.read(path) == record
    with pytest.raises(ValidationError):
        SurfaceRecord(
            footprint_coverage={
                "mask_cell_count": 3,
                "fraction_sha256": "d" * 64,
                "area_fraction_threshold": 0.5,
            }
        )


def test_descriptor_references_may_be_unset_or_integer_overrides():
    data = stanza()
    data["sources"] = [{"name": "dem", "descriptor": "us_3dep_1m"}]
    model = SurfacePreparation.model_validate(data)
    assert model.sources[0].horizontal_epsg is None
    assert model.sources[0].vertical_epsg is None
    data["sources"][0]["horizontal_epsg"] = 26918
    assert SurfacePreparation.model_validate(data).sources[0].horizontal_epsg == 26918
    data["sources"][0]["vertical_epsg"] = 5703
    assert SurfacePreparation.model_validate(data).sources[0].vertical_epsg == 5703


@pytest.mark.parametrize("reference", ["horizontal_epsg", "vertical_epsg"])
@pytest.mark.parametrize("value", ["per_file", "26918", True])
def test_descriptor_reference_override_must_be_an_integer(reference, value):
    data = stanza()
    data["sources"] = [{"name": "dem", "descriptor": "us_3dep_1m", reference: value}]
    with pytest.raises(ValidationError):
        SurfacePreparation.model_validate(data)
