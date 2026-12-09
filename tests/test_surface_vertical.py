"""Terrain ingestion and offline vertical preparation contracts (DR-3)."""

import hashlib
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyproj
import pytest
import rasterio
from rasterio.crs import CRS
from rasterio.transform import from_origin

from hhemt.exceptions import ConfigurationError
from hhemt.retrieval import registry
from hhemt.retrieval.base import SourceDescriptor
from hhemt.surface.config import SurfacePreparation, SurfaceSource
from hhemt.surface.ingest import SourceRaster, load_source
from hhemt.surface.locator import SurfaceProducts
from hhemt.surface.record import SurfaceRecord
from hhemt.surface.vertical import check_availability, prefetch_grids, reconcile


@pytest.fixture(autouse=True)
def _two_tiles_descriptor(monkeypatch):
    """A descriptor entry's omitted references are filled from its registered descriptor, so ``two_tiles`` exists."""
    descriptor = SourceDescriptor(
        key="two_tiles",
        label="two_tiles",
        layer="elevation",
        coverage="world",
        horizontal_epsg="per_file",
        vertical_epsg=5703,
        native_cell_size=2.0,
        data_year="2020",
        license_statements=({"text": "public domain", "url": "https://example.org/terms", "read_date": "2026-12-01"},),
        license_applied="CC0-1.0",
        license_reason=None,
        fetch=lambda bbox, dest, options: [],
    )
    monkeypatch.setitem(registry._DESCRIPTORS, "two_tiles", descriptor)


def entry(**changes):
    fields = dict(name="survey", path="terrain.tif", horizontal_epsg=26918, vertical_epsg=5703)
    fields.update(changes)
    return SurfaceSource(**fields)


def config(tmp_path, vertical_epsg=5773, sources=None):
    return SimpleNamespace(
        system_directory=tmp_path,
        target_dem_resolution=2.0,
        crs=SimpleNamespace(horizontal_epsg=26918, vertical_epsg=vertical_epsg),
        surface_preparation=SurfacePreparation(
            sources=sources or [entry()],
            missing_values={
                cause: {"method": "refuse"} for cause in ("inside_source", "between_sources", "outside_sources")
            },
            outside_watershed={"treatment": "open"},
        ),
    )


def source(**changes):
    return SourceRaster(
        entry(**changes),
        np.ma.array([[10.0, 20.0], [30.0, -9999.0]], mask=[[0, 0], [0, 1]]),
        from_origin(100, 204, 2, 2),
        CRS.from_epsg(26918),
        Path("terrain.tif"),
    )


def write_raster(path, crs="EPSG:26918", transform=None):
    transform = transform or from_origin(100, 204, 2, 2)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=2,
        height=2,
        count=1,
        dtype="float64",
        crs=crs,
        transform=transform,
        nodata=-9999,
    ) as dst:
        dst.write(np.array([[10, 20], [30, -9999]], dtype="float64"), 1)


def test_matching_horizontal_crs_preserves_loaded_array_identity(tmp_path, monkeypatch):
    raster = SimpleNamespace(crs=CRS.from_epsg(26918), transform=from_origin(100, 204, 2, 2))
    array = np.ma.array([[1234.123456, 2.0]])
    raster.read = lambda band, masked: array
    monkeypatch.setattr(rasterio, "open", lambda path: nullcontext(raster))

    def forbidden(*args, **kwargs):
        raise AssertionError("same-CRS ingestion must not reproject")

    monkeypatch.setattr(rasterio.warp, "reproject", forbidden)
    result = load_source(entry(), SimpleNamespace(cfg_system=config(tmp_path, vertical_epsg=5703))).files[0]
    assert result.array is array
    assert result.transform is raster.transform
    assert result.crs == raster.crs


def test_real_file_read_preserves_mask_and_float64(tmp_path):
    path = tmp_path / "terrain.tif"
    write_raster(path)
    result = load_source(entry(path=path), config(tmp_path, vertical_epsg=5703)).files[0]
    assert result.array.dtype == np.float64
    np.testing.assert_array_equal(result.array.mask, [[False, False], [False, True]])
    np.testing.assert_array_equal(result.array.compressed(), [10, 20, 30])


def test_stored_crs_mismatch_is_refused(tmp_path):
    path = tmp_path / "terrain.tif"
    write_raster(path, "EPSG:4326", from_origin(-76, 37, 0.01, 0.01))
    with pytest.raises(ConfigurationError, match="survey.*stored CRS.*declared EPSG:26918"):
        load_source(entry(path=path), config(tmp_path))


def test_missing_stored_crs_is_not_inferred(tmp_path):
    path = tmp_path / "terrain.tif"
    write_raster(path, crs=None)
    with pytest.raises(ConfigurationError, match="stored CRS None"):
        load_source(entry(path=path), config(tmp_path))


def test_other_horizontal_crs_reprojects_nearest_at_native_size(tmp_path, monkeypatch):
    path = tmp_path / "terrain.tif"
    write_raster(path, "EPSG:4326", from_origin(-76, 37, 0.001, 0.001))
    original = rasterio.warp.reproject
    calls = []

    def spy(**kwargs):
        calls.append(kwargs)
        return original(**kwargs)

    monkeypatch.setattr(rasterio.warp, "reproject", spy)
    cfg = config(tmp_path)
    cfg.target_dem_resolution = 10000
    cfg.crs.vertical_epsg = 5703
    result = load_source(entry(path=path, horizontal_epsg=4326), cfg).files[0]
    assert len(calls) == 1
    assert calls[0]["resampling"] == rasterio.warp.Resampling.nearest
    assert result.crs == CRS.from_epsg(26918)
    assert 50 < result.transform.a < 200
    assert result.array.dtype == np.float64
    assert result.array.count() > 0
    assert set(result.array.compressed()) <= {10, 20, 30}


def unavailable_group():
    return SimpleNamespace(
        best_available=False,
        transformers=[],
        unavailable_operations=[
            SimpleNamespace(grids=[SimpleNamespace(short_name="missing-geoid.tif", available=False)])
        ],
    )


def install_group(monkeypatch, cfg, group):
    calls = []
    old_data = pyproj.datadir.get_data_dir()
    old_network = pyproj.network.is_network_enabled()

    def build(source_crs, target_crs, **kwargs):
        assert not pyproj.network.is_network_enabled()
        assert pyproj.datadir.get_data_dir().split(":")[0] == str(cfg.system_directory / "surface" / "proj_grids")
        calls.append((source_crs, target_crs, kwargs))
        return group

    monkeypatch.setattr(pyproj.transformer, "TransformerGroup", build)
    return calls, old_data, old_network


def assert_environment_restored(old_data, old_network):
    assert pyproj.datadir.get_data_dir() == old_data
    assert pyproj.network.is_network_enabled() == old_network


def test_matching_vertical_reference_is_exact_noop(tmp_path, monkeypatch):
    original = source()

    def forbidden(*args, **kwargs):
        raise AssertionError("matching vertical reference must not construct a transformer")

    monkeypatch.setattr(pyproj.transformer, "TransformerGroup", forbidden)
    assert reconcile(original, config(tmp_path, vertical_epsg=5703)) is original


def test_missing_grid_refusal_names_source_epsgs_and_grid(tmp_path, monkeypatch):
    cfg = config(tmp_path)
    calls, old_data, old_network = install_group(monkeypatch, cfg, unavailable_group())
    with pytest.raises(ConfigurationError, match="survey.*5703.*5773.*missing-geoid.tif"):
        reconcile(source(), cfg)
    with pytest.raises(ConfigurationError, match="missing-geoid.tif"):
        check_availability(entry(), cfg)
    assert calls[0] == ("EPSG:26918+5703", "EPSG:26918+5773", {"always_xy": True})
    assert_environment_restored(old_data, old_network)


def test_explicit_offset_fallback_preserves_mask_and_input(tmp_path, monkeypatch):
    cfg = config(tmp_path)
    _, old_data, old_network = install_group(monkeypatch, cfg, unavailable_group())
    original = source(vertical_offset_m=0.5)
    result = reconcile(original, cfg)
    np.testing.assert_array_equal(result.array.compressed(), [10.5, 20.5, 30.5])
    np.testing.assert_array_equal(result.array.mask, original.array.mask)
    np.testing.assert_array_equal(original.array.compressed(), [10, 20, 30])
    assert result.transform is original.transform
    assert result.entry.vertical_epsg == 5773
    assert original.entry.vertical_epsg == 5703
    assert reconcile(result, cfg) is result
    check_availability(original.entry, cfg)
    assert_environment_restored(old_data, old_network)


def test_available_operation_transforms_valid_cell_centres_not_offset(tmp_path, monkeypatch):
    cfg = config(tmp_path)
    seen = []

    def transform(x, y, z, errcheck):
        assert errcheck
        seen.append((x, y, z))
        return x, y, z + 3

    group = SimpleNamespace(best_available=True, transformers=[SimpleNamespace(transform=transform)])
    _, old_data, old_network = install_group(monkeypatch, cfg, group)
    original = source(vertical_offset_m=99)
    result = reconcile(original, cfg)
    np.testing.assert_array_equal(result.array.compressed(), [13, 23, 33])
    np.testing.assert_array_equal(seen[0][0], [101, 103, 101])
    np.testing.assert_array_equal(seen[0][1], [203, 203, 201])
    np.testing.assert_array_equal(result.array.mask, original.array.mask)
    assert_environment_restored(old_data, old_network)


def test_prefetch_downloads_open_grids_and_preserves_record(tmp_path, monkeypatch):
    cfg = config(tmp_path)
    group = unavailable_group()
    downloads = []

    def download_grids(*, directory, open_license):
        assert open_license is True
        assert not pyproj.network.is_network_enabled()
        downloads.append(directory)
        (Path(directory) / "missing-geoid.tif").write_bytes(b"downloaded grid fixture")

    group.download_grids = download_grids
    _, old_data, old_network = install_group(monkeypatch, cfg, group)
    record_path = SurfaceProducts.for_system(cfg).record
    record = SurfaceRecord()
    record.append_stage(record_path, {"stage": "existing", "inputs": [], "operations": [], "outputs": []})
    grids = prefetch_grids(cfg)
    assert downloads == [str(tmp_path / "surface" / "proj_grids")]
    assert grids[0].sha256 == hashlib.sha256(b"downloaded grid fixture").hexdigest()
    assert grids[0].path.name == "missing-geoid.tif"
    saved = SurfaceRecord.read(record_path)
    assert saved.proj_grids == grids
    assert saved.stages[0].stage == "existing"
    assert_environment_restored(old_data, old_network)


def test_prefetch_same_vertical_reference_does_not_download_or_write(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("same vertical reference needs no grids")

    monkeypatch.setattr(pyproj.transformer, "TransformerGroup", forbidden)
    assert prefetch_grids(config(tmp_path, vertical_epsg=5703)) == []
    assert not (tmp_path / "surface").exists()


def descriptor_manifest(tmp_path, horizontal_override=None):
    import json

    directory = tmp_path / "surface" / "retrieved" / "two_tiles"
    directory.mkdir(parents=True)
    files = {}
    for name, epsg, top in (("east.tif", 26918, 4_000_000), ("west.tif", 26910, 4_500_000)):
        path = directory / name
        write_raster(path, crs=f"EPSG:{epsg}", transform=from_origin(500_000, top, 2, 2))
        files[name] = {
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "horizontal_epsg": epsg,
            "horizontal_epsg_origin": "read",
        }
    manifest = {
        "descriptor_key": "two_tiles",
        "horizontal_epsg": "per_file",
        "vertical_epsg": 5703,
        "data_year": "2020",
        "files": files,
    }
    (directory / "manifest.json").write_text(json.dumps(manifest))
    return SurfaceSource(
        name="survey",
        descriptor="two_tiles",
        horizontal_epsg=horizontal_override,
        vertical_epsg=5703,
        data_year="2020",
    ), directory


def test_descriptor_tiles_keep_one_rank_and_union_extent(tmp_path, monkeypatch):
    from shapely.geometry import box
    from shapely.ops import unary_union

    entry, directory = descriptor_manifest(tmp_path)
    original = rasterio.warp.reproject
    calls = []

    def spy(**kwargs):
        calls.append(kwargs)
        return original(**kwargs)

    monkeypatch.setattr(rasterio.warp, "reproject", spy)
    loaded = load_source(entry, config(tmp_path, vertical_epsg=5703))
    assert loaded.entry is entry
    assert entry.horizontal_epsg is None
    assert len(loaded.files) == 2
    assert {file.path for file in loaded.files} == {directory / "east.tif", directory / "west.tif"}
    assert all(file.entry.name == "survey" and file.crs == CRS.from_epsg(26918) for file in loaded.files)
    assert len(calls) == 1
    assert calls[0]["src_crs"] == CRS.from_epsg(26910)
    assert calls[0]["resampling"] == rasterio.warp.Resampling.nearest
    expected = unary_union(
        [box(*rasterio.transform.array_bounds(*file.array.shape, file.transform)) for file in loaded.files]
    )
    assert loaded.extent.equals(expected)
    assert loaded.extent.geom_type == "MultiPolygon"
    assert loaded.extent.area < loaded.extent.envelope.area


def test_descriptor_override_refuses_differently_projected_file_by_name(tmp_path):
    entry, _ = descriptor_manifest(tmp_path, horizontal_override=26918)
    with pytest.raises(ConfigurationError, match=r"west\.tif.*stored CRS.*declared EPSG:26918"):
        load_source(entry, config(tmp_path, vertical_epsg=5703))


def test_descriptor_manifest_checksum_is_enforced(tmp_path):
    entry, directory = descriptor_manifest(tmp_path)
    with (directory / "east.tif").open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ConfigurationError, match=r"checksum differs.*east\.tif"):
        load_source(entry, config(tmp_path, vertical_epsg=5703))


def test_descriptor_requires_materialized_manifest(tmp_path):
    entry = SurfaceSource(name="survey", descriptor="two_tiles", vertical_epsg=5703)
    with pytest.raises(ConfigurationError, match="retrieval manifest is absent"):
        load_source(entry, config(tmp_path, vertical_epsg=5703))


def test_preflight_refuses_unfilled_descriptor_vertical_reference(tmp_path):
    entry = SurfaceSource(name="survey", descriptor="two_tiles")
    with pytest.raises(ConfigurationError, match="vertical_epsg must be filled"):
        check_availability(entry, config(tmp_path))


def test_every_file_is_vertically_reconciled_before_return(tmp_path, monkeypatch):
    from hhemt.surface import vertical

    entry, _ = descriptor_manifest(tmp_path)
    seen = []
    original = vertical.reconcile

    def spy(file, cfg):
        seen.append(file.path)
        return original(file, cfg)

    monkeypatch.setattr(vertical, "reconcile", spy)
    loaded = load_source(entry, config(tmp_path, vertical_epsg=5703))
    assert seen == [file.path for file in loaded.files]
