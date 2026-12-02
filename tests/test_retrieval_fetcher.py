"""Offline retrieval contract tests: refusals precede IO, publication is atomic."""

import hashlib
import json
from dataclasses import FrozenInstanceError, replace
from pathlib import Path

import numpy as np
import pytest
from rasterio.io import MemoryFile
from rasterio.transform import from_origin

from hhemt.retrieval import registry
from hhemt.retrieval.base import SourceDescriptor, select_project_records
from hhemt.retrieval.fetcher import fetch

BBOX = (-77.0, 36.0, -76.0, 37.0)
COVERAGE = "POLYGON ((-80 30, -70 30, -70 40, -80 40, -80 30))"
STATEMENT = {"text": "Public domain", "url": "https://example.org/terms", "read_date": "2026-12-01"}


def raster_bytes(crs=4326):
    with MemoryFile() as memory:
        with memory.open(
            driver="GTiff",
            height=1,
            width=1,
            count=1,
            dtype="uint8",
            crs=crs,
            transform=from_origin(-77, 37, 1, 1),
        ) as raster:
            raster.write(np.ones((1, 1, 1), dtype="uint8"))
        return memory.read()


@pytest.fixture
def descriptor():
    def download(bbox, destination, options):
        assert bbox == BBOX
        path = destination / "tile.tif"
        path.write_bytes(raster_bytes())
        return [path]

    return SourceDescriptor(
        key="example",
        label="Example source",
        layer="elevation",
        coverage=COVERAGE,
        horizontal_epsg=4326,
        vertical_epsg=5703,
        native_cell_size=1.0,
        data_year="2020/2021",
        license_statements=(STATEMENT,),
        license_applied="public-domain",
        license_reason=None,
        fetch=download,
    )


def test_descriptor_is_frozen(descriptor):
    with pytest.raises(FrozenInstanceError):
        descriptor.key = "changed"


@pytest.mark.parametrize(
    "changes, bbox, message",
    [
        ({}, (-90, 36, -89, 37), "outside coverage"),
        ({"license_statements": ()}, BBOX, "license statements"),
        ({"license_applied": ""}, BBOX, "license_applied"),
        ({"license_statements": ({**STATEMENT, "url": ""},)}, BBOX, "incomplete license"),
        (
            {"license_statements": (STATEMENT, {**STATEMENT, "text": "Different terms"})},
            BBOX,
            "license_reason",
        ),
        ({}, (-76, 36, -77, 37), "non-empty EPSG:4326"),
        ({}, (-77, 36, float("nan"), 37), "finite"),
    ],
)
def test_refusals_precede_download_and_cache_creation(descriptor, tmp_path, changes, bbox, message):
    def forbidden(*args):
        pytest.fail("refused request reached download")

    descriptor = replace(descriptor, fetch=forbidden, **changes)
    cache = tmp_path / "cache"
    with pytest.raises(ValueError, match=message):
        fetch(descriptor, bbox, cache)
    assert not cache.exists()


def test_boundary_box_is_contained(descriptor, tmp_path):
    descriptor = replace(descriptor, coverage="POLYGON ((-77 36, -76 36, -76 37, -77 37, -77 36))")
    assert fetch(descriptor, BBOX, tmp_path) == [tmp_path / "tile.tif"]


def test_part_names_and_manifest_checksums(descriptor, tmp_path, monkeypatch):
    published = []
    original = Path.replace

    def observe(path, destination):
        assert path.name.endswith(".part")
        if Path(destination).name == "manifest.json":
            assert (tmp_path / "tile.tif").is_file()
        published.append((path.name, Path(destination).name))
        return original(path, destination)

    monkeypatch.setattr(Path, "replace", observe)
    paths = fetch(descriptor, BBOX, tmp_path)
    assert published == [("tile.tif.part", "tile.tif"), ("manifest.json.part", "manifest.json")]
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest["descriptor_key"] == descriptor.key
    assert manifest["license_statements"] == [STATEMENT]
    assert manifest["license_applied"] == "public-domain"
    assert manifest["files"] == {
        path.name: {
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "horizontal_epsg": 4326,
            "horizontal_epsg_origin": "read",
        }
        for path in paths
    }
    assert not list(tmp_path.glob("*.part"))


def test_download_failure_leaves_no_published_files(descriptor, tmp_path):
    def interrupted(bbox, destination, options):
        (destination / "tile.tif").write_bytes(b"incomplete")
        raise OSError("connection interrupted")

    with pytest.raises(OSError, match="interrupted"):
        fetch(replace(descriptor, fetch=interrupted), BBOX, tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_publish_failure_has_no_manifest(descriptor, tmp_path, monkeypatch):
    def interrupted(path, destination):
        raise OSError("rename failed")

    monkeypatch.setattr(Path, "replace", interrupted)
    with pytest.raises(OSError, match="rename failed"):
        fetch(descriptor, BBOX, tmp_path)
    assert not (tmp_path / "tile.tif").exists()
    assert not (tmp_path / "manifest.json").exists()
    assert (tmp_path / "tile.tif.part").is_file()


def test_3dep_multi_project_refused_before_download(descriptor, tmp_path):
    def forbidden(*args):
        pytest.fail("ambiguous projects reached download")

    descriptor = replace(descriptor, key="us_3dep_1m", fetch=forbidden)
    with pytest.raises(ValueError, match="multiple LiDAR projects"):
        fetch(descriptor, BBOX, tmp_path, {"tile_records": [{"project": "A"}, {"project": "B"}]})
    assert not (tmp_path / "manifest.json").exists()


def test_3dep_project_selection_is_forwarded(descriptor, tmp_path):
    records = [{"project": "A", "id": 1}, {"project": "B", "id": 2}]
    original = descriptor.fetch

    def download(bbox, destination, options):
        assert options == {"project": "B", "tile_records": [records[1]]}
        return original(bbox, destination, options)

    options = {"project": "B", "tile_records": records}
    fetch(replace(descriptor, key="us_3dep_1m", fetch=download), BBOX, tmp_path, options)
    assert options["tile_records"] == records


def test_discovered_3dep_records_obey_same_selection():
    records = [{"project": "A"}, {"project": "B"}]
    with pytest.raises(ValueError, match="multiple LiDAR projects"):
        select_project_records(records, {})
    assert select_project_records(records, {"project": "A"}) == [records[0]]
    assert select_project_records([records[0]], {}) == [records[0]]
    with pytest.raises(ValueError, match="absent"):
        select_project_records(records, {"project": "missing"})


@pytest.mark.parametrize("kind", ["outside", "duplicate", "reserved", "empty"])
def test_invalid_download_results_are_not_published(descriptor, tmp_path, kind):
    outside = tmp_path / "external.tif"
    outside.write_bytes(b"outside")

    def download(bbox, destination, options):
        path = destination / ("manifest.json" if kind == "reserved" else "tile.tif")
        path.write_bytes(raster_bytes())
        return {"outside": [outside], "duplicate": [path, path], "reserved": [path], "empty": []}[kind]

    cache = tmp_path / "cache"
    with pytest.raises(ValueError):
        fetch(replace(descriptor, fetch=download), BBOX, cache)
    assert not (cache / "manifest.json").exists()
    assert not (cache / "tile.tif").exists()


def test_nested_files_keep_relative_manifest_paths(descriptor, tmp_path):
    def download(bbox, destination, options):
        path = destination / "tiles" / "tile.tif"
        path.parent.mkdir()
        path.write_bytes(raster_bytes())
        return [path]

    paths = fetch(replace(descriptor, fetch=download), BBOX, tmp_path)
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert paths == [tmp_path / "tiles" / "tile.tif"]
    assert manifest["files"] == {
        "tiles/tile.tif": {
            "sha256": hashlib.sha256(raster_bytes()).hexdigest(),
            "horizontal_epsg": 4326,
            "horizontal_epsg_origin": "read",
        }
    }


def test_registry_imports_only_requested_module(descriptor, monkeypatch):
    monkeypatch.setattr(registry, "DESCRIPTOR_MODULES", {"example": "example.module"})
    monkeypatch.setattr(registry, "_DESCRIPTORS", {})
    imports = []

    def import_module(name):
        imports.append(name)
        registry.register(descriptor)

    monkeypatch.setattr(registry.importlib, "import_module", import_module)
    assert registry.get_descriptor("example") is descriptor
    assert registry.get_descriptor("example") is descriptor
    assert imports == ["example.module"]
    with pytest.raises(ValueError, match="already registered"):
        registry.register(descriptor)
    with pytest.raises(ValueError, match="unknown source"):
        registry.get_descriptor("missing")


def test_registry_refuses_module_that_did_not_register(monkeypatch):
    monkeypatch.setattr(registry, "DESCRIPTOR_MODULES", {"example": "empty.module"})
    monkeypatch.setattr(registry, "_DESCRIPTORS", {})
    monkeypatch.setattr(registry.importlib, "import_module", lambda name: None)
    with pytest.raises(ValueError, match="did not register"):
        registry.get_descriptor("example")


def test_per_file_projection_preserves_native_bytes(descriptor, tmp_path):
    native = {26918: raster_bytes(26918), 26910: raster_bytes(26910)}

    def download(bbox, destination, options):
        files = []
        for epsg, payload in native.items():
            path = destination / f"{epsg}.tif"
            path.write_bytes(payload)
            files.append(path)
        return files

    paths = fetch(replace(descriptor, horizontal_epsg="per_file", fetch=download), BBOX, tmp_path)
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    for path in paths:
        epsg = int(path.stem)
        assert path.read_bytes() == native[epsg]
        assert manifest["files"][path.name] == {
            "sha256": hashlib.sha256(native[epsg]).hexdigest(),
            "horizontal_epsg": epsg,
            "horizontal_epsg_origin": "read",
        }


@pytest.mark.parametrize(
    "payload, declaration, message",
    [
        (raster_bytes(None), "per_file", "no CRS"),
        (b"not a raster", "per_file", "cannot read native CRS"),
        (raster_bytes(26918), 4326, "expected EPSG:4326"),
    ],
)
def test_header_refusals_name_file(descriptor, tmp_path, payload, declaration, message):
    def download(bbox, destination, options):
        path = destination / "native.tif"
        path.write_bytes(payload)
        return [path]

    with pytest.raises(ValueError, match=message) as error:
        fetch(replace(descriptor, horizontal_epsg=declaration, fetch=download), BBOX, tmp_path)
    assert "native.tif" in str(error.value)
    assert not (tmp_path / "manifest.json").exists()


@pytest.mark.parametrize("name", [None, "missing"])
def test_variants_require_explicit_known_name(descriptor, tmp_path, name):
    variants = {
        "a": {"horizontal_epsg": 4326, "vertical_epsg": 3855, "data_year": "2023/2023", "url": "https://example.org/a"}
    }

    def forbidden(*args):
        pytest.fail("unselected variant reached download")

    with pytest.raises(ValueError, match="available variants: a"):
        fetch(replace(descriptor, variants=variants, fetch=forbidden), BBOX, tmp_path, {"variant": name})
    assert not tmp_path.joinpath("manifest.json").exists()


def test_selected_variant_metadata_replaces_descriptor(descriptor, tmp_path):
    variants = {
        "a": {"horizontal_epsg": 4326, "vertical_epsg": 3855, "data_year": "2023/2023", "url": "https://example.org/a"}
    }
    fetch(replace(descriptor, horizontal_epsg=4269, variants=variants), BBOX, tmp_path, {"variant": "a"})
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest["horizontal_epsg"] == 4326
    assert manifest["vertical_epsg"] == 3855
    assert manifest["data_year"] == "2023/2023"
    assert manifest["variant"] == "a"
