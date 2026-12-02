"""Offline four-source retrieval contracts against recorded discovery metadata.

Catalog/coverage responses are recorded from public endpoints; transport raster
and ZIP bodies are explicitly synthetic native-header fixtures. They exercise
the same header readers, byte preservation and publication path as real files,
without downloading multi-gigabyte national/state/volume products in unit tests.
"""

import hashlib
import io
import json
from dataclasses import replace
from datetime import date
from pathlib import Path
from urllib.parse import parse_qs, urlsplit
from zipfile import ZipFile

import numpy as np
import pytest
from rasterio.io import MemoryFile
from rasterio.transform import from_origin

from hhemt.retrieval import descriptors
from hhemt.retrieval.fetcher import fetch
from hhemt.retrieval.registry import get_descriptor

BBOX = (-76.31, 36.84, -76.29, 36.86)
RESPONSES = Path(__file__).parent / "fixtures" / "retrieval_responses"
GEOJSON = b'{"type":"FeatureCollection","features":[]}'


def native_raster_bytes(crs=3857):
    """A synthetic raster with the native CRS under test."""
    with MemoryFile() as memory:
        with memory.open(
            driver="GTiff",
            height=2,
            width=2,
            count=1,
            dtype="uint8",
            crs=crs,
            transform=from_origin(-8495000, 4415300, 30, 30),
        ) as raster:
            raster.write(np.full((1, 2, 2), 22, dtype="uint8"))
        return memory.read()


@pytest.fixture
def raster_bytes():
    return native_raster_bytes()


def native_netcdf_bytes():
    """An actual NetCDF container, not a TIFF disguised with an .nc suffix."""
    import xarray as xr

    volume = xr.Dataset(
        {"z": (("lat", "lon"), np.ones((4, 5), "float32"))},
        coords={"lat": np.linspace(36, 37, 4), "lon": np.linspace(-76, -75, 5)},
    )
    volume.lat.attrs.update(units="degrees_north", standard_name="latitude")
    volume.lon.attrs.update(units="degrees_east", standard_name="longitude")
    return volume.to_netcdf()


def archive_bytes(member="Virginia.geojson"):
    buffer = io.BytesIO()
    with ZipFile(buffer, "w") as archive:
        archive.writestr(member, GEOJSON)
    return buffer.getvalue()


@pytest.mark.parametrize("key", ["us_3dep_1m", "noaa_crm", "nlcd", "ms_building_footprints"])
def test_license_declaration(key):
    descriptor = get_descriptor(key)
    assert descriptor.license_applied
    assert descriptor.license_statements
    if descriptor.layer in ("land_cover", "footprints"):
        assert descriptor.vertical_epsg is None
    for statement in descriptor.license_statements:
        assert statement["text"] and statement["url"].startswith("https://")
        date.fromisoformat(statement["read_date"])
    if key == "ms_building_footprints":
        assert descriptor.license_applied == "ODbL-1.0"


def test_nlcd_native_metadata_matches_recorded_service():
    record = json.loads((RESPONSES / "nlcd_coverage.json").read_text())
    descriptor = get_descriptor("nlcd")
    assert record["requestResponseCRSs"] == f"EPSG:{descriptor.horizontal_epsg}"
    assert float(record["offsetVector"][0].split()[0]) == descriptor.native_cell_size
    assert record["defaultInterpolation"] == "nearest neighbor"


def test_nlcd_fetches_box_and_publishes_manifest(tmp_path, monkeypatch, raster_bytes):
    requests = []

    def open_response(url, timeout):
        requests.append(parse_qs(urlsplit(url).query))
        return io.BytesIO(raster_bytes)

    monkeypatch.setattr(descriptors.request, "urlopen", open_response)
    paths = fetch(get_descriptor("nlcd"), BBOX, tmp_path)
    assert [path.name for path in paths] == ["nlcd_2021.tif"]
    assert paths[0].read_bytes() == raster_bytes
    query = requests[0]
    assert query["coverage"] == ["mrlc_display:NLCD_2021_Land_Cover_L48"]
    assert query["response_crs"] == ["EPSG:3857"]
    assert query["resx"] == query["resy"] == ["30"]
    west, south, east, north = map(float, query["bbox"][0].split(","))
    assert west < east and south < north and west < -8_000_000
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest["files"]["nlcd_2021.tif"] == {
        "sha256": hashlib.sha256(raster_bytes).hexdigest(),
        "horizontal_epsg": 3857,
        "horizontal_epsg_origin": "read",
    }


def test_nlcd_service_exception_is_not_published(tmp_path, monkeypatch):
    monkeypatch.setattr(
        descriptors.request,
        "urlopen",
        lambda *args, **kwargs: io.BytesIO(b"<ServiceExceptionReport/>"),
    )
    with pytest.raises(ValueError, match="non-TIFF"):
        fetch(get_descriptor("nlcd"), BBOX, tmp_path)
    assert not (tmp_path / "manifest.json").exists()


def test_microsoft_replays_recorded_norfolk_discovery(tmp_path, monkeypatch):
    record = json.loads((RESPONSES / "census_norfolk.json").read_text())
    requests = []

    def open_response(url, timeout):
        requests.append(url)
        if urlsplit(url).path.endswith("/query"):
            assert parse_qs(urlsplit(url).query) == parse_qs(urlsplit(record["url"]).query)
            return io.BytesIO(json.dumps(record["response"]).encode())
        assert url.endswith("/Virginia.geojson.zip")
        return io.BytesIO(archive_bytes())

    monkeypatch.setattr(descriptors.request, "urlopen", open_response)
    files = fetch(get_descriptor("ms_building_footprints"), BBOX, tmp_path)
    assert len(requests) == 2
    assert [path.name for path in files] == ["Virginia.geojson"]
    assert files[0].read_bytes() == GEOJSON
    assert not list(tmp_path.glob("*.zip"))
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest["license_applied"] == "ODbL-1.0"


@pytest.mark.parametrize("response", [{"error": {"message": "unavailable"}}, {"features": []}])
def test_microsoft_refuses_missing_discovery(tmp_path, monkeypatch, response):
    monkeypatch.setattr(
        descriptors.request,
        "urlopen",
        lambda *args, **kwargs: io.BytesIO(json.dumps(response).encode()),
    )
    with pytest.raises(ValueError):
        fetch(get_descriptor("ms_building_footprints"), BBOX, tmp_path)
    assert not (tmp_path / "manifest.json").exists()


def test_microsoft_extracts_to_owned_filename_not_archive_path(tmp_path, monkeypatch):
    def open_response(url, timeout):
        if urlsplit(url).path.endswith("/query"):
            return io.BytesIO(b'{"features":[{"attributes":{"NAME":"Virginia"}}]}')
        return io.BytesIO(archive_bytes("../../escape.geojson"))

    monkeypatch.setattr(descriptors.request, "urlopen", open_response)
    files = fetch(get_descriptor("ms_building_footprints"), BBOX, tmp_path)
    assert files == [tmp_path / "Virginia.geojson"]
    assert not (tmp_path.parent / "escape.geojson").exists()


@pytest.mark.parametrize("crs", [26918, None])
def test_3dep_replays_norfolk_discovery_and_reads_header(tmp_path, monkeypatch, crs):
    record = json.loads((RESPONSES / "tnm_norfolk.json").read_text())
    payload = native_raster_bytes(crs)
    requested = []

    def open_response(url, timeout):
        requested.append(url)
        if urlsplit(url).path.endswith("/products"):
            query = parse_qs(urlsplit(url).query)
            assert query["bbox"] == [",".join(map(str, BBOX))]
            return io.BytesIO(json.dumps(record["response"]).encode())
        assert "/VA_HamptonRoads_B23/" in url
        return io.BytesIO(payload)

    monkeypatch.setattr(descriptors.request, "urlopen", open_response)
    descriptor = get_descriptor("us_3dep_1m")
    assert descriptor.horizontal_epsg == "per_file"
    assert descriptor.vertical_epsg == 5703
    if crs is None:
        with pytest.raises(ValueError, match="no CRS") as error:
            fetch(descriptor, BBOX, tmp_path, {"project": "VA_HamptonRoads_B23"})
        assert "USGS_1M_18_x38y408_VA_HamptonRoads_B23.tif" in str(error.value)
        assert not (tmp_path / "manifest.json").exists()
    else:
        paths = fetch(descriptor, BBOX, tmp_path, {"project": "VA_HamptonRoads_B23"})
        assert len(paths) == 2
        manifest = json.loads((tmp_path / "manifest.json").read_text())
        for path in paths:
            assert path.read_bytes() == payload
            assert manifest["files"][path.name] == {
                "sha256": hashlib.sha256(payload).hexdigest(),
                "horizontal_epsg": crs,
                "horizontal_epsg_origin": "read",
            }
    assert len(requested) == 3


def test_3dep_discovery_refuses_projects_across_pages_before_download(tmp_path, monkeypatch):
    recorded = json.loads((RESPONSES / "tnm_norfolk.json").read_text())["response"]
    offsets = []

    def open_response(url, timeout):
        assert urlsplit(url).path.endswith("/products")
        offset = int(parse_qs(urlsplit(url).query)["offset"][0])
        offsets.append(offset)
        page = {"total": recorded["total"], "items": recorded["items"][offset : offset + 2]}
        return io.BytesIO(json.dumps(page).encode())

    monkeypatch.setattr(descriptors.request, "urlopen", open_response)
    with pytest.raises(ValueError, match="multiple LiDAR projects"):
        fetch(get_descriptor("us_3dep_1m"), BBOX, tmp_path)
    assert offsets == [0, 2]
    assert not (tmp_path / "manifest.json").exists()


def test_noaa_all_page_products_have_sourced_variants():
    recorded = json.loads((RESPONSES / "noaa_products.json").read_text())
    variants = get_descriptor("noaa_crm").variants
    assert set(variants) == set(recorded["products"])
    for name, (year, horizontal, vertical) in recorded["products"].items():
        assert variants[name]["horizontal_epsg"] == {"WGS84": 4326, "NAD83": 4269}[horizontal]
        assert (
            variants[name]["vertical_epsg"]
            == {
                "EGM 2008": 3855,
                "Mean Sea Level": 5714,
                "Sea Level": 5714,
            }[vertical]
        )
        assert variants[name]["data_year"] == f"{year}/{year}"
        assert variants[name]["url"].startswith("https://www.ngdc.noaa.gov/thredds/fileServer/crm/")


@pytest.mark.parametrize("options", [{}, {"variant": "not-a-product"}])
def test_noaa_refuses_unselected_or_unknown_variant_without_io(tmp_path, monkeypatch, options):
    def forbidden(*args, **kwargs):
        pytest.fail("unselected NOAA product reached the network")

    monkeypatch.setattr(descriptors.request, "urlopen", forbidden)
    descriptor = get_descriptor("noaa_crm")
    with pytest.raises(ValueError, match="available variants") as error:
        fetch(descriptor, BBOX, tmp_path / "cache", options)
    for name in descriptor.variants:
        assert name in str(error.value)
    assert not (tmp_path / "cache").exists()


def test_noaa_replays_volume_coverage_and_preserves_file(tmp_path, monkeypatch):
    capabilities = (RESPONSES / "noaa_vol2_capabilities.xml").read_bytes()
    payload = native_netcdf_bytes()
    requested = []

    def open_response(url, timeout):
        requested.append(url)
        if "/wcs/" in url:
            assert "GetCapabilities" in url
            return io.BytesIO(capabilities)
        assert url.endswith("/fileServer/crm/cudem/crm_vol2_2023.nc")
        return io.BytesIO(payload)

    monkeypatch.setattr(descriptors.request, "urlopen", open_response)
    paths = fetch(get_descriptor("noaa_crm"), BBOX, tmp_path, {"variant": "vol2_2023"})
    assert len(requested) == 2
    assert paths[0].read_bytes() == payload
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest["vertical_epsg"] == 3855
    assert manifest["data_year"] == "2023/2023"
    assert manifest["variant"] == "vol2_2023"
    assert manifest["files"][paths[0].name]["horizontal_epsg"] == 4326
    assert manifest["files"][paths[0].name]["horizontal_epsg_origin"] == "read"


def test_noaa_refuses_box_outside_selected_product(tmp_path, monkeypatch):
    capabilities = (RESPONSES / "noaa_vol2_capabilities.xml").read_bytes()

    def open_response(url, timeout):
        assert "/wcs/" in url
        return io.BytesIO(capabilities)

    monkeypatch.setattr(descriptors.request, "urlopen", open_response)
    with pytest.raises(ValueError, match="outside coverage of NOAA variant"):
        fetch(get_descriptor("noaa_crm"), (-125, 35, -124, 36), tmp_path, {"variant": "vol2_2023"})
    assert not (tmp_path / "manifest.json").exists()


def test_microsoft_manifest_uses_vector_reader(tmp_path, monkeypatch):
    import pyogrio

    original = pyogrio.read_info
    read_paths = []

    def observe(path):
        read_paths.append(path)
        return original(path)

    def open_response(url, timeout):
        if urlsplit(url).path.endswith("/query"):
            return io.BytesIO(b'{"features":[{"attributes":{"NAME":"Virginia"}}]}')
        return io.BytesIO(archive_bytes())

    monkeypatch.setattr(pyogrio, "read_info", observe)
    monkeypatch.setattr(descriptors.request, "urlopen", open_response)
    fetch(get_descriptor("ms_building_footprints"), BBOX, tmp_path)
    assert [path.name for path in read_paths] == ["Virginia.geojson"]
    entry = json.loads((tmp_path / "manifest.json").read_text())["files"]["Virginia.geojson"]
    assert entry["horizontal_epsg"] == 4326
    assert entry["horizontal_epsg_origin"] == "read"


def test_unreadable_footprint_file_is_refused_by_name(tmp_path):
    def download(bbox, destination, options):
        path = destination / "unreadable.geojson"
        path.write_bytes(b"not GeoJSON")
        return [path]

    descriptor = replace(get_descriptor("ms_building_footprints"), fetch=download)
    with pytest.raises(ValueError, match="unreadable.geojson"):
        fetch(descriptor, BBOX, tmp_path)
    assert not (tmp_path / "manifest.json").exists()


# Preserve the reviewer's regression verbatim, including its local import order.
# isort: off
def test_noaa_crm_publishes_a_real_netcdf_volume(tmp_path):
    import numpy as np
    import xarray as xr
    from dataclasses import replace
    from hhemt.retrieval import registry
    from hhemt.retrieval.fetcher import fetch

    def download(bbox, destination, options):
        lat = np.linspace(36, 37, 4)
        lon = np.linspace(-76, -75, 5)
        volume = xr.Dataset({"z": (("lat", "lon"), np.ones((4, 5), "float32"))}, coords={"lat": lat, "lon": lon})
        volume.lat.attrs.update(units="degrees_north", standard_name="latitude")
        volume.lon.attrs.update(units="degrees_east", standard_name="longitude")
        path = destination / "crm.nc"
        volume.to_netcdf(path)
        return [path]

    descriptor = replace(registry.get_descriptor("noaa_crm"), fetch=download)
    fetch(descriptor, (-75.9, 36.1, -75.8, 36.2), tmp_path, {"variant": "vol1_2023"})
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest["files"]["crm.nc"]["horizontal_epsg"] == 4326


# isort: on


@pytest.mark.parametrize("epsg", [4326, 4269])
def test_noaa_explicit_cf_header_precedes_geographic_default(tmp_path, epsg):
    import xarray as xr
    from pyproj import CRS

    payload = native_netcdf_bytes()

    def download(bbox, destination, options):
        with xr.open_dataset(io.BytesIO(payload)) as source:
            volume = source.load()
        volume["crs"] = xr.DataArray(0, attrs=CRS.from_epsg(epsg).to_cf())
        volume.z.attrs["grid_mapping"] = "crs"
        path = destination / "native.nc"
        volume.to_netcdf(path)
        return [path]

    variant = "vol1_2023" if epsg == 4326 else "vol1_1998"
    descriptor = replace(get_descriptor("noaa_crm"), fetch=download)
    paths = fetch(descriptor, BBOX, tmp_path, {"variant": variant})
    entry = json.loads((tmp_path / "manifest.json").read_text())["files"][paths[0].name]
    assert entry["horizontal_epsg"] == epsg
    assert entry["horizontal_epsg_origin"] == "read"
    assert entry["sha256"] == hashlib.sha256(paths[0].read_bytes()).hexdigest()


@pytest.mark.parametrize("kind", ["unreadable", "no-crs", "no-epsg", "missing-mapping", "conflicting", "mismatch"])
def test_noaa_netcdf_header_refusals_keep_filename(tmp_path, kind):
    import xarray as xr
    from pyproj import CRS

    def download(bbox, destination, options):
        path = destination / "rejected.nc"
        if kind == "unreadable":
            path.write_bytes(b"not NetCDF")
            return [path]
        volume = xr.Dataset(
            {"z": (("y", "x"), np.ones((2, 2), "float32"))},
            coords={"x": [0, 1], "y": [0, 1]},
        )
        if kind == "missing-mapping":
            volume.z.attrs["grid_mapping"] = "absent"
        elif kind in ("no-epsg", "conflicting", "mismatch"):
            crs = (
                CRS.from_proj4("+proj=aeqd +lat_0=36.5 +lon_0=-76.5 +datum=WGS84 +units=m")
                if kind == "no-epsg"
                else CRS.from_epsg(4269)
            )
            volume["crs"] = xr.DataArray(0, attrs=crs.to_cf())
            volume.z.attrs["grid_mapping"] = "crs"
            if kind == "conflicting":
                volume.attrs["spatial_ref"] = CRS.from_epsg(4326).to_wkt()
        volume.to_netcdf(path)
        return [path]

    descriptor = replace(get_descriptor("noaa_crm"), fetch=download)
    with pytest.raises(ValueError, match="rejected.nc"):
        fetch(descriptor, BBOX, tmp_path, {"variant": "vol1_2023"})
    assert not (tmp_path / "manifest.json").exists()
    assert not (tmp_path / "rejected.nc").exists()
