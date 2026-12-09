"""Storage dispositions are refused at preflight, before any solver starts."""

import geopandas as gpd
import numpy as np
import pytest
import rasterio
import xarray as xr
from rasterio.transform import from_origin
from shapely.geometry import box

from hhemt.config.analysis import analysis_config
from hhemt.config.system import system_config
from hhemt.surface.config import StorageDispositions
from hhemt.surface.storage import read_storage_dispositions
from hhemt.validation import preflight_validate, running_identity
from tests.fixtures.surface_stanza import surface_stanza

_STORAGE_FIELD = "system.surface_preparation.storage"
_NETWORK = """\
[OPTIONS]
FLOW_UNITS CMS
[JUNCTIONS]
J1 0 1 0 0 50
[DIVIDERS]
DV1 0 C1 OVERFLOW 1 0 0 50
"""
_STORAGE = """\
[STORAGE]
S1 0 2 0 FUNCTIONAL 20 0 0 0
S2 0 2 0 FUNCTIONAL 20 0 0 0
S3 0 2 0 FUNCTIONAL 20 0 0 0
S4 0 2 0 FUNCTIONAL 20 0 0 0
"""


def _layer(path, records):
    frame = gpd.GeoDataFrame(
        {"node": [name for name, _ in records], "level_m": [elevation for _, elevation in records]},
        geometry=[box(0, 0, 0.00001, 0.00001) for _ in records],
        crs=4326,
    )
    frame.to_file(path, index=False)
    return frame


@pytest.fixture
def configs(tmp_path):
    model = tmp_path / "model.inp"
    model.write_text(_NETWORK + _STORAGE)
    dem = tmp_path / "dem.tif"
    with rasterio.open(
        dem,
        "w",
        driver="GTiff",
        width=2,
        height=2,
        count=1,
        dtype="float32",
        crs="EPSG:3857",
        transform=from_origin(0, 2, 1, 1),
    ) as target:
        target.write(np.full((2, 2), 8, dtype="float32"), 1)
    watershed = tmp_path / "watershed.gpkg"
    gpd.GeoDataFrame(geometry=[box(0, 0, 2, 2)], crs=3857).to_file(watershed, index=False)
    system = system_config(
        system_directory=tmp_path / "system",
        watershed_gis_polygon=watershed,
        surface_preparation=surface_stanza(dem),
        SWMM_model=model,
        TRITONSWMM_git_URL="https://example.invalid/triton",
        toggle_use_swmm_for_hydrology=False,
        toggle_use_constant_mannings=True,
        constant_mannings=0.035,
        target_dem_resolution=1.0,
        crs={"horizontal_epsg": 3857, "vertical_epsg": 5703},
    )
    events = tmp_path / "events.csv"
    events.write_text("event_index\n0\n")
    weather = tmp_path / "weather.nc"
    time = np.array(["2000-01-01T00:00", "2000-01-01T00:01"], dtype="datetime64[ns]")
    xr.Dataset({"rain": (("event_index", "time"), [[0.0, 0.0]])}, coords={"event_index": [0], "time": time}).to_netcdf(
        weather
    )
    analysis = analysis_config.model_construct(
        analysis_id="storage",
        adapter_keys=["tritonswmm"],
        hhemt_sha=running_identity().sha,
        weather_event_indices=["event_index"],
        weather_timeseries=weather,
        weather_events_to_simulate=events,
        weather_time_series_timestep_dimension_name="time",
        weather_time_series_spatial_mean_rainfall_datavar="rain",
        rainfall_units="mm/hr",
        run_mode="serial",
        toggle_sensitivity_analysis=False,
        toggle_external_boundaries=False,
        toggle_consolidate_timeseries=False,
        timeseries_keep_triton_gridded=None,
        manhole_diameter=1.0,
        manhole_loss_coefficient=0.0,
        hydraulic_timestep_s=1.0,
        TRITON_reporting_timestep_s=60,
        open_boundaries=1,
        TRITON_courant_number=0.5,
        TRITON_hextra_m=0.001,
    )
    return system, analysis


def _storage(tmp_path, records, bypass):
    layer = tmp_path / "storage.gpkg"
    _layer(layer, records)
    return StorageDispositions(
        fill_layer=layer, node_attribute="node", fill_elevation_attribute="level_m", bypass=bypass
    )


@pytest.mark.parametrize(
    ("records", "bypass", "reason", "offenders"),
    [
        ([("s2", 12), ("s3", 13)], ["s4"], "no disposition", ["S1"]),
        ([("s1", 11), ("s2", 12)], ["S2", "s3", "s4"], "both matched and bypassed", ["S2"]),
        ([("s1", 11), ("S9", 19), ("S10", 20)], ["s2", "s3", "s4"], "no [STORAGE] node", ["S9", "S10"]),
        ([("s3", 13), ("S3", 23)], ["s1", "s2", "s4"], "more than one fill record", ["S3"]),
        ([("S1", None), ("S2", float("inf"))], ["s3", "s4"], "missing or non-finite fill elevation", ["S1", "S2"]),
        ([("s1", 11), ("j1", 19)], ["s2", "s3", "s4", "dv1"], "ponded area", ["J1", "DV1"]),
    ],
    ids=["undecided", "both", "unmatched", "duplicate", "elevation", "ponded"],
)
def test_preflight_refuses_one_issue_per_kind(configs, tmp_path, records, bypass, reason, offenders):
    system, analysis = configs
    system.surface_preparation.storage = _storage(tmp_path, records, bypass)
    result = preflight_validate(system, analysis)
    assert len(result.errors) == 1, str(result)
    issue = result.errors[0]
    assert issue.field.startswith(_STORAGE_FIELD)
    assert reason in issue.message
    assert all(name in issue.message for name in offenders)


def test_preflight_accepts_mixed_dispositions(configs, tmp_path):
    system, analysis = configs
    system.surface_preparation.storage = _storage(tmp_path, [("s1", 11), ("s3", 13)], ["s2", "s4"])
    result = preflight_validate(system, analysis)
    assert result.is_valid, str(result)


def test_preflight_requires_all_storage_nodes_even_without_stanza(configs):
    system, analysis = configs
    result = preflight_validate(system, analysis)
    assert len(result.errors) == 1, str(result)
    assert result.errors[0].field == _STORAGE_FIELD
    assert all(name in result.errors[0].message for name in ("S1", "S2", "S3", "S4"))


@pytest.mark.parametrize("gate", ["no-coupled-adapter", "no-storage-rows"])
def test_preflight_does_not_read_inapplicable_fill_layer(configs, tmp_path, gate):
    system, analysis = configs
    system.surface_preparation.storage = StorageDispositions(
        fill_layer=tmp_path / "absent.gpkg", node_attribute="node", fill_elevation_attribute="level_m"
    )
    if gate == "no-coupled-adapter":
        analysis.adapter_keys = ["triton", "swmm"]
    else:
        system.SWMM_model.write_text(_NETWORK + "[STORAGE]\n; no storage rows\n")
    result = preflight_validate(system, analysis)
    assert result.is_valid, str(result)


def test_reader_reprojects_polygons_and_preserves_declared_elevations(tmp_path):
    path = tmp_path / "storage.gpkg"
    frame = _layer(path, [("S1", 11.25)])
    config = StorageDispositions(
        fill_layer=path, node_attribute="node", fill_elevation_attribute="level_m", bypass=["s2"]
    )
    (record,), bypass = read_storage_dispositions(config, horizontal_epsg=3857)
    assert (record.node_name, record.fill_elevation_m, bypass) == ("S1", 11.25, ["s2"])
    assert record.polygon.bounds == pytest.approx(frame.to_crs(epsg=3857).geometry.iloc[0].bounds)
