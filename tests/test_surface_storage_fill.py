"""AC-C2-1: storage fill acts on one product and routes the actual terrain to each adapter."""

from collections import Counter
from functools import partial
from types import SimpleNamespace

import geopandas as gpd
import numpy as np
import pytest
import yaml
from rasterio.transform import from_origin
from shapely.geometry import box

from hhemt.adapters import _triton_family, registry
from hhemt.analysis import TRITONSWMM_analysis
from hhemt.config.system import system_config
from hhemt.surface.aggregate import read_product
from hhemt.surface.config import InputReference, RaiseByHeight, StorageDispositions
from hhemt.surface.locator import SurfaceProducts
from hhemt.surface.runner import checksum, prepare_surface_from
from hhemt.system import TRITONSWMM_system
from tests.fixtures.surface_stanza import surface_stanza
from tests.test_surface_runner import write_raster

_YEAR = "2020/2020"


def _dated(stanza):
    """The stanza with the data year its source stands for, which the data-year check requires."""
    stanza["sources"][0]["data_year"] = _YEAR
    return stanza


@pytest.fixture
def terrain(tmp_path):
    data = np.arange(25, dtype=float).reshape(5, 5)
    data[0, :2] = [8, 11]
    dem = tmp_path / "dem.tif"
    write_raster(dem, data, from_origin(0, 5, 1, 1))
    layer = tmp_path / "storage.gpkg"
    gpd.GeoDataFrame({"node": ["pond"], "level_m": [10.0]}, geometry=[box(0, 4, 2, 5)], crs=3857).to_file(layer)
    model = tmp_path / "model.inp"
    model.write_text("[OPTIONS]\nFLOW_UNITS CMS\n[STORAGE]\nPond 6 7 0 FUNCTIONAL 20 0 0 0\n")
    watershed = tmp_path / "watershed.gpkg"
    gpd.GeoDataFrame(geometry=[box(0, 0, 5, 5)], crs=3857).to_file(watershed)
    cfg = system_config(
        system_directory=tmp_path / "system",
        watershed_gis_polygon=watershed,
        surface_preparation=_dated(surface_stanza(dem)),
        SWMM_model=model,
        TRITONSWMM_software_directory=tmp_path,
        TRITONSWMM_git_URL="https://example.invalid/triton",
        toggle_use_swmm_for_hydrology=False,
        toggle_use_constant_mannings=True,
        constant_mannings=0.035,
        target_dem_resolution=1.0,
        crs={"horizontal_epsg": 3857, "vertical_epsg": 5703},
    )
    storage = StorageDispositions(fill_layer=layer, node_attribute="node", fill_elevation_attribute="level_m")
    return cfg, storage, data


def _system(tmp_path, cfg, keys):
    config_path = tmp_path / "system.yaml"
    config_path.write_text(yaml.safe_dump(cfg.model_dump(mode="json")))
    system = TRITONSWMM_system(config_path, skip_log_update=True, skip_layout_state=True)
    system.enabled_adapter_keys = keys
    return system


def _prepare(cfg, *, overwrite=False):
    return prepare_surface_from(cfg.surface_preparation, cfg, SurfaceProducts.for_system(cfg), overwrite=overwrite)


def _filled(values):
    filled = values.copy()
    filled[0, :2] = np.maximum(filled[0, :2], 10)
    return filled


def test_storage_fill_rebuilds_the_old_cache_without_changing_unfilled_terrain(terrain, tmp_path):
    cfg, storage, data = terrain
    products = SurfaceProducts.for_system(cfg)
    assert "storage_fill" not in [stage.stage for stage in _prepare(cfg).stages]
    original_dem = products.dem.read_bytes()
    assert not products.dem_storage_filled.exists()
    assert products.dem_for(registry.descriptor("tritonswmm")) == products.dem

    cfg.surface_preparation.storage = storage
    record = _prepare(cfg)
    assert products.dem.read_bytes() == original_dem
    np.testing.assert_array_equal(read_product(products.dem_storage_filled).values, _filled(data))
    stages = [stage.stage for stage in record.stages]
    assert stages.count("storage_fill") == 1
    assert stages.index("storage_fill") > stages.index("aggregate")
    operations = record.stages[stages.index("storage_fill")].operations
    assert [op.params for op in operations] == [
        {"node": "Pond", "fill_elevation_m": 10.0, "top_of_storage_elevation": 13.0}
    ]
    assert products.dem_for(registry.descriptor("tritonswmm")) == products.dem_storage_filled
    assert products.dem_for(registry.descriptor("triton")) == products.dem

    system = _system(tmp_path, cfg, ("tritonswmm",))
    system.process_system_level_inputs()
    unfilled = _triton_family.triton_dem_path(system, key="triton")
    filled = _triton_family.triton_dem_path(system, key="tritonswmm")
    assert unfilled == cfg.system_directory / "elevation_1.00m.dem"
    assert filled == cfg.system_directory / "elevation_1.00m_storage_filled.dem"
    np.testing.assert_array_equal(np.loadtxt(unfilled, skiprows=6), data)
    np.testing.assert_array_equal(np.loadtxt(filled, skiprows=6), _filled(data))


@pytest.mark.parametrize("keys", [("triton", "tritonswmm"), ("tritonswmm", "triton")])
def test_mixed_setup_refreshes_both_stale_ascii_dems_once_per_product(terrain, tmp_path, monkeypatch, keys):
    cfg, storage, data = terrain
    cfg.surface_preparation.storage = storage
    system = _system(tmp_path, cfg, keys)
    system.process_system_level_inputs()
    paths = system.sys_paths
    np.testing.assert_array_equal(np.loadtxt(paths.dem_processed, skiprows=6), data)
    np.testing.assert_array_equal(np.loadtxt(paths.dem_storage_filled_processed, skiprows=6), _filled(data))

    # Rebuild only the GeoTIFFs. Both old ASCII files are intact but came from different terrain.
    updated = data - 2
    write_raster(cfg.surface_preparation.sources[0].path, updated, from_origin(0, 5, 1, 1))
    _prepare(system.cfg_system, overwrite=True)
    writes = Counter()
    original = _triton_family.write_triton_grid

    def count_writes(raster, path, **kwargs):
        writes[path] += 1
        original(raster, path, **kwargs)

    monkeypatch.setattr(_triton_family, "write_triton_grid", count_writes)
    system.process_system_level_inputs()
    products = SurfaceProducts.for_system(system.cfg_system)
    for ascii_dem, source, expected in (
        (paths.dem_processed, products.dem, updated),
        (paths.dem_storage_filled_processed, products.dem_storage_filled, _filled(updated)),
    ):
        np.testing.assert_array_equal(np.loadtxt(ascii_dem, skiprows=6), expected)
        assert ascii_dem.with_suffix(".dem.source.sha256").read_text().strip() == checksum(source)
    assert writes == {paths.dem_processed: 1, paths.dem_storage_filled_processed: 1}

    writes.clear()
    system.process_system_level_inputs()
    assert not writes
    system.process_system_level_inputs(overwrite_outputs_if_already_created=True)
    assert writes == {paths.dem_processed: 1, paths.dem_storage_filled_processed: 1}


def test_footprint_treatment_starts_with_each_adapters_own_terrain(terrain, tmp_path):
    cfg, storage, data = terrain
    cfg.surface_preparation.storage = storage
    cfg.surface_preparation.footprints = InputReference(path=storage.fill_layer, data_year="2020")
    system = _system(tmp_path, cfg, ("triton", "tritonswmm"))
    analysis = SimpleNamespace(
        cfg_analysis=SimpleNamespace(
            footprint_treatment=RaiseByHeight(kind="raise_by_height", area_fraction_threshold=0.5, height_m=2)
        ),
        analysis_paths=SimpleNamespace(analysis_dir=tmp_path / "analysis"),
    )
    # The stand-in analysis binds the real surface record copy, as the setup does for a real analysis.
    analysis.bind_surface_record = partial(TRITONSWMM_analysis.bind_surface_record, analysis)
    system._analysis = analysis
    system.process_system_level_inputs()
    for key, expected in (("triton", data.copy()), ("tritonswmm", _filled(data))):
        expected[0, :2] += 2
        dem = _triton_family.triton_dem_path(system, analysis, key)
        np.testing.assert_array_equal(np.loadtxt(dem, skiprows=6), expected)


def test_scenario_cfg_converts_water_surface_against_each_adapters_dem(terrain, tmp_path, monkeypatch):
    from pathlib import Path

    from tests.test_scenario_boundary_guards import _scenario_for_coupled_cfg

    cfg, storage, terrain_values = terrain
    cfg.surface_preparation.storage = storage
    keys = ("triton", "tritonswmm")
    system = _system(tmp_path, cfg, keys)
    system.process_system_level_inputs()
    # The fixture stops at cfg generation; it supplies build capabilities without a compiled solver.
    reads_both = "a146fb6ed7c22790fb9a15ff854c446db4519ad2"
    scenario, coupled_cfg = _scenario_for_coupled_cfg(
        tmp_path,
        monkeypatch,
        rim_from_dem=False,
        environment="container",
        branch_key=reads_both,
        recorded_sha=reads_both,
    )
    scenario._system.cfg_system.surface_preparation = cfg.surface_preparation
    scenario._system.enabled_adapter_keys = keys
    scenario._system.sys_paths = system.sys_paths
    unfilled = system.sys_paths.dem_processed
    source = tmp_path / "wse.asc"
    header = unfilled.read_text().splitlines(keepends=True)[:6]
    source.write_text("".join(header) + ("20 20 20 20 20\n" * 5))
    settings = scenario._analysis.cfg_analysis
    from hhemt.config.analysis import SuppliedRaster

    settings.initial_condition = SuppliedRaster(
        source="supplied_raster", path=source, kind="water_surface_elevation", units="m", datum_offset=0.0
    )

    scenario._generate_TRITON_SWMM_cfg()
    scenario._generate_TRITON_cfg()
    for config_path, dem in (
        (coupled_cfg, _filled(terrain_values)),
        (scenario.scen_paths.triton_cfg, terrain_values),
    ):
        h_infile = next(
            line.partition("=")[2] for line in config_path.read_text().splitlines() if line.startswith("h_infile=")
        )
        np.testing.assert_array_equal(np.loadtxt(Path(h_infile.strip('"'))), np.maximum(20 - dem, 0))
