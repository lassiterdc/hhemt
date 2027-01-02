"""AC-K2-1: each HEC-RAS adapter builds, names and records the terrain it reads."""

from types import SimpleNamespace

import numpy as np
import pytest
import rasterio

from hhemt.adapters import _hecras_family as family
from hhemt.adapters import registry
from hhemt.analysis import TRITONSWMM_analysis
from hhemt.comparison import terrain_record_path
from hhemt.surface.config import InputReference, RaiseByHeight
from hhemt.surface.locator import SurfaceProducts
from tests.test_surface_storage_fill import _filled, _system, terrain  # noqa: F401

pytestmark = pytest.mark.contract("hecras-adapter-terrain")

HECRAS_KEYS = ("hecras2d", "hecras2dloose", "hecras2dpipe")


@pytest.fixture
def prepared(terrain, tmp_path):  # noqa: F811
    """A prepared system with a filled pond and a footprint over it, and an analysis that raises footprints 2 m."""
    cfg, storage, data = terrain
    cfg.surface_preparation.storage = storage
    cfg.surface_preparation.footprints = InputReference(path=storage.fill_layer, data_year="2020")
    system = _system(tmp_path, cfg, HECRAS_KEYS)
    analysis = SimpleNamespace(
        cfg_analysis=SimpleNamespace(
            footprint_treatment=RaiseByHeight(kind="raise_by_height", area_fraction_threshold=0.5, height_m=2)
        ),
        analysis_paths=SimpleNamespace(analysis_dir=tmp_path / "analysis"),
    )
    analysis.bind_surface_record = lambda *args: TRITONSWMM_analysis.bind_surface_record(analysis, *args)
    system._analysis = analysis
    system.process_system_level_inputs()
    return system, data


@pytest.mark.parametrize(("key", "filled"), [("hecras2d", False), ("hecras2dloose", True), ("hecras2dpipe", True)])
def test_each_adapter_reads_its_own_treated_terrain_and_records_it(prepared, key, filled):
    system, data = prepared
    expected = _filled(data) if filled else data.copy()
    expected[0, :2] += 2
    np.testing.assert_array_equal(family.adapter_terrain(system, key).values, expected)

    family.record_adapter_terrain(system, key)
    record = terrain_record_path(system._analysis.analysis_paths.analysis_dir, key).read_text()
    with rasterio.open(record.split('"path": "')[1].split('"')[0]) as source:
        np.testing.assert_array_equal(source.read(1), expected)


def test_a_changed_dem_value_on_the_same_grid_is_a_new_build(prepared):
    system, _ = prepared
    adapter = registry.get("hecras2d")
    before = adapter.shared_stamp_extra(system)
    dem = system.sys_paths.dem_processed
    lines = dem.read_text().splitlines()
    lines[-1] = " ".join(["99.0", *lines[-1].split()[1:]])
    dem.write_text("\n".join(lines) + "\n")
    assert adapter.shared_stamp_extra(system) != before


def test_the_storage_filled_terrain_is_the_storage_product(prepared):
    system, _ = prepared
    products = SurfaceProducts.for_system(system.cfg_system)
    assert family.terrain_file(system, "hecras2dloose") == products.dem_storage_filled
    assert family.terrain_file(system, "hecras2d") == system.sys_paths.dem_processed
