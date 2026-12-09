"""AC-E2-1: the comparison reader on the seam double, which writes elevation only.

The double writes the same analytic field on the prepared grid, on a regular grid offset by half a cell and on a
triangular mesh. ``surface_fields`` must return both fields on the prepared grid in every case, take depth against the
terrain the adapter actually read, and refuse what would compare as agreement by accident.
"""

from __future__ import annotations

import json
from contextlib import nullcontext
from types import SimpleNamespace

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import rasterio
import xarray as xr
from rasterio.crs import CRS
from rasterio.transform import from_origin
from shapely.geometry import box

import hhemt.processing_analysis as pa
from hhemt import cf_conventions, comparison, regrid
from hhemt.adapters import registry
from hhemt.exceptions import ProcessingError
from hhemt.surface.config import StorageDispositions
from hhemt.surface.locator import SurfaceProducts, grid_digest
from tests.adapter_double.surface_double import SurfaceDoubleAdapter, SurfaceDoubleScenario, triangulated_grid

EPSG = 3857
CRS_ = CRS.from_epsg(EPSG)
PREPARED_TRANSFORM = from_origin(0.0, 6.0, 1.0, 1.0)
PREPARED_SHAPE = (6, 6)
PREPARED = (CRS_, PREPARED_TRANSFORM, PREPARED_SHAPE)
BASE_TERRAIN = 8.0


def ramp(x, y):
    return 6.0 + x


def step(x, y):
    return np.where(x < 3.0, 11.0, 12.0)


@pytest.fixture
def registered(monkeypatch):
    """The registry with room for this test's doubles; its own state is restored at teardown."""
    monkeypatch.setattr(registry, "_ADAPTERS", dict(registry._ADAPTERS))
    monkeypatch.setattr(registry, "_DESCRIPTORS", dict(registry._DESCRIPTORS))
    monkeypatch.setattr(registry, "_REGISTRATION_ORDER", list(registry._REGISTRATION_ORDER))
    monkeypatch.setattr(registry, "_FAMILY_TO_KEY", dict(registry._FAMILY_TO_KEY))
    return registry


@pytest.fixture
def analysis(tmp_path):
    cfg = SimpleNamespace(
        system_directory=tmp_path / "system",
        target_dem_resolution=1.0,
        processed_xllcorner=0.0,
        processed_yllcorner=0.0,
        nrows=PREPARED_SHAPE[0],
        ncols=PREPARED_SHAPE[1],
        crs=SimpleNamespace(horizontal_epsg=EPSG),
        surface_preparation=SimpleNamespace(storage=None),
    )
    return SimpleNamespace(
        _system=SimpleNamespace(cfg_system=cfg),
        analysis_paths=SimpleNamespace(
            analysis_dir=tmp_path / "analysis", analysis_datatree_zarr=tmp_path / "analysis" / "store.zarr"
        ),
    )


def write_terrain(path, value):
    data = np.full(PREPARED_SHAPE, value, dtype="float64")
    with rasterio.open(
        path, "w", driver="GTiff", height=6, width=6, count=1, dtype="float64", crs=CRS_, transform=PREPARED_TRANSFORM
    ) as target:
        target.write(data, 1)
    return path


def run_double(analysis, tmp_path, registered, adapter, *, terrain=None):
    """Register ``adapter`` and run its build-inputs and consolidate acts into the analysis store."""
    registered.register(adapter)
    scenario = SurfaceDoubleScenario(
        root=tmp_path / "scenario" / adapter.key,
        terrain=terrain,
        analysis_dir=analysis.analysis_paths.analysis_dir,
        store=analysis.analysis_paths.analysis_datatree_zarr,
    )
    adapter.build_inputs(scenario)
    adapter.consolidate(scenario)
    return adapter.key


def prepared_centres():
    return np.meshgrid(*regrid.cell_centres(PREPARED_TRANSFORM, PREPARED_SHAPE))


def at_event_zero(fields, name):
    return fields[name].isel(event_iloc=0)


# --- surface_fields on the three geometries ------------------------------------------------------------------------


def test_the_prepared_grid_double_is_read_as_stored_and_its_depth_is_taken_against_its_terrain(
    analysis, tmp_path, registered
):
    terrain = write_terrain(tmp_path / "bare.tif", BASE_TERRAIN)
    key = run_double(
        analysis, tmp_path, registered, SurfaceDoubleAdapter("doublegrid", ramp, PREPARED), terrain=terrain
    )
    fields = comparison.surface_fields(analysis, key)

    x, y = prepared_centres()
    assert list(fields.data_vars) == [comparison.WATER_SURFACE_ELEVATION, comparison.FLOOD_DEPTH]
    np.testing.assert_allclose(at_event_zero(fields, comparison.WATER_SURFACE_ELEVATION), ramp(x, y))
    # Elevation 6.5 .. 11.5 over terrain 8: the first three columns are below ground and clip to zero.
    np.testing.assert_allclose(at_event_zero(fields, comparison.FLOOD_DEPTH), np.maximum(ramp(x, y) - BASE_TERRAIN, 0))
    assert (at_event_zero(fields, comparison.FLOOD_DEPTH)[:, :2] == 0).all()
    assert fields.attrs["common_grid_id"] == grid_digest(*PREPARED)
    np.testing.assert_array_equal(fields["x"].values, regrid.cell_centres(PREPARED_TRANSFORM, PREPARED_SHAPE)[0])


def test_a_regular_grid_offset_by_half_a_cell_is_read_from_the_group_its_consolidate_act_regridded(
    analysis, tmp_path, registered
):
    native = (CRS_, from_origin(-0.5, 6.5, 1.0, 1.0), (7, 7))
    terrain = write_terrain(tmp_path / "bare.tif", BASE_TERRAIN)
    adapter = SurfaceDoubleAdapter("doubleoffset", ramp, PREPARED, native=native)
    key = run_double(analysis, tmp_path, registered, adapter, terrain=terrain)
    fields = comparison.surface_fields(analysis, key)

    x, y = prepared_centres()
    np.testing.assert_allclose(at_event_zero(fields, comparison.WATER_SURFACE_ELEVATION), ramp(x, y), atol=1e-12)
    np.testing.assert_allclose(
        at_event_zero(fields, comparison.FLOOD_DEPTH), np.maximum(ramp(x, y) - BASE_TERRAIN, 0), atol=1e-12
    )


def test_a_mesh_double_stores_only_its_mesh_and_the_reader_rasterizes_it(analysis, tmp_path, registered):
    mesh = triangulated_grid(CRS_, PREPARED_TRANSFORM, PREPARED_SHAPE)
    terrain = write_terrain(tmp_path / "bare.tif", BASE_TERRAIN)
    adapter = SurfaceDoubleAdapter("doublemesh", step, PREPARED, native=mesh)
    key = run_double(analysis, tmp_path, registered, adapter, terrain=terrain)

    store = analysis.analysis_paths.analysis_datatree_zarr
    stored = xr.open_zarr(store, group="doublemesh/mesh/summary", chunks=None, consolidated=False)
    assert set(stored.dims) >= {regrid.MESH_FACE_DIM, regrid.MESH_NODE_DIM}
    assert "x" not in stored.dims

    fields = comparison.surface_fields(analysis, key)
    elevation = at_event_zero(fields, comparison.WATER_SURFACE_ELEVATION).values
    np.testing.assert_array_equal(elevation[:, :3], 11.0)
    np.testing.assert_array_equal(elevation[:, 3:], 12.0)
    np.testing.assert_array_equal(at_event_zero(fields, comparison.FLOOD_DEPTH).values, elevation - BASE_TERRAIN)


def test_a_duplicated_mesh_face_id_is_refused(analysis, tmp_path, registered):
    mesh = triangulated_grid(CRS_, PREPARED_TRANSFORM, PREPARED_SHAPE)
    terrain = write_terrain(tmp_path / "bare.tif", BASE_TERRAIN)
    duplicated = np.zeros(len(mesh.face_nodes), dtype="int64")
    adapter = SurfaceDoubleAdapter("doublemesh", step, PREPARED, native=mesh, face_ids=duplicated)
    key = run_double(analysis, tmp_path, registered, adapter, terrain=terrain)
    with pytest.raises(ProcessingError, match="mesh_face_id is not unique"):
        comparison.surface_fields(analysis, key)


@pytest.mark.parametrize("native", ["grid", "mesh"])
def test_a_group_whose_common_grid_id_differs_is_refused(analysis, tmp_path, registered, native):
    geometry = None if native == "grid" else triangulated_grid(CRS_, PREPARED_TRANSFORM, PREPARED_SHAPE)
    terrain = write_terrain(tmp_path / "bare.tif", BASE_TERRAIN)
    adapter = SurfaceDoubleAdapter("doublegrid", ramp, PREPARED, native=geometry, common_grid_id="0" * 64)
    key = run_double(analysis, tmp_path, registered, adapter, terrain=terrain)
    with pytest.raises(ProcessingError, match="differs from the prepared grid"):
        comparison.surface_fields(analysis, key)


# --- the terrain an adapter read -----------------------------------------------------------------------------------


def test_depth_on_a_footprint_treated_cell_is_taken_against_the_treated_terrain_not_the_bare_one(
    analysis, tmp_path, registered
):
    """Base 8 m, treated 10 m, elevation 12 m: the adapter read the treated DEM, so depth is 2 m and not 4 m."""
    treated = write_terrain(tmp_path / "treated.tif", 10.0)
    key = run_double(
        analysis,
        tmp_path,
        registered,
        SurfaceDoubleAdapter("doublegrid", lambda x, y: np.full_like(x, 12.0), PREPARED),
        terrain=treated,
    )
    write_terrain(tmp_path / "bare.tif", BASE_TERRAIN)
    fields = comparison.surface_fields(analysis, key)
    np.testing.assert_array_equal(at_event_zero(fields, comparison.FLOOD_DEPTH).values, 2.0)


def test_the_reader_refuses_on_the_terrain_hash_after_the_surface_is_re_prepared_on_the_same_grid(
    analysis, tmp_path, registered
):
    terrain = write_terrain(tmp_path / "treated.tif", 10.0)
    key = run_double(
        analysis,
        tmp_path,
        registered,
        SurfaceDoubleAdapter("doublegrid", lambda x, y: np.full_like(x, 12.0), PREPARED),
        terrain=terrain,
    )
    assert comparison.surface_fields(analysis, key) is not None
    write_terrain(terrain, 9.0)  # re-prepared: same path, same grid, different values
    assert SurfaceProducts.for_system(analysis._system.cfg_system).common_grid_id() == grid_digest(*PREPARED), (
        "the grid digest alone cannot see this change"
    )
    with pytest.raises(ProcessingError, match="hashes to"):
        comparison.surface_fields(analysis, key)


def test_the_reader_refuses_when_the_adapter_wrote_no_terrain_record(analysis, tmp_path, registered):
    key = run_double(analysis, tmp_path, registered, SurfaceDoubleAdapter("doublegrid", ramp, PREPARED))
    assert not comparison.terrain_record_path(analysis.analysis_paths.analysis_dir, key).exists()
    with pytest.raises(ProcessingError, match="no terrain record"):
        comparison.surface_fields(analysis, key)


def test_a_terrain_on_another_grid_is_refused(analysis, tmp_path, registered):
    terrain = tmp_path / "shifted.tif"
    with rasterio.open(
        terrain, "w", driver="GTiff", height=6, width=6, count=1, dtype="float64", crs=CRS_,
        transform=from_origin(0.5, 6.0, 1.0, 1.0),
    ) as target:  # fmt: skip
        target.write(np.full(PREPARED_SHAPE, 8.0), 1)
    key = run_double(
        analysis, tmp_path, registered, SurfaceDoubleAdapter("doublegrid", ramp, PREPARED), terrain=terrain
    )
    with pytest.raises(ProcessingError, match="not on the prepared grid"):
        comparison.surface_fields(analysis, key)


# --- comparable ----------------------------------------------------------------------------------------------------


def test_a_name_is_comparable_only_where_the_two_adapters_mode_overrides_of_it_are_equal():
    differing = "flow_instability_index"
    coupled_modes = comparison._modes_of("tritonswmm")
    assert any(
        cf_conventions.variable_entry(differing, mode) != cf_conventions.variable_entry(differing, "triton_only")
        for mode in coupled_modes
    ), "the premise: the coupled adapter's meaning of this name differs from the surface adapter's"
    assert not comparison.comparable(differing, "triton", "tritonswmm")
    assert not comparison.comparable(differing, "tritonswmm", "triton")
    assert comparison.comparable(differing, "tritonswmm", "tritonswmm")
    assert comparison.comparable(comparison.FLOOD_DEPTH, "triton", "tritonswmm")


# --- pond_mask -----------------------------------------------------------------------------------------------------


@pytest.fixture
def storage(tmp_path, analysis):
    layer = tmp_path / "storage.gpkg"
    # The north-west 2 x 2 block of the 6 x 6 prepared grid.
    gpd.GeoDataFrame({"node": ["pond"], "level_m": [10.0]}, geometry=[box(0, 4, 2, 6)], crs=EPSG).to_file(layer)
    config = StorageDispositions(fill_layer=layer, node_attribute="node", fill_elevation_attribute="level_m")
    analysis._system.cfg_system.surface_preparation.storage = config
    return config


def test_the_pond_mask_covers_exactly_the_record_cells_when_one_of_two_adapters_is_coupled(analysis, storage):
    expected = np.zeros(PREPARED_SHAPE, dtype=bool)
    expected[:2, :2] = True
    for pair in (("tritonswmm", "triton"), ("triton", "tritonswmm")):
        mask = comparison.pond_mask(analysis, *pair)
        np.testing.assert_array_equal(mask.values, expected)
        assert mask.dims == ("y", "x")


@pytest.mark.parametrize("pair", [("triton", "tritonloose"), ("tritonswmm", "tritonswmm")])
def test_the_pond_mask_is_empty_when_both_adapters_or_neither_is_coupled(analysis, storage, pair):
    assert not comparison.pond_mask(analysis, *pair).any()


def test_the_pond_mask_is_empty_with_no_storage_fill_configured(analysis):
    assert not comparison.pond_mask(analysis, "tritonswmm", "triton").any()


# --- the consolidation gate ----------------------------------------------------------------------------------------


@pytest.fixture
def write_group(tmp_path, monkeypatch):
    """``_write_summary_group`` on a stub, recording each group the writer reaches its first mutation for."""
    appended = []
    monkeypatch.setattr(pa, "append_zarr", lambda ds, store, *, group, **kwargs: appended.append(group))
    monkeypatch.setattr(pa, "deferred_consolidation", lambda store: nullcontext())
    pp = pa.TRITONSWMM_analysis_post_processing.__new__(pa.TRITONSWMM_analysis_post_processing)
    pp._analysis = SimpleNamespace(
        analysis_paths=SimpleNamespace(analysis_datatree_zarr=tmp_path / "store.zarr"),
        df_sims=pd.DataFrame(index=[0]),
    )
    pp._prepare_summary_group = lambda ds, level: (ds, {})
    pp._summary_records = lambda mode: {}
    pp._refuse_unknown_variables = lambda ds, group: None
    return lambda group, ds: pp._write_summary_group(tmp_path / "store.zarr", group, ds), appended


def mesh_store(face_ids=None):
    from tests.test_regrid_kernel import mesh_dataset

    return mesh_dataset(face_ids=face_ids)


def test_consolidation_refuses_a_mesh_store_with_a_duplicated_face_id_before_writing(write_group):
    write, appended = write_group
    ids = np.arange(72)
    ids[5] = 4
    with pytest.raises(ProcessingError, match="mesh_face_id is not unique"):
        write("doublemesh/mesh/summary", mesh_store(ids))
    assert appended == []


def test_consolidation_refuses_a_mesh_group_that_carries_no_mesh_layout(write_group):
    write, appended = write_group
    flat = xr.Dataset({"max_flood_depth": (("event_iloc",), [1.0])}, coords={"event_iloc": [0]})
    with pytest.raises(ProcessingError, match="no mesh_face_id"):
        write("doublemesh/mesh/summary", flat)
    assert appended == []


def test_consolidation_writes_a_well_formed_mesh_store(write_group):
    write, appended = write_group
    write("doublemesh/mesh/summary", mesh_store())
    assert appended == ["doublemesh/mesh/summary"]


# --- the TRITON family writes the record ---------------------------------------------------------------------------


def recorded(analysis_dir, key):
    return json.loads(comparison.terrain_record_path(analysis_dir, key).read_text())


def test_the_triton_family_records_the_treated_dem_when_a_treatment_applies_and_the_system_dem_otherwise(tmp_path):
    from hhemt.adapters import _triton_family
    from tests.test_footprint_apply import stand_ins, treatment

    system, analysis = stand_ins(tmp_path, treatment("raise_by_height", 0.5, height_m=3))
    _triton_family.write_triton_inputs(system, analysis, "triton")
    treated = _triton_family.triton_dem_path(system, analysis, "triton")
    assert treated != system.sys_paths.dem_processed
    entry = recorded(analysis.analysis_paths.analysis_dir, "triton")
    assert entry == {"path": str(treated), "sha256": comparison._sha256(treated)}

    system, analysis = stand_ins(tmp_path / "untreated", None)
    _triton_family.write_triton_inputs(system, analysis, "triton")
    entry = recorded(analysis.analysis_paths.analysis_dir, "triton")
    assert entry == {
        "path": str(system.sys_paths.dem_processed),
        "sha256": comparison._sha256(system.sys_paths.dem_processed),
    }
