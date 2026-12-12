"""Reviewer tests for the HEC-RAS plan-HDF reader (chunk C4, DR-16), written against the committed 7.0.2 plan HDF.

Every expectation is recomputed from the raw HDF datasets, never from the reader's own output, so a reader that
drops the wrong cells, mislabels a dataset or mis-reduces the velocity fails here.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import h5py
import numpy as np
import pytest

from hhemt import regrid
from hhemt.adapters import _hecras_results, registry
from hhemt.cf_conventions import known_variable_names
from hhemt.exceptions import ProcessingError

PLAN = Path(__file__).parent / "fixtures" / "hecras" / "hecras_7_0_2_event_C.p01.hdf"
AREA = "Geometry/2D Flow Areas/Perimeter 1"
SERIES = "Results/Unsteady/Output/Output Blocks/Base Output/Unsteady Time Series"
SERIES_AREA = f"{SERIES}/2D Flow Areas/Perimeter 1"
SUMMARY_AREA = "Results/Unsteady/Output/Output Blocks/Base Output/Summary Output/2D Flow Areas/Perimeter 1"


@pytest.fixture(scope="module")
def raw():
    """The raw datasets the expectations are computed from; the first ``n`` cells are real, the rest ghosts."""
    with h5py.File(PLAN, "r") as hdf:
        n = int(hdf["Geometry/2D Flow Areas/Cell Info"][0, 1])
        return {
            "n": n,
            "n_total": hdf[f"{AREA}/Cells Center Coordinate"].shape[0],
            "ground": hdf[f"{AREA}/Cells Minimum Elevation"][:].astype("float64"),
            "surface": hdf[f"{SERIES_AREA}/Water Surface"][:].astype("float64"),
            "vx": hdf[f"{SERIES_AREA}/Cell Velocity - Velocity X"][:].astype("float64"),
            "vy": hdf[f"{SERIES_AREA}/Cell Velocity - Velocity Y"][:].astype("float64"),
            "peak": hdf[f"{SUMMARY_AREA}/Maximum Water Surface"][0].astype("float64"),
            "time_days": hdf[f"{SERIES}/Time"][:].astype("float64"),
            "centres": hdf[f"{AREA}/Cells Center Coordinate"][:],
        }


@pytest.fixture(scope="module")
def store():
    return _hecras_results.read_plan_hdf(PLAN)


def test_the_fixture_really_holds_ghost_cells(raw):
    # guards the tests below against passing vacuously if the fixture were ever replaced by a ghost-free file
    assert raw["n_total"] > raw["n"] > 0


def test_store_is_a_well_formed_native_mesh_with_real_cells_only(store, raw):
    regrid.check_mesh_store(store, "hecras2d/mesh/summary")
    assert store.sizes["mesh_face"] == raw["n"]
    assert np.isfinite(store["ground_elevation"].values).all()
    assert np.isfinite(store["water_surface_elevation"].values).all()
    np.testing.assert_array_equal(store["mesh_face_x"].values, raw["centres"][: raw["n"], 0])
    np.testing.assert_array_equal(store["mesh_face_y"].values, raw["centres"][: raw["n"], 1])


def test_every_face_is_a_simple_polygon_around_its_own_cell_centre(store):
    nodes = store["mesh_face_nodes"].values
    x, y = store["mesh_node_x"].values, store["mesh_node_y"].values
    cx, cy = store["mesh_face_x"].values, store["mesh_face_y"].values
    signs = set()
    for face, row in enumerate(nodes):
        ring = row[row >= 0]
        px, py = x[ring], y[ring]
        area2 = np.sum(px * np.roll(py, -1) - np.roll(px, -1) * py)
        assert area2 != 0
        signs.add(np.sign(area2))
        assert px.min() < cx[face] < px.max() and py.min() < cy[face] < py.max()
    assert len(signs) == 1, "vertex order must wind the same way on every face"
    # no node the faces do not use
    assert set(np.unique(nodes[nodes >= 0])) == set(range(store.sizes["mesh_node"]))


def test_surface_depth_and_peaks_are_the_solver_values_and_their_difference_from_ground(store, raw):
    n = raw["n"]
    surface = raw["surface"][:, :n]
    np.testing.assert_allclose(store["water_surface_elevation"].values, surface, atol=1e-4)
    np.testing.assert_allclose(store["flood_depth"].values, surface - raw["ground"][:n], atol=1e-5)
    np.testing.assert_allclose(store["max_water_surface_elevation"].values, raw["peak"][:n], atol=1e-4)
    np.testing.assert_allclose(store["max_flood_depth"].values, raw["peak"][:n] - raw["ground"][:n], atol=1e-5)
    assert store["flood_depth"].dims == ("timestep", "mesh_face")


def test_time_axis_is_minutes_since_the_run_start(store, raw):
    np.testing.assert_allclose(store["timestep"].values, raw["time_days"] * 1440.0, atol=1e-6)
    assert store["timestep"].attrs["units"] == "min"


def test_velocities_are_recorded_component_for_component(store, raw):
    n = raw["n"]
    np.testing.assert_allclose(store["x_flood_velocity"].values, raw["vx"][:, :n], atol=1e-6)
    np.testing.assert_allclose(store["y_flood_velocity"].values, raw["vy"][:, :n], atol=1e-6)


def test_velocity_maxima_are_recomputed_from_the_raw_series(store, raw):
    n = raw["n"]
    depth = raw["surface"][:, :n] - raw["ground"][:n]
    vx, vy = raw["vx"][:, :n], raw["vy"][:, :n]
    wet = depth > _hecras_results.FLOOD_VELOCITY_MIN_DEPTH_M
    speed = np.where(wet, np.hypot(vx, vy), -np.inf)
    ever = wet.any(axis=0)
    assert ever.any() and (~ever).any(), "the fixture must hold both wet and never-wet cells"
    at = speed.argmax(axis=0)
    cols = np.arange(n)
    got = store["max_flood_velocity"].values
    np.testing.assert_allclose(got[ever], speed[at, cols][ever], rtol=1e-5)
    assert np.isnan(got[~ever]).all()
    np.testing.assert_allclose(
        store["time_of_max_flood_velocity"].values[ever], (raw["time_days"] * 1440.0)[at][ever], atol=1e-6
    )
    np.testing.assert_allclose(store["x_flood_velocity_at_time_of_max_flood_velocity"].values[ever], vx[at, cols][ever])
    np.testing.assert_allclose(store["y_flood_velocity_at_time_of_max_flood_velocity"].values[ever], vy[at, cols][ever])
    for name in (
        "time_of_max_flood_velocity",
        "x_flood_velocity_at_time_of_max_flood_velocity",
        "y_flood_velocity_at_time_of_max_flood_velocity",
    ):
        assert np.isnan(store[name].values[~ever]).all()


def test_a_deeper_velocity_threshold_leaves_more_cells_undefined(store):
    deeper = _hecras_results.read_plan_hdf(PLAN, flood_velocity_min_depth_m=0.05)
    assert int(deeper["max_flood_velocity"].isnull().sum()) > int(store["max_flood_velocity"].isnull().sum())
    # a threshold above every depth leaves no defined velocity
    none = _hecras_results.read_plan_hdf(PLAN, flood_velocity_min_depth_m=1e6)
    assert none["max_flood_velocity"].isnull().all()


def test_the_surface_residual_is_zero_against_the_plans_own_ground_and_names_its_terrain(store):
    assert float(store["max_abs_water_surface_residual"]) == pytest.approx(0.0, abs=1e-5)
    assert "facepoint" in store["terrain_elevation"].attrs["terrain_source"]
    assert "facepoint" in store["max_abs_water_surface_residual"].attrs["terrain_source"]


def test_the_surface_residual_is_the_largest_terrain_offset_and_is_not_corrected(store):
    n = store.sizes["mesh_face"]
    offset = np.zeros(n)
    offset[7] = -0.4
    offset[200] = 0.15
    terrain = store["ground_elevation"].values.astype("float64") + offset
    ds = _hecras_results.read_plan_hdf(PLAN, terrain_m=terrain, terrain_source="given DEM")
    assert float(ds["max_abs_water_surface_residual"]) == pytest.approx(0.4, abs=1e-4)
    assert ds["terrain_elevation"].attrs["terrain_source"] == "given DEM"
    # recorded, never corrected: the stored surface and depth are the solver's and the plan's, unchanged
    np.testing.assert_array_equal(ds["water_surface_elevation"].values, store["water_surface_elevation"].values)
    np.testing.assert_array_equal(ds["flood_depth"].values, store["flood_depth"].values)


def test_terrain_given_as_a_function_receives_the_real_cell_centres(store):
    seen = {}

    def terrain(x, y):
        seen["x"], seen["y"] = x.copy(), y.copy()
        return store["ground_elevation"].values.astype("float64")

    _hecras_results.read_plan_hdf(PLAN, terrain_m=terrain)
    np.testing.assert_array_equal(seen["x"], store["mesh_face_x"].values)
    np.testing.assert_array_equal(seen["y"], store["mesh_face_y"].values)


def test_a_terrain_of_the_wrong_length_is_refused():
    with pytest.raises(ProcessingError, match="real cells"):
        _hecras_results.read_plan_hdf(PLAN, terrain_m=np.zeros(480))


def test_a_plan_without_cell_velocity_is_refused(tmp_path):
    copy = tmp_path / "plan.hdf"
    shutil.copy(PLAN, copy)
    with h5py.File(copy, "a") as hdf:
        del hdf[f"{SERIES_AREA}/Cell Velocity - Velocity Y"]
    with pytest.raises(ProcessingError, match="cell velocity"):
        _hecras_results.read_plan_hdf(copy)


def test_a_file_that_is_not_a_plan_hdf_and_an_unknown_area_are_refused(tmp_path):
    junk = tmp_path / "junk.hdf"
    junk.write_bytes(b"not hdf5")
    with pytest.raises(ProcessingError, match="HDF5"):
        _hecras_results.read_plan_hdf(junk)
    with pytest.raises(ProcessingError, match="no 2D flow area"):
        _hecras_results.read_plan_hdf(PLAN, area="Nowhere")


def test_every_written_variable_is_in_the_adapters_output_vocabulary(store):
    known = known_variable_names(registry.get("hecras2d"))
    assert sorted(str(n) for n in store.data_vars if str(n) not in known) == []
    assert set(_hecras_results.VOCABULARY_EXTENSION) <= set(store.data_vars)
