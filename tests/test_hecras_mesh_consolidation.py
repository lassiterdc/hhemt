"""Chunk 1b.1 (DR-3): each HEC-RAS key's native-mesh peaks reach the analysis tree and ``surface_fields`` reads them.

Every per-event store here is the real reader's output on the committed 7.0.2 plan HDF, written where the adapter's
``consolidate`` writes it, so the analysis consolidation is exercised on the layout it will meet and not on a double.
The peaks are overwritten with a field that depends on the cell centre and the event, so the expected raster is
computed from those centres, never from the consolidation's own output.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from rasterio.crs import CRS
from rasterio.transform import from_origin

from hhemt import comparison
from hhemt.adapters import _hecras_family as family
from hhemt.adapters import _hecras_results, registry
from hhemt.exceptions import ProcessingError
from hhemt.processing_analysis import TRITONSWMM_analysis_post_processing as Post
from hhemt.regrid import MESH_FACE_ID, MESH_FACE_NODES, is_mesh_group
from hhemt.utils import write_zarr

PLAN = Path(__file__).parent / "fixtures" / "hecras" / "hecras_7_0_2_event_C.p01.hdf"
HECRAS_KEYS = ["hecras2d", "hecras2dloose", "hecras2dpipe"]
EVENTS = [3, 7]  # not 0..n-1, so a join on position instead of on event_iloc would be wrong
X0 = 500000.0


def _slug(event_iloc: int) -> str:
    return f"event_id.{event_iloc}"


def _stored_peaks(base: xr.Dataset, event_iloc: int) -> xr.Dataset:
    """``base`` with its two surface peaks replaced by a field of the cell centre that differs per event."""
    ds = base.copy(deep=True)
    ramp = ds["mesh_face_x"].values - X0
    ds["max_water_surface_elevation"] = ("mesh_face", (20.0 + event_iloc + ramp / 100.0).astype("float32"))
    ds["max_flood_depth"] = ("mesh_face", (1.0 + event_iloc + ramp / 1000.0).astype("float32"))
    return ds


@pytest.fixture(scope="module")
def plan_store() -> xr.Dataset:
    return _hecras_results.read_plan_hdf(PLAN)


@pytest.fixture(scope="module")
def prepared(plan_store):
    """The prepared grid: the plan's 200 m square at its own 10 m cell size, in the plan's CRS."""
    return CRS.from_wkt(plan_store.attrs["crs_wkt"]), from_origin(X0, 4100200.0, 10.0, 10.0), (20, 20)


def _analysis(tmp_path, events):
    analysis_dir = tmp_path / "analysis"
    return SimpleNamespace(
        df_sims=pd.DataFrame(index=pd.Index(events)),
        analysis_paths=SimpleNamespace(
            analysis_dir=analysis_dir,
            simulation_directory=analysis_dir / "sims",
            analysis_datatree_zarr=analysis_dir / "store.zarr",
        ),
        _retrieve_weather_indexer_using_integer_index=lambda ei: {"event_id": int(ei)},
        _system=SimpleNamespace(cfg_system=SimpleNamespace()),
    )


def _plan_keys(monkeypatch, keys):
    """The keys the analysis plans; ``run_plan`` is the one source the group listing consults."""
    monkeypatch.setattr("hhemt.run_plan.run_plan", lambda analysis: SimpleNamespace(adapter_keys=list(keys)))


def _removed(monkeypatch, *event_ids):
    monkeypatch.setattr("hhemt.scenario_records.event_is_removed", lambda analysis_dir, event_id: event_id in event_ids)


def _write_event_store(analysis, key, event_iloc, ds):
    sim = Path(analysis.analysis_paths.simulation_directory) / _slug(event_iloc)
    path = family.mesh_summary_path(sim, key)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_zarr(ds, path)
    return path


def _store(analysis) -> Path:
    return Path(analysis.analysis_paths.analysis_datatree_zarr)


def _consolidate_to_store(post, analysis, key):
    """The analysis consolidation's two acts for one key: join the events, then write the group as the tree does."""
    group = post._native_mesh_groups()[key]
    ds = post._retrieve_mesh_output(key, group, _store(analysis))
    post._write_summary_group(_store(analysis), group, ds)
    return group, ds


# --- the declared group --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("key", HECRAS_KEYS)
def test_every_hecras_key_declares_a_mesh_summary_group_that_names_its_own_tree(key):
    declared = registry.descriptor(key).consolidated_groups[family.MESH_SUMMARY_RENDERER]
    assert declared == f"/{key}/mesh/summary"
    assert is_mesh_group(declared)


def test_the_pipe_key_keeps_its_conduit_group_beside_the_mesh_group():
    groups = registry.descriptor("hecras2dpipe").consolidated_groups
    assert groups["conduit_flow"] == "/hecras2dpipe/swmm_link/summary"
    assert groups[family.MESH_SUMMARY_RENDERER] == "/hecras2dpipe/mesh/summary"


def test_only_planned_keys_that_declare_a_mesh_group_are_consolidated(tmp_path, monkeypatch):
    # "swmm" declares no mesh group; hecras2dloose is registered but not planned.
    _plan_keys(monkeypatch, ["hecras2d", "hecras2dpipe", "swmm"])
    assert Post(_analysis(tmp_path, EVENTS))._native_mesh_groups() == {
        "hecras2d": "hecras2d/mesh/summary",
        "hecras2dpipe": "hecras2dpipe/mesh/summary",
    }


# --- the consolidation itself ---------------------------------------------------------------------------------------


def test_the_group_joins_the_events_on_event_iloc_and_keeps_peaks_not_series(tmp_path, plan_store):
    analysis = _analysis(tmp_path, EVENTS)
    for ei in EVENTS:
        _write_event_store(analysis, "hecras2d", ei, _stored_peaks(plan_store, ei))
    ds = Post(analysis)._retrieve_mesh_output("hecras2d", "hecras2d/mesh/summary", _store(analysis))

    assert list(ds["event_iloc"].values) == EVENTS
    assert list(ds["event_id"].values) == [_slug(ei) for ei in EVENTS]
    assert "timestep" not in ds.dims
    series = [name for name, da in plan_store.data_vars.items() if "timestep" in da.dims]
    assert series, "the plan store must carry a series for this test to mean anything"
    assert not set(series) & set(ds.variables)
    peaks = [name for name, da in plan_store.data_vars.items() if "timestep" not in da.dims]
    assert set(peaks) <= set(ds.data_vars)
    # The mesh is stored once, not once per event.
    assert ds[MESH_FACE_NODES].dims == ("mesh_face", "mesh_vertex")
    assert ds[MESH_FACE_ID].dims == ("mesh_face",)
    face_x = plan_store["mesh_face_x"].values
    for position, ei in enumerate(EVENTS):
        np.testing.assert_allclose(
            ds["max_water_surface_elevation"].isel(event_iloc=position).values,
            20.0 + ei + (face_x - X0) / 100.0,
            rtol=1e-6,
        )


@pytest.mark.parametrize("key", HECRAS_KEYS)
def test_surface_fields_reads_each_key_back_on_the_prepared_grid(tmp_path, prepared, plan_store, monkeypatch, key):
    _plan_keys(monkeypatch, HECRAS_KEYS)
    analysis = _analysis(tmp_path, EVENTS)
    for ei in EVENTS:
        _write_event_store(analysis, key, ei, _stored_peaks(plan_store, ei))
    group, _ = _consolidate_to_store(Post(analysis), analysis, key)
    assert group == f"{key}/mesh/summary"

    products = SimpleNamespace(prepared_grid=lambda: prepared)
    monkeypatch.setattr("hhemt.comparison.SurfaceProducts", SimpleNamespace(for_system=lambda cfg: products))
    fields = comparison.surface_fields(analysis, key)

    transform = prepared[1]
    ramp = np.broadcast_to(transform.c + transform.a * (np.arange(20) + 0.5) - X0, (20, 20))  # rows y, columns x
    assert set(fields.data_vars) == {comparison.WATER_SURFACE_ELEVATION, comparison.FLOOD_DEPTH}
    assert dict(fields.sizes) == {"event_iloc": 2, "y": 20, "x": 20}
    for position, ei in enumerate(EVENTS):
        np.testing.assert_allclose(
            fields[comparison.WATER_SURFACE_ELEVATION].isel(event_iloc=position).values,
            20.0 + ei + ramp / 100.0,
            rtol=1e-6,
        )
        np.testing.assert_allclose(
            fields[comparison.FLOOD_DEPTH].isel(event_iloc=position).values, 1.0 + ei + ramp / 1000.0, rtol=1e-6
        )
    assert fields.attrs["adapter_key"] == key


def test_an_adapter_with_no_surface_or_mesh_group_is_still_refused_by_the_reader():
    with pytest.raises(ProcessingError, match="no surface or native-mesh summary group"):
        comparison._group_of("swmm")


# --- refusals -------------------------------------------------------------------------------------------------------


def test_a_scenario_on_a_different_mesh_refuses_the_group_naming_it(tmp_path, plan_store):
    analysis = _analysis(tmp_path, EVENTS)
    _write_event_store(analysis, "hecras2d", EVENTS[0], _stored_peaks(plan_store, EVENTS[0]))
    shifted = _stored_peaks(plan_store, EVENTS[1])
    shifted = shifted.assign_coords(mesh_node_x=shifted["mesh_node_x"] + 1.0)
    _write_event_store(analysis, "hecras2d", EVENTS[1], shifted)
    with pytest.raises(ProcessingError, match=rf"{_slug(EVENTS[1])} holds a different mesh.*mesh_node_x"):
        Post(analysis)._retrieve_mesh_output("hecras2d", "hecras2d/mesh/summary", _store(analysis))


def test_a_scenario_without_a_mesh_store_raises_file_not_found_naming_it(tmp_path, plan_store):
    analysis = _analysis(tmp_path, EVENTS)
    _write_event_store(analysis, "hecras2d", EVENTS[0], _stored_peaks(plan_store, EVENTS[0]))
    with pytest.raises(FileNotFoundError, match=_slug(EVENTS[1])):
        Post(analysis)._retrieve_mesh_output("hecras2d", "hecras2d/mesh/summary", _store(analysis))


def test_a_removed_scenario_refuses_without_a_group_and_keeps_the_group_that_exists(tmp_path, plan_store, monkeypatch):
    _plan_keys(monkeypatch, HECRAS_KEYS)
    analysis = _analysis(tmp_path, EVENTS)
    for ei in EVENTS:
        _write_event_store(analysis, "hecras2d", ei, _stored_peaks(plan_store, ei))
    post = Post(analysis)

    _removed(monkeypatch, _slug(EVENTS[1]))
    with pytest.raises(ProcessingError, match=rf"{_slug(EVENTS[1])}.*directory removed"):
        post._retrieve_mesh_output("hecras2d", "hecras2d/mesh/summary", _store(analysis))

    _removed(monkeypatch)  # nobody removed: write the group while every scenario still has its store
    _consolidate_to_store(post, analysis, "hecras2d")
    _removed(monkeypatch, _slug(EVENTS[1]))
    assert post._retrieve_mesh_output("hecras2d", "hecras2d/mesh/summary", _store(analysis)) is None
