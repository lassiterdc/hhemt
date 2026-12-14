"""Chunk 1b.2 (DR-4): ``hhemt rasterize-mesh`` writes a native-mesh store as GeoTIFFs, through the one regrid kernel.

The mesh is the real reader's output on the committed 7.0.2 plan HDF. Each GeoTIFF is compared with an array computed
by calling ``regrid.rasterize_mesh`` on the same store and field, so the export is held to the kernel and never to its
own output; the refusals are those the kernel and the terrain-record check owe.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import rasterio
import xarray as xr
from rasterio.crs import CRS
from rasterio.transform import from_origin
from typer.testing import CliRunner

from hhemt import comparison, regrid
from hhemt.adapters import _hecras_family as family
from hhemt.adapters import _hecras_results
from hhemt.cli import app
from hhemt.exceptions import ProcessingError
from hhemt.processing_analysis import TRITONSWMM_analysis_post_processing as Post
from hhemt.surface.locator import grid_digest
from hhemt.utils import write_zarr

PLAN = Path(__file__).parent / "fixtures" / "hecras" / "hecras_7_0_2_event_C.p01.hdf"
KEY = "hecras2d"
EVENTS = [3, 7]  # not 0..n-1, so a band taken by position instead of event_iloc would be wrong
X0 = 500000.0
WSE = "max_water_surface_elevation"
DEPTH = "max_flood_depth"
runner = CliRunner()


def _peaks(base: xr.Dataset, event_iloc: int) -> xr.Dataset:
    ds = base.copy(deep=True)
    ramp = ds["mesh_face_x"].values - X0
    ds[WSE] = ("mesh_face", (20.0 + event_iloc + ramp / 100.0).astype("float32"))
    ds[DEPTH] = ("mesh_face", (1.0 + event_iloc + ramp / 1000.0).astype("float32"))
    return ds


@pytest.fixture(scope="module")
def plan_store() -> xr.Dataset:
    return _hecras_results.read_plan_hdf(PLAN)


@pytest.fixture(scope="module")
def prepared(plan_store):
    return CRS.from_wkt(plan_store.attrs["crs_wkt"]), from_origin(X0, 4100200.0, 10.0, 10.0), (20, 20)


@pytest.fixture
def analysis(tmp_path, prepared, monkeypatch):
    analysis_dir = tmp_path / "analysis"
    fake = SimpleNamespace(
        df_sims=pd.DataFrame(index=pd.Index(EVENTS)),
        analysis_paths=SimpleNamespace(
            analysis_dir=analysis_dir,
            simulation_directory=analysis_dir / "sims",
            analysis_datatree_zarr=analysis_dir / "store.zarr",
        ),
        _retrieve_weather_indexer_using_integer_index=lambda ei: {"event_id": int(ei)},
        _system=SimpleNamespace(cfg_system=SimpleNamespace()),
    )
    products = SimpleNamespace(prepared_grid=lambda: prepared)
    monkeypatch.setattr("hhemt.surface.locator.SurfaceProducts", SimpleNamespace(for_system=lambda cfg: products))
    monkeypatch.setattr("hhemt.run_plan.run_plan", lambda a: SimpleNamespace(adapter_keys=[KEY]))
    monkeypatch.setattr("hhemt.scenario_records.event_is_removed", lambda analysis_dir, event_id: False)
    return fake


def _event_store(analysis, plan_store, event_iloc, *, attrs=None) -> Path:
    sim = Path(analysis.analysis_paths.simulation_directory) / f"event_id.{event_iloc}"
    path = family.mesh_summary_path(sim, KEY)
    path.parent.mkdir(parents=True, exist_ok=True)
    ds = _peaks(plan_store, event_iloc)
    ds.attrs.update(attrs or {})
    write_zarr(ds, path)
    return path


def _consolidate(analysis, plan_store) -> None:
    for ei in EVENTS:
        _event_store(analysis, plan_store, ei)
    post = Post(analysis)
    group = post._native_mesh_groups()[KEY]
    store = Path(analysis.analysis_paths.analysis_datatree_zarr)
    joined = post._retrieve_mesh_output(KEY, group, store)
    assert joined is not None
    post._write_summary_group(store, group, joined)


def _terrain(analysis, prepared, *, tamper=False) -> None:
    """A terrain file on the prepared grid with the record the adapter writes beside its inputs."""
    crs, transform, shape = prepared
    path = Path(analysis.analysis_paths.analysis_dir) / "dem.tif"
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=shape[0],
        width=shape[1],
        count=1,
        dtype="float64",
        crs=crs,
        transform=transform,
    ) as target:
        target.write(np.zeros(shape), 1)
    comparison.write_terrain_record(analysis.analysis_paths.analysis_dir, KEY, path)
    if tamper:
        with rasterio.open(path, "r+") as target:
            target.write(np.ones(shape), 1)


def _read(path: Path):
    with rasterio.open(path) as source:
        return source.read(), source.crs, source.transform, source.descriptions, source.nodata


def _kernel(mesh: xr.Dataset, name: str, crs, transform, shape) -> np.ndarray:
    field = mesh[name].transpose(..., "mesh_face")
    return regrid.rasterize_mesh(mesh, field, dst_crs=crs, dst_transform=transform, dst_shape=shape)


# --- what is written ------------------------------------------------------------------------------------------------


def test_a_per_event_store_is_written_with_the_kernels_values_on_the_prepared_grid(
    tmp_path, analysis, plan_store, prepared
):
    store = _event_store(analysis, plan_store, EVENTS[0])
    paths = regrid.export_mesh_rasters(analysis, KEY, tmp_path / "out", store=store, fields=[WSE])

    assert [p.name for p in paths] == [f"{KEY}_mesh_summary_{WSE}.tif"]
    data, crs, transform, _, nodata = _read(paths[0])
    expected = _kernel(_peaks(plan_store, EVENTS[0]), WSE, *prepared)
    assert data.shape == (1, *prepared[2])
    assert np.isfinite(expected).any()
    np.testing.assert_array_equal(data[0], expected)
    assert crs == prepared[0]
    assert tuple(transform)[:6] == tuple(prepared[1])[:6]
    assert np.isnan(nodata)


def test_the_analysis_group_writes_one_band_per_event_labelled_by_event_iloc(tmp_path, analysis, plan_store, prepared):
    _consolidate(analysis, plan_store)
    _terrain(analysis, prepared)
    paths = regrid.export_mesh_rasters(analysis, KEY, tmp_path / "out")

    by_name = {p.name: p for p in paths}
    assert {f"{KEY}_{WSE}.tif", f"{KEY}_{DEPTH}.tif"} <= set(by_name)
    data, _, _, descriptions, _ = _read(by_name[f"{KEY}_{WSE}.tif"])
    assert data.shape == (2, *prepared[2])
    assert descriptions == tuple(f"event_iloc={ei}" for ei in EVENTS)
    for band, ei in enumerate(EVENTS):
        np.testing.assert_array_equal(data[band], _kernel(_peaks(plan_store, ei), WSE, *prepared))
    assert not np.array_equal(data[0], data[1], equal_nan=True)


def test_a_named_grid_is_written_on_that_grid(tmp_path, analysis, plan_store, prepared):
    store = _event_store(analysis, plan_store, EVENTS[0])
    crs = prepared[0]
    transform, shape = from_origin(X0, 4100200.0, 20.0, 20.0), (10, 10)
    paths = regrid.export_mesh_rasters(
        analysis, KEY, tmp_path / "out", store=store, grid=(crs, transform, shape), fields=[WSE]
    )
    data, _, written, _, _ = _read(paths[0])
    assert data.shape == (1, 10, 10)
    assert tuple(written)[:6] == tuple(transform)[:6]
    np.testing.assert_array_equal(data[0], _kernel(_peaks(plan_store, EVENTS[0]), WSE, crs, transform, shape))


# --- refusals -------------------------------------------------------------------------------------------------------


def test_a_target_crs_other_than_the_meshs_is_refused_and_writes_nothing(tmp_path, analysis, plan_store, prepared):
    store = _event_store(analysis, plan_store, EVENTS[0])
    with pytest.raises(ProcessingError, match="CRS mismatch"):
        regrid.export_mesh_rasters(
            analysis,
            KEY,
            tmp_path / "out",
            store=store,
            grid=(CRS.from_epsg(4326), prepared[1], prepared[2]),
            fields=[WSE],
        )
    assert not list((tmp_path / "out").glob("*.tif"))


def test_a_field_the_store_does_not_hold_is_refused(tmp_path, analysis, plan_store):
    store = _event_store(analysis, plan_store, EVENTS[0])
    with pytest.raises(ProcessingError, match="not face-valued fields"):
        regrid.export_mesh_rasters(analysis, KEY, tmp_path / "out", store=store, fields=["no_such_field"])


def test_depth_is_refused_when_its_terrain_record_is_missing_or_stale_and_water_surface_is_not(
    tmp_path, analysis, plan_store, prepared
):
    store = _event_store(analysis, plan_store, EVENTS[0])
    out = tmp_path / "out"
    with pytest.raises(ProcessingError, match="wrote no terrain record"):
        regrid.export_mesh_rasters(analysis, KEY, out, store=store, fields=[DEPTH])
    _terrain(analysis, prepared, tamper=True)
    with pytest.raises(ProcessingError, match="hashes to"):
        regrid.export_mesh_rasters(analysis, KEY, out, store=store, fields=[WSE, DEPTH])
    assert not list(out.glob("*.tif"))
    assert regrid.export_mesh_rasters(analysis, KEY, out, store=store, fields=[WSE])


def test_a_store_stamped_with_another_grid_is_refused(tmp_path, analysis, plan_store, prepared):
    other = grid_digest(prepared[0], from_origin(0.0, 0.0, 1.0, 1.0), (4, 4))
    store = _event_store(analysis, plan_store, EVENTS[0], attrs={"common_grid_id": other})
    with pytest.raises(ProcessingError, match="differs from the prepared grid"):
        regrid.export_mesh_rasters(analysis, KEY, tmp_path / "out", store=store, fields=[WSE])


def test_an_adapter_with_no_mesh_group_is_refused(tmp_path, analysis):
    with pytest.raises(ProcessingError, match="no surface or native-mesh summary group"):
        regrid.export_mesh_rasters(analysis, "swmm", tmp_path / "out")


# --- the command ----------------------------------------------------------------------------------------------------


@pytest.fixture
def cli(tmp_path, analysis, monkeypatch):
    """The command with its system and analysis replaced by ``analysis``; the configs only have to exist."""
    system_yaml, analysis_yaml = tmp_path / "system.yaml", tmp_path / "analysis.yaml"
    system_yaml.write_text("")
    analysis_yaml.write_text("")
    monkeypatch.setattr("hhemt.system.TRITONSWMM_system", lambda path: SimpleNamespace())
    monkeypatch.setattr(
        "hhemt.analysis.TRITONSWMM_analysis", lambda path, system, hpc_system_config_yaml=None: analysis
    )

    def invoke(*args):
        return runner.invoke(
            app,
            ["rasterize-mesh", "--system-config", str(system_yaml), "--analysis-config", str(analysis_yaml), *args],
        )

    return invoke


def test_the_command_writes_a_geotiff_whose_cells_equal_the_kernels_array(
    tmp_path, cli, analysis, plan_store, prepared
):
    store = _event_store(analysis, plan_store, EVENTS[0])
    out = tmp_path / "out"
    result = cli("--key", KEY, "--out-dir", str(out), "--store", str(store), "--field", WSE)

    assert result.exit_code == 0, result.output
    written = sorted(out.glob("*.tif"))
    assert len(written) == 1
    assert written[0].name in result.output.replace("\n", "")
    data, *_ = _read(written[0])
    np.testing.assert_array_equal(data[0], _kernel(_peaks(plan_store, EVENTS[0]), WSE, *prepared))


def test_the_command_writes_on_a_named_grid(tmp_path, cli, analysis, plan_store, prepared):
    store = _event_store(analysis, plan_store, EVENTS[0])
    out = tmp_path / "out"
    result = cli(
        "--key", KEY, "--out-dir", str(out), "--store", str(store), "--field", WSE,
        "--grid-crs", prepared[0].to_wkt(), "--grid-transform", f"20,0,{X0},0,-20,4100200", "--grid-shape", "10,10",
    )  # fmt: skip
    assert result.exit_code == 0, result.output
    data, _, transform, _, _ = _read(next(out.glob("*.tif")))
    assert data.shape == (1, 10, 10)
    assert tuple(transform)[:6] == (20.0, 0.0, X0, 0.0, -20.0, 4100200.0)


def test_the_command_refuses_a_crs_mismatch_with_a_nonzero_exit_and_writes_nothing(tmp_path, cli, analysis, plan_store):
    store = _event_store(analysis, plan_store, EVENTS[0])
    out = tmp_path / "out"
    result = cli(
        "--key", KEY, "--out-dir", str(out), "--store", str(store), "--field", WSE,
        "--grid-crs", "EPSG:4326", "--grid-transform", "20,0,0,0,-20,100", "--grid-shape", "10,10",
    )  # fmt: skip
    assert result.exit_code != 0
    assert "CRS mismatch" in result.output.replace("\n", " ")
    assert not list(out.glob("*.tif"))


@pytest.mark.parametrize("given", [["--grid-crs", "EPSG:32618"], ["--grid-shape", "10,10", "--grid-crs", "EPSG:32618"]])
def test_a_partly_named_grid_is_refused_before_anything_is_read(tmp_path, cli, given):
    result = cli("--key", KEY, "--out-dir", str(tmp_path / "out"), *given)
    assert result.exit_code == 2
    assert "given together" in result.output.replace("\n", " ")
