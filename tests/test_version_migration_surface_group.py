"""V0037 moves only consolidated surface branches and stamps only verified grids."""

import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest
import xarray as xr
import yaml

from hhemt.exceptions import ProcessingError
from hhemt.processing_analysis import TRITONSWMM_analysis_post_processing
from hhemt.sensitivity_analysis import _copy_data_group
from hhemt.surface.locator import SurfaceProducts
from hhemt.utils import consolidate_zarr_store, deferred_consolidation
from hhemt.version_migration import runner
from hhemt.version_migration.exceptions import MigrationConflictError, RegistryError


@pytest.fixture
def grid_case(tmp_path):
    resolution, x, top, rows, cols = 0.1, 100, 20, 3, 4
    epsg = 3857
    anchors = dict(
        target_dem_resolution=resolution,
        processed_xllcorner=x,
        processed_yllcorner=top - rows * resolution,
        nrows=rows,
        ncols=cols,
    )
    cfg = SimpleNamespace(**anchors, crs=SimpleNamespace(horizontal_epsg=epsg), system_directory=tmp_path)
    config = tmp_path / "cached_configs" / "system.yaml"
    config.parent.mkdir()
    config.write_text(yaml.safe_dump(anchors | {"crs": {"horizontal_epsg": epsg}}))
    runner.baseline(tmp_path, 36)
    # The differences between stored float64 centres are not precisely 0.1.
    ds = xr.Dataset(
        {"depth": (("y", "x"), np.arange(rows * cols, dtype="float32").reshape(rows, cols))},
        coords={"x": x + (np.arange(cols) + 0.5) * resolution, "y": top - (np.arange(rows) + 0.5) * resolution},
        attrs={"crs": "EPSG:3857"},
    )
    return ds, cfg, config


def _put(store, group, ds):
    ds.to_zarr(store, group=group, mode="a", consolidated=False, zarr_format=3)


def test_migration_renames_exact_branches_and_preserves_values(tmp_path, grid_case):
    ds, cfg, _ = grid_case
    analysis = tmp_path / "analysis_datatree.zarr"
    experiment = tmp_path / "experiment_datatree.zarr"
    old, new = "triton_only/triton/summary", "triton_only/surface/summary"
    _put(analysis, old, ds)
    _put(analysis, "triton_only/triton/other", ds)
    _put(experiment, "member_0/tritonswmm/triton/timeseries", ds.expand_dims(event_iloc=[0]))
    _put(experiment, "member_0/triton/summary", ds)
    consolidate_zarr_store(analysis)
    consolidate_zarr_store(experiment)
    field = "consolidated_summaries_cleared"
    record = {"state": "done", "stems": {"TRITON_summary": {old: ["depth"]}}}
    log = tmp_path / "sims" / "event_id.0" / "log_triton.json"
    log.parent.mkdir(parents=True)
    log.write_text(json.dumps({field: record}))
    removed = tmp_path / "_status" / "member_records" / "member_0" / "_status" / "scenario_records" / "event_id.1.json"
    removed.parent.mkdir(parents=True)
    removed.write_text(json.dumps({"model_logs": {"triton": {field: record}}}))

    runner.run_migration(tmp_path, target=37, apply=True)

    digest = SurfaceProducts.for_system(cfg).common_grid_id()
    for store, group, expected in (
        (analysis, new, ds),
        (experiment, "member_0/tritonswmm/surface/timeseries", ds.expand_dims(event_iloc=[0])),
    ):
        actual = xr.open_zarr(store, group=group, consolidated=True)
        assert actual.depth.dtype == expected.depth.dtype
        assert actual.depth.values.tobytes() == expected.depth.values.tobytes()
        xr.testing.assert_identical(actual, expected.assign_attrs(common_grid_id=digest))
    assert not (analysis / old).exists()
    assert (analysis / "triton_only/triton/other").is_dir()
    assert (experiment / "member_0/triton/summary").is_dir()
    record["stems"]["TRITON_summary"] = {new: ["depth"]}
    assert json.loads(log.read_text())[field] == record
    assert json.loads(removed.read_text())["model_logs"]["triton"][field] == record
    with pytest.raises(RegistryError, match="downgrade"):
        runner.run_migration(tmp_path, target=36, apply=True)


@pytest.mark.parametrize("reason", ["no_anchors", "cell_shift", "mesh", "wrong_crs", "missing_crs", "wrong_shape"])
def test_migration_reports_unverified_groups_as_unstamped(tmp_path, grid_case, capsys, reason):
    ds, cfg, config = grid_case
    if reason == "no_anchors":
        config.write_text("crs: {horizontal_epsg: 3857}\n")
    elif reason == "cell_shift":
        x = ds.x.values.copy()
        x[1] += cfg.target_dem_resolution / 2
        ds = ds.assign_coords(x=x)
    elif reason == "mesh":
        ds = ds.stack(cell=("y", "x")).reset_index("cell")
    elif reason == "wrong_crs":
        ds = ds.assign_attrs(crs="EPSG:26918")
    elif reason == "missing_crs":
        ds.attrs.clear()
    else:
        ds = ds.isel(x=slice(1, None))
    store = tmp_path / "analysis_datatree.zarr"
    old, new = "triton_loose/triton/summary", "triton_loose/surface/summary"
    _put(store, old, ds.assign_attrs(common_grid_id="unverified"))
    runner.run_migration(tmp_path, target=37, apply=True)
    assert "common_grid_id" not in xr.open_zarr(store, group=new, consolidated=True).attrs
    assert f"unstamped=['{new}']" in capsys.readouterr().out
    assert not (store / old).exists()


def test_migration_refuses_both_kinds_before_mutating(tmp_path, grid_case):
    ds, _, _ = grid_case
    store = tmp_path / "analysis_datatree.zarr"
    for group in ("triton_loose/triton/summary", "triton_only/triton/summary", "triton_only/surface/timeseries"):
        _put(store, group, ds)
    with pytest.raises(MigrationConflictError, match="sibling surface group already exists"):
        runner.run_migration(tmp_path, target=37, apply=True)
    xr.testing.assert_identical(xr.open_zarr(store, group="triton_loose/triton/summary", consolidated=False), ds)


def _snapshot(root):
    """Every path under ``root`` with the sha256 of each file, so a dry run that writes one byte is visible."""
    return {
        path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None
        for path in sorted(root.rglob("*"))
    }


def test_migration_plans_from_the_physical_surface_group_when_the_root_index_is_stale(tmp_path, grid_case):
    ds, cfg, _ = grid_case
    store = tmp_path / "analysis_datatree.zarr"
    old, new, unrelated = "tritonswmm/triton/summary", "tritonswmm/surface/summary", "swmm_only/swmm_node/summary"
    _put(store, unrelated, ds)
    consolidate_zarr_store(store)
    indexed_root = (store / "zarr.json").read_bytes()
    _put(store, old, ds)
    (store / "zarr.json").write_bytes(indexed_root)
    assert (store / old / "zarr.json").is_file()
    assert old not in json.loads(indexed_root)["consolidated_metadata"]["metadata"]
    before = _snapshot(tmp_path)

    planned = runner.run_migration(tmp_path, target=37, apply=False)

    assert planned.migrations_planned == ["V0037__surface_group_kind"]
    assert planned.migrations_applied == []
    assert json.loads((tmp_path / "_version.json").read_text())["layout_version"] == 36
    assert _snapshot(tmp_path) == before

    runner.run_migration(tmp_path, target=37, apply=True)

    assert json.loads((tmp_path / "_version.json").read_text())["layout_version"] == 37
    assert not (store / old).exists()
    digest = SurfaceProducts.for_system(cfg).common_grid_id()
    xr.testing.assert_identical(
        xr.open_zarr(store, group=new, consolidated=True), ds.assign_attrs(common_grid_id=digest)
    )
    listed = json.loads((store / "zarr.json").read_text())["consolidated_metadata"]["metadata"]
    assert new in listed and unrelated in listed
    assert not [name for name in listed if name.startswith("tritonswmm/triton")]


def _process(cfg):
    return TRITONSWMM_analysis_post_processing(SimpleNamespace(_system=SimpleNamespace(cfg_system=cfg)))


def test_consolidator_stamps_and_refuses_conflicting_grid(tmp_path, grid_case):
    ds, cfg, _ = grid_case
    store, group = tmp_path / "analysis_datatree.zarr", "triton_only/surface/summary"
    ds = ds.expand_dims(event_iloc=[0])
    with pytest.raises(ProcessingError, match="differs from the prepared grid"):
        _process(cfg)._write_summary_group(store, group, ds.assign_attrs(common_grid_id="different"), whole=True)
    assert not store.exists()
    _process(cfg)._write_summary_group(store, group, ds, whole=True)
    actual = xr.open_zarr(store, group=group, consolidated=True)
    assert actual.attrs["common_grid_id"] == SurfaceProducts.for_system(cfg).common_grid_id()
    other = SimpleNamespace(**(vars(cfg) | {"processed_xllcorner": cfg.processed_xllcorner + 1}))
    with pytest.raises(ProcessingError, match="differs from the prepared grid"):
        _process(other)._write_summary_group(store, group, ds, whole=True)
    xr.testing.assert_identical(xr.open_zarr(store, group=group, consolidated=True), actual)


@pytest.mark.parametrize("stamp", [None, "different"])
def test_experiment_copy_refuses_missing_or_conflicting_source_grid(tmp_path, grid_case, stamp):
    ds, cfg, _ = grid_case
    src, dst = tmp_path / "analysis_datatree.zarr", tmp_path / "experiment_datatree.zarr"
    group = "triton_only/surface/timeseries"
    ds = ds.expand_dims(event_iloc=[0])
    _put(src, group, ds if stamp is None else ds.assign_attrs(common_grid_id=stamp))
    digest = SurfaceProducts.for_system(cfg).common_grid_id()
    message = "re-consolidate this analysis" if stamp is None else "differs from the prepared grid"
    with deferred_consolidation(dst), pytest.raises(ProcessingError, match=message):
        _copy_data_group(src, group, dst, f"member_0/{group}", 5, member_id="0", common_grid_id=digest)
    assert not dst.exists()
