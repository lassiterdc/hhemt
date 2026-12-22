"""Reviewer stress of ``compare_analyses`` against real-store semantics and malformed inputs."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from rasterio.crs import CRS
from rasterio.transform import from_origin

from hhemt import comparison, regrid
from hhemt.exceptions import ProcessingError
from hhemt.surface.locator import grid_digest

pytestmark = pytest.mark.contract("cross-analysis-flood-comparison")

EPSG = 3857
CRS_ = CRS.from_epsg(EPSG)
SHAPE = (4, 4)
TRANSFORM = from_origin(0.0, 4.0, 1.0, 1.0)
ISABEL = (2003, "surge", "Isabel")
IRENE = (2011, "surge", "Irene")
ELEVATION = comparison.WATER_SURFACE_ELEVATION
DEPTH = comparison.FLOOD_DEPTH


def _depth(cells: dict[tuple[int, int], float], shape=SHAPE) -> np.ndarray:
    out = np.zeros(shape, dtype="float64")
    for cell, value in cells.items():
        out[cell] = value
    return out


def _fields(depth: np.ndarray, elevation=None):
    return (depth + 8.0 if elevation is None else elevation), depth


def _analysis(tmp_path, name, rows, *, key, ilocs=None, transform=TRANSFORM, shape=SHAPE):
    """Stub analysis whose ``df_sims`` index and store ``event_iloc`` coordinate are ``ilocs`` (not positional)."""
    rows = list(rows)
    ilocs = list(range(len(rows))) if ilocs is None else list(ilocs)
    analysis_dir = tmp_path / name / "analysis"
    store = analysis_dir / "store.zarr"
    cfg = SimpleNamespace(
        system_directory=tmp_path / name / "system",
        target_dem_resolution=abs(transform.a),
        processed_xllcorner=transform.c,
        processed_yllcorner=transform.f + shape[0] * transform.e,
        nrows=shape[0],
        ncols=shape[1],
        crs=SimpleNamespace(horizontal_epsg=EPSG),
        surface_preparation=SimpleNamespace(storage=None),
    )
    records = [{"year": s[0], "event_type": s[1], "event_id": s[2]} for s, _ in rows]
    df = pd.DataFrame(records, index=pd.Index(ilocs, name="event_iloc"))
    analysis = SimpleNamespace(
        _system=SimpleNamespace(cfg_system=cfg),
        analysis_paths=SimpleNamespace(analysis_dir=analysis_dir, analysis_datatree_zarr=store),
        df_sims=df,
        cfg_analysis=SimpleNamespace(weather_event_indices=list(comparison.STORM_KEY_COLUMNS)),
    )
    xs, ys = regrid.cell_centres(transform, shape)
    ds = xr.Dataset(
        {
            ELEVATION: (("event_iloc", "y", "x"), np.stack([f[0] for _, f in rows])),
            DEPTH: (("event_iloc", "y", "x"), np.stack([f[1] for _, f in rows])),
        },
        # Real consolidated stores also carry an ``event_id`` coordinate along ``event_iloc``.
        coords={
            "event_iloc": ilocs,
            "event_id": ("event_iloc", [s[2] for s, _ in rows]),
            "y": ys,
            "x": xs,
        },
        attrs={"common_grid_id": grid_digest(CRS_, transform, shape)},
    )
    store.parent.mkdir(parents=True, exist_ok=True)
    ds.to_zarr(store, group=comparison._group_of(key).lstrip("/"), mode="a", consolidated=False)
    return analysis


def _compare(a, b, *, wet=0.1, **kwargs):
    return comparison.compare_analyses(a, "triton", b, "tritonswmm", wet_threshold_m=wet, **kwargs)


def test_join_uses_each_analysis_own_event_iloc_when_not_positional(tmp_path):
    """df_sims index and store ``event_iloc`` are labels (a failed event leaves gaps), not row positions."""
    isabel_a, irene_a = _fields(_depth({(1, 1): 1.0})), _fields(_depth({(2, 2): 3.0}))
    isabel_b, irene_b = _fields(_depth({(1, 1): 0.5})), _fields(_depth({(2, 2): 1.0}))
    a = _analysis(tmp_path, "a", [(ISABEL, isabel_a), (IRENE, irene_a)], key="triton", ilocs=[7, 2])
    # B holds the storms in the opposite order under different labels.
    b = _analysis(tmp_path, "b", [(IRENE, irene_b), (ISABEL, isabel_b)], key="tritonswmm", ilocs=[40, 5])
    results = _compare(a, b)
    assert results[ISABEL]["depth_bias_m"] == pytest.approx(0.5)
    assert results[IRENE]["depth_bias_m"] == pytest.approx(2.0)


def test_result_keys_are_plain_python_tuples(tmp_path):
    rows = [(ISABEL, _fields(_depth({(1, 1): 1.0})))]
    a = _analysis(tmp_path, "a", rows, key="triton")
    b = _analysis(tmp_path, "b", rows, key="tritonswmm")
    (key,) = _compare(a, b)
    assert key == ISABEL
    assert all(type(part) in (int, str) for part in key)


def test_depth_exactly_at_threshold_is_not_wet_and_no_cells_gives_none(tmp_path):
    rows = [(ISABEL, _fields(_depth({(1, 1): 0.1})))]
    a = _analysis(tmp_path, "a", rows, key="triton")
    b = _analysis(tmp_path, "b", rows, key="tritonswmm")
    stats = _compare(a, b)[ISABEL]
    assert stats["cells_compared"] == 0
    assert stats["wet_cells_a"] == 0
    assert stats["depth_rmse_m"] is None and stats["depth_bias_m"] is None
    assert stats["flood_area_a_m2"] == 0.0


def test_a_cell_nonfinite_in_either_analysis_is_excluded_from_every_count(tmp_path):
    depth_a = _depth({(1, 1): 1.0, (2, 2): 1.0, (3, 3): 1.0})
    elevation_a = depth_a + 8.0
    elevation_a[2, 2] = np.nan  # elevation missing, depth wet
    depth_b = _depth({(1, 1): 0.5, (2, 2): 0.5, (3, 3): 0.5})
    depth_b[3, 3] = np.nan  # depth missing
    a = _analysis(tmp_path, "a", [(ISABEL, _fields(depth_a, elevation_a))], key="triton")
    b = _analysis(tmp_path, "b", [(ISABEL, _fields(depth_b))], key="tritonswmm")
    stats = _compare(a, b)[ISABEL]
    assert stats["cells_compared"] == 1
    assert stats["wet_cells_a"] == 1 and stats["wet_cells_b"] == 1
    assert stats["depth_bias_m"] == pytest.approx(0.5)


def test_a_cell_wet_in_one_analysis_only_is_compared_and_counted(tmp_path):
    a = _analysis(tmp_path, "a", [(ISABEL, _fields(_depth({(0, 0): 2.0})))], key="triton")
    b = _analysis(tmp_path, "b", [(ISABEL, _fields(_depth({})))], key="tritonswmm")
    stats = _compare(a, b)[ISABEL]
    assert stats["cells_compared"] == 1 and stats["wet_cells_b"] == 0 and stats["wet_cells_both"] == 0
    assert stats["depth_bias_m"] == pytest.approx(2.0)
    assert stats["depth_max_abs_difference_m"] == pytest.approx(2.0)


def test_flood_area_uses_the_cell_size_of_the_grid(tmp_path):
    transform = from_origin(0.0, 8.0, 2.0, 2.0)
    rows = [(ISABEL, _fields(_depth({(1, 1): 1.0, (2, 2): 1.0})))]
    a = _analysis(tmp_path, "a", rows, key="triton", transform=transform)
    b = _analysis(tmp_path, "b", rows, key="tritonswmm", transform=transform)
    assert _compare(a, b)[ISABEL]["flood_area_a_m2"] == pytest.approx(8.0)


@pytest.mark.parametrize("bad", [float("nan"), -0.1, float("inf")])
def test_a_malformed_wet_threshold_is_refused(tmp_path, bad):
    rows = [(ISABEL, _fields(_depth({(1, 1): 1.0})))]
    a = _analysis(tmp_path, "a", rows, key="triton")
    b = _analysis(tmp_path, "b", rows, key="tritonswmm")
    with pytest.raises(ProcessingError, match="wet_threshold_m"):
        _compare(a, b, wet=bad)


def test_a_store_lacking_a_storm_the_table_lists_is_refused(tmp_path):
    rows = [(ISABEL, _fields(_depth({(1, 1): 1.0}))), (IRENE, _fields(_depth({(1, 1): 1.0})))]
    a = _analysis(tmp_path, "a", rows, key="triton")
    b = _analysis(tmp_path, "b", rows, key="tritonswmm")
    # The table of B lists an event_iloc the store does not hold.
    b.df_sims.index = pd.Index([0, 9], name="event_iloc")
    with pytest.raises(ProcessingError, match="missing storm.*event_iloc=9"):
        _compare(a, b)


def test_analyses_without_a_storm_table_or_with_different_columns_are_refused(tmp_path):
    rows = [(ISABEL, _fields(_depth({(1, 1): 1.0})))]
    a = _analysis(tmp_path, "a", rows, key="triton")
    b = _analysis(tmp_path, "b", rows, key="tritonswmm")
    no_table = SimpleNamespace(**{**vars(b), "df_sims": None})
    with pytest.raises(ProcessingError, match="df_sims"):
        _compare(a, no_table)
    relabeled = SimpleNamespace(**{**vars(b), "df_sims": b.df_sims.rename(columns={"event_id": "storm"})})
    relabeled.cfg_analysis = SimpleNamespace(weather_event_indices=["year", "event_type", "storm"])
    with pytest.raises(ProcessingError, match="different columns"):
        _compare(a, relabeled)


def test_a_storm_name_shared_across_years_is_two_storms(tmp_path):
    other = (2012, "surge", "Isabel")
    rows = [(ISABEL, _fields(_depth({(1, 1): 1.0}))), (other, _fields(_depth({(2, 2): 1.0})))]
    a = _analysis(tmp_path, "a", rows, key="triton")
    b = _analysis(tmp_path, "b", list(reversed(rows)), key="tritonswmm")
    results = _compare(a, b)
    assert set(results) == {ISABEL, other}
    assert results[ISABEL]["cells_compared"] == 1 and results[ISABEL]["depth_rmse_m"] == pytest.approx(0.0)


# --- resampling records ---------------------------------------------------------------------------------------------


def _shifted_b(tmp_path, rows, **kwargs):
    shifted = from_origin(0.5, 4.5, 1.0, 1.0)
    return shifted, _analysis(tmp_path, "b", rows, key="tritonswmm", transform=shifted, **kwargs)


def _resampled(rows, ilocs, *, transform=TRANSFORM, flip_y=False):
    xs, ys = regrid.cell_centres(transform, SHAPE)
    ds = xr.Dataset(
        {
            ELEVATION: (("event_iloc", "y", "x"), np.stack([f[0] for _, f in rows])),
            DEPTH: (("event_iloc", "y", "x"), np.stack([f[1] for _, f in rows])),
        },
        coords={"event_iloc": list(ilocs), "y": ys, "x": xs},
        attrs={"crs_wkt": CRS_.to_wkt()},
    )
    return ds.isel(y=slice(None, None, -1)) if flip_y else ds


def test_a_resampled_field_stored_south_up_is_accepted_and_values_stay_aligned(tmp_path):
    a_rows = [(ISABEL, _fields(_depth({(0, 0): 1.0})))]
    b_rows = [(ISABEL, _fields(_depth({(0, 0): 0.0})))]
    a = _analysis(tmp_path, "a", a_rows, key="triton")
    shifted, b = _shifted_b(tmp_path, b_rows)
    # The resampled B field has a wet cell at the north-west corner of A's grid, written with y ascending.
    record = {
        "source_digest": grid_digest(CRS_, shifted, SHAPE),
        "fields": _resampled([(ISABEL, _fields(_depth({(0, 0): 0.5})))], [0], flip_y=True),
    }
    stats = _compare(a, b, resampling=record)[ISABEL]
    assert stats["cells_compared"] == 1
    assert stats["depth_bias_m"] == pytest.approx(0.5)


def test_a_record_resampling_a_onto_the_grid_of_b_is_accepted_symmetrically(tmp_path):
    a_rows = [(ISABEL, _fields(_depth({(0, 0): 1.0})))]
    b_rows = [(ISABEL, _fields(_depth({(0, 0): 0.25})))]
    a = _analysis(tmp_path, "a", a_rows, key="triton")
    shifted, b = _shifted_b(tmp_path, b_rows)
    # A's resampled field on B's (shifted) grid, indexed by A's event_iloc.
    record = {
        "source_digest": grid_digest(CRS_, TRANSFORM, SHAPE),
        "fields": _resampled(a_rows, [0], transform=shifted),
    }
    stats = _compare(a, b, resampling=record)[ISABEL]
    assert stats["depth_bias_m"] == pytest.approx(0.75)


def test_a_resampled_field_is_indexed_by_the_source_analysis_event_iloc_label(tmp_path):
    a_rows = [(ISABEL, _fields(_depth({(1, 1): 1.0})))]
    b_rows = [(ISABEL, _fields(_depth({(1, 1): 0.5})))]
    a = _analysis(tmp_path, "a", a_rows, key="triton", ilocs=[3])
    shifted, b = _shifted_b(tmp_path, b_rows, ilocs=[8])
    source = grid_digest(CRS_, shifted, SHAPE)
    good = {"source_digest": source, "fields": _resampled(b_rows, [8])}
    assert _compare(a, b, resampling=good)[ISABEL]["depth_bias_m"] == pytest.approx(0.5)
    wrong_label = {"source_digest": source, "fields": _resampled(b_rows, [0])}
    with pytest.raises(ProcessingError, match="missing storm.*event_iloc=8"):
        _compare(a, b, resampling=wrong_label)


def test_a_resampled_field_missing_the_surface_variable_is_refused(tmp_path):
    rows = [(ISABEL, _fields(_depth({(1, 1): 1.0})))]
    a = _analysis(tmp_path, "a", rows, key="triton")
    shifted, b = _shifted_b(tmp_path, rows)
    fields = _resampled(rows, [0]).drop_vars(DEPTH)
    with pytest.raises(ProcessingError, match="no max_flood_depth"):
        _compare(a, b, resampling={"source_digest": grid_digest(CRS_, shifted, SHAPE), "fields": fields})


def test_a_resampled_field_on_a_grid_with_a_different_crs_is_refused(tmp_path):
    rows = [(ISABEL, _fields(_depth({(1, 1): 1.0})))]
    a = _analysis(tmp_path, "a", rows, key="triton")
    shifted, b = _shifted_b(tmp_path, rows)
    fields = _resampled(rows, [0])
    fields.attrs["crs_wkt"] = CRS.from_epsg(32618).to_wkt()
    with pytest.raises(ProcessingError, match="actual digest"):
        _compare(a, b, resampling={"source_digest": grid_digest(CRS_, shifted, SHAPE), "fields": fields})


def test_a_resampled_field_with_an_origin_shifted_a_quarter_cell_is_refused(tmp_path):
    rows = [(ISABEL, _fields(_depth({(1, 1): 1.0})))]
    a = _analysis(tmp_path, "a", rows, key="triton")
    shifted, b = _shifted_b(tmp_path, rows)
    fields = _resampled(rows, [0], transform=from_origin(0.25, 4.25, 1.0, 1.0))
    with pytest.raises(ProcessingError, match="actual digest"):
        _compare(a, b, resampling={"source_digest": grid_digest(CRS_, shifted, SHAPE), "fields": fields})


def test_a_resampled_field_with_uneven_cell_centres_is_refused(tmp_path):
    rows = [(ISABEL, _fields(_depth({(1, 1): 1.0})))]
    a = _analysis(tmp_path, "a", rows, key="triton")
    shifted, b = _shifted_b(tmp_path, rows)
    fields = _resampled(rows, [0])
    fields = fields.assign_coords(x=fields["x"].values + np.array([0.0, 0.0, 0.0, 0.3]))
    with pytest.raises(ProcessingError, match="evenly spaced"):
        _compare(a, b, resampling={"source_digest": grid_digest(CRS_, shifted, SHAPE), "fields": fields})


def test_a_resampling_record_without_fields_or_with_a_missing_path_is_refused(tmp_path):
    rows = [(ISABEL, _fields(_depth({(1, 1): 1.0})))]
    a = _analysis(tmp_path, "a", rows, key="triton")
    shifted, b = _shifted_b(tmp_path, rows)
    source = grid_digest(CRS_, shifted, SHAPE)
    with pytest.raises(ProcessingError, match="no resampled field"):
        _compare(a, b, resampling={"source_digest": source})
    with pytest.raises(ProcessingError, match="does not exist"):
        _compare(a, b, resampling={"source_digest": source, "fields": tmp_path / "nowhere.zarr"})
    with pytest.raises(ProcessingError, match="no source digest"):
        _compare(a, b, resampling={"fields": _resampled(rows, [0])})


def test_a_resampled_field_read_from_a_zarr_store_path_is_accepted(tmp_path):
    a_rows = [(ISABEL, _fields(_depth({(1, 1): 1.0})))]
    b_rows = [(ISABEL, _fields(_depth({(1, 1): 0.5})))]
    a = _analysis(tmp_path, "a", a_rows, key="triton")
    shifted, b = _shifted_b(tmp_path, b_rows)
    path = tmp_path / "resampled.zarr"
    _resampled(b_rows, [0]).to_zarr(path, consolidated=False)
    record = {"source_digest": grid_digest(CRS_, shifted, SHAPE), "fields": path}
    assert _compare(a, b, resampling=record)[ISABEL]["depth_bias_m"] == pytest.approx(0.5)


def test_a_resampled_field_stating_no_crs_is_refused(tmp_path):
    """A field with no stated CRS has no actual digest; the target CRS must not be assumed for it."""
    rows = [(ISABEL, _fields(_depth({(1, 1): 1.0})))]
    a = _analysis(tmp_path, "a", rows, key="triton")
    shifted, b = _shifted_b(tmp_path, rows)
    fields = _resampled(rows, [0])
    fields.attrs.pop("crs_wkt")
    with pytest.raises(ProcessingError):
        _compare(a, b, resampling={"source_digest": grid_digest(CRS_, shifted, SHAPE), "fields": fields})


def test_float32_depth_stored_at_the_threshold_is_not_wet(tmp_path):
    """Solver outputs are float32; a stored 0.1 is at the 0.1 m threshold, not above it."""
    depth = _depth({(1, 1): 0.1}).astype("float32")
    rows = [(ISABEL, (depth + np.float32(8.0), depth))]
    a = _analysis(tmp_path, "a", rows, key="triton")
    b = _analysis(tmp_path, "b", rows, key="tritonswmm")
    stats = _compare(a, b)[ISABEL]
    assert stats["wet_cells_a"] == 0 and stats["cells_compared"] == 0
