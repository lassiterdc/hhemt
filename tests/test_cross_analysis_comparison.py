"""AC-K2-1: cross-analysis comparison, joined by storm and refused on missing storms or shifted grids."""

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
TRANSFORM = from_origin(0.0, 4.0, 1.0, 1.0)
SHAPE = (4, 4)
SHIFTED_TRANSFORM = from_origin(0.5, 4.5, 1.0, 1.0)
BASE_TERRAIN = 8.0
ISABEL = (2003, "surge", "Isabel")
IRENE = (2011, "surge", "Irene")


def _depth_pattern(shape: tuple[int, int], offset: tuple[int, int]) -> np.ndarray:
    """Two wet cells on an otherwise jointly dry grid."""
    pattern = np.zeros(shape, dtype="float64")
    row, col = offset
    pattern[row + 1, col + 1] = 1.0
    pattern[row + 2, col + 2] = 0.4
    return pattern


def _second_depth_pattern(shape: tuple[int, int], offset: tuple[int, int]) -> np.ndarray:
    pattern = np.zeros(shape, dtype="float64")
    row, col = offset
    pattern[row + 1, col + 1] = 0.5
    pattern[row + 1, col + 2] = 2.0
    return pattern


def _surface(depth: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return depth + BASE_TERRAIN, depth


def _make_analysis(tmp_path, name: str, rows, *, key: str, transform=TRANSFORM, shape=SHAPE):
    """An analysis stub whose surface group holds each listed storm's elevation and depth on its grid."""
    rows = list(rows)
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
    df = pd.DataFrame(
        [{"year": storm[0], "event_type": storm[1], "event_id": storm[2]} for storm, _ in rows],
        index=pd.Index(range(len(rows)), name="event_iloc"),
    )
    analysis = SimpleNamespace(
        _system=SimpleNamespace(cfg_system=cfg),
        analysis_paths=SimpleNamespace(analysis_dir=analysis_dir, analysis_datatree_zarr=store),
        df_sims=df,
        cfg_analysis=SimpleNamespace(weather_event_indices=list(comparison.STORM_KEY_COLUMNS)),
    )
    _write_fields(analysis, key, transform, shape, [fields for _, fields in rows])
    return analysis


def _write_fields(analysis, key: str, transform, shape, fields) -> None:
    xs, ys = regrid.cell_centres(transform, shape)
    elevations = np.stack([elevation for elevation, _ in fields], axis=0)
    depths = np.stack([depth for _, depth in fields], axis=0)
    ds = xr.Dataset(
        {
            comparison.WATER_SURFACE_ELEVATION: (("event_iloc", "y", "x"), elevations),
            comparison.FLOOD_DEPTH: (("event_iloc", "y", "x"), depths),
        },
        coords={"event_iloc": list(range(len(fields))), "y": ys, "x": xs},
        attrs={"common_grid_id": grid_digest(CRS_, transform, shape)},
    )
    store = analysis.analysis_paths.analysis_datatree_zarr
    store.parent.mkdir(parents=True, exist_ok=True)
    ds.to_zarr(store, group=comparison._group_of(key).lstrip("/"), mode="a", consolidated=False)


def _fields_dataset(transform, shape, event_ilocs, fields, *, crs=CRS_) -> xr.Dataset:
    xs, ys = regrid.cell_centres(transform, shape)
    elevations = np.stack([elevation for elevation, _ in fields], axis=0)
    depths = np.stack([depth for _, depth in fields], axis=0)
    return xr.Dataset(
        {
            comparison.WATER_SURFACE_ELEVATION: (("event_iloc", "y", "x"), elevations),
            comparison.FLOOD_DEPTH: (("event_iloc", "y", "x"), depths),
        },
        coords={"event_iloc": list(event_ilocs), "y": ys, "x": xs},
        attrs={"crs_wkt": crs.to_wkt()},
    )


def _pair(shape=SHAPE, *, offset=(0, 0), rows=None):
    """Storm rows for two analyses on one grid with the same storms in the same order."""
    rows = [ISABEL, IRENE] if rows is None else rows
    a_rows = [(storm, _surface(_depth_pattern(shape, offset))) for storm in rows]
    b_rows = [(storm, _surface(_second_depth_pattern(shape, offset))) for storm in rows]
    return a_rows, b_rows


def _written_pair(tmp_path, a_rows, b_rows, *, a_transform=TRANSFORM, b_transform=TRANSFORM, shape=SHAPE):
    analysis_a = _make_analysis(tmp_path, "a", a_rows, key="triton", transform=a_transform, shape=shape)
    analysis_b = _make_analysis(tmp_path, "b", b_rows, key="tritonswmm", transform=b_transform, shape=shape)
    return analysis_a, analysis_b


def _record(fields, source_digest, destination_digest=None, field_digest=None):
    return comparison.ResamplingRecord(
        source_digest=source_digest,
        destination_digest=destination_digest,
        field_digest=field_digest,
        fields=fields,
    )


EXPECTED_DEPTH_DIFFERENCES = np.array([0.5, -2.0, 0.4])


def _assert_expected_statistics(stats):
    assert stats["cells_compared"] == 3
    assert stats["wet_cells_a"] == 2
    assert stats["wet_cells_b"] == 2
    assert stats["wet_cells_both"] == 1
    assert stats["flood_area_a_m2"] == pytest.approx(2.0)
    assert stats["flood_area_b_m2"] == pytest.approx(2.0)
    assert stats["depth_bias_m"] == pytest.approx(EXPECTED_DEPTH_DIFFERENCES.mean())
    assert stats["depth_rmse_m"] == pytest.approx(np.sqrt(np.mean(EXPECTED_DEPTH_DIFFERENCES**2)))
    assert stats["depth_max_abs_difference_m"] == pytest.approx(2.0)
    assert stats["elevation_bias_m"] == pytest.approx(EXPECTED_DEPTH_DIFFERENCES.mean())


# --- joining, ordering and the statistics ---------------------------------------------------------------------------


def test_permuted_storm_order_gives_equal_results(tmp_path):
    a_rows, b_rows = _pair()
    analysis_a, analysis_b = _written_pair(tmp_path, a_rows, b_rows)
    expected = comparison.compare_analyses(analysis_a, "triton", analysis_b, "tritonswmm", wet_threshold_m=0.1)

    analysis_a_permuted = _make_analysis(tmp_path, "a_permuted", list(reversed(a_rows)), key="triton")
    analysis_b_permuted = _make_analysis(tmp_path, "b_permuted", [b_rows[1], b_rows[0]], key="tritonswmm")
    actual = comparison.compare_analyses(
        analysis_a_permuted, "triton", analysis_b_permuted, "tritonswmm", wet_threshold_m=0.1
    )

    assert set(actual) == {ISABEL, IRENE}
    assert actual == expected
    for stats in expected.values():
        _assert_expected_statistics(stats)


def test_a_storm_missing_from_either_analysis_is_refused(tmp_path):
    a_rows, b_rows = _pair(rows=[ISABEL, IRENE])
    analysis_a = _make_analysis(tmp_path, "a", a_rows, key="triton")
    analysis_b_missing = _make_analysis(
        tmp_path, "b_missing", [row for row in b_rows if row[0] != ISABEL], key="tritonswmm"
    )
    with pytest.raises(ProcessingError, match="missing.*Isabel"):
        comparison.compare_analyses(analysis_a, "triton", analysis_b_missing, "tritonswmm", wet_threshold_m=0.1)

    analysis_a_missing = _make_analysis(tmp_path, "a_missing", [row for row in a_rows if row[0] != IRENE], key="triton")
    analysis_b_full = _make_analysis(tmp_path, "b_full", b_rows, key="tritonswmm")
    with pytest.raises(ProcessingError, match="missing.*Irene"):
        comparison.compare_analyses(analysis_a_missing, "triton", analysis_b_full, "tritonswmm", wet_threshold_m=0.1)


def test_a_duplicated_storm_is_refused(tmp_path):
    depth_a = _depth_pattern(SHAPE, (0, 0))
    depth_b = _second_depth_pattern(SHAPE, (0, 0))
    analysis_a = _make_analysis(tmp_path, "a", [(ISABEL, _surface(depth_a)), (ISABEL, _surface(depth_a))], key="triton")
    analysis_b = _make_analysis(tmp_path, "b", [(ISABEL, _surface(depth_b))], key="tritonswmm")
    with pytest.raises(ProcessingError, match="duplicate storm.*Isabel"):
        comparison.compare_analyses(analysis_a, "triton", analysis_b, "tritonswmm", wet_threshold_m=0.1)


def test_padding_with_jointly_dry_cells_leaves_statistics_unchanged(tmp_path):
    a_rows, b_rows = _pair()
    analysis_a, analysis_b = _written_pair(tmp_path, a_rows, b_rows)
    expected = comparison.compare_analyses(analysis_a, "triton", analysis_b, "tritonswmm", wet_threshold_m=0.1)

    padded_transform = from_origin(-1.0, 5.0, 1.0, 1.0)
    padded_shape = (6, 6)
    padded_a_rows = []
    padded_b_rows = []
    for (storm, (elev_a, depth_a)), (_, (elev_b, depth_b)) in zip(a_rows, b_rows, strict=True):
        padded_elev_a = np.full(padded_shape, BASE_TERRAIN, dtype="float64")
        padded_elev_a[1:5, 1:5] = elev_a
        padded_depth_a = np.zeros(padded_shape, dtype="float64")
        padded_depth_a[1:5, 1:5] = depth_a
        padded_a_rows.append((storm, (padded_elev_a, padded_depth_a)))
        padded_elev_b = np.full(padded_shape, BASE_TERRAIN, dtype="float64")
        padded_elev_b[1:5, 1:5] = elev_b
        padded_depth_b = np.zeros(padded_shape, dtype="float64")
        padded_depth_b[1:5, 1:5] = depth_b
        padded_b_rows.append((storm, (padded_elev_b, padded_depth_b)))
    padded_a = _make_analysis(
        tmp_path, "a_padded", padded_a_rows, key="triton", transform=padded_transform, shape=padded_shape
    )
    padded_b = _make_analysis(
        tmp_path, "b_padded", padded_b_rows, key="tritonswmm", transform=padded_transform, shape=padded_shape
    )

    actual = comparison.compare_analyses(padded_a, "triton", padded_b, "tritonswmm", wet_threshold_m=0.1)

    assert actual == expected


# --- grids and resampling records ----------------------------------------------------------------------------------


def _shifted_pair(tmp_path):
    a_rows, b_rows = _pair()
    analysis_a, analysis_b = _written_pair(tmp_path, a_rows, b_rows, b_transform=SHIFTED_TRANSFORM)
    return analysis_a, analysis_b, a_rows, b_rows


def test_a_half_cell_shifted_grid_is_refused_without_a_resampling_record(tmp_path):
    analysis_a, analysis_b, _, _ = _shifted_pair(tmp_path)
    with pytest.raises(ProcessingError, match="pass a resampling record"):
        comparison.compare_analyses(analysis_a, "triton", analysis_b, "tritonswmm", wet_threshold_m=0.1)


def test_a_self_consistent_b_to_b_record_compared_against_a_is_refused(tmp_path):
    analysis_a, analysis_b, _, b_rows = _shifted_pair(tmp_path)
    digest_b = grid_digest(CRS_, SHIFTED_TRANSFORM, SHAPE)
    fields = _fields_dataset(SHIFTED_TRANSFORM, SHAPE, [0, 1], [fields for _, fields in b_rows])
    record = _record(fields, digest_b, digest_b, digest_b)

    with pytest.raises(ProcessingError, match="resampled field's actual digest.*differs from analysis_a"):
        comparison.compare_analyses(
            analysis_a, "triton", analysis_b, "tritonswmm", resampling=record, wet_threshold_m=0.1
        )


def test_the_digest_stated_in_the_record_is_not_trusted(tmp_path):
    analysis_a, analysis_b, _, b_rows = _shifted_pair(tmp_path)
    digest_a = grid_digest(CRS_, TRANSFORM, SHAPE)
    digest_b = grid_digest(CRS_, SHIFTED_TRANSFORM, SHAPE)
    # The record claims destination A, but its field still lies on B's grid.
    fields = _fields_dataset(SHIFTED_TRANSFORM, SHAPE, [0, 1], [fields for _, fields in b_rows])
    record = _record(fields, digest_b, digest_a, digest_a)

    with pytest.raises(ProcessingError, match="actual digest.*differs.*actual digest"):
        comparison.compare_analyses(
            analysis_a, "triton", analysis_b, "tritonswmm", resampling=record, wet_threshold_m=0.1
        )


def test_a_resampled_field_actually_on_the_other_grid_is_accepted_and_used(tmp_path):
    a_rows, b_rows = _pair()
    analysis_a, analysis_b = _written_pair(tmp_path, a_rows, list(reversed(b_rows)), b_transform=SHIFTED_TRANSFORM)
    digest_b = grid_digest(CRS_, SHIFTED_TRANSFORM, SHAPE)
    # The resampled field lies on A's grid and follows B's event_iloc order: reversed, so IRENE at 0 and ISABEL at 1.
    irene_depth = np.zeros(SHAPE, dtype="float64")
    irene_depth[1, 1] = 1.0
    resampled = [_surface(irene_depth), _surface(_second_depth_pattern(SHAPE, (0, 0)))]
    fields = _fields_dataset(TRANSFORM, SHAPE, [0, 1], resampled)
    # Deliberately state B's digest as the destination: acceptance follows the field's actual digest.
    record = _record(fields, digest_b, digest_b, digest_b)

    results = comparison.compare_analyses(
        analysis_a, "triton", analysis_b, "tritonswmm", resampling=record, wet_threshold_m=0.1
    )

    assert set(results) == {ISABEL, IRENE}
    _assert_expected_statistics(results[ISABEL])
    assert results[IRENE]["cells_compared"] == 2
    assert results[IRENE]["depth_bias_m"] == pytest.approx(0.2)
    assert results[IRENE]["depth_rmse_m"] == pytest.approx(np.sqrt(0.08))


def test_a_resampling_record_naming_neither_analysis_is_refused(tmp_path):
    analysis_a, analysis_b, _, b_rows = _shifted_pair(tmp_path)
    digest_a = grid_digest(CRS_, TRANSFORM, SHAPE)
    fields = _fields_dataset(TRANSFORM, SHAPE, [0, 1], [fields for _, fields in b_rows])
    record = _record(fields, "0" * 64, digest_a)
    with pytest.raises(ProcessingError, match="source digest.*neither"):
        comparison.compare_analyses(
            analysis_a, "triton", analysis_b, "tritonswmm", resampling=record, wet_threshold_m=0.1
        )


def test_a_resampled_field_stating_no_crs_is_refused(tmp_path):
    a_rows, b_rows = _pair()
    analysis_a, analysis_b = _written_pair(tmp_path, a_rows, b_rows, b_transform=SHIFTED_TRANSFORM)
    fields = _fields_dataset(TRANSFORM, SHAPE, [0, 1], [fields for _, fields in b_rows])
    fields.attrs.pop("crs_wkt")
    record = _record(fields, grid_digest(CRS_, SHIFTED_TRANSFORM, SHAPE))
    with pytest.raises(ProcessingError, match="states no CRS"):
        comparison.compare_analyses(
            analysis_a, "triton", analysis_b, "tritonswmm", resampling=record, wet_threshold_m=0.1
        )


def test_a_float32_depth_stored_at_the_threshold_is_not_wet(tmp_path):
    depth = np.zeros(SHAPE, dtype="float32")
    depth[0, 0] = np.float32(0.1)
    rows = [(ISABEL, (depth + np.float32(BASE_TERRAIN), depth))]
    analysis_a = _make_analysis(tmp_path, "a", rows, key="triton")
    analysis_b = _make_analysis(tmp_path, "b", rows, key="tritonswmm")
    stats = comparison.compare_analyses(analysis_a, "triton", analysis_b, "tritonswmm", wet_threshold_m=0.1)[ISABEL]
    assert stats["wet_cells_a"] == 0
    assert stats["cells_compared"] == 0
