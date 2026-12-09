"""M6 step series and M7 Courant refinement on synthetic levels and synthetic decoded captures. No solver runs."""

from __future__ import annotations

import math

import numpy as np
import pytest
import xarray as xr

from hhemt.verification.numerics import (
    LevelSeries,
    convergence_row,
    coupling_interval_sensitivity,
    courant_convergence,
    nonconvergence,
    step_series,
)
from hhemt.verification.rows import NOT_VERIFIED, UNRESOLVED, VERIFIED, VerificationInputError


def _courant(values, quantity="max flood depth"):
    return LevelSeries(kind="courant", quantity=quantity, values=values)


def test_geometrically_shrinking_differences_give_a_ratio_above_one():
    result = courant_convergence(_courant({0.5: 10.0, 0.25: 6.0, 0.125: 5.0}))
    assert (result.d1, result.d2) == (4.0, 1.0)
    assert result.ratio == 4.0
    assert convergence_row(result, "A-CONV/summary.csv").verdict == VERIFIED


def test_equal_differences_give_a_ratio_of_exactly_one_and_are_not_verified():
    result = courant_convergence(_courant({0.5: 10.0, 0.25: 8.0, 0.125: 6.0}))
    assert result.ratio == 1.0
    assert convergence_row(result, "A-CONV/summary.csv").verdict == NOT_VERIFIED


def test_the_ratio_uses_absolute_differences_so_a_sign_flip_does_not_change_it():
    result = courant_convergence(_courant({0.5: 10.0, 0.25: 12.0, 0.125: 11.5}))
    assert (result.d1, result.d2, result.ratio) == (2.0, 0.5, 4.0)


def test_degenerate_levels_give_inf_for_a_zero_d2_and_nan_when_nothing_moves():
    assert courant_convergence(_courant({0.5: 1.0, 0.25: 2.0, 0.125: 2.0})).ratio == math.inf
    flat = courant_convergence(_courant({0.5: 3.0, 0.25: 3.0, 0.125: 3.0}))
    assert math.isnan(flat.ratio)
    # no ratio exists for a scalar that does not move, so M7 decides nothing
    assert convergence_row(flat, "A-CONV/summary.csv").verdict == UNRESOLVED


@pytest.mark.parametrize(
    "values",
    [
        {0.5: 1.0},
        {0.5: 1.0, 0.25: 2.0},
        {0.5: 1.0, 0.125: 2.0},
        {0.25: 1.0, 0.125: 2.0},
        {0.5: 1.0, 0.25: 2.0, 0.125: 3.0, 0.0625: 4.0},
        {0.5: 1.0, 0.25: 2.0, 0.1: 3.0},
        {0.5: 1.0, 0.25: float("nan"), 0.125: 3.0},
    ],
)
def test_a_series_that_is_not_exactly_the_three_courant_levels_is_refused_never_given_a_ratio(values):
    with pytest.raises(VerificationInputError):
        courant_convergence(_courant(values))


def test_coupling_interval_series_are_sensitivity_and_refused_by_the_convergence_function():
    series = LevelSeries(kind="coupling_interval", quantity="max flood depth", values={1: 10.0, 2: 9.0, 4: 7.0})
    with pytest.raises(VerificationInputError, match="sensitivity"):
        courant_convergence(series)
    result = coupling_interval_sensitivity(series)
    assert "sensitivity" in result.label
    assert result.reference_interval == 1.0
    assert result.difference_from_reference == {1.0: 0.0, 2.0: -1.0, 4.0: -3.0}
    assert result.max_abs_difference == 3.0
    with pytest.raises(VerificationInputError):
        coupling_interval_sensitivity(_courant({0.5: 1.0, 0.25: 2.0, 0.125: 3.0}))
    with pytest.raises(VerificationInputError):
        coupling_interval_sensitivity(LevelSeries("coupling_interval", "q", {1: 1.0}))


def _limiter(dt, reason, rank, row, col):
    n = len(dt)
    return xr.Dataset(
        {
            "dt_limiter_dt": ("step", np.array(dt, dtype=float)),
            "dt_limiter_reason": ("step", np.array(reason, dtype="int32")),
            "dt_limiter_rank": ("step", np.array(rank, dtype="int32")),
            "dt_limiter_row": ("step", np.array(row, dtype="int32")),
            "dt_limiter_col": ("step", np.array(col, dtype="int32")),
        },
        coords={"step": np.arange(n)},
    )


def test_step_series_reports_the_realised_distribution_and_the_limiting_cell_share():
    # 6 steps: four cell-limited (three by cell (0,5,3), one by (1,7,1)), one clipped to a print, one init_dt
    ds = _limiter(
        dt=[1.0, 2.0, 2.0, 4.0, 3.0, 8.0],
        reason=[0, 0, 0, 0, 1, 2],
        rank=[0, 0, 0, 1, 0, 0],
        row=[5, 5, 5, 7, 0, 0],
        col=[3, 3, 3, 1, 0, 0],
    )
    s = step_series(ds)
    assert s.n_steps == 6
    assert (s.dt_min_s, s.dt_max_s) == (1.0, 8.0)
    assert s.dt_median_s == 2.5 and s.dt_mean_s == pytest.approx(20.0 / 6)
    assert s.reason_fraction == {
        "cell_limited": pytest.approx(4 / 6),
        "clipped_to_print_instant": pytest.approx(1 / 6),
        "init_dt_fallback": pytest.approx(1 / 6),
    }
    top = s.limiting_cells.iloc[0]
    assert (top["rank"], top["row"], top["col"], top["n_steps"]) == (0, 5, 3, 3)
    assert s.top_cell_share == pytest.approx(0.75)
    assert s.limiting_cells["share"].sum() == pytest.approx(1.0)


def test_step_series_with_no_cell_limited_step_has_no_share_and_an_empty_cell_table():
    s = step_series(_limiter([1.0, 2.0], [1, 2], [0, 0], [0, 0], [0, 0]))
    assert math.isnan(s.top_cell_share) and s.limiting_cells.empty
    with pytest.raises(VerificationInputError):
        step_series(_limiter([], [], [], [], []))


def test_nonconvergence_counts_steps_with_a_node_left_unconverged():
    ds = xr.Dataset(
        {
            "swmm_step_nonconverged_nodes": ("swmm_step", np.array([0, 2, 0, 5], dtype="int32")),
            "swmm_step_trials": ("swmm_step", np.array([3, 8, 4, 8], dtype="int32")),
        }
    )
    r = nonconvergence(ds)
    assert (r.n_steps, r.n_nonconverged_steps, r.fraction_nonconverged) == (4, 2, 0.5)
    assert (r.max_nonconverged_nodes, r.total_nonconverged_entries) == (5, 7)
    assert (r.mean_trials, r.max_trials) == (5.75, 8)
