"""M6 step series and M7 Courant refinement on synthetic levels and synthetic decoded captures. No solver runs."""

from __future__ import annotations

import math

import numpy as np
import pytest
import xarray as xr

from hhemt.verification.ledger import node_closure
from hhemt.verification.numerics import (
    InterventionPair,
    LevelSeries,
    OpenLoopArm,
    co_location,
    co_location_row,
    convergence_row,
    coupling_interval_sensitivity,
    courant_convergence,
    intervention_harm_rows,
    missing_pair_rows,
    nonconvergence,
    nonconvergence_diagnostic_row,
    step_series,
)
from hhemt.verification.rows import (
    DIAGNOSTIC,
    NOT_CHECKED,
    NOT_VERIFIED,
    UNRESOLVED,
    VERIFIED,
    VerificationInputError,
)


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


def _arm(label, closure, steps):
    return OpenLoopArm(label, np.asarray(closure, dtype="float64"), np.asarray(steps, dtype="int64"))


def _pair(base, arm, base_steps=(2, 2), arm_steps=(1, 1)):
    return InterventionPair(
        intervention="MAX_TRIALS",
        base_value=8.0,
        intervention_value=32.0,
        base=_arm("MAX_TRIALS=8", base, base_steps),
        intervention_arm=_arm("MAX_TRIALS=32", arm, arm_steps),
        node_ids=("J1", "J2"),
    )


def test_a_base_arm_carrying_the_error_is_not_verified_and_an_arm_adding_it_is_unresolved():
    tolerance = np.array([1.0, 1.0])
    removed = intervention_harm_rows(_pair([4.0, 0.0], [1.0, 0.0]), tolerance_m3=tolerance, evidence_path="A/pairs.csv")
    assert [row.verdict for row in removed] == [NOT_VERIFIED, VERIFIED]
    assert removed[0].measured == 4.0 and "MAX_TRIALS 8 -> 32" in removed[0].quantity
    added = intervention_harm_rows(_pair([1.0, 0.0], [4.0, 0.0]), tolerance_m3=tolerance, evidence_path="A/pairs.csv")
    assert [row.verdict for row in added] == [UNRESOLVED, VERIFIED]
    assert added[0].measured == 4.0


def test_a_pair_that_moves_the_closure_inside_the_tolerance_verifies_the_intervention():
    rows = intervention_harm_rows(
        _pair([4.0, 0.0], [4.0, 0.0]), tolerance_m3=np.array([1.0, 1.0]), evidence_path="A/pairs.csv"
    )
    assert [row.verdict for row in rows] == [VERIFIED, VERIFIED]


def test_a_node_whose_non_converged_count_the_intervention_does_not_lower_is_not_checked():
    rows = intervention_harm_rows(
        _pair([4.0, 0.0], [1.0, 0.0], base_steps=(2, 2), arm_steps=(2, 1)),
        tolerance_m3=np.array([1.0, 1.0]),
        evidence_path="A/pairs.csv",
    )
    assert rows[0].verdict == NOT_CHECKED and "does not lower" in rows[0].reason
    assert rows[1].verdict == VERIFIED


def test_no_tolerance_leaves_every_node_not_checked():
    rows = intervention_harm_rows(_pair([4.0, 0.0], [1.0, 0.0]), tolerance_m3=None, evidence_path="A/pairs.csv")
    assert [row.verdict for row in rows] == [NOT_CHECKED, NOT_CHECKED]
    assert all("no node tolerance" in row.reason for row in rows)


def test_the_pair_refuses_a_single_value_and_an_arm_that_does_not_match_the_node_list():
    with pytest.raises(VerificationInputError, match="declares no intervention"):
        InterventionPair(
            "MAX_TRIALS",
            8.0,
            8.0,
            OpenLoopArm("a", np.zeros(2), np.zeros(2, dtype="int64")),
            OpenLoopArm("b", np.zeros(2), np.zeros(2, dtype="int64")),
            ("J1", "J2"),
        )
    with pytest.raises(VerificationInputError, match="for 2 nodes"):
        InterventionPair(
            "MAX_TRIALS",
            8.0,
            32.0,
            OpenLoopArm("a", np.zeros(1), np.zeros(1, dtype="int64")),
            OpenLoopArm("b", np.zeros(2), np.zeros(2, dtype="int64")),
            ("J1", "J2"),
        )


def test_the_pair_refuses_the_direction_dr13_does_not_pair():
    # DR-13 pairs MAX_TRIALS raised and HEAD_TOLERANCE lowered; the opposite direction grades a pair
    # whose harm reading means the reverse of what it says.
    a = OpenLoopArm("a", np.zeros(2), np.zeros(2, dtype="int64"))
    b = OpenLoopArm("b", np.zeros(2), np.zeros(2, dtype="int64"))
    with pytest.raises(VerificationInputError, match="MAX_TRIALS raised"):
        InterventionPair("MAX_TRIALS", 32.0, 8.0, a, b, ("J1", "J2"))
    with pytest.raises(VerificationInputError, match="HEAD_TOLERANCE lowered"):
        InterventionPair("HEAD_TOLERANCE", 1e-3, 1e-2, a, b, ("J1", "J2"))
    relaxed = InterventionPair("HEAD_TOLERANCE", 1e-2, 1e-3, a, b, ("J1", "J2"))
    assert relaxed.name == "HEAD_TOLERANCE 0.01 -> 0.001"


def test_every_event_node_and_intervention_without_a_pair_reads_not_checked():
    rows = missing_pair_rows(
        {"E1": [_pair([0.0, 0.0], [0.0, 0.0])]},
        events=("E1", "E2"),
        node_ids=("J1", "J2"),
        interventions=("MAX_TRIALS", "HEAD_TOLERANCE"),
        evidence_path="A/pairs.csv",
    )
    assert len(rows) == 6 and all(row.verdict == NOT_CHECKED for row in rows)
    assert "HEAD_TOLERANCE" in rows[0].quantity and "E1" in rows[0].quantity


def _volume(dv, inflow, nodes=("J1", "J2")):
    zero = np.zeros(np.shape(dv))
    return xr.Dataset(
        {
            "node_dv_m3": (("timestep", "node_id"), np.asarray(dv, dtype="float64")),
            "node_volume_change_m3": (("timestep", "node_id"), zero),
            "link_storage_m3": (("timestep", "node_id"), zero),
            "inflow_volume_m3": (("timestep", "node_id"), np.asarray(inflow, dtype="float64")),
            "outflow_volume_m3": (("timestep", "node_id"), zero),
        },
        coords={"timestep": np.arange(np.shape(dv)[0]), "node_id": np.asarray(nodes, dtype=object)},
    )


def test_co_location_crosses_the_non_converged_nodes_with_the_nodes_missing_their_tolerance():
    grade = node_closure(_volume([[0.0, 0.5]], [[1.0, 1.0]]), abs_floor_m3=0.0, k=0.0)
    apart = co_location(np.array([3, 0]), grade)
    assert (apart.nonconverged_node_ids, apart.over_tolerance_node_ids) == (("J1",), ("J2",))
    assert (apart.n_both, apart.share_both) == (0, 0.0)
    overlapping = co_location(np.array([1, 1]), grade)
    assert (overlapping.n_both, overlapping.share_both) == (1, 0.5)
    assert co_location_row(overlapping, "A/rpt").verdict == DIAGNOSTIC
    with pytest.raises(VerificationInputError, match="one non-negative whole number"):
        co_location(np.array([1.0, 0.0]), grade)


def test_the_non_convergence_share_is_reported_as_a_diagnostic_with_no_verdict():
    ds = xr.Dataset(
        {
            "swmm_step_nonconverged_nodes": ("swmm_step", np.array([0, 2, 0, 5], dtype="int32")),
            "swmm_step_trials": ("swmm_step", np.array([3, 8, 4, 8], dtype="int32")),
        }
    )
    row = nonconvergence_diagnostic_row(nonconvergence(ds), "A/swmm_step_diag.bin")
    assert (row.verdict, row.measured, row.reason) == (DIAGNOSTIC, 0.5, None)
