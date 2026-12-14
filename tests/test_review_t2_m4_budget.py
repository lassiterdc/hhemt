"""M4 per-interval budget grade and the signed, time-ordered local grade (design decision DR-7). No solver runs."""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

from hhemt.verification.agreement import (
    d8_downstream,
    local_grade,
    m4_rows,
    surface_budget,
    surface_budget_row,
    upstream_event_summary,
)
from hhemt.verification.rows import (
    NOT_CHECKED,
    NOT_VERIFIED,
    VERIFIED,
    VerificationInputError,
)

INF = np.inf
NAN = np.nan
# A one-row strip of five cells draining east: 0 -> 1 -> 2 -> 3 -> 4, and cell 4 is the pit.
STRIP_DOWNSTREAM = np.array([1, 2, 3, 4, 4])
NEVER = np.full((1, 5), INF)


def _strip(**cells):
    """Return a (1, 5) event-time grid that is ``inf`` (recorded, never) except at the given cells (``c1=50.0``)."""
    grid = NEVER.copy()
    for name, value in cells.items():
        grid[0, int(name.lstrip("c"))] = value
    return grid


def _grade(diff, divergence, flooding, intake):
    return local_grade(diff, divergence, flooding, intake, STRIP_DOWNSTREAM, top_fraction=0.2)


# Cell 4 is the largest-difference cell, so with top_fraction 0.2 of five cells it is the one cell graded.
DEEPER = np.array([[0.0, 0.01, 0.02, 0.03, 0.5]])
SHALLOWER = -DEEPER
DIVERGES_AT_100 = np.full((1, 5), 100.0)


def test_a_deeper_cell_with_only_prior_intake_fails_the_local_grade():
    grade = _grade(DEEPER, DIVERGES_AT_100, NEVER, _strip(c1=50.0))
    assert grade.verdict == NOT_VERIFIED and (grade.n_failed, grade.n_passed) == (1, 0)


def test_a_deeper_cell_with_prior_flooding_upstream_passes_and_a_shallower_one_needs_intake_instead():
    assert _grade(DEEPER, DIVERGES_AT_100, _strip(c1=50.0), NEVER).verdict == VERIFIED
    # the same record read for a shallower cell is the wrong sign: it needs intake, not flooding
    assert _grade(SHALLOWER, DIVERGES_AT_100, _strip(c1=50.0), NEVER).verdict == NOT_VERIFIED
    assert _grade(SHALLOWER, DIVERGES_AT_100, NEVER, _strip(c1=50.0)).verdict == VERIFIED


def test_exchange_after_the_divergence_or_downstream_of_the_cell_does_not_explain_it():
    assert _grade(DEEPER, DIVERGES_AT_100, _strip(c1=150.0), NEVER).verdict == NOT_VERIFIED
    assert _grade(DEEPER, DIVERGES_AT_100, _strip(c1=100.0), NEVER).verdict == NOT_VERIFIED  # strictly before
    # cell 2 diverges; flooding at cell 4 lies below it on the flow path, outside its contributing area
    diff = np.array([[0.0, 0.01, 0.5, 0.03, 0.02]])
    assert _grade(diff, DIVERGES_AT_100, _strip(c4=50.0), NEVER).verdict == NOT_VERIFIED
    assert _grade(diff, DIVERGES_AT_100, _strip(c0=50.0), NEVER).verdict == VERIFIED


def test_a_cell_with_no_recorded_timing_reads_not_checked_not_verified():
    no_divergence = DIVERGES_AT_100.copy()
    no_divergence[0, 4] = NAN
    grade = _grade(DEEPER, no_divergence, _strip(c1=50.0), NEVER)
    assert grade.verdict == NOT_CHECKED and grade.n_not_checked == 1 and grade.reason
    # unrecorded exchange in the area with no recorded qualifying event leaves the cell undecided, never failed
    assert _grade(DEEPER, DIVERGES_AT_100, _strip(c0=NAN), NEVER).verdict == NOT_CHECKED
    # a recorded qualifying event decides it whatever else in the area is unrecorded
    assert _grade(DEEPER, DIVERGES_AT_100, _strip(c0=NAN, c1=50.0), NEVER).verdict == VERIFIED


def test_a_failing_cell_is_never_offset_by_passing_cells():
    diff = np.array([[0.0, 0.0, 0.0, 0.4, 0.5]])  # cells 4 and 3 graded
    flooding = _strip(c0=50.0)  # lies upstream of both
    both = local_grade(diff, DIVERGES_AT_100, flooding, NEVER, STRIP_DOWNSTREAM, top_fraction=0.4)
    assert (both.n_passed, both.n_failed) == (2, 0) and both.verdict == VERIFIED
    diverges = DIVERGES_AT_100.copy()
    diverges[0, 3] = 10.0  # cell 3 diverges before the flooding at cell 0
    mixed = local_grade(diff, diverges, flooding, NEVER, STRIP_DOWNSTREAM, top_fraction=0.4)
    assert (mixed.n_passed, mixed.n_failed) == (1, 1) and mixed.verdict == NOT_VERIFIED


def test_the_graded_cells_are_the_largest_absolute_differences_and_at_least_one():
    diff = np.array([[0.1, -0.9, 0.2, 0.3, 0.0]])
    grade = local_grade(diff, DIVERGES_AT_100, NEVER, NEVER, STRIP_DOWNSTREAM, top_fraction=0.4)
    assert list(grade.cell_index) == [1, 3]
    assert len(local_grade(diff, DIVERGES_AT_100, NEVER, NEVER, STRIP_DOWNSTREAM, top_fraction=0.01).cell_index) == 1
    with pytest.raises(VerificationInputError, match="non-zero"):
        local_grade(np.zeros((1, 5)), DIVERGES_AT_100, NEVER, NEVER, STRIP_DOWNSTREAM)
    with pytest.raises(VerificationInputError, match="top_fraction"):
        local_grade(diff, DIVERGES_AT_100, NEVER, NEVER, STRIP_DOWNSTREAM, top_fraction=0.0)


def test_upstream_summary_follows_branching_flow_and_counts_unrecorded_cells_in_the_area():
    # cells 0 and 1 join at 2, which drains to the pit 3
    downstream = np.array([2, 2, 3, 3])
    earliest, unrecorded = upstream_event_summary(downstream, np.array([5.0, 7.0, INF, NAN]))
    assert list(earliest) == [5.0, 7.0, 5.0, 5.0]
    assert list(unrecorded) == [0, 0, 0, 1]
    with pytest.raises(VerificationInputError, match="cycle"):
        upstream_event_summary(np.array([1, 0]), np.array([1.0, 2.0]))


def _balance(storage, exchange=None, backflow=None, runoff=0.0, inflow=0.0, clamp=0.0):
    storage = np.asarray(storage, dtype=float)
    zero = np.zeros_like(storage)
    data = {
        "d_storage_m3": storage,
        "runoff_m3": zero + runoff,
        "inflow_m3": zero + inflow,
        "extbc_m3": zero,
        "clamp_m3": zero + clamp,
        "edge_west_m3": zero,
        "edge_east_m3": zero,
        "edge_south_m3": zero,
        "edge_north_m3": zero,
    }
    if exchange is not None:
        data["swmm_exchange_m3"] = np.asarray(exchange, dtype=float)
    if backflow is not None:
        data["outfall_backflow_m3"] = np.asarray(backflow, dtype=float)
    return xr.Dataset({k: ("timestep", v) for k, v in data.items()})


COUPLED = _balance([10.0, 19.0], exchange=[3.0, 5.0], backflow=[1.0, 0.0], runoff=2.0, inflow=1.0)
TRITON_ONLY = _balance([6.0, 14.0], runoff=2.0, inflow=1.0)


def test_the_budget_closes_when_exchange_backflow_boundary_and_rain_account_for_the_surface_difference():
    budget = surface_budget(COUPLED, TRITON_ONLY, abs_tol_m3=1e-6, rel_tol=0.0)
    assert list(budget.surface_difference_m3) == [4.0, 5.0]
    assert list(budget.terms_m3["swmm_exchange"]) == [3.0, 5.0]
    assert list(budget.terms_m3["outfall_backflow"]) == [1.0, 0.0]
    assert budget.verdict == VERIFIED and budget.max_abs_interval_residual_m3 == 0.0


def test_a_surface_difference_the_terms_do_not_account_for_fails_the_budget_in_that_interval():
    unaccounted = _balance([10.0, 20.5], exchange=[3.0, 5.0], backflow=[1.0, 0.0], runoff=2.0, inflow=1.0)
    budget = surface_budget(unaccounted, TRITON_ONLY, abs_tol_m3=1e-6, rel_tol=0.0)
    assert budget.verdict == NOT_VERIFIED and budget.max_abs_interval_residual_m3 == pytest.approx(1.5)
    assert surface_budget(unaccounted, TRITON_ONLY, abs_tol_m3=2.0, rel_tol=0.0).verdict == VERIFIED
    # a clamped volume is a term of its own: the budget closes on it and names it, rather than hiding it
    clamped = _balance([10.0, 20.5], exchange=[3.0, 5.0], backflow=[1.0, 0.0], runoff=2.0, inflow=1.0, clamp=[0.0, 1.5])
    closed = surface_budget(clamped, TRITON_ONLY, abs_tol_m3=1e-6, rel_tol=0.0)
    assert closed.verdict == VERIFIED and closed.terms_m3["clamp"].tolist() == [0.0, 1.5]


def test_budget_refuses_mismatched_runs_and_a_triton_only_balance_with_sewer_water():
    with pytest.raises(VerificationInputError, match="same, non-zero number"):
        surface_budget(COUPLED, _balance([6.0]), abs_tol_m3=0.0, rel_tol=0.0)
    with_sewer = _balance([6.0, 14.0], exchange=[1.0, 0.0], runoff=2.0, inflow=1.0)
    with pytest.raises(VerificationInputError, match="sewer exchange"):
        surface_budget(COUPLED, with_sewer, abs_tol_m3=0.0, rel_tol=0.0)
    with pytest.raises(VerificationInputError, match="lacks the column"):
        surface_budget(COUPLED.drop_vars("runoff_m3"), TRITON_ONLY, abs_tol_m3=0.0, rel_tol=0.0)
    with pytest.raises(VerificationInputError, match="negative"):
        surface_budget(COUPLED, TRITON_ONLY, abs_tol_m3=-1.0, rel_tol=0.0)


def test_a_closing_budget_with_a_failing_local_grade_reports_both_rows_separately():
    budget = surface_budget(COUPLED, TRITON_ONLY, abs_tol_m3=1e-6, rel_tol=0.0)
    failing_local = _grade(DEEPER, DIVERGES_AT_100, NEVER, _strip(c1=50.0))
    budget_row, local_row = m4_rows(budget, failing_local, "m4/coupled_vs_triton.json")
    assert budget_row == surface_budget_row(budget, "m4/coupled_vs_triton.json")
    assert (budget_row.verdict, local_row.verdict) == (VERIFIED, NOT_VERIFIED)
    assert budget_row.quantity != local_row.quantity and local_row.measured == 1
    unchecked = _grade(DEEPER, np.full((1, 5), NAN), NEVER, NEVER)
    _, nc_row = m4_rows(budget, unchecked, "m4/coupled_vs_triton.json")
    assert nc_row.verdict == NOT_CHECKED and nc_row.reason and nc_row.measured is None


def test_d8_downstream_routes_a_tilted_plane_downhill():
    pytest.importorskip("pyflwdir")
    dem = np.tile(np.arange(5.0, 0.0, -1.0), (3, 1))  # elevation falls toward the east
    downstream = d8_downstream(dem)
    index = np.arange(dem.size).reshape(dem.shape)
    inland = index[:, :-1].ravel()
    assert np.all(downstream[inland] % dem.shape[1] == inland % dem.shape[1] + 1)
    with pytest.raises(VerificationInputError, match="two-dimensional"):
        d8_downstream(np.zeros(4))
