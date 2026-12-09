"""M10 known-answer checks K1-K3 on synthetic rasters and records. No solver runs.

Expected values are written out here from the pin's formulas (swmm_triton.h:3754-3760, 3796-3819, 1246-1309) and from
hand-chosen inputs, never read back from the code under test.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import xarray as xr

from hhemt.verification.known_answer import (
    EPS12_DOUBLE,
    K1Result,
    k1_check,
    k1_row,
    k2_bound_check,
    k2_bound_row,
    k2_check,
    k2_check_shared,
    k2_expected_flow,
    k2_row,
    k3_check,
    k3_expected_applied,
    k3_expected_stage,
    k3_hold_from_boundary,
    k3_interval_check,
    k3_no_boundary_row,
    k3_rows,
    observed_exchange_flow_m3s,
    print_aligned_mask,
)
from hhemt.verification.rows import NOT_CHECKED, NOT_VERIFIED, UNRESOLVED, VERIFIED, VerificationInputError

FT3 = 0.028316847
G = 9.81
C, D, MAXD, DX = 0.4, 1.0, 2.0, 100.0
PARAMS = dict(loss_coefficient=C, diameter_m=D, max_depth_m=MAXD, dx_m=DX)
AREA = math.pi / 4.0


def _expected(hold, new_depth, dt=1.0):
    flow, branch = k2_expected_flow(np.array([hold]), np.array([new_depth]), np.array([dt]), **PARAMS)
    return float(flow[0]), str(branch[0])


# ------------------------------------------------------------------------------------------------------------------
# K1
# ------------------------------------------------------------------------------------------------------------------


def test_k1_is_verified_below_its_tolerances_and_not_verified_above_them():
    velocity = np.array([[1e-6, 4e-4], [np.nan, 2e-5]])
    change = np.array([[1e-5, -3e-4], [2e-5, np.nan]])
    ok = k1_check(velocity, change, velocity_tolerance_ms=1e-3, depth_change_tolerance_m=1e-3)
    assert ok.verdict == VERIFIED
    assert (ok.max_velocity_ms, ok.max_depth_change_m) == (4e-4, 3e-4)
    fast = k1_check(velocity, change, velocity_tolerance_ms=3e-4, depth_change_tolerance_m=1e-3)
    assert fast.verdict == NOT_VERIFIED
    moved = k1_check(velocity, change, velocity_tolerance_ms=1e-3, depth_change_tolerance_m=2e-4)
    assert moved.verdict == NOT_VERIFIED
    at = k1_check(velocity, change, velocity_tolerance_ms=4e-4, depth_change_tolerance_m=1e-3)
    assert at.verdict == NOT_VERIFIED  # "below" is strict


def test_k1_refuses_empty_rasters_and_a_non_positive_tolerance_and_its_row_scales_by_tolerance():
    with pytest.raises(VerificationInputError):
        k1_check(np.full((2, 2), np.nan), np.zeros((2, 2)), velocity_tolerance_ms=1.0, depth_change_tolerance_m=1.0)
    with pytest.raises(VerificationInputError):
        k1_check(np.zeros(2), np.zeros(2), velocity_tolerance_ms=0.0, depth_change_tolerance_m=1.0)
    result = K1Result(2e-3, 1e-3, 1e-3, 1e-2, NOT_VERIFIED)
    row = k1_row(result, "A-K1/summary.csv")
    assert row.measured == pytest.approx(2.0) and "0.001 m/s" in row.tolerance


# ------------------------------------------------------------------------------------------------------------------
# K2
# ------------------------------------------------------------------------------------------------------------------


def test_k2_weir_is_the_signed_two_thirds_formula_for_a_wet_cell_with_the_node_at_or_below_max_depth():
    h = 0.25
    flow, branch = _expected(h, 1.0)
    assert branch == "capped" or branch == "weir"
    # dx = 100 m and dt = 1 s, so the cap does not bind: hold + flow dt / dx^2 stays far above EPS12
    assert branch == "weir"
    assert flow == pytest.approx(-(2.0 / 3.0) * C * math.pi * D * math.sqrt(2 * G * h) * h, rel=1e-12)
    assert flow == pytest.approx(-0.46384, rel=1e-4)
    # at new_depth == max_depth the weir still applies (<=)
    assert _expected(h, MAXD)[1] == "weir"


def test_k2_orifice_and_surcharge_forms_follow_the_pins_predicates():
    h = 0.25
    flow, branch = _expected(h, 2.1)  # max_depth < new_depth <= max_depth + h
    assert branch == "orifice"
    assert flow == pytest.approx(-C * AREA * math.sqrt(2 * G * (h + MAXD - 2.1)), rel=1e-12)
    assert _expected(h, MAXD + h)[1] == "orifice"  # the boundary new_depth == max_depth + h is still the orifice
    flow, branch = _expected(h, 2.5)  # new_depth > max_depth + h: sewer to surface, positive
    assert branch == "surcharge"
    assert flow == pytest.approx(C * AREA * math.sqrt(2 * G * (2.5 - MAXD - h)), rel=1e-12) and flow > 0
    # a dry cell under a surcharging node is the third case too; a dry cell under a low node moves nothing
    assert _expected(0.0, 2.5)[1] == "surcharge"
    assert _expected(0.0, 1.0) == (0.0, "none")


def test_k2_caps_the_drainage_at_the_cells_water_where_it_would_go_below_eps12():
    h, dx, dt = 0.25, 1.0, 1.0
    flow, branch = k2_expected_flow(
        np.array([h]), np.array([1.0]), np.array([dt]), loss_coefficient=C, diameter_m=D, max_depth_m=MAXD, dx_m=dx
    )
    assert str(branch[0]) == "capped"
    assert flow[0] == pytest.approx(-h * dx * dx / dt, rel=1e-12)
    # the float-build epsilon moves the threshold: a cell holding 5e-7 m with a tiny uncapped weir flow
    tiny, tiny_branch = k2_expected_flow(
        np.array([5e-7]),
        np.array([1.0]),
        np.array([1.0]),
        loss_coefficient=C,
        diameter_m=D,
        max_depth_m=MAXD,
        dx_m=1.0,
        eps12=1e-6,
    )
    assert str(tiny_branch[0]) == "capped" and tiny[0] == pytest.approx(-5e-7)


def test_k2_side_file_value_of_plus_35_315_cfs_is_a_drainage_of_one_cubic_metre_per_second():
    assert observed_exchange_flow_m3s(np.array([35.315]))[0] == pytest.approx(-1.0, rel=1e-4)
    assert observed_exchange_flow_m3s(np.array([-35.315]))[0] == pytest.approx(1.0, rel=1e-4)


def _check(q_cfs, hold, new, dt=1.0, dx=DX):
    return k2_check(
        np.atleast_1d(q_cfs),
        np.atleast_1d(hold),
        np.atleast_1d(new),
        np.atleast_1d(dt),
        loss_coefficient=C,
        diameter_m=D,
        max_depth_m=MAXD,
        dx_m=dx,
        abs_tol_m3s=1e-9,
        rel_tol=1e-6,
    )


def test_k2_passes_the_converted_signed_value_and_fails_sign_reversed_and_unconverted_values():
    h = 0.25
    expected = -(2.0 / 3.0) * C * math.pi * D * math.sqrt(2 * G * h) * h  # m3/s into the cell
    good = -expected / FT3  # what the side-file logs: positive for a drainage
    assert _check(good, h, 1.0).verdict == VERIFIED
    assert _check(-good, h, 1.0).verdict == NOT_VERIFIED  # sign reversed
    assert _check(-expected, h, 1.0).verdict == NOT_VERIFIED  # left in m3/s, never converted to ft3/s
    assert _check(good * 1.01, h, 1.0).verdict == NOT_VERIFIED


def test_k2_passes_a_capped_drainage_that_empties_the_cell():
    h, dx = 0.25, 1.0
    capped_flow = -h * dx * dx / 1.0
    result = _check(-capped_flow / FT3, h, 1.0, dx=dx)
    assert result.verdict == VERIFIED and result.n_capped == 1
    assert result.expected_flow_m3s[0] == pytest.approx(-0.25)


def test_k2_checks_each_step_and_one_wrong_step_fails_the_whole():
    hold = np.array([0.25, 0.1, 0.0])
    new = np.array([1.0, 2.05, 3.0])  # weir, orifice (2.0 < 2.05 <= 2.1), surcharge
    flows = np.array(
        [
            -(2.0 / 3.0) * C * math.pi * D * math.sqrt(2 * G * 0.25) * 0.25,
            -C * AREA * math.sqrt(2 * G * (0.1 + 2.0 - 2.05)),
            C * AREA * math.sqrt(2 * G * (3.0 - 2.0 - 0.0)),
        ]
    )
    q = -flows / FT3
    ok = k2_check(q, hold, new, np.ones(3), abs_tol_m3s=1e-9, rel_tol=1e-6, **PARAMS)
    assert ok.verdict == VERIFIED and ok.branch.tolist() == ["weir", "orifice", "surcharge"]
    q_bad = q.copy()
    q_bad[1] = 0.0
    bad = k2_check(q_bad, hold, new, np.ones(3), abs_tol_m3s=1e-9, rel_tol=1e-6, **PARAMS)
    assert bad.step_verified.tolist() == [True, False, True] and bad.verdict == NOT_VERIFIED
    assert "2 of 3" in k2_row(bad, "A-K2H/side.csv").quantity


def test_k2_refuses_negative_depths_nonpositive_steps_and_shape_mismatches():
    with pytest.raises(VerificationInputError):
        k2_expected_flow(np.array([-0.1]), np.array([1.0]), np.array([1.0]), **PARAMS)
    with pytest.raises(VerificationInputError):
        k2_expected_flow(np.array([0.1]), np.array([1.0]), np.array([0.0]), **PARAMS)
    with pytest.raises(VerificationInputError):
        k2_expected_flow(np.array([0.1, 0.2]), np.array([1.0]), np.array([1.0, 1.0]), **PARAMS)


SHARED = dict(
    loss_coefficients=np.array([0.4, 0.4]),
    diameters_m=np.array([1.0, 1.0]),
    max_depths_m=np.array([2.0, 2.0]),
)


def test_k2_shared_cell_scales_outflows_together_so_the_cell_ends_at_exactly_zero():
    h, dx, dt = 0.25, 1.0, 1.0
    weir = -(2.0 / 3.0) * C * math.pi * D * math.sqrt(2 * G * h) * h
    # both nodes drain by the weir; together they would take 2 * 0.4638 m3/s from a cell holding 0.25 m3
    expected_scale = (-(h * dx * dx / dt)) / (2 * weir)
    q = -np.array([[weir * expected_scale, weir * expected_scale]]) / FT3
    result = k2_check_shared(
        q,
        [h],
        np.array([[1.0, 1.5]]),
        [dt],
        dx_m=dx,
        abs_tol_m3s=1e-9,
        rel_tol=1e-6,
        captured_scale=[expected_scale],
        **SHARED,
    )
    assert result.verdict == VERIFIED
    assert result.expected_scale[0] == pytest.approx(expected_scale)
    assert result.expected_flow_m3s[0].sum() * dt / dx**2 + h == pytest.approx(0.0, abs=1e-12)
    assert result.expected_flow_m3s[0].tolist() == pytest.approx([-0.125, -0.125])
    wrong_scale = k2_check_shared(
        q, [h], np.array([[1.0, 1.5]]), [dt], dx_m=dx, abs_tol_m3s=1e-9, rel_tol=1e-6, captured_scale=[1.0], **SHARED
    )
    assert wrong_scale.verdict == NOT_VERIFIED and wrong_scale.scale_matches.tolist() == [False]
    unscaled = k2_check_shared(
        -np.array([[weir, weir]]) / FT3,
        [h],
        np.array([[1.0, 1.5]]),
        [dt],
        dx_m=dx,
        abs_tol_m3s=1e-9,
        rel_tol=1e-6,
        **SHARED,
    )
    assert unscaled.verdict == NOT_VERIFIED


def test_k2_shared_cell_applies_no_scale_when_the_cell_keeps_its_water_and_never_scales_inflows():
    h, dt = 0.25, 1.0
    weir = -(2.0 / 3.0) * C * math.pi * D * math.sqrt(2 * G * h) * h
    big = k2_check_shared(
        -np.array([[weir, weir]]) / FT3,
        [h],
        np.array([[1.0, 1.5]]),
        [dt],
        dx_m=100.0,
        abs_tol_m3s=1e-9,
        rel_tol=1e-6,
        **SHARED,
    )
    assert big.verdict == VERIFIED and big.expected_scale[0] == 1.0
    # node 2 surcharges (+), node 1 drains: on a 0.5 m cell only the outflow is scaled, by (0.0625 + inflow) / 0.4638,
    # which is inside (0, 1), and the cell ends at zero
    dx = 0.5
    inflow = C * AREA * math.sqrt(2 * G * (2.3 - MAXD - h))
    scale = (-(h * dx * dx / dt) - inflow) / weir
    assert 0.0 < scale < 1.0
    q = -np.array([[weir * scale, inflow]]) / FT3
    mixed = k2_check_shared(q, [h], np.array([[1.0, 2.3]]), [dt], dx_m=dx, abs_tol_m3s=1e-9, rel_tol=1e-6, **SHARED)
    assert mixed.verdict == VERIFIED
    assert mixed.expected_flow_m3s[0, 1] == pytest.approx(inflow)
    assert mixed.expected_scale[0] == pytest.approx(scale)
    assert h + mixed.expected_flow_m3s[0].sum() * dt / dx**2 == pytest.approx(0.0, abs=1e-12)
    with pytest.raises(VerificationInputError):
        k2_check_shared(
            q[:, :1],
            [h],
            np.array([[1.0]]),
            [dt],
            dx_m=dx,
            abs_tol_m3s=0,
            rel_tol=0,
            loss_coefficients=np.array([0.4]),
            diameters_m=np.array([1.0]),
            max_depths_m=np.array([2.0]),
        )


def test_k2_bound_rows_check_the_weir_bound_the_ledger_match_and_the_start_volume():
    h0, dx = 0.25, 10.0
    upper = (2.0 / 3.0) * C * math.pi * D * math.sqrt(2 * G * h0) * h0  # about 0.4638 m3/s
    drain = np.array([0.4, 0.3, 0.1])  # m3/s out of the cell, one second each
    q = drain / FT3
    kwargs = dict(
        h0_m=h0,
        loss_coefficient=C,
        diameter_m=D,
        dx_m=dx,
        abs_tol_m3=1e-9,
        rel_tol=1e-6,
        reported_max_node_depth_m=1.9,
        max_depth_m=MAXD,
    )
    ok = k2_bound_check(q, np.ones(3), np.array([2.0, 3.0]), np.array([-0.7, -0.1]), **kwargs)
    assert ok.verdict == VERIFIED and ok.total_drained_m3 == pytest.approx(0.8)
    assert ok.volume_limit_m3 == pytest.approx(h0 * dx * dx)
    assert upper > 0.4
    over = k2_bound_check(
        np.array([0.6, 0.3, 0.1]) / FT3, np.ones(3), np.array([2.0, 3.0]), np.array([-0.9, -0.1]), **kwargs
    )
    assert over.step_in_bound.tolist() == [False, True, True] and over.verdict == NOT_VERIFIED
    mismatch = k2_bound_check(q, np.ones(3), np.array([2.0, 3.0]), np.array([-0.7, -0.2]), **kwargs)
    assert mismatch.interval_matches_ledger.tolist() == [True, False] and mismatch.verdict == NOT_VERIFIED
    refilled = k2_bound_check(-q, np.ones(3), np.array([2.0, 3.0]), np.array([0.7, 0.1]), **kwargs)
    assert refilled.verdict == NOT_VERIFIED  # water entering the cell is outside the drainage bound


# ------------------------------------------------------------------------------------------------------------------
# K3
# ------------------------------------------------------------------------------------------------------------------

Z, INVERT, HEXTRA, DX3 = 1.0, 0.2, 0.01, 2.0  # dx^2 = 4 m2
SIMTIME = np.array([2.0, 4.0, 6.0, 8.0])
DT = np.full(4, 2.0)
BOUNDARY_T = np.array([0.0, 10.0])
BOUNDARY_WL = np.array([1.5, 2.5])  # WL(t) = 1.5 + 0.1 t -> 1.6, 1.8, 2.0, 2.2 at midpoints 1, 3, 5, 7
HOLD = np.array([0.6, 0.8, 1.0, 1.2])
Q_OUT = np.array([-0.4, 0.5, -2.0, -3.0])  # requests: 0.4, 0, 2.0, 3.0
REQUEST = np.array([0.4, 0.0, 2.0, 3.0])
# ample: 0.6 - 0.4 * 2 / 4 = 0.4; supply-limited: 1.0 - 2.0 * 2 / 4 = 0.0 < EPS12 -> hold dx^2 / dt = 2.0;
# 1.2 - 3.0 * 2 / 4 = -0.3 -> 1.2 * 2 = 2.4
APPLIED = np.array([0.4, 0.0, 2.0, 2.4])
STAGE = Z + HOLD


def _stage_ds(stage=STAGE, applied=APPLIED, q_out=Q_OUT):
    def two(values, other):
        return np.stack([values, np.full_like(values, other)], axis=1)

    return xr.Dataset(
        {
            "outfall_stage_m": (("swmm_step", "node_id"), two(np.asarray(stage, float), 7.0)),
            "outfall_discharge_m3s": (("swmm_step", "node_id"), two(np.asarray(q_out, float), -9.0)),
            "outfall_backflow_applied_m3s": (("swmm_step", "node_id"), two(np.asarray(applied, float), 5.0)),
        },
        coords={
            "swmm_step": np.arange(4),
            "node_id": np.array(["OF1", "OF2"], dtype=object),
            "simtime": ("swmm_step", SIMTIME),
            "dt": ("swmm_step", DT),
        },
    )


def _k3(ds=None, hold=HOLD, evaluated=(True, False, True, False), **kw):
    args = dict(
        hold_m=hold,
        z_cell_m=Z,
        invert_m=INVERT,
        hextra_m=HEXTRA,
        dx_m=DX3,
        evaluated=np.array(evaluated),
        stage_tol_m=1e-9,
        applied_abs_tol_m3s=1e-9,
        applied_rel_tol=1e-9,
    )
    args.update(kw)
    return k3_check(_stage_ds() if ds is None else ds, "OF1", **args)


def test_k3_hold_comes_from_the_boundary_file_at_the_step_midpoint_and_the_dem():
    hold = k3_hold_from_boundary(SIMTIME, DT, BOUNDARY_T, BOUNDARY_WL, Z)
    assert hold.tolist() == pytest.approx([0.6, 0.8, 1.0, 1.2])
    below = k3_hold_from_boundary(SIMTIME, DT, BOUNDARY_T, BOUNDARY_WL, 1.9)  # a cell above the early tide stays dry
    assert below.tolist() == pytest.approx([0.0, 0.0, 0.1, 0.3])
    with pytest.raises(VerificationInputError, match="cover"):
        k3_hold_from_boundary(SIMTIME + 5.0, DT, BOUNDARY_T, BOUNDARY_WL, Z)


def test_k3_expected_stage_uses_hold_against_hextra_never_the_recorded_stage():
    stage = k3_expected_stage(np.array([0.0, 0.009, 0.01, 0.5]), Z, INVERT, HEXTRA)
    assert stage.tolist() == pytest.approx([INVERT, INVERT, Z + 0.01, Z + 0.5])


def test_k3_applied_backflow_is_the_request_with_ample_supply_and_hold_dx2_over_dt_when_limited():
    applied, limited = k3_expected_applied(REQUEST, HOLD, DT, dx_m=DX3)
    assert applied.tolist() == pytest.approx(APPLIED.tolist())
    assert limited.tolist() == [False, False, True, True]
    # a request that leaves exactly EPS12 or more is ample: 0.5 - 1.0 * 2 / 4 = 0
    edge, edge_limited = k3_expected_applied(np.array([1.0]), np.array([0.5]), np.array([2.0]), dx_m=DX3)
    assert edge_limited.tolist() == [True] and edge[0] == pytest.approx(0.5 * 4 / 2)
    assert EPS12_DOUBLE == 1e-12


def test_k3_print_aligned_records_are_those_whose_step_starts_at_a_print_time():
    mask = print_aligned_mask(SIMTIME, DT, np.array([0.0, 4.0, 8.0]), tol_s=1e-6)
    assert mask.tolist() == [True, False, True, False]


def test_k3_verifies_correct_stage_and_backflow_on_print_aligned_records():
    r = _k3()
    assert (r.n_evaluated, r.n_requested, r.n_supply_limited) == (2, 2, 1)
    assert (r.stage_verdict, r.backflow_verdict, r.supply_limited_verdict) == (VERIFIED, VERIFIED, VERIFIED)
    assert r.max_applied_error_m3s == pytest.approx(0.0, abs=1e-12)
    rows = k3_rows(r, "A-K3/outfall_stage.bin", stage_tol_m=1e-9, applied_tol_text="1e-9 abs + 1e-9 rel")
    assert [row.verdict for row in rows] == [VERIFIED, VERIFIED, VERIFIED]


def test_k3_a_recorded_zero_applied_against_ample_supply_fails():
    applied = APPLIED.copy()
    applied[0] = 0.0  # request 0.4 with 0.6 m of supply, nothing taken
    r = _k3(_stage_ds(applied=applied))
    assert r.backflow_verdict == NOT_VERIFIED and r.supply_limited_verdict == VERIFIED
    assert r.max_applied_error_m3s == pytest.approx(0.4)


def test_k3_a_biased_stage_fails_and_wet_dry_is_decided_by_hold_not_by_the_stage():
    biased = STAGE.copy()
    biased[0] += 0.1
    assert _k3(_stage_ds(stage=biased)).stage_verdict == NOT_VERIFIED
    # hold 0.005 < hextra: the dry rule gives the invert even though the recorded stage claims a wet surface
    hold = HOLD.copy()
    hold[0] = 0.005
    wet_claim = _k3(_stage_ds(stage=STAGE), hold=hold)
    assert wet_claim.expected_stage_m[0] == pytest.approx(INVERT)
    assert wet_claim.stage_verdict == NOT_VERIFIED
    stage = STAGE.copy()
    stage[0] = INVERT
    assert (
        _k3(
            _stage_ds(stage=stage, applied=np.array([0.0, 0.0, 2.0, 2.4]), q_out=np.array([0.0, 0.5, -2.0, -3.0])),
            hold=hold,
        ).stage_verdict
        == VERIFIED
    )


def test_k3_a_replenished_cell_that_loses_no_net_depth_still_passes():
    # the cell's depth is the same at every step (held level and edge fluxes refill it); only the law is judged
    hold = np.full(4, 0.9)
    request = np.array([0.4, 0.4, 0.4, 0.4])
    applied, _ = k3_expected_applied(request, hold, DT, dx_m=DX3)
    ds = _stage_ds(stage=Z + hold, applied=applied, q_out=-request)
    r = _k3(ds, hold=hold, evaluated=(True, True, True, True))
    assert r.backflow_verdict == VERIFIED and r.stage_verdict == VERIFIED
    assert r.supply_limited_verdict == NOT_CHECKED  # ample supply throughout


def test_k3_with_no_nonzero_request_is_not_checked_and_never_verified():
    ds = _stage_ds(applied=np.zeros(4), q_out=np.array([0.5, 0.0, 1.0, 2.0]))
    r = _k3(ds)
    assert r.n_requested == 0
    assert r.backflow_verdict == NOT_CHECKED and r.supply_limited_verdict == NOT_CHECKED
    assert r.stage_verdict == VERIFIED
    rows = k3_rows(r, "A-K3/outfall_stage.bin", stage_tol_m=1e-9, applied_tol_text="tol")
    assert rows[1].verdict == NOT_CHECKED and "non-zero request" in rows[1].reason
    assert rows[2].verdict == NOT_CHECKED and "supply-limited" in rows[2].reason


def test_k3_with_no_evaluated_record_has_no_stage_verdict():
    r = _k3(evaluated=(False, False, False, False))
    assert r.stage_verdict == NOT_CHECKED and r.backflow_verdict == NOT_CHECKED


def test_k3_records_off_the_print_grid_are_consistency_records_that_never_carry_a_verdict():
    r = _k3()
    # records 1 and 3 are not evaluated: their stage (1.8, 2.2) differs from the invert, so they can be checked
    assert r.consistency_checkable.tolist() == [False, True, False, True]
    assert r.consistency_applied_agrees.tolist() == [True, True, True, True]
    # a stage equal to the invert cannot separate wet from dry, so that record is not checkable
    stage = STAGE.copy()
    stage[1] = INVERT
    assert _k3(_stage_ds(stage=stage)).consistency_checkable.tolist() == [False, False, False, True]
    # an invert above z_cell + hextra cannot separate them either
    assert not _k3(invert_m=1.5).consistency_checkable.any()
    # and a consistency disagreement is reported there but does not change a verdict
    applied = APPLIED.copy()
    applied[3] = 0.0
    off = _k3(_stage_ds(applied=applied))
    assert off.consistency_applied_agrees.tolist() == [True, True, True, False]
    assert off.backflow_verdict == VERIFIED


def test_k3_interval_sums_match_the_ledger_negated_backflow_and_deficit():
    kwargs = dict(abs_tol_m3=1e-9, rel_tol=1e-9)
    # print intervals end at 4 and 8; applied volume 0.4*2 + 0 = 0.8 and (2.0 + 2.4)*2 = 8.8; unmet (3-2.4)*2 + 0 = 1.2
    ledger_backflow = np.array([-0.8, -8.8])
    ledger_deficit = np.array([0.0, 1.2])
    ok = k3_interval_check(
        SIMTIME, DT, APPLIED, REQUEST, np.array([4.0, 8.0]), ledger_backflow, ledger_deficit, **kwargs
    )
    assert ok.verdict == VERIFIED
    assert ok.applied_volume_m3.tolist() == pytest.approx([0.8, 8.8])
    assert ok.deficit_volume_m3.tolist() == pytest.approx([0.0, 1.2])
    positive = k3_interval_check(
        SIMTIME, DT, APPLIED, REQUEST, np.array([4.0, 8.0]), -ledger_backflow, ledger_deficit, **kwargs
    )
    assert positive.verdict == NOT_VERIFIED  # the ledger term is signed into the domain, so it is the negative
    wrong_deficit = k3_interval_check(
        SIMTIME, DT, APPLIED, REQUEST, np.array([4.0, 8.0]), ledger_backflow, np.array([0.0, 0.2]), **kwargs
    )
    assert wrong_deficit.verdict == NOT_VERIFIED
    with pytest.raises(VerificationInputError, match="after the last print"):
        k3_interval_check(
            SIMTIME, DT, APPLIED, REQUEST, np.array([4.0, 6.0]), ledger_backflow, ledger_deficit, **kwargs
        )


def test_k3_names_the_examined_outfalls_when_none_is_a_boundary_cell():
    row = k3_no_boundary_row({"OF2": False, "OF1": False}, "A-K3/outfalls.csv")
    assert row.verdict == NOT_CHECKED and "OF1, OF2" in row.reason
    with pytest.raises(VerificationInputError):
        k3_no_boundary_row({"OF1": True}, "A-K3/outfalls.csv")


def test_k2_bound_is_unresolved_when_the_node_exceeded_its_max_depth_and_says_so_in_its_row():
    q = np.array([0.4, 0.3, 0.1]) / FT3
    kwargs = dict(h0_m=0.25, loss_coefficient=C, diameter_m=D, dx_m=10.0, abs_tol_m3=0.0021, rel_tol=0.0007)
    args = (q, np.ones(3), np.array([2.0, 3.0]), np.array([-0.7, -0.1]))
    below = k2_bound_check(*args, reported_max_node_depth_m=1.9, max_depth_m=MAXD, **kwargs)
    assert below.verdict == VERIFIED and below.node_within_max_depth is True
    surcharged = k2_bound_check(*args, reported_max_node_depth_m=2.4, max_depth_m=MAXD, **kwargs)
    assert surcharged.verdict == UNRESOLVED and surcharged.node_within_max_depth is False
    row = k2_bound_row(surcharged, "A-K2/side.csv")
    assert row.verdict == UNRESOLVED and "0.0021" in row.tolerance and "0.0007" in row.tolerance
    assert "max depth" in k2_bound_row(below, "A-K2/side.csv").tolerance


def test_k2_bound_requires_the_node_depth_inputs_so_an_unknown_node_depth_cannot_verify_it():
    q = np.array([0.4, 0.3, 0.1]) / FT3
    kwargs = dict(h0_m=0.25, loss_coefficient=C, diameter_m=D, dx_m=10.0, abs_tol_m3=0.0021, rel_tol=0.0007)
    args = (q, np.ones(3), np.array([2.0, 3.0]), np.array([-0.7, -0.1]))
    with pytest.raises(TypeError):
        k2_bound_check(*args, **kwargs)
    with pytest.raises(TypeError):
        k2_bound_check(*args, reported_max_node_depth_m=1.0, **kwargs)
    with pytest.raises(TypeError):
        k2_bound_check(*args, max_depth_m=MAXD, **kwargs)
