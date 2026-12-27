"""Reviewer's tests for chunk 1b.1, the verification measure package (design C2, DR-5 to DR-9, DR-11).

Every input here is synthetic and differs from the coder's. Tests named FINDING fail on the reviewed commit; the rest
pin behaviour the review checked and found correct, with numbers computed independently of the code under test. No
solver runs.
"""

from __future__ import annotations

import inspect
import math

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from hhemt.coupling_exchange import FT3_TO_M3_FACTOR
from hhemt.verification import agreement, known_answer, ledger, neutrality, numerics, rows
from hhemt.verification.agreement import difference_row, field_agreement, outfall_transfer
from hhemt.verification.known_answer import (
    k2_bound_check,
    k2_bound_row,
    k2_check,
    k2_check_shared,
    k2_row,
    k2_shared_cell_expected,
    k3_check,
)
from hhemt.verification.ledger import domain_ledger
from hhemt.verification.neutrality import neutrality as m9_neutrality
from hhemt.verification.numerics import LevelSeries, convergence_row, courant_convergence
from hhemt.verification.rows import (
    DIAGNOSTIC,
    NOT_APPLICABLE,
    NOT_CHECKED,
    NOT_VERIFIED,
    UNRESOLVED,
    VERDICTS,
    VERIFIED,
    ResultRow,
    VerificationInputError,
    event_table,
)

pytestmark = pytest.mark.contract("verification-measures")

G = 9.81


# ---------------------------------------------------------------------------------------------------------------------
# Check 2: every tolerance is a required argument
# ---------------------------------------------------------------------------------------------------------------------


def _public_functions():
    out = []
    for module in (rows, ledger, agreement, numerics, neutrality, known_answer):
        for name in getattr(module, "__all__", ()):
            obj = getattr(module, name)
            if inspect.isfunction(obj):
                out.append(obj)
    return out


def _tolerance_cases():
    return [
        (fn, name, param)
        for fn in _public_functions()
        for name, param in inspect.signature(fn).parameters.items()
        if "tol" in name
    ]


def test_the_tolerance_arguments_are_found_so_the_checks_below_are_not_vacuous():
    names = {fn.__name__ for fn, _, _ in _tolerance_cases()}
    assert {
        "domain_ledger",
        "swmm_continuity",
        "exchange_conservation",
        "difference_row",
        "k1_check",
        "k2_check",
        "k2_check_shared",
        "k2_bound_check",
        "k3_check",
        "k3_interval_check",
        "print_aligned_mask",
    } <= names


@pytest.mark.parametrize("fn,name,param", _tolerance_cases(), ids=lambda v: getattr(v, "__name__", None) or str(v))
def test_a_tolerance_has_no_default_and_omitting_it_is_a_type_error(fn, name, param):
    assert param.default is inspect.Parameter.empty, f"{fn.__name__}({name}) has a default"
    others = {
        n: None
        for n, p in inspect.signature(fn).parameters.items()
        if n != name and p.default is inspect.Parameter.empty and p.kind is not inspect.Parameter.VAR_KEYWORD
    }
    with pytest.raises(TypeError, match=name):
        fn(**others)


# ---------------------------------------------------------------------------------------------------------------------
# DR-9: a row states its tolerance, value included, before the measured value is read
# ---------------------------------------------------------------------------------------------------------------------


def test_FINDING_k2_bound_row_carries_the_tolerance_values_it_was_judged_against():
    q_cfs = np.array([1.0, 0.8, 0.6])  # ft3/s, positive surface to sewer
    dt = np.array([10.0, 10.0, 10.0])
    drained = float((q_cfs * FT3_TO_M3_FACTOR * dt).sum())
    result = k2_bound_check(
        q_cfs,
        dt,
        np.array([30.0]),
        np.array([-drained]),
        h0_m=0.5,
        loss_coefficient=0.6,
        diameter_m=1.2,
        dx_m=10.0,
        abs_tol_m3=0.0123,
        rel_tol=0.0456,
        reported_max_node_depth_m=1.0,
        max_depth_m=2.0,
    )
    assert result.verdict == VERIFIED
    row = k2_bound_row(result, "A-K2/exchange.bin")
    assert "0.0123" in row.tolerance and "0.0456" in row.tolerance


def test_FINDING_k2_shared_cell_row_carries_the_tolerance_values_it_was_judged_against():
    hold = np.array([0.3, 0.3])
    depths = np.array([[0.1, 0.1], [0.1, 0.1]])
    dt = np.array([1.0, 1.0])
    kw = dict(
        loss_coefficients=np.array([0.6, 0.5]),
        diameters_m=np.array([1.2, 1.0]),
        max_depths_m=np.array([2.0, 2.0]),
        dx_m=10.0,
    )
    flows, _ = k2_shared_cell_expected(hold, depths, dt, **kw)
    result = k2_check_shared(-flows / FT3_TO_M3_FACTOR, hold, depths, dt, abs_tol_m3s=0.0071, rel_tol=0.0033, **kw)
    assert result.verdict == VERIFIED
    row = k2_row(result, "A-K2H/exchange.bin")
    assert "0.0071" in row.tolerance and "0.0033" in row.tolerance


# ---------------------------------------------------------------------------------------------------------------------
# Check 3: a measure that decided nothing never reports VERIFIED
# ---------------------------------------------------------------------------------------------------------------------


def test_FINDING_k2_with_no_step_in_a_flow_branch_verifies_nothing_so_it_is_not_verified_true():
    zeros = np.zeros(3)
    result = k2_check(
        zeros,
        zeros,  # a dry cell every step
        np.full(3, 0.1),  # the node stays below max depth, so the pin's branch is "none"
        np.ones(3),
        loss_coefficient=0.6,
        diameter_m=1.2,
        max_depth_m=2.0,
        dx_m=10.0,
        abs_tol_m3s=1e-9,
        rel_tol=0.0,
    )
    assert set(result.branch.tolist()) == {"none"}
    assert result.verdict in (UNRESOLVED, NOT_CHECKED)


def test_FINDING_k2_shared_cell_with_no_step_in_a_flow_branch_is_not_verified_true():
    result = k2_check_shared(
        np.zeros((2, 2)),
        np.zeros(2),
        np.full((2, 2), 0.1),
        np.ones(2),
        loss_coefficients=np.array([0.6, 0.5]),
        diameters_m=np.array([1.2, 1.0]),
        max_depths_m=np.array([2.0, 2.0]),
        dx_m=10.0,
        abs_tol_m3s=1e-9,
        rel_tol=0.0,
    )
    assert result.verdict in (UNRESOLVED, NOT_CHECKED)


def test_FINDING_m7_with_nothing_moving_across_the_levels_has_no_ratio_and_is_not_verified_true():
    flat = courant_convergence(LevelSeries("courant", "flooded cells", {0.5: 7.0, 0.25: 7.0, 0.125: 7.0}))
    assert math.isnan(flat.ratio)
    assert convergence_row(flat, "A-CONV/summary.csv").verdict in (UNRESOLVED, NOT_CHECKED)


def test_FINDING_a_numpy_float32_nan_measured_value_is_refused_like_a_float_nan():
    with pytest.raises(VerificationInputError):
        ResultRow("M1", "q", VERIFIED, "e", "t", np.float32("nan"), "a/b.csv")


# ---------------------------------------------------------------------------------------------------------------------
# M9 reading (DR-7): off against on
# ---------------------------------------------------------------------------------------------------------------------


def test_FINDING_m9_a_treatment_shift_inside_the_repeat_scatter_is_unresolved_not_not_verified():
    # Repeats scatter by 1.0 in both treatments and the on treatment sits 0.5 below the off treatment on either repeat
    # pairing (0 vs -0.5, 1 vs 0.5), so the effect, 0.5, is hidden by the noise, 1.0. The largest of the four cross
    # pairs adds the off scatter to the shift (|1 - (-0.5)| = 1.5) and claims an effect beyond the noise.
    r = m9_neutrality("q", np.array([0.0]), np.array([1.0]), np.array([-0.5]), np.array([0.5]))
    assert (r.within_off, r.within_on) == (1.0, 1.0)
    assert r.verdict == UNRESOLVED


def test_m9_exact_identity_and_a_clear_effect_on_inputs_the_coder_did_not_use():
    same = np.array([[1.5, -2.0], [0.25, 9.0]])
    assert m9_neutrality("q", same, same, same, same).verdict == VERIFIED
    clear = m9_neutrality("q", same, same + 1e-3, same + 5.0, same + 5.0 + 2e-3)
    assert clear.verdict == NOT_VERIFIED


# ---------------------------------------------------------------------------------------------------------------------
# M1
# ---------------------------------------------------------------------------------------------------------------------


def _balance(storage, runoff):
    n = len(storage)
    zero = np.zeros(n)
    data = {
        "d_storage_m3": np.array(storage, dtype=float),
        "runoff_m3": np.array(runoff, dtype=float),
        "inflow_m3": zero,
        "extbc_m3": zero,
        "clamp_m3": zero,
        "swmm_exchange_m3": zero,
        "edge_west_m3": zero,
        "edge_east_m3": zero,
        "edge_south_m3": zero,
        "edge_north_m3": zero,
        "residual_m3": zero,
    }
    return xr.Dataset(
        {k: ("timestep", v) for k, v in data.items()}, coords={"time_s": ("timestep", np.arange(n) + 1.0)}
    )


def test_m1_residual_is_storage_minus_terms_and_opposite_interval_errors_do_not_cancel_the_verdict():
    result = domain_ledger(_balance([10.5, 9.5], [10.0, 10.0]), family="coupled", abs_tol_m3=0.1, rel_tol=0.0)
    assert result.interval_residual_m3.tolist() == pytest.approx([0.5, -0.5])
    assert result.residual_m3 == pytest.approx(0.0, abs=1e-12)
    assert result.verdict == NOT_VERIFIED


def test_m1_edge_fluxes_enter_the_residual_each_with_its_own_sign():
    balance = _balance([4.0], [5.0])
    balance["edge_west_m3"] = ("timestep", np.array([-2.0]))
    balance["edge_north_m3"] = ("timestep", np.array([1.0]))
    result = domain_ledger(balance, family="triton_only", abs_tol_m3=1e-12, rel_tol=0.0)
    assert result.residual_m3 == pytest.approx(0.0, abs=1e-12) and result.verdict == VERIFIED
    assert result.terms_m3["edge_west_m3"] == -2.0 and result.terms_m3["edge_north_m3"] == 1.0


# ---------------------------------------------------------------------------------------------------------------------
# M4 and M5
# ---------------------------------------------------------------------------------------------------------------------


def test_m4_statistics_and_extent_on_a_field_the_coder_did_not_use():
    a = field_agreement(np.array([0.0, 0.2, 0.6]), np.array([0.1, 0.0, 0.7]), wet_threshold_m=0.15)
    assert a.depth.bias == pytest.approx(0.0, abs=1e-12)
    assert a.depth.mae == pytest.approx(0.4 / 3) and a.depth.rmse == pytest.approx(math.sqrt(0.02))
    assert (a.wet_reference, a.wet_other, a.both_wet) == (2, 1, 1) and a.csi == pytest.approx(0.5)


def test_m4_difference_row_judges_the_largest_difference_and_states_the_tolerance():
    diff = agreement.difference_statistics([0.0, 1.0], [0.0, 1.25])
    ok = difference_row("M4", "depth", diff, max_abs_tolerance=0.3, unit="m", evidence_path="a.nc")
    bad = difference_row("M4", "depth", diff, max_abs_tolerance=0.2, unit="m", evidence_path="a.nc")
    assert (ok.verdict, bad.verdict) == (VERIFIED, NOT_VERIFIED) and "0.2 m" in bad.tolerance


def _stage_ds(stage, simtime, dt):
    stage = np.asarray(stage, dtype=float)[:, None]
    return xr.Dataset(
        {"outfall_stage_m": (("swmm_step", "node_id"), stage)},
        coords={
            "swmm_step": np.arange(len(simtime)),
            "node_id": np.array(["OF9"], dtype=object),
            "simtime": ("swmm_step", np.asarray(simtime, dtype=float)),
            "dt": ("swmm_step", np.asarray(dt, dtype=float)),
        },
    )


def test_m5_two_hops_on_inputs_the_coder_did_not_use():
    t = outfall_transfer(
        _stage_ds([2.6, 4.1], simtime=[20.0, 40.0], dt=[20.0, 20.0]),  # midpoints 10 s and 30 s
        "OF9",
        forcing_time_s=np.array([0.0, 40.0]),
        forcing_level_m=np.array([2.0, 4.0]),  # 2.5 and 3.5 at the midpoints
        surface_time_s=np.array([0.0, 10.0, 30.0, 40.0]),
        surface_m=np.array([2.0, 2.7, 3.9, 4.0]),  # 2.7 and 3.9 at the midpoints
    )
    assert t.forcing_to_surface.bias == pytest.approx(0.3) and t.forcing_to_surface.max_abs == pytest.approx(0.4)
    assert t.surface_to_stage.bias == pytest.approx(0.05) and t.surface_to_stage.max_abs == pytest.approx(0.2)


# ---------------------------------------------------------------------------------------------------------------------
# M10: K2 and K3 formulas recomputed here from the design text
# ---------------------------------------------------------------------------------------------------------------------

C, D, MAXD, DX = 0.6, 1.2, 2.0, 10.0
AREA = math.pi * D * D / 4


@pytest.mark.parametrize(
    "hold,new_depth,expected,branch",
    [
        (0.04, 0.5, -(2 / 3) * C * math.pi * D * math.sqrt(2 * G * 0.04) * 0.04, "weir"),
        (0.04, MAXD, -(2 / 3) * C * math.pi * D * math.sqrt(2 * G * 0.04) * 0.04, "weir"),  # at max depth: still weir
        (0.04, 2.03, -C * AREA * math.sqrt(2 * G * (0.04 + MAXD - 2.03)), "orifice"),
        (0.04, 2.1, C * AREA * math.sqrt(2 * G * (2.1 - MAXD - 0.04)), "surcharge"),
        (0.0, 2.5, C * AREA * math.sqrt(2 * G * (2.5 - MAXD)), "surcharge"),
        (0.0, 0.5, 0.0, "none"),
    ],
)
def test_k2_expected_flow_matches_the_design_formulas_at_the_pins_predicates(hold, new_depth, expected, branch):
    flow, label = known_answer.k2_expected_flow(
        np.array([hold]),
        np.array([new_depth]),
        np.array([1.0]),
        loss_coefficient=C,
        diameter_m=D,
        max_depth_m=MAXD,
        dx_m=DX,
    )
    assert flow[0] == pytest.approx(expected, rel=1e-12, abs=1e-15)
    assert label[0] == branch


def test_k2_capped_drainage_is_minus_hold_dx2_over_dt_and_the_uncapped_weir_value_fails_there():
    hold, dt = 1e-4, 1.0e4  # the weir would drain 6.7e-4 m of water over dt but the cell holds 1e-4 m
    cap = -hold * DX * DX / dt
    kw = dict(loss_coefficient=C, diameter_m=D, max_depth_m=MAXD, dx_m=DX, abs_tol_m3s=1e-12, rel_tol=0.0)
    args = (np.array([hold]), np.array([0.5]), np.array([dt]))
    ok = k2_check(np.array([-cap / FT3_TO_M3_FACTOR]), *args, **kw)
    assert ok.branch.tolist() == ["capped"] and ok.expected_flow_m3s[0] == pytest.approx(cap)
    assert ok.verdict == VERIFIED
    weir = -(2 / 3) * C * math.pi * D * math.sqrt(2 * G * hold) * hold
    assert k2_check(np.array([-weir / FT3_TO_M3_FACTOR]), *args, **kw).verdict == NOT_VERIFIED


def _k3_ds(stage, discharge, applied, simtime, dt):
    col = lambda v: np.asarray(v, dtype=float)[:, None]  # noqa: E731
    return xr.Dataset(
        {
            "outfall_stage_m": (("swmm_step", "node_id"), col(stage)),
            "outfall_discharge_m3s": (("swmm_step", "node_id"), col(discharge)),
            "outfall_backflow_applied_m3s": (("swmm_step", "node_id"), col(applied)),
        },
        coords={
            "swmm_step": np.arange(len(stage)),
            "node_id": np.array(["OF7"], dtype=object),
            "simtime": ("swmm_step", np.asarray(simtime, dtype=float)),
            "dt": ("swmm_step", np.asarray(dt, dtype=float)),
        },
    )


Z, INVERT, HEXTRA = 1.0, -0.5, 0.001
K3_HOLD = np.array([0.5, 0.01, 0.0, 0.3])
K3_Q_OUT = np.array([-2.0, -5.0, -1.0, 0.0])  # requests 2, 5, 1, 0 m3/s; dt 10 s and dx 10 m, so hold dx^2/dt = 10 hold
K3_STAGE = np.array([1.5, 1.01, INVERT, 1.3])
K3_APPLIED = np.array([2.0, 0.1, 0.0, 0.0])  # ample, limited (10 * 0.01), limited (10 * 0), none


def _k3(applied=K3_APPLIED, stage=K3_STAGE, evaluated=(True, True, True, True)):
    ds = _k3_ds(stage, K3_Q_OUT, applied, [10.0, 20.0, 30.0, 40.0], [10.0] * 4)
    return k3_check(
        ds,
        "OF7",
        hold_m=K3_HOLD,
        z_cell_m=Z,
        invert_m=INVERT,
        hextra_m=HEXTRA,
        dx_m=DX,
        evaluated=np.array(evaluated),
        stage_tol_m=1e-9,
        applied_abs_tol_m3s=1e-9,
        applied_rel_tol=0.0,
    )


def test_k3_ample_and_supply_limited_records_verify_and_the_counts_are_reported():
    r = _k3()
    assert (r.stage_verdict, r.backflow_verdict, r.supply_limited_verdict) == (VERIFIED, VERIFIED, VERIFIED)
    assert (r.n_evaluated, r.n_requested, r.n_supply_limited) == (4, 3, 2)
    assert r.expected_applied_m3s.tolist() == pytest.approx([2.0, 0.1, 0.0, 0.0])
    assert r.expected_stage_m.tolist() == pytest.approx([1.5, 1.01, INVERT, 1.3])


def test_k3_a_limited_record_that_took_the_whole_request_fails_the_supply_limited_branch():
    r = _k3(applied=np.array([2.0, 5.0, 0.0, 0.0]))
    assert r.supply_limited_verdict == NOT_VERIFIED and r.backflow_verdict == NOT_VERIFIED


def test_k3_without_an_evaluated_supply_limited_record_that_branch_is_not_checked():
    r = _k3(evaluated=(True, False, False, True))
    assert r.supply_limited_verdict == NOT_CHECKED and r.backflow_verdict == VERIFIED
    assert r.n_supply_limited == 0 and r.n_requested == 1


def test_k3_stage_bias_on_a_wet_record_and_a_wet_stage_on_a_dry_record_both_fail():
    assert _k3(stage=np.array([1.5, 1.01, INVERT, 1.31])).stage_verdict == NOT_VERIFIED
    assert _k3(stage=np.array([1.5, 1.01, 1.0, 1.3])).stage_verdict == NOT_VERIFIED  # hold 0 must give the invert


# ---------------------------------------------------------------------------------------------------------------------
# M8 (event_table) on inputs the coder did not use
# ---------------------------------------------------------------------------------------------------------------------


def _row(measure, quantity, measured, verdict=VERIFIED):
    if verdict == NOT_CHECKED:
        return rows.not_checked_row(measure, quantity, "e", "t", "no capture", "x/y.csv")
    return ResultRow(measure, quantity, verdict, "e", "t", measured, "x/y.csv")


EV = ["storm_b", "storm_a", "storm_c"]
SC = [("M3", "volume"), ("M6", "volume"), ("M5", "hop 1")]


def _by_event():
    return {
        "storm_a": [_row("M3", "volume", 1.0), _row("M6", "volume", 2.0), _row("M5", "hop 1", 0.1)],
        "storm_c": [_row("M5", "hop 1", 0.3), _row("M6", "volume", 6.0), _row("M3", "volume", 5.0)],
        "storm_b": [
            _row("M6", "volume", 4.0),
            _row("M3", "volume", 3.0),
            _row("M5", "hop 1", None, verdict=NOT_CHECKED),
        ],
    }


def test_m8_follows_the_requested_event_and_scalar_order_and_keeps_one_quantity_of_two_measures_apart():
    table = event_table(_by_event(), events=EV, scalars=SC, context=None)
    assert table["event"].tolist() == ["storm_b"] * 3 + ["storm_a"] * 3 + ["storm_c"] * 3
    assert table["measure"].tolist() == ["M3", "M6", "M5"] * 3
    assert table["measured"].tolist()[:2] == [3.0, 4.0] and table["measured"].tolist()[3:6] == [1.0, 2.0, 0.1]
    assert table.loc[2, "verdict"] == NOT_CHECKED and table.loc[2, "reason"] == "no capture"


def test_m8_context_is_per_scalar_with_an_explicit_marker_for_the_scalar_that_has_none():
    context = {("M3", "volume"): np.array([10.0, 20.0, 30.0, 40.0, 50.0]), ("M9", "ignored"): [1.0]}
    table = event_table(_by_event(), events=EV, scalars=SC, context=context)
    m3 = table[table["measure"] == "M3"]
    assert m3["context_available"].all() and (m3["context_n"] == 5).all() and (m3["context_median"] == 30.0).all()
    m6 = table[table["measure"] == "M6"]
    assert not m6["context_available"].any() and m6["context_median"].isna().all() and (m6["context_n"] == 0).all()
    assert isinstance(table, pd.DataFrame)


def test_m8_a_missing_scalar_names_the_event_and_the_scalar_and_a_missing_event_names_the_event():
    rows_ = _by_event()
    rows_["storm_c"] = [r for r in rows_["storm_c"] if r.measure != "M5"]
    with pytest.raises(VerificationInputError) as err:
        event_table(rows_, events=EV, scalars=SC, context=None)
    assert "storm_c" in str(err.value) and "M5" in str(err.value) and "hop 1" in str(err.value)
    del rows_["storm_a"]
    with pytest.raises(VerificationInputError) as err:
        event_table(rows_, events=EV, scalars=SC, context=None)
    assert "storm_a" in str(err.value)


def test_m8_an_event_with_an_empty_row_list_is_refused_naming_the_event():
    rows_ = _by_event()
    rows_["storm_b"] = []
    with pytest.raises(VerificationInputError, match="storm_b"):
        event_table(rows_, events=EV, scalars=SC, context=None)


def test_the_verdict_scale_is_the_six_of_dr4():
    assert VERDICTS == (VERIFIED, NOT_VERIFIED, UNRESOLVED, NOT_CHECKED, NOT_APPLICABLE, DIAGNOSTIC)


# ---------------------------------------------------------------------------------------------------------------------
# Round 2
# ---------------------------------------------------------------------------------------------------------------------


def test_FINDING_k2_bound_without_the_node_depth_inputs_does_not_verify_a_bound_that_needs_them():
    # DR-8 gives the bound only while the reported maximum node depth stays at or below max_depth; with no depth
    # given the condition is unknown, so the bound row cannot be VERIFIED (a TypeError for the missing inputs is
    # equally acceptable).
    q_cfs = np.array([1.0, 0.8, 0.6])
    dt = np.array([10.0, 10.0, 10.0])
    drained = float((q_cfs * FT3_TO_M3_FACTOR * dt).sum())
    kw = dict(h0_m=0.5, loss_coefficient=0.6, diameter_m=1.2, dx_m=10.0, abs_tol_m3=0.0123, rel_tol=0.0456)
    try:
        result = k2_bound_check(q_cfs, dt, np.array([30.0]), np.array([-drained]), **kw)
    except TypeError:
        return
    assert result.verdict != VERIFIED


def test_m9_mean_based_between_is_unresolved_when_means_agree_and_not_verified_on_a_clear_shift():
    flat = m9_neutrality("q", np.array([0.0]), np.array([1.0]), np.array([0.0]), np.array([1.0]))
    assert flat.verdict == UNRESOLVED
    shifted = m9_neutrality("q", np.array([0.0]), np.array([0.2]), np.array([3.0]), np.array([3.2]))
    assert shifted.verdict == NOT_VERIFIED
