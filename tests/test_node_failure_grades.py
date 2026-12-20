"""Reviewer controls for the node failure grades (DR-6): written independently of the coder's tests."""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest
import xarray as xr

from hhemt.verification import ledger
from hhemt.verification.node_tolerance import (
    NodeTolerance,
    gamma,
    legacy_e4ee1f5_tolerance,
    load_node_tolerance,
    tolerance_for_record_version,
)
from hhemt.verification.rows import NOT_CHECKED, NOT_VERIFIED, VERIFIED, VerificationInputError

U = 2.0**-53

V2 = NodeTolerance(
    floor_m3=0.5,
    k=10.0,
    floor_link_m3=0.2,
    k_link=5.0,
    fork_url="https://example.invalid/fork",
    fork_commit="abc123",
    events=("e1",),
    rule={"q": 0.999},
)


def _node_ds(**overrides: float) -> xr.Dataset:
    """One node, one interval, every V2 term zero unless overridden; 10 steps."""
    base = {name: 0.0 for name in ledger._NODE_UPDATE_TERMS}
    base.update(overrides)
    data = {name: (("interval", "node_id"), np.array([[value]])) for name, value in base.items()}
    for step in ("steps_normal", "steps_surcharged", "steps_flooded"):
        data[step] = (("interval", "node_id"), np.array([[4]]))
    return xr.Dataset(data, coords={"node_id": ["J1"]})


def _link_ds(*, h1=(0.0, 0.0), h2=(0.0, 0.0), v=(0.0, 0.0), a1=0.0, a2=0.0, q=0.0) -> xr.Dataset:
    def col(x: float):
        return (("interval", "link_id"), np.array([[x]]))

    return xr.Dataset(
        {
            "conduit_volume_start_m3": col(v[0]),
            "conduit_volume_end_m3": col(v[1]),
            "half_volume_end1_start_m3": col(h1[0]),
            "half_volume_end1_end_m3": col(h1[1]),
            "half_volume_end2_start_m3": col(h2[0]),
            "half_volume_end2_end_m3": col(h2[1]),
            "attribution_end1_m3": col(a1),
            "attribution_end2_m3": col(a2),
            "abs_q_dt_m3": col(q),
            "n_steps": (("interval",), np.array([3])),
        },
        coords={"link_id": ["C1"]},
    )


# -- gamma -------------------------------------------------------------------------------------


def test_gamma_matches_higham_and_zero():
    assert gamma(0) == 0.0
    assert gamma(3) == pytest.approx(3 * U / (1 - 3 * U), rel=1e-15)
    with pytest.raises(VerificationInputError):
        gamma(-1)
    with pytest.raises(VerificationInputError):
        gamma(2**53)


# -- magnitude gate: controls g = 0, +2, -2 against bound 1 ----------------------------------


def test_gap_gate_controls_both_signs():
    assert [ledger.gap_verdict(g, 1.0) for g in (0.0, 2.0, -2.0)] == ["VALID", "UNDECIDED", "UNDECIDED"]
    assert ledger.g_within_bound(1.0, 1.0) is True  # boundary inclusive
    assert ledger.g_within_bound(-1.0, 1.0) is True
    with pytest.raises(VerificationInputError):
        ledger.g_within_bound(float("nan"), 1.0)
    with pytest.raises(VerificationInputError):
        ledger.g_within_bound(0.0, -1.0)


# -- R_node ------------------------------------------------------------------------------------


def test_r_node_arithmetic_and_tolerance_max_rule():
    # R = dv - dvol - link_storage - q_lost = 10 - 3 - 2 - 1 = 4 ; G_ind = 1+2+3 = 6 -> tol = max(0.5, 60)
    ds = _node_ds(
        node_dv_m3=10,
        node_volume_change_m3=3,
        link_storage_m3=2,
        q_lost_m3=1,
        gind_link_m3=1,
        gind_lateral_m3=2,
        gind_exchange_m3=3,
        d_drop_m3=0.5,
        c_floor_m3=0.25,
    )
    g = ledger.node_update_grade(ds, V2)
    assert g.r_node_m3[0, 0] == pytest.approx(4.0)
    assert g.g_ind_m3[0, 0] == pytest.approx(6.0)
    assert g.tolerance_m3[0, 0] == pytest.approx(60.0)
    assert g.h_m3[0, 0] == pytest.approx(4.0 - 0.5 + 0.25)
    assert g.verdict == VERIFIED


def test_r_node_floor_governs_when_gind_small_and_fails_above():
    # R = 0.6 > floor 0.5, G_ind 0 -> NOT VERIFIED; R = 0.5 exactly -> VERIFIED (inclusive)
    bad = ledger.node_update_grade(_node_ds(node_dv_m3=0.6), V2)
    assert bad.verdict == NOT_VERIFIED and bad.n_over == 1
    edge = ledger.node_update_grade(_node_ds(node_dv_m3=0.5), V2)
    assert edge.verdict == VERIFIED
    # sign: a negative residual of the same size also fails
    assert ledger.node_update_grade(_node_ds(node_dv_m3=-0.6), V2).verdict == NOT_VERIFIED


def test_r_node_refuses_legacy_tolerance_and_negative_terms_and_missing_term():
    with pytest.raises(VerificationInputError):
        ledger.node_update_grade(_node_ds(), legacy_e4ee1f5_tolerance())
    with pytest.raises(VerificationInputError):
        ledger.node_update_grade(_node_ds(q_lost_m3=-1.0), V2)
    with pytest.raises(VerificationInputError):
        ledger.node_update_grade(_node_ds().drop_vars("q_lost_m3"), V2)


# -- D and C: gamma(N-1) x value ----------------------------------------------------------------


def test_store_drop_and_floor_zero_passes_nonzero_with_few_steps_fails():
    assert ledger.store_loss_creation_grade(_node_ds()).verdict == VERIFIED
    # N = 12 steps: tolerance gamma(11) x value is far below the value
    g = ledger.store_loss_creation_grade(_node_ds(d_drop_m3=1.0))
    assert g.verdict == NOT_VERIFIED and g.n_over_d == 1 and g.n_over_c == 0
    assert g.d_tolerance_m3[0, 0] == pytest.approx(gamma(11) * 1.0, rel=1e-12)
    assert g.worst_term == "d_drop"
    g2 = ledger.store_loss_creation_grade(_node_ds(c_floor_m3=1.0))
    assert g2.worst_term == "c_floor" and g2.verdict == NOT_VERIFIED


def test_store_grade_single_step_has_zero_gamma():
    ds = _node_ds(d_drop_m3=1.0)
    ds["steps_normal"] = (("interval", "node_id"), np.array([[1]]))
    ds["steps_surcharged"] = (("interval", "node_id"), np.array([[0]]))
    ds["steps_flooded"] = (("interval", "node_id"), np.array([[0]]))
    g = ledger.store_loss_creation_grade(ds)
    assert g.d_tolerance_m3[0, 0] == 0.0 and g.verdict == NOT_VERIFIED


def test_store_grade_refuses_negative_value_and_missing_counts():
    with pytest.raises(VerificationInputError):
        ledger.store_loss_creation_grade(_node_ds(d_drop_m3=-1.0))
    with pytest.raises(VerificationInputError):
        ledger.store_loss_creation_grade(_node_ds().drop_vars("steps_flooded"))


# -- conduit e_end and the magnitude gate ---------------------------------------------------------


def test_e_end_valid_and_over_tolerance():
    # half volumes change by 1 at end1, 1 at end2, conduit by 2 -> g = 0 ; attribution end1 = 1 -> e_end1 = 0
    ok = ledger.conduit_attribution_grade(_link_ds(h1=(0, 1), h2=(0, 1), v=(0, 2), a1=1.0, a2=1.0, q=1.0), V2)
    assert ok.verdict == VERIFIED and bool(ok.gap_valid[0, 0])
    assert ok.e_link_m3[0, 0] == pytest.approx(0.0)
    # attribution off by 1 at end1, tolerance max(0.2, 5*1)=5 -> still passes; q=0 -> tol 0.2 -> fails
    bad = ledger.conduit_attribution_grade(_link_ds(h1=(0, 1), h2=(0, 1), v=(0, 2), a1=2.0, a2=1.0, q=0.0), V2)
    assert bad.verdict == NOT_VERIFIED and bad.n_over == 1 and bad.worst_end == 1
    assert bad.e_end1_m3[0, 0] == pytest.approx(1.0)
    ok2 = ledger.conduit_attribution_grade(_link_ds(h1=(0, 1), h2=(0, 1), v=(0, 2), a1=2.0, a2=1.0, q=1.0), V2)
    assert ok2.verdict == VERIFIED


@pytest.mark.parametrize("v_end", [4.0, 0.0])  # gap = +2 and -2 against a near-zero bound
def test_gap_failure_of_either_sign_is_undecided_and_not_checked(v_end):
    # e_end would fail (a1 wildly wrong) but the gate fails first: UNDECIDED never reads NOT VERIFIED
    g = ledger.conduit_attribution_grade(_link_ds(h1=(0, 1), h2=(0, 1), v=(0, v_end), a1=99.0, a2=0.0, q=0.0), V2)
    assert not bool(g.gap_valid[0, 0])
    assert g.n_undecided_ends == 2 and g.n_over == 0
    assert g.verdict == NOT_CHECKED
    row = ledger.conduit_attribution_row(g, "ev")
    assert row.verdict == NOT_CHECKED


def test_gap_bound_is_gamma9_of_six_magnitudes():
    g = ledger.conduit_attribution_grade(_link_ds(h1=(1, 2), h2=(3, -4), v=(5, 6), a1=0, a2=0), V2)
    expect = 9 * U / (1 - 9 * U) * (1 + 2 + 3 + 4 + 5 + 6)
    assert g.bound_g_m3[0, 0] == pytest.approx(expect, rel=1e-12)


def test_conduit_grade_refuses_without_link_tolerance_or_negative_qdt():
    no_link = NodeTolerance(0.5, 10.0, None, None, "u", "c", ("e",), {"r": 1.0})
    with pytest.raises(VerificationInputError):
        ledger.conduit_attribution_grade(_link_ds(), no_link)
    with pytest.raises(VerificationInputError):
        ledger.conduit_attribution_grade(_link_ds(q=-1.0), V2)


# -- system identity S ---------------------------------------------------------------------------


def test_system_identity_sign_and_tolerance():
    r = np.array([[1.0, 2.0], [0.0, 0.0]])
    e = np.array([[0.5], [0.0]])
    s = ledger.system_identity(r, e, tolerance_m3=2.5)
    assert s.total_m3 == pytest.approx(2.5)  # 3.0 - 0.5, not 3.0 + 0.5
    assert s.verdict == VERIFIED
    assert ledger.system_identity(r, e, tolerance_m3=2.4).verdict == NOT_VERIFIED
    with pytest.raises(VerificationInputError):
        ledger.system_identity(r, e[:1], tolerance_m3=1.0)


# -- P2 two-channel reducer: all eight combinations --------------------------------------------------


@pytest.mark.parametrize("e_above,g_above,q_above", list(itertools.product([False, True], repeat=3)))
def test_p2_reducer_eight_combinations(e_above, g_above, q_above):
    v = ledger.p2_reducer(
        e_end_m3=2.0 if e_above else 0.0,
        gap_m3=2.0 if g_above else 0.0,
        bound_g_m3=1.0,
        q_lost_m3=2.0 if q_above else 0.0,
        e_end_tolerance_m3=1.0,
        q_lost_tolerance_m3=1.0,
    )
    exp_attr = "UNDECIDED" if g_above else ("SUPPORT" if e_above else "REJECT")
    exp_booked = "SUPPORT" if q_above else "REJECT"
    assert v.attribution == exp_attr and v.booked_loss == exp_booked
    if exp_attr == "SUPPORT" or exp_booked == "SUPPORT":
        assert v.total == "SUPPORT"
    elif exp_attr == "REJECT" and exp_booked == "REJECT":
        assert v.total == "REJECT"
    else:
        assert v.total == "UNDECIDED"


def test_p2_stock_spill_fixture_and_negative_gap_gate():
    v = ledger.p2_reducer(
        e_end_m3=0.0, gap_m3=0.0, bound_g_m3=1.0, q_lost_m3=2.0, e_end_tolerance_m3=1.0, q_lost_tolerance_m3=1.0
    )
    assert (v.booked_loss, v.total) == ("SUPPORT", "SUPPORT")
    neg = ledger.p2_reducer(
        e_end_m3=0.0, gap_m3=-2.0, bound_g_m3=1.0, q_lost_m3=0.0, e_end_tolerance_m3=1.0, q_lost_tolerance_m3=1.0
    )
    assert neg.attribution == "UNDECIDED" and neg.total == "UNDECIDED"


def test_p2_falsified_requires_all_reject_and_undecided_never_falsifies():
    rej = ledger.p2_reducer(
        e_end_m3=0, gap_m3=0, bound_g_m3=1, q_lost_m3=0, e_end_tolerance_m3=1, q_lost_tolerance_m3=1
    )
    und = ledger.p2_reducer(
        e_end_m3=0, gap_m3=5, bound_g_m3=1, q_lost_m3=0, e_end_tolerance_m3=1, q_lost_tolerance_m3=1
    )
    assert ledger.p2_falsified([rej, rej]) is True
    assert ledger.p2_falsified([rej, und]) is False
    with pytest.raises(VerificationInputError):
        ledger.p2_falsified([])


# -- tolerance provenance and version dispatch ------------------------------------------------------


_GOOD = """
floor_m3: 0.4
k: 12
floor_link_m3: 0.1
k_link: 3
fork_url: https://example.invalid/fork
fork_commit: deadbeef
events: [dorian]
rule: {floor_quantile: 0.999}
"""


def test_tolerance_file_loads_and_refuses_missing_provenance(tmp_path):
    p = tmp_path / "node_tolerance_v2.yaml"
    p.write_text(_GOOD)
    tol = load_node_tolerance(p)
    assert (tol.floor_m3, tol.k, tol.floor_link_m3, tol.k_link) == (0.4, 12.0, 0.1, 3.0)
    assert tol.record_version == "DNV2"
    for drop in ("fork_url", "fork_commit", "events", "rule"):
        lines = [ln for ln in _GOOD.splitlines() if not ln.startswith(drop + ":")]
        q = tmp_path / f"no_{drop}.yaml"
        q.write_text("\n".join(lines))
        with pytest.raises(VerificationInputError):
            load_node_tolerance(q)
    neg = tmp_path / "neg.yaml"
    neg.write_text(_GOOD.replace("k: 12", "k: -1"))
    with pytest.raises(VerificationInputError):
        load_node_tolerance(neg)
    with pytest.raises(VerificationInputError):
        load_node_tolerance(tmp_path / "absent.yaml")


def test_version_dispatch_and_legacy_values():
    dnv1 = tolerance_for_record_version("DNV1")
    assert (dnv1.floor_m3, dnv1.k) == (0.18, 48.0)
    with pytest.raises(VerificationInputError):
        tolerance_for_record_version("DNV2")
    with pytest.raises(VerificationInputError):
        tolerance_for_record_version("DNV3")


def test_node_volume_rows_dnv2_has_three_rows_and_not_checked_never_hides_failure():
    rows = ledger.node_volume_rows(_node_ds(node_dv_m3=5.0), V2, "ev")
    assert len(rows) == 3
    assert rows[0].verdict == NOT_VERIFIED
    assert not math.isnan(float(ledger.node_update_grade(_node_ds(), V2).worst_ratio))
