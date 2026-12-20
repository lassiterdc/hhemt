"""M1 domain ledger, M2 SWMM continuity and M3 exchange conservation on synthetic series.

Every number is chosen by hand and differs per column and per interval, so a swapped or dropped term changes the
result. No solver runs.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import xarray as xr
import yaml

from hhemt.coupling_exchange import FT3_TO_M3_FACTOR
from hhemt.verification.ledger import (
    conduit_attribution_grade,
    conduit_attribution_row,
    continuity_row,
    domain_ledger,
    exchange_conservation,
    g_within_bound,
    gap_verdict,
    h_diagnostic_row,
    ledger_row,
    m2_rows,
    node_closure,
    node_update_grade,
    node_volume_rows,
    p2_falsified,
    p2_reducer,
    path3_volume,
    store_loss_creation_grade,
    store_loss_creation_row,
    swmm_continuity,
    system_identity,
    system_identity_row,
)
from hhemt.verification.node_tolerance import (
    E4EE1F5_F4_BUILD_COMMIT,
    E4EE1F5_FLOOR_M3,
    E4EE1F5_K,
    NodeTolerance,
    gamma,
    legacy_e4ee1f5_tolerance,
    load_node_tolerance,
    tolerance_for_record_version,
)
from hhemt.verification.rows import DIAGNOSTIC, NOT_CHECKED, NOT_VERIFIED, VERIFIED, VerificationInputError

TERMS = {
    "runoff_m3": [10.0, 20.0],
    "inflow_m3": [2.0, 1.0],
    "extbc_m3": [-1.0, 0.5],
    "clamp_m3": [0.0, 0.0],
    "swmm_exchange_m3": [-3.0, -4.0],
    "edge_west_m3": [-1.0, -0.5],
    "edge_east_m3": [-2.0, -1.0],
    "edge_south_m3": [0.5, 0.25],
    "edge_north_m3": [0.3, 0.2],
}
BACKFLOW = {"outfall_backflow_m3": [-0.5, -0.25]}


def _balance(*, terms=None, outfall=False, deficit=(0.0, 0.0), storage_adjust=(0.0, 0.0), drop=None):
    cols = {k: np.array(v) for k, v in (terms or TERMS).items()}
    if outfall:
        cols.update({k: np.array(v) for k, v in BACKFLOW.items()})
    storage = sum(cols.values()) + np.array(storage_adjust)
    data = {"d_storage_m3": storage, **cols, "residual_m3": np.zeros(2)}
    if outfall:
        data["outfall_backflow_deficit_m3"] = np.array(deficit)
    for name in drop or ():
        del data[name]
    return xr.Dataset({k: ("timestep", v) for k, v in data.items()}, coords={"time_s": ("timestep", [600.0, 1200.0])})


def test_terms_that_sum_exactly_give_zero_residual_and_verified():
    ledger = domain_ledger(_balance(), family="coupled", abs_tol_m3=1e-9, rel_tol=0.0)
    assert ledger.residual_m3 == 0.0
    assert ledger.max_abs_interval_residual_m3 == 0.0
    assert ledger.verdict == VERIFIED
    assert ledger.terms_m3["runoff_m3"] == pytest.approx(30.0)
    assert ledger.terms_m3["swmm_exchange_m3"] == pytest.approx(-7.0)
    assert ledger.deficit_m3 is None


def test_a_nonzero_clamp_is_its_own_term_and_the_residual_stays_zero():
    terms = {**TERMS, "clamp_m3": [0.25, 0.5]}
    ledger = domain_ledger(_balance(terms=terms), family="coupled", abs_tol_m3=1e-9, rel_tol=0.0)
    assert ledger.clamp_m3 == pytest.approx(0.75)
    assert ledger.terms_m3["clamp_m3"] == pytest.approx(0.75)
    assert ledger.residual_m3 == pytest.approx(0.0, abs=1e-12)
    assert ledger.verdict == VERIFIED


def test_a_clamp_the_storage_does_not_account_for_shows_in_the_residual():
    # storage was built from the clamp-free terms, so the booked clamp of 0.75 is unexplained and counts in the sum
    balance = _balance()
    balance["clamp_m3"] = ("timestep", np.array([0.25, 0.5]))
    ledger = domain_ledger(balance, family="coupled", abs_tol_m3=1e-9, rel_tol=0.0)
    assert ledger.residual_m3 == pytest.approx(-0.75)
    assert ledger.interval_residual_m3.tolist() == pytest.approx([-0.25, -0.5])
    assert ledger.verdict == NOT_VERIFIED


def test_the_backflow_deficit_never_enters_the_residual():
    quiet = domain_ledger(_balance(outfall=True), family="coupled", abs_tol_m3=1e-9, rel_tol=0.0)
    loud = domain_ledger(_balance(outfall=True, deficit=(3.0, 4.0)), family="coupled", abs_tol_m3=1e-9, rel_tol=0.0)
    assert loud.deficit_m3 == pytest.approx(7.0)
    assert loud.residual_m3 == quiet.residual_m3 == 0.0
    assert loud.terms_m3["outfall_backflow_m3"] == pytest.approx(-0.75)
    assert "outfall_backflow_deficit_m3" not in loud.terms_m3
    assert loud.verdict == VERIFIED


def test_the_residual_is_judged_per_interval_against_a_relative_tolerance():
    ledger = domain_ledger(_balance(storage_adjust=(0.0, 0.01)), family="coupled", abs_tol_m3=0.0, rel_tol=1e-3)
    # interval 2's scale (sum of |terms| and |storage|) is about 55, so its tolerance is about 0.055 and 0.01 passes
    assert ledger.verdict == VERIFIED and ledger.residual_m3 == pytest.approx(0.01)
    tight = domain_ledger(_balance(storage_adjust=(0.0, 0.01)), family="coupled", abs_tol_m3=0.0, rel_tol=1e-5)
    assert tight.verdict == NOT_VERIFIED


def test_ledger_row_states_the_tolerance_and_carries_the_residual():
    ledger = domain_ledger(_balance(storage_adjust=(0.5, 0.0)), family="coupled", abs_tol_m3=1e-6, rel_tol=0.0)
    row = ledger_row(ledger, "A-BASE/domain_balance.csv")
    assert row.measure == "M1" and row.verdict == NOT_VERIFIED and row.measured == pytest.approx(0.5)
    assert "1e-06 m3" in row.tolerance


def test_a_triton_only_ledger_with_exchange_is_refused_and_one_without_passes():
    with pytest.raises(VerificationInputError, match="TRITON-only"):
        domain_ledger(_balance(), family="triton_only", abs_tol_m3=1e-9, rel_tol=0.0)
    terms = {**TERMS, "swmm_exchange_m3": [0.0, 0.0]}
    only = domain_ledger(_balance(terms=terms), family="triton_only", abs_tol_m3=1e-9, rel_tol=0.0)
    assert only.verdict == VERIFIED and only.family == "triton_only"


def test_a_ledger_missing_a_column_or_holding_one_outfall_column_is_refused():
    with pytest.raises(VerificationInputError, match="edge_north_m3"):
        domain_ledger(_balance(drop=["edge_north_m3"]), family="coupled", abs_tol_m3=0.0, rel_tol=0.0)
    half = _balance()
    half["outfall_backflow_m3"] = ("timestep", np.zeros(2))
    with pytest.raises(VerificationInputError, match="only one of the two"):
        domain_ledger(half, family="coupled", abs_tol_m3=0.0, rel_tol=0.0)
    bad = _balance()
    bad["runoff_m3"] = ("timestep", np.array([1.0, np.nan]))
    with pytest.raises(VerificationInputError, match="finite"):
        domain_ledger(bad, family="coupled", abs_tol_m3=0.0, rel_tol=0.0)


def test_continuity_passes_within_tolerance_and_names_the_worst_scalar_and_node():
    nodes = pd.Series({"J1": 0.02, "J2": -0.4, "OUT": np.nan})
    result = swmm_continuity({"flow_routing": 0.1, "runoff": -0.3}, nodes, tolerance_percent=0.5)
    assert result.verdict == VERIFIED
    assert (result.worst_scalar, result.worst_scalar_percent) == ("runoff", -0.3)
    assert (result.worst_node, result.n_nodes_checked, result.n_nodes_over) == ("J2", 2, 0)
    over = swmm_continuity({"flow_routing": 0.1}, nodes, tolerance_percent=0.05)
    assert over.verdict == NOT_VERIFIED
    node_only = swmm_continuity({"flow_routing": 0.1}, nodes, tolerance_percent=0.3)
    assert node_only.verdict == VERIFIED and node_only.n_nodes_over == 1


def test_continuity_fails_on_a_scalar_alone_and_refuses_an_empty_table():
    assert swmm_continuity({"flow_routing": 2.0}, None, tolerance_percent=1.0).verdict == NOT_VERIFIED
    assert swmm_continuity({"flow_routing": 0.5}, None, tolerance_percent=1.0).n_nodes_checked == 0
    with pytest.raises(VerificationInputError):
        swmm_continuity({}, None, tolerance_percent=1.0)


def test_exchange_conservation_is_the_side_file_volume_against_the_negated_ledger():
    flows = np.array([[0.5, 0.25], [1.0, 0.0]])  # m3/s, positive surface to sewer
    ok = exchange_conservation(flows, 60.0, np.array([-45.0, -60.0]), abs_tol_m3=1e-9, rel_tol=0.0)
    assert ok.side_volume_m3.tolist() == [45.0, 60.0]
    assert ok.verdict == VERIFIED
    flipped = exchange_conservation(flows, 60.0, np.array([45.0, 60.0]), abs_tol_m3=1e-9, rel_tol=0.0)
    assert flipped.verdict == NOT_VERIFIED and flipped.max_abs_imbalance_m3 == pytest.approx(120.0)


def _node_volume(dv, dvol, link, inflow, outflow, nodes=("J1", "J2")):
    terms = {
        "node_dv_m3": dv,
        "node_volume_change_m3": dvol,
        "link_storage_m3": link,
        "inflow_volume_m3": inflow,
        "outflow_volume_m3": outflow,
    }
    return xr.Dataset(
        {name: (("timestep", "node_id"), np.asarray(values, dtype="float64")) for name, values in terms.items()},
        coords={"timestep": np.arange(np.shape(dv)[0]), "node_id": np.asarray(nodes, dtype=object)},
    )


def test_the_m2_system_row_names_the_scalar_that_decided_it():
    row = continuity_row(swmm_continuity({"flow_routing": 0.1, "runoff": -0.3}, None, tolerance_percent=0.5), "A/rpt")
    assert (row.verdict, row.measured) == (VERIFIED, -0.3)
    assert "'runoff'" in row.quantity


def test_the_node_term_passes_on_a_closure_inside_the_floor_and_fails_outside_it():
    ds = _node_volume(
        dv=[[1.0, 1.0], [2.0, 2.02]],
        dvol=[[0.5, 0.5], [1.0, 1.0]],
        link=[[0.5, 0.5], [1.0, 1.0]],
        inflow=[[1.0, 1.0], [1.0, 1.0]],
        outflow=[[0.0, 0.0], [0.0, 0.0]],
    )
    grade = node_closure(ds, abs_floor_m3=1e-3, k=1e-3)
    assert (grade.worst_node, grade.worst_interval) == ("J2", 1)
    assert grade.worst_closure_m3 == pytest.approx(0.02)
    assert (grade.n_over, grade.verdict) == (1, NOT_VERIFIED)
    excused = node_closure(ds, abs_floor_m3=0.05, k=0.0)
    assert (excused.verdict, excused.worst_ratio) == (VERIFIED, pytest.approx(0.4))


def test_a_node_below_the_floor_is_graded_on_the_floor_alone():
    ds = _node_volume(
        dv=[[0.0, 0.04]],
        dvol=[[0.0, 0.0]],
        link=[[0.0, 0.0]],
        inflow=[[0.0, 2e-6]],
        outflow=[[0.0, 0.0]],
    )
    grade = node_closure(ds, abs_floor_m3=0.05, k=1e6)
    # J1 carries no inflow, so its floor stands; J2 carries 2e-6 m3, so k * inflow decides (2.0 m3).
    assert grade.tolerance_m3[0].tolist() == [0.05, pytest.approx(2.0)]
    assert grade.verdict == VERIFIED


def test_m2_rows_leave_the_node_term_not_checked_when_the_run_captured_no_record():
    continuity = swmm_continuity({"flow_routing": 0.1}, None, tolerance_percent=0.5)
    system, node = m2_rows(continuity, None, "A/rpt")
    assert (system.verdict, node.verdict) == (VERIFIED, NOT_CHECKED)
    assert "swmm_node_volume.bin" in node.reason
    graded = node_closure(
        _node_volume(dv=[[1.0, 1.0]], dvol=[[0.5, 0.5]], link=[[0.5, 0.5]], inflow=[[1.0, 1.0]], outflow=[[0.0, 0.0]]),
        abs_floor_m3=1e-6,
        k=0.0,
    )
    _, node_row = m2_rows(continuity, graded, "A/rpt")
    assert node_row.verdict == VERIFIED
    assert node_row.measured == "0 m3 local closure at node 'J1' at interval 0, tolerance 1e-06 m3"


def test_the_node_term_refuses_a_missing_term_and_a_negative_gross_volume():
    ds = _node_volume(dv=[[0.0, 0.0]], dvol=[[0.0, 0.0]], link=[[0.0, 0.0]], inflow=[[0.0, 0.0]], outflow=[[0.0, 0.0]])
    with pytest.raises(VerificationInputError, match="inflow_volume_m3"):
        node_closure(ds.drop_vars("inflow_volume_m3"), abs_floor_m3=0.0, k=0.0)
    negative = _node_volume(
        dv=[[0.0, 0.0]], dvol=[[0.0, 0.0]], link=[[0.0, 0.0]], inflow=[[-1.0, 0.0]], outflow=[[0.0, 0.0]]
    )
    with pytest.raises(VerificationInputError, match="negative"):
        node_closure(negative, abs_floor_m3=0.0, k=0.0)


def test_exchange_conservation_refuses_mismatched_interval_counts():
    with pytest.raises(VerificationInputError):
        exchange_conservation(np.zeros((3, 2)), 60.0, np.zeros(2), abs_tol_m3=0.0, rel_tol=0.0)


def test_path3_volume_totals_the_positive_and_negative_parts():
    ds = xr.Dataset(
        {
            "swmm_step_path3_volume_pos": ("swmm_step", np.array([1.5, 0.0, 2.0])),
            "swmm_step_path3_volume_neg": ("swmm_step", np.array([-0.25, -1.0, 0.0])),
        }
    )
    vol = path3_volume(ds)
    assert (vol.n_steps, vol.positive_m3, vol.negative_m3, vol.net_m3) == (3, 3.5, -1.25, 2.25)
    with pytest.raises(VerificationInputError):
        path3_volume(xr.Dataset())


# ------------------------------------------------------------------------------------------------
# The node failure grades (DR-6, C04, C09): synthetic records and every pasted arithmetic control


def _v2(*, floor=0.18, k=48.0, floor_link=0.01, k_link=0.01) -> NodeTolerance:
    return NodeTolerance(
        floor_m3=floor,
        k=k,
        floor_link_m3=floor_link,
        k_link=k_link,
        fork_url="https://github.com/lassiterdc/triton",
        fork_commit="abc1234def",
        events=("dorian", "nov_2009"),
        rule={"floor_quantile": 0.999, "k_quantile": 0.999},
        calibration_run_ids=("run1", "run2"),
        record_version="DNV2",
    )


def _dnv2(**columns) -> xr.Dataset:
    defaults = {
        "node_dv_m3": 0.0,
        "node_volume_change_m3": 0.0,
        "link_storage_m3": 0.0,
        "inflow_volume_m3": 0.0,
        "outflow_volume_m3": 0.0,
        "q_lost_m3": 0.0,
        "d_drop_m3": 0.0,
        "c_floor_m3": 0.0,
        "gind_link_m3": 0.0,
        "gind_lateral_m3": 0.0,
        "gind_exchange_m3": 0.0,
        "steps_normal": 1,
        "steps_surcharged": 0,
        "steps_flooded": 0,
    }
    data = {}
    for name, value in {**defaults, **columns}.items():
        dtype = "int64" if name.startswith("steps_") else "float64"
        data[name] = (("timestep", "node_id"), np.asarray(value, dtype=dtype).reshape(1, -1))
    return xr.Dataset(data, coords={"timestep": [0], "node_id": np.asarray(["J1"], dtype=object)})


def _dnv1(**columns) -> xr.Dataset:
    defaults = {
        "node_dv_m3": 0.0,
        "node_volume_change_m3": 0.0,
        "link_storage_m3": 0.0,
        "inflow_volume_m3": 0.0,
        "outflow_volume_m3": 0.0,
        "steps_normal": 1,
        "steps_surcharged": 0,
        "steps_flooded": 0,
    }
    data = {}
    for name, value in {**defaults, **columns}.items():
        dtype = "int64" if name.startswith("steps_") else "float64"
        data[name] = (("timestep", "node_id"), np.asarray(value, dtype=dtype).reshape(1, -1))
    return xr.Dataset(data, coords={"timestep": [0], "node_id": np.asarray(["J1"], dtype=object)})


_DCA1_DEFAULTS = {
    "conduit_volume_start_m3": 0.0,
    "conduit_volume_end_m3": 0.0,
    "half_volume_end1_start_m3": 0.0,
    "half_volume_end1_end_m3": 0.0,
    "half_volume_end2_start_m3": 0.0,
    "half_volume_end2_end_m3": 0.0,
    "attribution_end1_m3": 0.0,
    "attribution_end2_m3": 0.0,
    "abs_q_dt_m3": 0.0,
}


def _dca1(**columns) -> xr.Dataset:
    columns = {**_DCA1_DEFAULTS, **columns}
    n_steps = columns.pop("n_steps", 4)
    data = {
        name: (("timestep", "link_id"), np.asarray(value, dtype="float64").reshape(1, -1))
        for name, value in columns.items()
    }
    return xr.Dataset(
        data,
        coords={
            "timestep": [0],
            "link_id": np.asarray(["C1"], dtype=object),
            "n_steps": ("timestep", np.asarray([n_steps], dtype="int64")),
        },
    )


def _graded_pair(node_columns, conduit_columns):
    node_grade = node_update_grade(_dnv2(**node_columns), _v2())
    conduit_grade = conduit_attribution_grade(_dca1(**conduit_columns), _v2())
    identity = system_identity(node_grade.r_node_m3, conduit_grade.e_link_m3, tolerance_m3=1e-9)
    return node_grade, conduit_grade, identity


def test_the_pasted_arithmetic_controls_all_hold():
    """Property: every arithmetic control pasted in diagnosis U12 reads its expected R_node, E_link, S, D - C and H.

    Class: pass-through, conduit fill, stock spill, pure phantom, store drop on exit, floor creation, offsetting ends.
    Why: each control is a hand-computed balance of the two control volumes; a sign error or a missing q_lost term
    changes one of them while the others stay plausible.
    What kills it: R_node without q_lost, H without the - d_drop + c_floor signs, E_link without both end
    attributions, or S summing only nodes or only conduits.
    Second correct implementation: the vectorised formulas over one-interval fixtures; same values.
    """
    # Pass-through: every term zero.
    node, conduit, identity = _graded_pair({}, {})
    assert (float(node.r_node_m3[0, 0]), float(conduit.e_link_m3[0, 0]), identity.total_m3) == (0.0, 0.0, 0.0)

    # Conduit fill: lateral 2 in, q 0, conduit gains 2, attributed 2.
    node, conduit, identity = _graded_pair(
        {"node_dv_m3": 2.0, "link_storage_m3": 2.0},
        {
            "conduit_volume_end_m3": 2.0,
            "half_volume_end1_end_m3": 2.0,
            "attribution_end1_m3": 2.0,
        },
    )
    assert (float(node.r_node_m3[0, 0]), float(conduit.e_link_m3[0, 0]), identity.total_m3) == (0.0, 0.0, 0.0)
    assert (float(conduit.e_end1_m3[0, 0]), float(conduit.e_end2_m3[0, 0])) == (0.0, 0.0)
    assert conduit.verdict == VERIFIED

    # Stock spill: dV 2, booked loss 2.
    node, conduit, identity = _graded_pair({"node_dv_m3": 2.0, "q_lost_m3": 2.0}, {})
    assert (float(node.r_node_m3[0, 0]), identity.total_m3) == (0.0, 0.0)

    # Pure phantom: retained forced-pond store, dV 2, store +2, attributed 2, conduit 0.
    node, conduit, identity = _graded_pair(
        {"node_dv_m3": 2.0, "node_volume_change_m3": 2.0, "link_storage_m3": 2.0},
        {"attribution_end1_m3": 2.0},
    )
    assert float(node.r_node_m3[0, 0]) == pytest.approx(-2.0)
    assert float(conduit.e_link_m3[0, 0]) == pytest.approx(-2.0)
    assert identity.total_m3 == pytest.approx(0.0)
    assert float(node.d_drop_m3[0, 0] - node.c_floor_m3[0, 0]) == 0.0
    assert float(node.h_m3[0, 0]) == pytest.approx(-2.0)

    # Store drop on exit: R_node +2 = D, S +2.
    node, _, identity = _graded_pair({"node_dv_m3": 2.0, "d_drop_m3": 2.0, "steps_normal": 2}, {})
    assert float(node.r_node_m3[0, 0]) == pytest.approx(2.0)
    assert float(node.d_drop_m3[0, 0]) == pytest.approx(2.0)
    assert identity.total_m3 == pytest.approx(2.0)
    assert float(node.h_m3[0, 0]) == 0.0
    store = store_loss_creation_grade(_dnv2(node_dv_m3=2.0, d_drop_m3=2.0, steps_normal=2))
    assert store.verdict == NOT_VERIFIED and store.n_over_d == 1

    # Floor creation: R_node -0.5, C 0.5, S -0.5.
    node, _, identity = _graded_pair({"node_dv_m3": -0.5, "c_floor_m3": 0.5}, {})
    assert float(node.r_node_m3[0, 0]) == pytest.approx(-0.5)
    assert float(node.c_floor_m3[0, 0]) == pytest.approx(0.5)
    assert identity.total_m3 == pytest.approx(-0.5)
    assert float(node.h_m3[0, 0]) == 0.0

    # Offsetting end attribution: ends attribute -1 and +3 against half-volume changes of 1 and 1.
    _, conduit, identity = _graded_pair(
        {},
        {
            "conduit_volume_end_m3": 2.0,
            "half_volume_end1_end_m3": 1.0,
            "half_volume_end2_end_m3": 1.0,
            "attribution_end1_m3": -1.0,
            "attribution_end2_m3": 3.0,
        },
    )
    assert float(conduit.e_link_m3[0, 0]) == pytest.approx(0.0)
    assert (float(conduit.e_end1_m3[0, 0]), float(conduit.e_end2_m3[0, 0])) == pytest.approx((-2.0, 2.0))
    assert conduit.gap_valid[0, 0] and conduit.verdict == NOT_VERIFIED and conduit.n_over == 2
    assert identity.total_m3 == 0.0


def test_r_node_subtracts_q_lost_and_is_graded_against_the_floor_and_k_times_g_ind():
    """Property: R_node = dv - dvol - dlink - q_lost; the tolerance is max(floor, k x G_ind) with G_ind the sum of
    the three gind terms, and the verdict is decided by the worst node-interval ratio.

    Class: one node-interval with distinct terms; a run over the floor and one excused by k x G_ind.
    Why: an R_node omitting q_lost passes stock spills, and a tolerance using inflow instead of G_ind is fitted to the
    wrong denominator.
    What kills it: the dnv1 closure formula or a floor-only / k-only tolerance.
    Second correct implementation: the explicit array formula; same values.
    """
    grade = node_update_grade(
        _dnv2(node_dv_m3=10.0, node_volume_change_m3=3.0, link_storage_m3=2.0, q_lost_m3=1.0),
        _v2(floor=0.5, k=48.0),
    )
    assert float(grade.r_node_m3[0, 0]) == pytest.approx(4.0)
    assert (grade.n_over, grade.verdict) == (1, NOT_VERIFIED)
    assert grade.worst_r_node_m3 == pytest.approx(4.0) and grade.worst_tolerance_m3 == pytest.approx(0.5)
    excused = node_update_grade(_dnv2(node_dv_m3=0.5, gind_link_m3=0.01, gind_lateral_m3=0.01), _v2(floor=0.18, k=48.0))
    assert float(excused.g_ind_m3[0, 0]) == pytest.approx(0.02)
    assert float(excused.tolerance_m3[0, 0]) == pytest.approx(0.96)
    assert excused.verdict == VERIFIED
    assert float(node_update_grade(_dnv2(node_dv_m3=0.5), _v2(floor=0.18)).r_node_m3[0, 0]) == pytest.approx(0.5)
    assert node_update_grade(_dnv2(node_dv_m3=0.5), _v2(floor=0.6)).verdict == VERIFIED
    with pytest.raises(VerificationInputError, match="negative"):
        node_update_grade(_dnv2(q_lost_m3=-0.1), _v2())
    with pytest.raises(VerificationInputError, match="lacks"):
        node_update_grade(_dnv1(), _v2())


def test_d_and_c_are_graded_against_gamma_of_n_minus_one_times_value():
    """Property: D and C are zero-target terms graded against gamma(N - 1) x value; because increments are
    non-negative, a true zero stays exactly zero and any non-zero value fails, and the summation error of N
    sequential increments stays inside gamma(N - 1) x the computed value.

    Class: 1024 sequential increments of 0.1 (the F1-14 case), a true zero at N = 0, and N = 1.
    Why: D and C are sequential binary64 sums of non-negative per-step increments; the bound states why a zero
    cannot appear from roundoff and why any computed drop or creation is a real physical defect.
    What kills it: a floor tolerance that excuses a real store drop, or gamma(N) in place of gamma(N - 1).
    Second correct implementation: the same relative bound computed per element; same verdicts.
    """
    total = 0.0
    for _ in range(1024):
        total += 0.1
    assert abs(total - 1024 * 0.1) <= gamma(1023) * total
    dropped = store_loss_creation_grade(_dnv2(d_drop_m3=total, steps_normal=1024))
    assert dropped.d_tolerance_m3[0, 0] == pytest.approx(gamma(1023) * total)
    assert (dropped.verdict, dropped.n_over_d) == (NOT_VERIFIED, 1)
    assert store_loss_creation_grade(_dnv2(steps_normal=0)).verdict == VERIFIED
    assert store_loss_creation_grade(_dnv2(steps_normal=1024, steps_flooded=3)).verdict == VERIFIED
    single = store_loss_creation_grade(_dnv2(d_drop_m3=2.0, steps_normal=1))
    assert (single.verdict, single.n_over_d) == (NOT_VERIFIED, 1)
    assert gamma(0) == 0.0
    with pytest.raises(VerificationInputError):
        gamma(-1)
    with pytest.raises(VerificationInputError):
        gamma(True)


def test_node_volume_rows_carry_r_node_store_terms_and_a_diagnostic_h_row():
    """Property: a DNV2 record yields R_node, the D/C row and a DIAGNOSTIC H row, H = R_node - d_drop + c_floor.

    Class: one DNV2 node-interval with distinct dv, dvol, dlink, q_lost, d_drop and c_floor.
    Why: a pass on R_node never stands in for a pass on D and C, so the two rows must be separate, and H is reported
    beside them instead of deciding anything.
    What kills it: folding D and C into R_node, or dropping the H row.
    """
    ds = _dnv2(node_dv_m3=2.0, node_volume_change_m3=1.0, d_drop_m3=0.5, c_floor_m3=0.25)
    grade = node_update_grade(ds, _v2(floor=0.5, k=0.0))
    assert float(grade.r_node_m3[0, 0]) == pytest.approx(1.0)
    assert float(grade.h_m3[0, 0]) == pytest.approx(0.75)
    rows = node_volume_rows(ds, _v2(floor=0.5, k=0.0), "A-BASE/dnv2.bin")
    assert [row.verdict for row in rows[:2]] == [NOT_VERIFIED, NOT_VERIFIED]
    assert rows[2].verdict == DIAGNOSTIC and rows[2].measured == pytest.approx(0.75)
    assert h_diagnostic_row(grade, "A-BASE/dnv2.bin").verdict == DIAGNOSTIC
    row = store_loss_creation_row(store_loss_creation_grade(_dnv2(d_drop_m3=2.0, steps_normal=2)), "A-BASE/dnv2.bin")
    assert row.verdict == NOT_VERIFIED and "gamma" in row.tolerance


def test_a_dnv1_record_is_still_graded_with_the_e4ee1f5_values_and_reads_store_terms_not_checked():
    """Property: node_volume_rows grades a DNV1 record with the e4ee1f5 floor 0.18 and k 48 even when a V2 tolerance is
    passed, and leaves D and C NOT CHECKED because DNV1 carries neither.

    Class: a DNV1 closure inside and outside the 0.18 m3 floor.
    Why: DR-1 keeps the hold's DNV1 files readable, and C09 says the e4ee1f5 values stay the grade for DNV1 runs.
    What kills it: applying the V2 floor to a DNV1 record, or inventing D and C zeros.
    """
    dnv1 = legacy_e4ee1f5_tolerance()
    assert (dnv1.floor_m3, dnv1.k, dnv1.record_version) == (E4EE1F5_FLOOR_M3, E4EE1F5_K, "DNV1")
    assert dnv1.fork_commit == E4EE1F5_F4_BUILD_COMMIT
    passing = _dnv1(node_dv_m3=1.0, node_volume_change_m3=0.5, link_storage_m3=0.5, inflow_volume_m3=1.0)
    rows = node_volume_rows(passing, _v2(floor=999.0, k=999.0), "A/rpt")
    assert rows[0].verdict == VERIFIED and "0.18" in rows[0].tolerance
    assert rows[1].verdict == NOT_CHECKED and "DNV1" in rows[1].reason
    failing = _dnv1(node_dv_m3=1.0, node_volume_change_m3=0.5, link_storage_m3=0.0, inflow_volume_m3=0.0)
    assert node_volume_rows(failing, _v2(floor=999.0, k=999.0), "A/rpt")[0].verdict == NOT_VERIFIED
    with pytest.raises(VerificationInputError, match="DNV2"):
        node_volume_rows(_dnv2(), dnv1, "A/bin")


def test_the_gap_gate_is_a_magnitude_test_and_both_signs_are_undecided():
    """Property: |g| <= bound_g holds at 0 and fails for both +2 and -2 against bound 1: VALID, UNDECIDED, UNDECIDED.

    Class: g = 0, +2, -2 against bound_g = 1 (the AC-B1-1 signed-gap controls), plus an array and a negative bound.
    Why: F1-15 adopted the magnitude test after a signed comparison admitted real gaps of one sign.
    What kills it: ``g <= bound_g`` without the absolute value, or ``|g| < bound_g`` at equality.
    """
    assert g_within_bound(0.0, 1.0) is True
    assert g_within_bound(1.0, 1.0) is True
    assert g_within_bound(2.0, 1.0) is False
    assert g_within_bound(-2.0, 1.0) is False
    assert (gap_verdict(0.0, 1.0), gap_verdict(2.0, 1.0), gap_verdict(-2.0, 1.0)) == (
        "VALID",
        "UNDECIDED",
        "UNDECIDED",
    )
    np.testing.assert_array_equal(g_within_bound(np.array([0.0, 2.0, -2.0]), 1.0), [True, False, False])
    with pytest.raises(VerificationInputError):
        g_within_bound(0.0, -1.0)
    with pytest.raises(VerificationInputError):
        g_within_bound(float("nan"), 1.0)


def test_the_gap_is_evaluated_in_the_fixed_order_and_its_bound_covers_the_six_snapshots():
    """Property: g = ((h1_end - h1_start) + (h2_end - h2_start)) - (v_end - v_start) in exactly that order and bound_g =
    gamma(9) x (|h1_start| + |h1_end| + |h2_start| + |h2_end| + |v_start| + |v_end|).

    Class: six distinct non-binary snapshot values.
    Why: C09 fixes the expression and its order because the bound applies to that arithmetic only; a reassociation
    changes the low bits and makes the analytic bound unsound.
    What kills it: combining the three deltas in another order, or bounding with the sum of the deltas instead of the
    six snapshot magnitudes.
    Second correct implementation: the same expression in numpy float64; same bits.
    """
    h1_start, h1_end, h2_start, h2_end, v_start, v_end = 0.1, 0.3, 0.7, 1.1, 0.4, 1.2
    expected_gap = ((h1_end - h1_start) + (h2_end - h2_start)) - (v_end - v_start)
    expected_bound = gamma(9) * (abs(h1_start) + abs(h1_end) + abs(h2_start) + abs(h2_end) + abs(v_start) + abs(v_end))
    grade = conduit_attribution_grade(
        _dca1(
            half_volume_end1_start_m3=h1_start,
            half_volume_end1_end_m3=h1_end,
            half_volume_end2_start_m3=h2_start,
            half_volume_end2_end_m3=h2_end,
            conduit_volume_start_m3=v_start,
            conduit_volume_end_m3=v_end,
        ),
        _v2(),
    )
    assert grade.gap_m3[0, 0] == expected_gap
    assert grade.bound_g_m3[0, 0] == expected_bound


def test_a_zero_gap_snapshot_passes_and_a_genuine_gap_reads_not_checked():
    """Property: a snapshot-consistent fixture has g = 0 within bound_g and passes e_end, while a genuine 8.73 ft3 gap
    exceeds bound_g and leaves both ends UNDECIDED / NOT CHECKED.

    Class: uniform area motion (h1 1->2, h2 3->4, v 4->6, attributions 1 and 1) and an 8.73 ft3 v-only gap.
    Why: C09's round-3 controls record that a zero gap is accepted and a genuine 8.73 ft3 gap rejected; the gate must
    never turn a real geometric disagreement into a pass or a fail.
    What kills it: a fixed absolute tolerance on g, or an UNDECIDED folded to VERIFIED.
    """
    consistent = _dca1(
        conduit_volume_start_m3=4.0,
        conduit_volume_end_m3=6.0,
        half_volume_end1_start_m3=1.0,
        half_volume_end1_end_m3=2.0,
        half_volume_end2_start_m3=3.0,
        half_volume_end2_end_m3=4.0,
        attribution_end1_m3=1.0,
        attribution_end2_m3=1.0,
    )
    grade = conduit_attribution_grade(consistent, _v2(floor_link=1e-9, k_link=1e-9))
    assert grade.gap_m3[0, 0] == 0.0 and bool(grade.gap_valid[0, 0])
    assert (grade.verdict, grade.n_undecided_ends) == (VERIFIED, 0)
    gap = 8.73 * FT3_TO_M3_FACTOR
    broken = conduit_attribution_grade(_dca1(conduit_volume_end_m3=gap), _v2())
    assert broken.gap_m3[0, 0] == pytest.approx(-gap)
    assert not bool(broken.gap_valid[0, 0])
    assert (broken.verdict, broken.n_undecided_ends, broken.n_over) == (NOT_CHECKED, 2, 0)
    row = conduit_attribution_row(broken, "A-BASE/dca1.bin")
    assert row.verdict == NOT_CHECKED and "2 of 2" in row.reason


def test_conduit_end_grade_applies_the_link_tolerance_only_where_the_gap_is_valid():
    """Property: e_end is |e_end| <= max(floor_link, k_link x abs_q_dt); a valid end over tolerance is NOT VERIFIED,
    while an end behind an invalid gap is UNDECIDED and a grade with no failure but an undecided end is NOT CHECKED.

    Class: a consistent fixture whose end-1 attribution is 0.1 m3 above its half-volume; a floor of 0.01 and 0.2.
    Why: the conduit aggregate E_link cancels equal and opposite end errors, so only the local e_end grade decides it.
    What kills it: grading e_end on E_link, or treating an UNDECIDED end as a pass.
    """
    columns = {
        "conduit_volume_end_m3": 2.0,
        "half_volume_end1_end_m3": 1.0,
        "half_volume_end2_end_m3": 1.0,
        "attribution_end1_m3": 1.1,
        "attribution_end2_m3": 1.0,
    }
    strict = conduit_attribution_grade(_dca1(**columns), _v2(floor_link=0.01, k_link=0.01))
    assert float(strict.e_end1_m3[0, 0]) == pytest.approx(0.1)
    assert float(strict.e_end2_m3[0, 0]) == pytest.approx(0.0)
    assert strict.verdict == NOT_VERIFIED and strict.n_over == 1
    row = conduit_attribution_row(strict, "A/dca1.bin")
    assert row.verdict == NOT_VERIFIED and "conduit 'C1' end 1" in row.measured
    loose = conduit_attribution_grade(_dca1(**columns), _v2(floor_link=0.2, k_link=0.01))
    assert loose.verdict == VERIFIED
    scaled = conduit_attribution_grade(_dca1(**{**columns, "abs_q_dt_m3": 20.0}), _v2(floor_link=0.01, k_link=0.01))
    assert float(scaled.tolerance_m3[0, 0]) == pytest.approx(0.2)
    assert scaled.verdict == VERIFIED
    with pytest.raises(VerificationInputError, match="V2 node tolerance"):
        conduit_attribution_grade(_dca1(**columns), legacy_e4ee1f5_tolerance())
    no_link_values = NodeTolerance(
        floor_m3=0.18,
        k=48.0,
        floor_link_m3=None,
        k_link=None,
        fork_url="https://github.com/lassiterdc/triton",
        fork_commit="abc1234def",
        events=("dorian",),
        rule={"k_quantile": 0.999},
        record_version="DNV2",
    )
    with pytest.raises(VerificationInputError, match="floor_link"):
        conduit_attribution_grade(_dca1(**columns), no_link_values)
    with pytest.raises(VerificationInputError, match="abs_q_dt_m3"):
        conduit_attribution_grade(_dca1(**columns).drop_vars("abs_q_dt_m3"), _v2())


def test_e_link_is_the_conduit_volume_change_less_both_end_attributions():
    """Property: E_link = (v_end - v_start) - attrib_end1 - attrib_end2, reported and never a decider of e_end.

    Class: one conduit with distinct positive and negative end attributions summing to the volume change.
    Why: U12 keeps E_link for the system identity because offsetting end errors cancel in it.
    What kills it: omitting an end attribution or grading it as a pass/fail.
    """
    grade = conduit_attribution_grade(
        _dca1(
            conduit_volume_start_m3=1.0,
            conduit_volume_end_m3=4.0,
            attribution_end1_m3=2.5,
            attribution_end2_m3=-0.5,
        ),
        _v2(),
    )
    assert float(grade.e_link_m3[0, 0]) == pytest.approx(1.0)
    assert float(grade.dvol_link_m3[0, 0]) == pytest.approx(3.0)


def test_system_identity_subtracts_the_conduit_sum_from_the_node_sum_and_grades_the_total():
    """Property: S = sum over nodes of R_node - sum over conduits of E_link, per interval and in total, graded against
    the system continuity tolerance; mismatched interval counts are refused.

    Class: one interval with two nodes and two conduits; a second case over two intervals with a cancelling total.
    Why: the two control volumes share their boundaries, so only their sum is the routing continuity residual.
    What kills it: adding the two sums, grading per-node or per-conduit, or allowing differing interval counts.
    """
    r_node = np.array([[2.0, -0.5], [-1.5, 1.0]])
    e_link = np.array([[1.0, 0.5], [0.0, -0.5]])
    identity = system_identity(r_node, e_link, tolerance_m3=1e-9)
    np.testing.assert_allclose(identity.interval_m3, [0.0, 0.0])
    assert identity.total_m3 == 0.0 and identity.s_m3 == 0.0 and identity.verdict == VERIFIED
    row = system_identity_row(identity, "A/node_and_conduit.bin")
    assert row.measured == 0.0 and row.verdict == VERIFIED and "S" in row.quantity
    nonzero = system_identity(np.array([[1.0]]), np.array([[0.0]]), tolerance_m3=0.5)
    assert nonzero.verdict == NOT_VERIFIED and nonzero.total_m3 == pytest.approx(1.0)
    with pytest.raises(VerificationInputError):
        system_identity(np.zeros((2, 1)), np.zeros((3, 1)), tolerance_m3=1.0)


@pytest.mark.parametrize(
    "e_over,g_over,q_over,attribution,booked_loss,total",
    [
        (False, False, False, "REJECT", "REJECT", "REJECT"),
        (False, False, True, "REJECT", "SUPPORT", "SUPPORT"),
        (False, True, False, "UNDECIDED", "REJECT", "UNDECIDED"),
        (False, True, True, "UNDECIDED", "SUPPORT", "SUPPORT"),
        (True, False, False, "SUPPORT", "REJECT", "SUPPORT"),
        (True, False, True, "SUPPORT", "SUPPORT", "SUPPORT"),
        (True, True, False, "UNDECIDED", "REJECT", "UNDECIDED"),
        (True, True, True, "UNDECIDED", "SUPPORT", "SUPPORT"),
    ],
)
def test_p2_reducer_classifies_all_eight_field_combinations(e_over, g_over, q_over, attribution, booked_loss, total):
    """Property: P2's two channels classify every combination of |e_end| above precision, |g| above bound_g and Q_lost
    above precision; a failed gate leaves attribution UNDECIDED whatever e_end reads, and the total SUPPORTS if
    either channel supports and REJECTS only when both reject.

    Class: the eight combinations of the three booleans (the round-6 table).
    Why: the reducer is the single implementation of P2's falsifier; an UNDECIDED total never counts toward
    falsification.
    What kills it: reading e_end before the gate, or rejecting when booked loss supports.
    Second correct implementation: the same three-condition decision; same table.
    """
    verdict = p2_reducer(
        e_end_m3=2.0 if e_over else 0.0,
        gap_m3=2.0 if g_over else 0.0,
        bound_g_m3=1.0,
        q_lost_m3=2.0 if q_over else 0.0,
        e_end_tolerance_m3=1.0,
        q_lost_tolerance_m3=1.0,
    )
    assert (verdict.attribution, verdict.booked_loss, verdict.total) == (attribution, booked_loss, total)


def test_the_stock_spill_fixture_reads_booked_loss_support_and_an_undecided_never_falsifies():
    """Property: the stock-spill fixture (e_end 0, g 0, Q_lost 2) gives booked-loss SUPPORT and total SUPPORT;
    p2_falsified is True only when every verdict reads REJECT, so an UNDECIDED never counts toward falsification.

    Class: the stock-spill control, a pure REJECT verdict, and a mixed REJECT + UNDECIDED population.
    Why: P2 OBSERVATION of the stock spill and the falsifier's rule that UNDECIDED does not count.
    What kills it: an empty-population vacuous True, or an UNDECIDED folded into REJECT.
    """
    tolerances = {"e_end_tolerance_m3": 0.0, "q_lost_tolerance_m3": 0.0}
    stock_spill = p2_reducer(e_end_m3=0.0, gap_m3=0.0, bound_g_m3=0.5, q_lost_m3=2.0, **tolerances)
    assert (stock_spill.attribution, stock_spill.booked_loss, stock_spill.total) == (
        "REJECT",
        "SUPPORT",
        "SUPPORT",
    )
    reject = p2_reducer(e_end_m3=0.0, gap_m3=0.0, bound_g_m3=0.5, q_lost_m3=0.0, **tolerances)
    undecided = p2_reducer(e_end_m3=0.0, gap_m3=2.0, bound_g_m3=0.5, q_lost_m3=0.0, **tolerances)
    assert reject.total == "REJECT" and undecided.total == "UNDECIDED"
    assert p2_falsified([reject]) is True
    assert p2_falsified([reject, undecided]) is False
    with pytest.raises(VerificationInputError):
        p2_falsified([])
    with pytest.raises(VerificationInputError):
        p2_reducer(e_end_m3=[], gap_m3=[], bound_g_m3=1.0, q_lost_m3=0.0, **tolerances)


# ------------------------------------------------------------------------------------------------
# node_tolerance: the V2 file, its provenance refusal and the DNV1 dnv1 values


def _v2_document() -> dict:
    return {
        "floor_m3": 0.05,
        "k": 12.0,
        "floor_link_m3": 0.02,
        "k_link": 30.0,
        "fork_url": "https://github.com/lassiterdc/triton",
        "fork_commit": "abc1234def",
        "events": ["dorian", "nov_2009"],
        "rule": {"dry_inflow_m3": 0.001, "floor_quantile": 0.999, "k_quantile": 0.999},
        "calibration_run_ids": ["run1", "run2"],
    }


def test_node_tolerance_v2_loads_values_and_provenance_and_refuses_a_file_without_one(tmp_path):
    """Property: node_tolerance_v2.yaml loads floor, k, floor_link and k_link with the fork build pin, events and rule;
    a file missing any value or provenance field is refused.

    Class: a complete file, the nested build form, and one deletion per required field.
    Why: C4 publishes the values with the fork URL and commit, the events and the rule; grading with values of unknown
    origin is refused by design.
    What kills it: accepting a file with values alone, or requiring only one of the provenance fields.
    """
    path = tmp_path / "node_tolerance_v2.yaml"
    document = _v2_document()
    path.write_text(yaml.safe_dump(document))
    tolerance = load_node_tolerance(path)
    assert (tolerance.floor_m3, tolerance.k, tolerance.floor_link_m3, tolerance.k_link) == (0.05, 12.0, 0.02, 30.0)
    assert tolerance.fork_url == document["fork_url"] and tolerance.fork_commit == "abc1234def"
    assert tolerance.events == ("dorian", "nov_2009") and tolerance.rule["floor_quantile"] == 0.999
    assert tolerance.record_version == "DNV2"
    nested = {key: value for key, value in document.items() if not key.startswith("fork_")}
    nested["build"] = {"url": document["fork_url"], "commit": document["fork_commit"]}
    path.write_text(yaml.safe_dump(nested))
    assert load_node_tolerance(path).fork_commit == "abc1234def"
    for missing in (
        "floor_m3",
        "k",
        "floor_link_m3",
        "k_link",
        "fork_url",
        "fork_commit",
        "events",
        "rule",
    ):
        path.write_text(yaml.safe_dump({key: value for key, value in document.items() if key != missing}))
        with pytest.raises(VerificationInputError):
            load_node_tolerance(path)
    for broken in (
        {**document, "floor_m3": -1.0},
        {**document, "k": "many"},
        {**document, "fork_commit": ""},
        {**document, "events": []},
        {**document, "rule": {}},
    ):
        path.write_text(yaml.safe_dump(broken))
        with pytest.raises(VerificationInputError):
            load_node_tolerance(path)
    with pytest.raises(VerificationInputError):
        load_node_tolerance(tmp_path / "absent.yaml")


def test_tolerance_for_record_version_returns_the_legacy_values_for_dnv1_and_loads_v2(tmp_path):
    """Property: a DNV1 record resolves to the e4ee1f5 tolerance (0.18 m3, k 48) with no file; a DNV2 record loads the
    file and refuses when the path is absent; an unknown version is refused.

    Class: the three record versions and the missing-path case.
    Why: DR-1 keeps DNV1 readable and C09 keeps the e4ee1f5 values as its grade while V2 needs its published file.
    What kills it: grading DNV1 with V2 values, or defaulting a missing V2 file to dnv1.
    """
    dnv1 = tolerance_for_record_version("DNV1")
    assert (dnv1.floor_m3, dnv1.k, dnv1.record_version) == (E4EE1F5_FLOOR_M3, E4EE1F5_K, "DNV1")
    assert dnv1.fork_commit == E4EE1F5_F4_BUILD_COMMIT
    path = tmp_path / "node_tolerance_v2.yaml"
    path.write_text(yaml.safe_dump(_v2_document()))
    v2 = tolerance_for_record_version("DNV2", path)
    assert (v2.floor_m3, v2.k, v2.record_version) == (0.05, 12.0, "DNV2")
    with pytest.raises(VerificationInputError):
        tolerance_for_record_version("DNV2")
    with pytest.raises(VerificationInputError):
        tolerance_for_record_version("DNV3", path)
