"""M1 domain ledger, M2 SWMM continuity and M3 exchange conservation on synthetic series.

Every number is chosen by hand and differs per column and per interval, so a swapped or dropped term changes the
result. No solver runs.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from hhemt.verification.ledger import (
    continuity_row,
    domain_ledger,
    exchange_conservation,
    ledger_row,
    m2_rows,
    node_closure,
    path3_volume,
    swmm_continuity,
)
from hhemt.verification.rows import NOT_CHECKED, NOT_VERIFIED, VERIFIED, VerificationInputError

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
