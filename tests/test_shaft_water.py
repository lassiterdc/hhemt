"""Shaft water on a hand-worked step trace and the node balance with and without it (DR-11)."""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

from hhemt.coupling_exchange import FT3_TO_M3_FACTOR
from hhemt.verification.ledger import (
    NOT_TRACED,
    node_running_balance,
    node_shaft_water_balance,
    shaft_water_by_node,
)
from hhemt.verification.rows import NOT_CHECKED, NOT_VERIFIED, VERIFIED, VerificationInputError

pytestmark = pytest.mark.contract("swmm-shaft-water-balance")

_NODE_TERMS = (
    "node_dv_m3",
    "node_volume_change_m3",
    "q_lost_m3",
    "link_storage_m3",
    "gind_link_m3",
    "gind_lateral_m3",
    "gind_exchange_m3",
)
_PIPE_TERMS = (
    "half_volume_end1_start_m3",
    "half_volume_end1_end_m3",
    "half_volume_end2_start_m3",
    "half_volume_end2_end_m3",
    "attribution_end1_m3",
    "attribution_end2_m3",
)


def _trace(nodes=("J1", "J2")) -> xr.Dataset:
    """A trace with a normal step, a ponded step, a full-pipe EXTRAN step and a flooded step.

    All values are in the engine's units (ft, ft2). J1 moves +1.5 ft3 of excess-area water on the normal
    step only. J2 sums 1.0 * -0.2 and 1.0 * 0.3 ft3 over its two normal steps, for +0.1 ft3.
    """
    branch = np.array([[0, 0], [0, 0], [1, 0], [2, 2]], dtype="int32")
    flags = np.array([[0, 0], [2, 0], [0, 2], [2, 2]], dtype="int32")  # bit 1 isPonded
    area = np.array([[4.0, 2.5], [100.0, 2.0], [100.0, 100.0], [100.0, 100.0]])
    new_area = np.array([[1.0, 1.5], [100.0, 1.0], [100.0, 100.0], [100.0, 100.0]])
    depth_old = np.array([[1.0, 2.0], [1.5, 2.5], [2.0, 2.5], [2.5, 2.5]])
    depth_new = np.array([[1.5, 1.8], [2.5, 2.8], [3.0, 3.5], [3.5, 3.5]])
    n = len(nodes)
    return xr.Dataset(
        {
            name: (("swmm_step", "node_id"), values[:, :n])
            for name, values in {
                "node_branch": branch,
                "node_flags": flags,
                "node_depth_old": depth_old,
                "node_depth_new": depth_new,
                "node_surface_area": area,
                "node_new_surface_area": new_area,
            }.items()
        },
        coords={"swmm_step": np.arange(len(branch)), "node_id": np.asarray(nodes, dtype=f"<U{max(map(len, nodes))}")},
    )


def _dataset(dim: str, names, columns: dict) -> xr.Dataset:
    n_records = next(iter(columns.values())).shape[0]
    return xr.Dataset(
        {name: (("timestep", dim), values) for name, values in columns.items()},
        coords={dim: names, "time_s": ("timestep", 120.0 * np.arange(1, n_records + 1))},
    )


def _balance_inputs(final_by_node: dict[str, float]):
    """One record per node, a balanced zero half-pipe change, and 200 m3 of gross inflow."""
    names = list(final_by_node)
    node_columns = {term: np.zeros((1, len(names))) for term in _NODE_TERMS}
    for j, node in enumerate(names):
        node_columns["node_dv_m3"][0, j] = final_by_node[node]
        node_columns["gind_link_m3"][0, j] = 200.0
    pipe_columns = {term: np.zeros((1, len(names))) for term in _PIPE_TERMS}
    pipe_columns["half_volume_end1_start_m3"][:] = 2.0
    pipe_columns["half_volume_end1_end_m3"][:] = 2.0
    ends = {node: [(f"C{node}", 1)] for node in names}
    return (
        _dataset("node_id", names, node_columns),
        _dataset("link_id", [f"C{node}" for node in names], pipe_columns),
        ends,
    )


def test_shaft_water_sums_excess_area_times_level_change_only_on_normal_unponded_steps() -> None:
    node_ids, shaft = shaft_water_by_node(_trace())
    assert node_ids == ("J1", "J2")
    np.testing.assert_allclose(shaft, [1.5 * FT3_TO_M3_FACTOR, 0.1 * FT3_TO_M3_FACTOR])


def test_a_negative_level_change_carries_its_sign_and_a_ponded_step_is_left_out() -> None:
    trace = _trace(nodes=("J1",))
    trace["node_depth_new"] = (("swmm_step", "node_id"), np.array([[0.8], [5.0], [5.0], [5.0]]))
    trace["node_flags"] = (("swmm_step", "node_id"), np.array([[0], [2], [0], [2]], dtype="int32"))
    node_ids, shaft = shaft_water_by_node(trace)
    assert node_ids == ("J1",)
    # only step 0 counts: 3.0 ft2 * -0.2 ft = -0.6 ft3
    np.testing.assert_allclose(shaft, [-0.6 * FT3_TO_M3_FACTOR])


def test_the_balance_with_shaft_water_differs_from_without_and_untraced_nodes_are_marked() -> None:
    node_volume, conduit, ends = _balance_inputs({"J1": 1.02, "J2": -0.5, "J3": 0.2})
    base = node_running_balance(node_volume, conduit, ends)
    assert base.verdicts == (NOT_VERIFIED, VERIFIED, VERIFIED)

    result = node_shaft_water_balance(node_volume, conduit, ends, _trace())
    assert result.node_ids == ("J1", "J2", "J3")
    assert result.traced == (True, True, False)
    assert result.traced_nodes == ("J1", "J2") and result.untraced_nodes == ("J3",)
    assert result.verdicts_without_shaft_water == base.verdicts
    np.testing.assert_allclose(result.balance_without_shaft_m3, [1.02, -0.5, 0.2])
    np.testing.assert_allclose(result.shaft_water_m3[:2], [1.5 * FT3_TO_M3_FACTOR, 0.1 * FT3_TO_M3_FACTOR])
    assert np.isnan(result.shaft_water_m3[2]) and np.isnan(result.balance_with_shaft_m3[2])
    np.testing.assert_allclose(
        result.balance_with_shaft_m3[:2],
        [1.02 - 1.5 * FT3_TO_M3_FACTOR, -0.5 - 0.1 * FT3_TO_M3_FACTOR],
    )
    assert result.verdicts_with_shaft_water == (VERIFIED, VERIFIED, NOT_TRACED)
    assert result.failing_nodes_with_shaft_water == ()


def test_no_trace_marks_every_node_not_traced_and_keeps_the_present_balance() -> None:
    node_volume, conduit, ends = _balance_inputs({"J1": 1.02, "J2": -0.5})
    result = node_shaft_water_balance(node_volume, conduit, ends)
    assert result.traced == (False, False)
    assert result.untraced_nodes == ("J1", "J2")
    assert result.verdicts_with_shaft_water == (NOT_TRACED, NOT_TRACED)
    assert result.verdicts_without_shaft_water == (NOT_VERIFIED, VERIFIED)
    assert np.all(np.isnan(result.shaft_water_m3)) and np.all(np.isnan(result.balance_with_shaft_m3))
    np.testing.assert_allclose(result.balance_without_shaft_m3, [1.02, -0.5])


def test_a_node_whose_balance_disagrees_or_carries_too_little_water_stays_not_checked() -> None:
    node_volume, conduit, ends = _balance_inputs({"J1": 0.2, "J2": 0.0})
    node_volume["gind_link_m3"] = (("timestep", "node_id"), np.array([[2.0, 200.0]]))
    # J1 has 1 m3 of throughput (half of 2), so it is below the 10 m3 floor; J2 carries enough.
    node_volume["link_storage_m3"] = (("timestep", "node_id"), np.array([[0.0, 0.0]]))
    conduit["attribution_end1_m3"] = (("timestep", "link_id"), np.array([[0.0, 1e-3]]))
    result = node_shaft_water_balance(node_volume, conduit, ends, _trace())
    assert result.verdicts_without_shaft_water == (NOT_CHECKED, NOT_CHECKED)
    assert result.verdicts_with_shaft_water == (NOT_CHECKED, NOT_CHECKED)


def test_a_trace_missing_a_field_or_holding_a_non_finite_value_is_refused() -> None:
    with pytest.raises(VerificationInputError, match="node_surface_area"):
        shaft_water_by_node(_trace().drop_vars("node_surface_area"))
    bad = _trace()
    bad["node_depth_new"] = (("swmm_step", "node_id"), np.array([[np.nan, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]]))
    with pytest.raises(VerificationInputError, match="non-finite"):
        shaft_water_by_node(bad)
    wrong_shape = _trace()
    wrong_shape["node_depth_old"] = (("swmm_step",), np.zeros(4))
    with pytest.raises(VerificationInputError, match="shape"):
        shaft_water_by_node(wrong_shape)
