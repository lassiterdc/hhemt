"""The node running balance, its planted-leak check, the print-interval locator and the engine's end order.

Chunk test: it guards ``hhemt.verification.ledger``'s running balance and ``hhemt.verification.model_ends``, and is
promoted into a module test or deleted at the run's final landing.

Every dataset is built here with hand-chosen volumes in the names the two capture readers return, so the expected
balances and verdicts are written down and never read back from the code under test.
"""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

from hhemt.verification.ledger import (
    interval_locator,
    node_interval_storage,
    node_running_balance,
    node_running_balance_row,
    planted_leak_coverage,
)
from hhemt.verification.model_ends import conduit_ends
from hhemt.verification.rows import (
    NOT_CHECKED,
    NOT_VERIFIED,
    UNRESOLVED,
    VERIFIED,
    VerificationInputError,
)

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


def _dataset(dim: str, names: list[str], columns: dict[str, np.ndarray]) -> xr.Dataset:
    n_records = next(iter(columns.values())).shape[0]
    return xr.Dataset(
        {name: (("timestep", dim), values) for name, values in columns.items()},
        coords={dim: names, "time_s": ("timestep", 120.0 * np.arange(1, n_records + 1))},
    )


def _one_conduit_per_node(n_records: int, nodes: dict[str, dict], steps: dict | None = None):
    """Node record, pipe record and end map with end 1 of one conduit at each node.

    ``nodes[name]`` gives any of the node terms plus ``half`` (change of the end-1 half volume) and ``charge``
    (end-1 attribution), each a scalar applied to every record or a sequence of one value per record.
    """
    names = list(nodes)

    def column(key: str) -> np.ndarray:
        return np.column_stack(
            [np.broadcast_to(np.asarray(nodes[name].get(key, 0.0), dtype="float64"), n_records) for name in names]
        )

    node_columns = {term: column(term) for term in _NODE_TERMS}
    if steps is not None:
        node_columns.update({key: np.asarray(values).reshape(n_records, len(names)) for key, values in steps.items()})
    zero = np.zeros((n_records, len(names)))
    pipe_columns = dict.fromkeys(_PIPE_TERMS, zero)
    pipe_columns["half_volume_end1_start_m3"] = np.full_like(zero, 2.0)
    pipe_columns["half_volume_end1_end_m3"] = 2.0 + column("half")
    pipe_columns["attribution_end1_m3"] = column("charge")
    ends = {name: [(f"C{name}", 1)] for name in names}
    return (
        _dataset("node_id", names, node_columns),
        _dataset("link_id", [f"C{name}" for name in names], pipe_columns),
        ends,
    )


def _through(volume: float, n_records: int = 1) -> dict:
    """Gross inflow terms that give a node ``volume`` m3 of throughput: half the sum of the three, split unevenly."""
    per = 2.0 * volume / n_records
    return {"gind_link_m3": per * 0.5, "gind_lateral_m3": per * 0.25, "gind_exchange_m3": per * 0.25}


def test_the_residual_takes_each_term_with_its_own_sign():
    """Property: r = dv - node volume change - q_lost - half-pipe change.

    Class: four different non-zero terms that close to zero. What kills it: any flipped sign or dropped term.
    """
    node, pipe, ends = _one_conduit_per_node(
        1,
        {"J": {"node_dv_m3": 7.0, "node_volume_change_m3": 2.0, "q_lost_m3": 1.5, "half": 3.5, **_through(100.0)}},
    )
    balance = node_running_balance(node, pipe, ends)
    np.testing.assert_allclose(balance.residual_m3, [[0.0]])
    np.testing.assert_allclose(balance.throughput_m3, [100.0])


def test_a_steady_small_leak_that_no_single_record_shows_fails_on_the_balance():
    """Property: the verdict reads the sum from the start of the event, and the whole series is kept.

    Class: 30 records that each miss 0.1 m3, below both limits. What kills it: a per-record grade.
    """
    node, pipe, ends = _one_conduit_per_node(30, {"J": {"node_dv_m3": 0.1, **_through(50.0, 30)}})
    balance = node_running_balance(node, pipe, ends)
    assert np.abs(balance.residual_m3).max() < 1.0
    np.testing.assert_allclose(balance.balance_m3[:, 0], 0.1 * np.arange(1, 31))
    assert balance.failing_nodes == ("J",)


def test_water_that_moves_in_and_out_cancels_in_the_balance():
    """Property: the verdict reads the signed sum, not the size of the single records.

    Class: residuals of +5 and -5 m3 in turn. What kills it: a sum of absolute values or a largest-record grade.
    """
    node, pipe, ends = _one_conduit_per_node(4, {"J": {"node_dv_m3": [5.0, -5.0, 5.0, -5.0], **_through(100.0, 4)}})
    balance = node_running_balance(node, pipe, ends)
    assert balance.passing_nodes == ("J",)
    np.testing.assert_allclose(balance.balance_m3[:, 0], [5.0, 0.0, 5.0, 0.0])


def test_the_three_outcomes_at_the_one_percent_one_m3_and_ten_m3_borders():
    """Property: a node fails above both 1 percent and 1 m3; otherwise it is graded only above 10 m3.

    Class: a node on each side of each of the three borders, one of them failing with a negative balance.
    What kills it: >= for >, min for max of the two limits, a signed comparison, or the 10 m3 rule applied first.
    """
    cases = {
        "at_percent": (1000.0, 10.0, VERIFIED),
        "over_percent": (1000.0, 10.001, NOT_VERIFIED),
        "at_floor": (50.0, 1.0, VERIFIED),
        "under_floor_negative": (50.0, -1.001, NOT_VERIFIED),
        "over_floor_under_percent": (1000.0, 5.0, VERIFIED),
        "at_ten": (10.0, 0.0, NOT_CHECKED),
        "over_ten": (10.001, 0.0, VERIFIED),
        "little_water_failing": (5.0, 1.5, NOT_VERIFIED),
    }
    node, pipe, ends = _one_conduit_per_node(
        1, {name: {"node_dv_m3": lost, **_through(through)} for name, (through, lost, _) in cases.items()}
    )
    balance = node_running_balance(node, pipe, ends)
    assert dict(zip(balance.node_ids, balance.verdicts, strict=True)) == {
        name: verdict for name, (_, _, verdict) in cases.items()
    }


def test_a_node_whose_two_pipe_records_disagree_in_one_record_is_not_checked_by_name():
    """Property: end charges must equal link_storage within 1e-6 m3 in every record, else NOT CHECKED.

    Class: two nodes that would both fail, one off by 2e-6 m3 in its second record only and one by 5e-7 m3.
    What kills it: a check of the summed volumes or of the last record, or a looser limit.
    """
    node, pipe, ends = _one_conduit_per_node(
        3,
        {
            "bad": {"node_dv_m3": 2.0, "charge": 1.0, "link_storage_m3": [1.0, 1.0 + 2e-6, 1.0], **_through(50.0, 3)},
            "good": {"node_dv_m3": 2.0, "charge": 1.0, "link_storage_m3": [1.0, 1.0 + 5e-7, 1.0], **_through(50.0, 3)},
        },
    )
    balance = node_running_balance(node, pipe, ends)
    assert balance.disagreeing_nodes == ("bad",)
    assert balance.unchecked_nodes == ("bad",)
    assert balance.failing_nodes == ("good",)


def test_a_record_without_the_booked_loss_or_on_other_print_intervals_is_refused():
    """Property: a DNV1 record and a pipe record of another run are refused, not graded.

    Class: the node record without q_lost, and the pipe record with shifted times.
    What kills it: a zero filled in for an absent term, or records matched by position in place of time.
    """
    node, pipe, ends = _one_conduit_per_node(2, {"J": _through(50.0, 2)})
    with pytest.raises(VerificationInputError, match="q_lost_m3"):
        node_running_balance(node.drop_vars("q_lost_m3"), pipe, ends)
    with pytest.raises(VerificationInputError, match="print intervals"):
        node_running_balance(node, pipe.assign_coords(time_s=("timestep", [120.0, 360.0])), ends)


def test_the_planted_leak_is_counted_over_the_passing_nodes_of_all_events_together():
    """Property: 5 percent of the throughput is added to each passing node; 95 percent over all events is enough.

    Class: an event with one of ten planted leaks missed (90 percent) beside one with all 30 caught, together
    97.5 percent; a failing node and a node with little water carry no leak.
    What kills it: a per-event requirement, or a leak planted in a failing or NOT CHECKED node.
    """
    missed = _through(12.0)  # 5 percent is 0.6 m3, under the 1 m3 floor
    caught = _through(1000.0)  # 5 percent is 50 m3, over the 10 m3 limit
    first = {f"n{k}": caught for k in range(9)}
    first |= {"small": missed, "failing": {"node_dv_m3": 40.0, **_through(1000.0)}, "dry": _through(2.0)}
    second = {f"n{k}": caught for k in range(30)}
    coverage = planted_leak_coverage(
        {
            "a": node_running_balance(*_one_conduit_per_node(1, first)),
            "b": node_running_balance(*_one_conduit_per_node(1, second)),
        }
    )
    assert coverage.planted == {"a": 10, "b": 30}
    assert coverage.caught == {"a": 9, "b": 30}
    assert coverage.share_by_event == {"a": 0.9, "b": 1.0}
    assert coverage.shown


@pytest.mark.parametrize(
    ("leaking", "n_missed", "verdict"),
    [(True, 0, NOT_VERIFIED), (True, 1, NOT_VERIFIED), (False, 0, VERIFIED), (False, 1, UNRESOLVED)],
)
def test_the_row_names_failing_nodes_and_is_unresolved_when_the_check_is_not_shown(leaking, n_missed, verdict):
    """Property: any failing node reads NOT VERIFIED by name; with none, coverage below 95 percent is UNRESOLVED.

    Class: with and without a failing node, with the planted leak caught at 100 and at 50 percent.
    What kills it: the coverage gate overriding a failure, or a VERIFIED from a check not shown to work.
    """
    nodes = {"sound": _through(1000.0)}
    if n_missed:
        nodes["faint"] = _through(12.0)
    if leaking:
        nodes["J_leak"] = {"node_dv_m3": 40.0, **_through(1000.0)}
    balance = node_running_balance(*_one_conduit_per_node(1, nodes))
    row = node_running_balance_row(balance, planted_leak_coverage({"a": balance}), "evidence.json")
    assert row.verdict == verdict
    assert ("J_leak" in row.measured) is leaking


def test_the_row_of_an_event_with_no_graded_node_is_not_checked():
    """Property: an event in which nothing could be graded is NOT CHECKED, not VERIFIED or UNRESOLVED.

    Class: one node with little water and one whose records disagree. What kills it: an empty failing list read as
    a pass.
    """
    balance = node_running_balance(
        *_one_conduit_per_node(1, {"dry": _through(2.0), "bad": {"link_storage_m3": 1.0, **_through(50.0)}})
    )
    row = node_running_balance_row(balance, planted_leak_coverage({"a": balance}), "evidence.json")
    assert row.verdict == NOT_CHECKED


def test_the_locator_picks_the_pipe_storage_of_each_record_from_the_branch_counts():
    """Property: link_storage when every step was normal, none when every step was surcharged, else half pipes.

    Class: one record per branch mix, including a flooded step beside each pure one.
    What kills it: a flooded step counted as normal or surcharged, or one rule applied to the whole event.
    """
    node, pipe, ends = _one_conduit_per_node(
        5,
        {
            "J": {
                "node_dv_m3": 10.0,
                "node_volume_change_m3": 1.0,
                "q_lost_m3": 0.5,
                "link_storage_m3": 4.0,
                "half": 7.0,
            }
        },
        steps={
            "steps_normal": [3, 0, 2, 3, 0],
            "steps_surcharged": [0, 3, 1, 0, 2],
            "steps_flooded": [0, 0, 0, 1, 1],
        },
    )
    locator = interval_locator(node, pipe, ends)
    np.testing.assert_array_equal(
        locator.storage_term[:, 0], ["link_storage", "none", "half_pipes", "half_pipes", "half_pipes"]
    )
    np.testing.assert_allclose(locator.residual_m3[:, 0], [4.5, 8.5, 1.5, 1.5, 1.5])


def _inp(row: str, a: float, b: float, units: str = "CFS", offsets: str = "DEPTH", shape: str = "CIRCULAR") -> str:
    return (
        f"[OPTIONS]\nFLOW_UNITS {units}\nLINK_OFFSETS {offsets}\n"
        f"[JUNCTIONS]\nA {a} 10\nB {b} 10\n"
        f"[CONDUITS]\n{row}\n"
        f"[XSECTIONS]\nC1 {shape} 1 0 0 0\n"
    )


@pytest.mark.parametrize(
    ("row", "a", "b", "units", "shape", "a_end"),
    [
        ("C1 A B 100 0.01 0 0", 5.0, 4.0, "CFS", "CIRCULAR", 1),  # with the slope
        ("C1 A B 100 0.01 0 0", 4.0, 5.0, "CFS", "CIRCULAR", 2),  # against it
        ("C1 A B 100 0.01 0 2", 5.0, 4.0, "CFS", "CIRCULAR", 2),  # the offsets turn the slope round
        ("C1 A B 100 0.01 0 0", 4.0, 4.0, "CFS", "CIRCULAR", 1),  # flat
        ("C1 A B 100 0.01 0 0", 4.0, 5.0, "CFS", "DUMMY", 1),  # never reversed
        ("C1 A B 100 0.01 0 -0.5", 1.0, 1.2, "CFS", "CIRCULAR", 2),  # a negative offset counts as 0
        ("C1 A B 100 0.01 1.0 0", 0.1, 1.1, "CMS", "CIRCULAR", 2),  # equal in meters, lower at A in feet
    ],
)
def test_conduit_ends_follow_the_order_the_engine_solves(row, a, b, units, shape, a_end):
    """Property: the two ends swap exactly when invert + offset is lower at the first node, as the engine compares.

    Class: slope with and against the row, offsets, a flat pipe, a DUMMY, a negative offset and a metric pipe.
    What kills it: the file order, inverts alone, <= for <, or a comparison in meters.
    """
    assert conduit_ends(_inp(row, a, b, units, shape=shape)) == {"A": [("C1", a_end)], "B": [("C1", 3 - a_end)]}


def test_conduit_ends_refuse_elevation_offsets():
    """Property: offsets given as elevations are refused with the reason.

    Class: a valid ELEVATION model. What kills it: its offsets added to the inverts as depths.
    """
    with pytest.raises(VerificationInputError, match="LINK_OFFSETS ELEVATION"):
        conduit_ends(_inp("C1 A B 100 0.01 5 4", 5.0, 4.0, offsets="ELEVATION"))


def test_the_balance_of_a_conduit_laid_against_its_slope_closes_only_with_the_engine_order():
    """Property: each node takes the half pipe of its own end after the reversal.

    Class: row A to B with A lower, so end 1 lies at B. What kills it: the file order, which leaves -2 and +2 m3.
    """
    ends = conduit_ends(_inp("C1 A B 100 0.01 0 0", 4.0, 5.0))
    node_columns = {term: np.zeros((1, 2)) for term in _NODE_TERMS}
    node_columns["node_dv_m3"] = node_columns["link_storage_m3"] = np.array([[1.0, 3.0]])  # nodes A, B
    pipe_columns = {term: np.zeros((1, 1)) for term in _PIPE_TERMS}
    pipe_columns["half_volume_end1_end_m3"] = pipe_columns["attribution_end1_m3"] = np.array([[3.0]])
    pipe_columns["half_volume_end2_end_m3"] = pipe_columns["attribution_end2_m3"] = np.array([[1.0]])
    balance = node_running_balance(
        _dataset("node_id", ["A", "B"], node_columns), _dataset("link_id", ["C1"], pipe_columns), ends
    )
    np.testing.assert_allclose(balance.balance_m3, [[0.0, 0.0]])
    assert balance.disagreeing_nodes == ()


def _exact_run(nodes: dict[str, dict], n_records: int, pipe_volume_change=None):
    """A DNV4 node record with the pipe record of the exact update: one conduit per node, its end 1 at the node.

    ``nodes`` is as in ``_one_conduit_per_node``; ``charge`` is also what the pipe's volume changes by unless
    ``pipe_volume_change`` says otherwise. ``carried`` is the largest carried level of each record, in m.
    """
    node, pipe, ends = _one_conduit_per_node(n_records, nodes)
    node.attrs["record_version"] = "DNV4"
    node["carried_level_max_m"] = (
        ("timestep", "node_id"),
        np.column_stack(
            [np.broadcast_to(np.asarray(v.get("carried", 0.0), dtype="float64"), n_records) for v in nodes.values()]
        ),
    )
    change = pipe["attribution_end1_m3"].values if pipe_volume_change is None else pipe_volume_change
    pipe["conduit_volume_start_m3"] = (("timestep", "link_id"), np.zeros_like(change))
    pipe["conduit_volume_end_m3"] = (("timestep", "link_id"), np.array(change))
    return node, pipe, ends


def test_an_exact_run_takes_the_charged_pipe_water_as_the_store_and_never_subtracts_the_carried_water():
    """Property: r = dv - node volume change - q_lost - link_storage, whatever the half pipes and the carried water.

    Class: the half pipe changes by 9 m3 where 3 m3 is charged, with carried water of 0.005 m.
    What kills it: the half-pipe store of the present rule, or the carried water taken off the balance.
    """
    node, pipe, ends = _exact_run(
        {
            "J": {
                "node_dv_m3": 7.0,
                "node_volume_change_m3": 2.0,
                "link_storage_m3": 3.0,
                "charge": 3.0,
                "half": 9.0,
                "carried": 0.005,
                **_through(100.0),
            }
        },
        1,
    )
    balance = node_running_balance(node, pipe, ends)
    np.testing.assert_allclose(balance.residual_m3, [[2.0]])


def test_water_stored_late_or_early_fails_its_own_interval_although_the_total_is_zero():
    """Property: each print interval is graded on its own against max(0.001 m3, 0.001 m x area).

    Class: a node 1 m3 late and made good, one 1 m3 early and made good, one inside the limit, and one whose balance
    is exact while a step carried 0.011 m. What kills it: a grade of the total, or a limit without the area.
    """
    node, _, _ = _exact_run(
        {
            "late": {"node_dv_m3": [1.0, -1.0]},
            "early": {"node_dv_m3": [-1.0, 1.0]},
            "inside": {"node_dv_m3": [0.0019, -0.0019]},
            "carried": {"carried": [0.0, 0.011]},
            "sound": {"carried": [0.01, 0.0]},
        },
        2,
    )
    grade = node_interval_storage(node, 2.0)
    np.testing.assert_allclose(grade.limit_m3, 0.002)
    assert grade.failing_nodes == ("late", "early", "carried")
    assert grade.verdict == NOT_VERIFIED
    assert node_interval_storage(node, 2000.0).failing_nodes == ("carried",)
    with pytest.raises(VerificationInputError, match="surface area"):
        node_interval_storage(node, 0.0)
    node.attrs["record_version"] = "DNV2"
    with pytest.raises(VerificationInputError, match="DNV4"):
        node_interval_storage(node, 2.0)


def test_an_exact_run_refuses_a_pipe_whose_two_charges_miss_its_volume_change():
    """Property: attribution_end1 + attribution_end2 equals the conduit's volume change within 1e-6 m3.

    Class: one conduit whose volume changes by 3 m3 and is charged 2 m3, in the second record only.
    What kills it: no check, or a check of the record total that another record makes good for.
    """
    nodes = {"J": {"charge": 2.0, "link_storage_m3": 2.0, **_through(50.0, 2)}}
    node, pipe, ends = _exact_run(nodes, 2, pipe_volume_change=np.array([[2.0], [3.0]]))
    with pytest.raises(VerificationInputError, match="CJ"):
        node_running_balance(node, pipe, ends)
    node.attrs["record_version"] = "DNV2"
    node_running_balance(node, pipe, ends)
