"""AC-T1-1: the DR-1 node volume record, the M2 node term and the DR-4 verdict tallies, end to end.

The record is written here in the solver layout (four int32 header, then one fixed-size record per print
interval) so the reader is exercised against bytes rather than against a reader-built object.
"""

from __future__ import annotations

import struct

import numpy as np
import pandas as pd
import pytest

from hhemt.coupling_diagnostics import MAGIC_SWMM_NODE_VOLUME, read_swmm_node_volume
from hhemt.coupling_exchange import FT3_TO_M3_FACTOR
from hhemt.verification.ledger import m2_rows, node_closure, swmm_continuity
from hhemt.verification.rows import (
    DIAGNOSTIC,
    NOT_APPLICABLE,
    NOT_CHECKED,
    NOT_VERIFIED,
    VERIFIED,
    diagnostic_row,
    not_applicable_row,
    not_checked_row,
    tally_verdicts,
)

NODES = ("J1", "J2")


def _record(t_end, d_v, d_node_volume, link_storage, inflow_volume, outflow_volume, steps):
    return {
        "t_end": t_end,
        "d_v": d_v,
        "d_node_volume": d_node_volume,
        "link_storage": link_storage,
        "inflow_volume": inflow_volume,
        "outflow_volume": outflow_volume,
        "steps": steps,
    }


def _write_node_volume(tmp_path, records, nodes=NODES):
    """Write ``swmm_node_volume.bin`` and its sidecar in the layout the solver writes."""
    path = tmp_path / "swmm_node_volume.bin"
    n = len(nodes)
    with path.open("wb") as handle:
        handle.write(struct.pack("<4i", MAGIC_SWMM_NODE_VOLUME, 1, 8, n))
        for record in records:
            handle.write(struct.pack("<d", record["t_end"]))
            for name in ("d_v", "d_node_volume", "link_storage", "inflow_volume", "outflow_volume"):
                handle.write(struct.pack(f"<{n}d", *record[name]))
            for column in range(3):
                handle.write(struct.pack(f"<{n}i", *(row[column] for row in record["steps"])))
    sidecar = tmp_path / "swmm_node_volume.nodes"
    sidecar.write_text("".join(f"{node}\n" for node in nodes))
    return path, sidecar


def test_the_record_reader_decodes_every_term_in_m3_and_keeps_the_branch_step_counts(tmp_path):
    path, sidecar = _write_node_volume(
        tmp_path,
        [
            _record(
                60.0,
                [1.0, 2.0],
                [0.5, 1.0],
                [0.5, 1.0],
                [1.0, 3.0],
                [1.0, 0.0],
                [(5, 1, 0), (4, 2, 1)],
            )
        ],
    )
    ds = read_swmm_node_volume(path, sidecar)
    assert tuple(ds["node_id"].values) == NODES
    assert ds["time_s"].values.tolist() == [60.0]
    assert ds["node_dv_m3"].values.tolist() == [[1.0 * FT3_TO_M3_FACTOR, 2.0 * FT3_TO_M3_FACTOR]]
    assert ds["inflow_volume_m3"].values.tolist() == [[1.0 * FT3_TO_M3_FACTOR, 3.0 * FT3_TO_M3_FACTOR]]
    assert ds["steps_flooded"].values.tolist() == [[0, 1]]
    assert ds["node_dv_m3"].attrs["units"] == "m3"


def test_m2_grades_the_system_scalars_and_leaves_the_node_term_not_checked_without_the_record():
    continuity = swmm_continuity({"flow_routing": 0.1}, pd.Series({"J2": -0.4}), tolerance_percent=0.3)
    system, node = m2_rows(continuity, None, "A-BASE/run1/rpt")
    assert (system.verdict, system.measured) == (VERIFIED, 0.1)
    assert "'flow_routing'" in system.quantity
    assert node.verdict == NOT_CHECKED and "swmm_node_volume.bin" in node.reason


def test_m2_grades_the_node_term_against_the_floor_and_k_so_a_closure_beyond_both_fails(tmp_path):
    path, sidecar = _write_node_volume(
        tmp_path,
        [
            _record(
                60.0,
                [1.0, 2.02],
                [0.5, 1.0],
                [0.5, 1.0],
                [1.0, 1.0],
                [0.0, 0.0],
                [(6, 0, 0), (6, 0, 0)],
            )
        ],
    )
    ds = read_swmm_node_volume(path, sidecar)
    grade = node_closure(ds, abs_floor_m3=0.0, k=0.0)
    # J2 takes in 2.02 ft3 of which 1.0 ft3 of depth and 1.0 ft3 of link storage are accounted for.
    assert (grade.worst_node, grade.worst_closure_m3) == ("J2", pytest.approx(0.02 * FT3_TO_M3_FACTOR))
    assert grade.verdict == NOT_VERIFIED
    excused = node_closure(ds, abs_floor_m3=0.03 * FT3_TO_M3_FACTOR, k=0.0)
    assert excused.verdict == VERIFIED


def test_the_failing_and_missing_tallies_leave_not_applicable_and_diagnostic_rows_out():
    rows = [
        not_applicable_row(
            "M2", "node term", "within tolerance", "1e-6 m3", "a stock run captures no node record", "A/rpt"
        ),
        diagnostic_row("M6", "non-convergence share", "reported only", 0.25, "A/swmm_step_diag.bin"),
        not_checked_row("M4", "agreement", "no drift", "1e-3 m", "no second model was run", "A/rpt"),
    ]
    tally = tally_verdicts(rows)
    assert (tally.failing, tally.missing) == (0, 1)
    assert (tally.counts[NOT_APPLICABLE], tally.counts[DIAGNOSTIC]) == (1, 1)


def test_a_graded_m6_pair_feeds_the_tally_with_not_verified_and_unresolved_failing_and_not_checked_missing():
    """The AC-T1-1 M6 pairs at tolerance 1, fed to the DR-4 tally: failing counts both failure verdicts."""
    from hhemt.verification.numerics import InterventionPair, OpenLoopArm, intervention_harm_rows

    def rows_for(base_closure, arm_closure, tolerance):
        pair = InterventionPair(
            "MAX_TRIALS",
            8.0,
            32.0,
            OpenLoopArm("base", np.array([base_closure]), np.array([2], dtype="int64")),
            OpenLoopArm("arm", np.array([arm_closure]), np.array([1], dtype="int64")),
            ("J1",),
        )
        return intervention_harm_rows(pair, tolerance_m3=tolerance, evidence_path="A/pairs.csv")

    tolerance = np.array([1.0])
    graded = rows_for(4.0, 1.0, tolerance) + rows_for(1.0, 4.0, tolerance) + rows_for(4.0, 4.0, tolerance)
    assert [row.verdict for row in graded] == [NOT_VERIFIED, "UNRESOLVED", VERIFIED]
    unset = rows_for(4.0, 1.0, None)
    tally = tally_verdicts(graded + unset)
    assert (tally.failing, tally.missing, tally.total) == (2, 1, 4)
