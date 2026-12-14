"""The DR-9 result row: what it admits and what it refuses, plus the agreement-row verdict rule."""

from __future__ import annotations

import numpy as np
import pytest

from hhemt.verification.agreement import difference_row, difference_statistics
from hhemt.verification.rows import (
    CONTEXT_COLUMNS,
    DIAGNOSTIC,
    NOT_APPLICABLE,
    NOT_CHECKED,
    NOT_VERIFIED,
    UNRESOLVED,
    VERIFIED,
    ResultRow,
    VerificationInputError,
    diagnostic_row,
    event_table,
    not_applicable_row,
    not_checked_row,
    rows_to_frame,
    tally_verdicts,
)


def _row(**kw):
    base = dict(
        measure="M1",
        quantity="residual",
        verdict=VERIFIED,
        expectation="zero",
        tolerance="1e-6 m3",
        measured=0.0,
        evidence_path="A-BASE/run1/domain_balance.csv",
    )
    base.update(kw)
    return ResultRow(**base)


def test_a_complete_row_round_trips_into_a_frame_in_field_order():
    frame = rows_to_frame([_row(), _row(measure="M10", measured=2.5)])
    assert list(frame.columns) == [
        "measure",
        "quantity",
        "verdict",
        "expectation",
        "tolerance",
        "measured",
        "evidence_path",
        "reason",
    ]
    assert frame["measured"].tolist() == [0.0, 2.5]
    assert frame["reason"].isna().all()


def test_not_checked_needs_its_reason_and_needs_no_measured_value():
    row = not_checked_row("M10", "K3", "exp", "tol", "no outfall qualifies", "a/b.csv")
    assert row.verdict == NOT_CHECKED and row.measured is None
    with pytest.raises(VerificationInputError, match="reason"):
        ResultRow("M10", "K3", NOT_CHECKED, "exp", "tol", None, "a/b.csv")


@pytest.mark.parametrize(
    "overrides",
    [
        {"verdict": "PASSED"},
        {"measure": "M11"},
        {"measure": "M0"},
        {"measured": None},
        {"measured": float("nan")},
        {"reason": "because"},
        {"tolerance": "  "},
        {"expectation": ""},
        {"evidence_path": "/abs/path.csv"},
        {"evidence_path": "../outside.csv"},
        {"evidence_path": "a/../../b.csv"},
    ],
)
def test_a_row_that_breaks_the_schema_is_refused(overrides):
    with pytest.raises(VerificationInputError):
        _row(**overrides)


def test_a_relative_evidence_path_with_dots_in_names_is_kept():
    assert _row(evidence_path="v1.2/run..a/file.csv").evidence_path == "v1.2/run..a/file.csv"


def test_difference_row_passes_at_the_tolerance_and_fails_above_it():
    diff = difference_statistics([1.0, 2.0, 3.0], [1.0, 2.5, 3.0])  # max_abs 0.5
    at = difference_row("M4", "depth", diff, max_abs_tolerance=0.5, unit="m", evidence_path="x.nc")
    over = difference_row("M4", "depth", diff, max_abs_tolerance=0.49, unit="m", evidence_path="x.nc")
    assert (at.verdict, over.verdict) == (VERIFIED, NOT_VERIFIED)
    assert at.measured == pytest.approx(0.5)
    assert "0.49" in over.tolerance


EVENTS = [f"E{i}" for i in range(1, 7)]
SCALARS = [("M1", "residual"), ("M2", "continuity"), ("M7", "d1/d2")]


def _event_rows(i, drop=None):
    rows = [
        _row(measure="M1", quantity="residual", measured=0.1 * i),
        _row(measure="M2", quantity="continuity", measured=10.0 * i, verdict=NOT_VERIFIED),
        _row(measure="M7", quantity="d1/d2", measured=1.0 + i),
        _row(measure="M9", quantity="neutrality", measured=0.0),  # not an M1-M7 scalar: left out of the table
    ]
    return [r for r in rows if r.quantity != drop]


def _all_events():
    return {e: _event_rows(i) for i, e in enumerate(EVENTS, 1)}


def test_event_table_has_one_row_per_event_and_scalar_in_the_requested_order():
    table = event_table(_all_events(), events=EVENTS, scalars=SCALARS, context=None)
    assert len(table) == 6 * 3
    assert table["event"].tolist() == [e for e in EVENTS for _ in SCALARS]
    assert table["quantity"].tolist() == ["residual", "continuity", "d1/d2"] * 6
    e3 = table[table["event"] == "E3"].set_index("quantity")
    assert e3["measured"].tolist() == pytest.approx([0.3, 30.0, 4.0])
    assert e3.loc["continuity", "verdict"] == NOT_VERIFIED
    assert list(table.columns[-len(CONTEXT_COLUMNS) :]) == list(CONTEXT_COLUMNS)


def test_event_table_context_absent_is_an_explicit_empty_marker_and_present_carries_the_distribution():
    absent = event_table(_all_events(), events=EVENTS, scalars=SCALARS, context=None)
    assert not absent["context_available"].any() and (absent["context_n"] == 0).all()
    assert absent["context_median"].isna().all()
    context = {("M1", "residual"): np.arange(1.0, 72.0), ("M7", "d1/d2"): [2.0, np.nan, 4.0]}
    table = event_table(_all_events(), events=EVENTS, scalars=SCALARS, context=context)
    first = table[table["quantity"] == "residual"].iloc[0]
    assert (first["context_available"], first["context_n"]) == (True, 71)
    assert (first["context_min"], first["context_median"], first["context_max"]) == (1.0, 36.0, 71.0)
    assert first["context_p05"] == pytest.approx(4.5) and first["context_p95"] == pytest.approx(67.5)
    nan_dropped = table[table["quantity"] == "d1/d2"].iloc[0]
    assert (nan_dropped["context_n"], nan_dropped["context_median"]) == (2, 3.0)
    omitted = table[table["quantity"] == "continuity"].iloc[0]
    assert not omitted["context_available"] and np.isnan(omitted["context_max"])


def test_event_table_refuses_a_missing_event_and_a_missing_scalar_naming_both():
    rows = _all_events()
    with pytest.raises(VerificationInputError, match="E6"):
        event_table({k: v for k, v in rows.items() if k != "E6"}, events=EVENTS, scalars=SCALARS, context=None)
    rows["E4"] = _event_rows(4, drop="continuity")
    with pytest.raises(VerificationInputError, match=r"E4.*continuity"):
        event_table(rows, events=EVENTS, scalars=SCALARS, context=None)


def test_event_table_refuses_duplicates_extra_events_non_m1_to_m7_scalars_and_empty_context():
    rows = _all_events()
    with pytest.raises(VerificationInputError, match="twice"):
        event_table({**rows, "E1": _event_rows(1) + _event_rows(1)}, events=EVENTS, scalars=SCALARS, context=None)
    with pytest.raises(VerificationInputError, match="unrequested"):
        event_table({**rows, "E7": _event_rows(7)}, events=EVENTS, scalars=SCALARS, context=None)
    with pytest.raises(VerificationInputError, match="M1-M7"):
        event_table(rows, events=EVENTS, scalars=[("M9", "neutrality")], context=None)
    with pytest.raises(VerificationInputError, match="finite"):
        event_table(rows, events=EVENTS, scalars=SCALARS, context={("M1", "residual"): [np.nan]})


def test_a_diagnostic_row_reports_a_value_with_no_verdict_and_carries_no_reason():
    row = diagnostic_row("M6", "non-convergence share", "reported only", 0.25, "A-BASE/run1/swmm_step_diag.bin")
    assert (row.verdict, row.measured, row.reason) == (DIAGNOSTIC, 0.25, None)
    with pytest.raises(VerificationInputError, match="reason"):
        _row(verdict=DIAGNOSTIC, measured=1.0, reason="because")
    with pytest.raises(VerificationInputError, match="measured"):
        _row(verdict=DIAGNOSTIC, measured=None)


def test_a_not_applicable_row_names_the_purpose_that_makes_the_measure_inapplicable():
    row = not_applicable_row(
        "M2", "node term", "within tolerance", "1e-6 m3", "a stock SWMM run captures no node record", "A/rpt"
    )
    assert (row.verdict, row.measured) == (NOT_APPLICABLE, None)
    assert row.reason == "a stock SWMM run captures no node record"
    with pytest.raises(VerificationInputError, match="NOT APPLICABLE"):
        _row(verdict=NOT_APPLICABLE, measured=None)


def test_the_failing_and_missing_tallies_leave_diagnostics_and_inapplicable_rows_out():
    rows = [
        _row(),
        _row(verdict=NOT_VERIFIED, measured=1.0),
        _row(verdict=UNRESOLVED, measured=1.0),
        _row(verdict=NOT_CHECKED, measured=None, reason="no record"),
        _row(verdict=NOT_APPLICABLE, measured=None, reason="cannot apply"),
        _row(verdict=DIAGNOSTIC, measured=0.5),
    ]
    tally = tally_verdicts(rows)
    assert (tally.failing, tally.missing, tally.total) == (2, 1, 6)
    assert (tally.counts[DIAGNOSTIC], tally.counts[NOT_APPLICABLE]) == (1, 1)
    assert sum(tally.counts.values()) == tally.total
