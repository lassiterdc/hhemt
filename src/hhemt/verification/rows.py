"""The result row every verification measure writes, and its validation (design decisions DR-4, DR-9).

A row carries one verdict among ``VERIFIED``, ``NOT VERIFIED``, ``UNRESOLVED``, ``NOT CHECKED``,
``NOT APPLICABLE`` and ``DIAGNOSTIC``, the expectation and the tolerance (both written before the value
is read), the measured value and a relative evidence path. A ``NOT CHECKED`` row carries the reason the
measure could not be taken and a ``NOT APPLICABLE`` row carries the purpose that makes the measure
inapplicable; both are reasons, and no other verdict carries one. ``DIAGNOSTIC`` is a reported quantity
with no verdict at all. Neither ``NOT APPLICABLE`` nor ``DIAGNOSTIC`` counts toward the failing or the
missing tally (DR-4). A measure that cannot produce a row does not get one filled in with a verdict: it
raises :class:`VerificationInputError` or returns an explicit ``NOT CHECKED`` row with the reason.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import PurePosixPath, PureWindowsPath

import numpy as np
import pandas as pd

from ..exceptions import TRITONSWMMError

__all__ = [
    "DIAGNOSTIC",
    "NOT_APPLICABLE",
    "NOT_CHECKED",
    "NOT_VERIFIED",
    "UNRESOLVED",
    "VERDICTS",
    "VERIFIED",
    "CONTEXT_COLUMNS",
    "ResultRow",
    "VerdictTally",
    "VerificationInputError",
    "diagnostic_row",
    "event_table",
    "not_applicable_row",
    "not_checked_row",
    "pass_fail",
    "rows_to_frame",
    "tally_verdicts",
]

VERIFIED = "VERIFIED"
NOT_VERIFIED = "NOT VERIFIED"
UNRESOLVED = "UNRESOLVED"
NOT_CHECKED = "NOT CHECKED"
NOT_APPLICABLE = "NOT APPLICABLE"
DIAGNOSTIC = "DIAGNOSTIC"
VERDICTS = (VERIFIED, NOT_VERIFIED, UNRESOLVED, NOT_CHECKED, NOT_APPLICABLE, DIAGNOSTIC)

_MEASURE_PATTERN = re.compile(r"^M(10|[1-9])$")


class VerificationInputError(TRITONSWMMError):
    """A verification measure was handed input it must refuse rather than turn into a verdict.

    Raised for inputs of the wrong shape, a refinement sequence missing a required level, a
    sensitivity series offered to a convergence function, and a row that breaks the DR-9 schema.
    """


@dataclass(frozen=True)
class ResultRow:
    """One verification result row.

    Attributes
    ----------
    measure : str
        ``M1`` to ``M10``.
    quantity : str
        What was measured, in words a table column can carry.
    verdict : str
        One of :data:`VERDICTS`. ``NOT APPLICABLE`` marks a measure that cannot apply to a run by the run's own
        purpose, and ``DIAGNOSTIC`` a quantity reported with no verdict.
    expectation : str
        The expectation, written before the value was read.
    tolerance : str
        The tolerance, written before the value was read.
    measured : float or int or str or None
        The measured value, naming the deciding quantity where the measure has one (the node and interval
        whose closure decided an M2 node-term grade). Required unless the verdict is ``NOT CHECKED``.
    evidence_path : str
        Path of the evidence, relative to the campaign data root (POSIX separators, no ``..``).
    reason : str or None
        Why the row is ``NOT CHECKED``, or the purpose that makes it ``NOT APPLICABLE``; required there and
        refused on every other verdict.
    """

    measure: str
    quantity: str
    verdict: str
    expectation: str
    tolerance: str
    measured: float | int | str | None
    evidence_path: str
    reason: str | None = None

    def __post_init__(self) -> None:
        if not _MEASURE_PATTERN.match(self.measure):
            raise VerificationInputError(f"result row measure {self.measure!r} is not one of M1 to M10")
        if self.verdict not in VERDICTS:
            raise VerificationInputError(f"result row verdict {self.verdict!r} is not one of {VERDICTS}")
        for name in ("quantity", "expectation", "tolerance", "evidence_path"):
            if not str(getattr(self, name)).strip():
                raise VerificationInputError(f"result row field {name!r} is empty")
        path = str(self.evidence_path)
        if (
            PurePosixPath(path).is_absolute()
            or PureWindowsPath(path).is_absolute()
            or ".." in PurePosixPath(path).parts
        ):
            raise VerificationInputError(
                f"result row evidence path {path!r} must be relative and stay inside the data root"
            )
        if self.verdict in (NOT_CHECKED, NOT_APPLICABLE):
            if not (self.reason and self.reason.strip()):
                raise VerificationInputError(f"a {self.verdict} row must carry its reason")
            return
        if self.reason is not None:
            raise VerificationInputError(
                f"a {self.verdict} row carries no reason; only NOT CHECKED and NOT APPLICABLE rows do"
            )
        if self.measured is None:
            raise VerificationInputError(f"a {self.verdict} row needs a measured value; none was given")
        if not isinstance(self.measured, str) and not math.isfinite(float(self.measured)):
            raise VerificationInputError(f"a {self.verdict} row needs a finite measured value, not {self.measured!r}")

    def as_dict(self) -> dict[str, object]:
        """Return the row as a plain dict, one entry per field."""
        return asdict(self)


def not_checked_row(
    measure: str, quantity: str, expectation: str, tolerance: str, reason: str, evidence_path: str
) -> ResultRow:
    """Build a ``NOT CHECKED`` row; the reason is the one argument that is never optional."""
    return ResultRow(measure, quantity, NOT_CHECKED, expectation, tolerance, None, evidence_path, reason)


def not_applicable_row(
    measure: str, quantity: str, expectation: str, tolerance: str, purpose: str, evidence_path: str
) -> ResultRow:
    """Build a ``NOT APPLICABLE`` row; ``purpose`` names why the run makes the measure inapplicable."""
    return ResultRow(measure, quantity, NOT_APPLICABLE, expectation, tolerance, None, evidence_path, purpose)


def diagnostic_row(
    measure: str, quantity: str, expectation: str, measured: float | int, evidence_path: str
) -> ResultRow:
    """Build a ``DIAGNOSTIC`` row: a reported quantity with no verdict and therefore no tolerance to meet."""
    return ResultRow(
        measure,
        quantity,
        DIAGNOSTIC,
        expectation,
        "none: a diagnostic is reported without a verdict",
        measured,
        evidence_path,
    )


def pass_fail(passed: bool) -> str:
    """Return ``VERIFIED`` for a passed check and ``NOT VERIFIED`` for a failed one."""
    return VERIFIED if passed else NOT_VERIFIED


@dataclass(frozen=True)
class VerdictTally:
    """How many rows carry each verdict, with the two tallies a report quotes.

    Attributes
    ----------
    counts : dict of str to int
        One count per :data:`VERDICTS` entry, zero included.
    failing : int
        Rows that ``NOT VERIFIED`` or ``UNRESOLVED``.
    missing : int
        Rows that ``NOT CHECKED``.
    total : int
        Every row counted, which is the sum of ``counts``.
    """

    counts: dict[str, int]
    failing: int
    missing: int
    total: int


def tally_verdicts(rows: Sequence[ResultRow]) -> VerdictTally:
    """Count ``rows`` by verdict; ``NOT APPLICABLE`` and ``DIAGNOSTIC`` enter neither tally (DR-4)."""
    counts = dict.fromkeys(VERDICTS, 0)
    for row in rows:
        counts[row.verdict] += 1
    return VerdictTally(
        counts=counts,
        failing=counts[NOT_VERIFIED] + counts[UNRESOLVED],
        missing=counts[NOT_CHECKED],
        total=len(rows),
    )


def rows_to_frame(rows: list[ResultRow]) -> pd.DataFrame:
    """Return the rows as a DataFrame with one column per field, in the field order."""
    return pd.DataFrame([row.as_dict() for row in rows], columns=pd.Index(list(ResultRow.__dataclass_fields__)))


# The columns M8 adds from the production distribution; ``context_available`` is the explicit empty marker.
CONTEXT_COLUMNS = (
    "context_available",
    "context_n",
    "context_min",
    "context_p05",
    "context_median",
    "context_p95",
    "context_max",
)
_EVENT_MEASURES = tuple(f"M{i}" for i in range(1, 8))


def event_table(
    rows_by_event: Mapping[str, Sequence[ResultRow]],
    *,
    events: Sequence[str],
    scalars: Sequence[tuple[str, str]],
    context: Mapping[tuple[str, str], Sequence[float]] | None,
) -> pd.DataFrame:
    """M8: tabulate every M1-M7 scalar across the events, with the production distribution as context.

    Parameters
    ----------
    rows_by_event : mapping of str to sequence of ResultRow
        The DR-9 rows each event produced.
    events : sequence of str
        The events the table must cover (the six verification events), in table order.
    scalars : sequence of (measure, quantity)
        The scalars every event must carry, identified by a row's ``measure`` (``M1`` to ``M7``) and ``quantity``.
    context : mapping of (measure, quantity) to values, or None
        The same scalar over the production events (71 of them). A scalar the mapping omits, or ``None`` for all, gets
        ``context_available`` False and empty statistics; a scalar's values are never invented.

    Returns
    -------
    pandas.DataFrame
        One row per (event, scalar), in ``events`` then ``scalars`` order: ``event``, the row fields, then
        :data:`CONTEXT_COLUMNS`.

    Raises
    ------
    VerificationInputError
        If an event is missing, carries an event not asked for, lacks a scalar or holds one twice, a scalar is not
        M1-M7, or a context series has no finite value.
    """
    events = list(events)
    scalars = [(str(m), str(q)) for m, q in scalars]
    if not events or not scalars:
        raise VerificationInputError("the event table needs at least one event and one scalar")
    bad = [m for m, _ in scalars if m not in _EVENT_MEASURES]
    if bad:
        raise VerificationInputError(f"the event table tabulates M1-M7 scalars only, not {sorted(set(bad))}")
    missing = [e for e in events if e not in rows_by_event]
    if missing:
        raise VerificationInputError(f"the event table lacks the event(s) {missing}")
    extra = [e for e in rows_by_event if e not in events]
    if extra:
        raise VerificationInputError(f"the event table was given the unrequested event(s) {extra}")
    stats: dict[tuple[str, str], dict[str, object]] = {}
    for key in scalars:
        values = None if context is None or key not in context else np.asarray(context[key], dtype="float64")
        if values is None:
            stats[key] = dict.fromkeys(CONTEXT_COLUMNS, np.nan) | {"context_available": False, "context_n": 0}
            continue
        values = values[np.isfinite(values)]
        if values.size == 0:
            raise VerificationInputError(f"the context for {key} has no finite value")
        p05, median, p95 = np.quantile(values, [0.05, 0.5, 0.95])
        stats[key] = {
            "context_available": True,
            "context_n": int(values.size),
            "context_min": float(values.min()),
            "context_p05": float(p05),
            "context_median": float(median),
            "context_p95": float(p95),
            "context_max": float(values.max()),
        }
    records: list[dict[str, object]] = []
    for event in events:
        by_key: dict[tuple[str, str], ResultRow] = {}
        for row in rows_by_event[event]:
            key = (row.measure, row.quantity)
            if key in by_key:
                raise VerificationInputError(f"event {event!r} holds the scalar {key} twice")
            by_key[key] = row
        for key in scalars:
            if key not in by_key:
                raise VerificationInputError(f"event {event!r} lacks the scalar {key}")
            records.append({"event": event, **by_key[key].as_dict(), **stats[key]})
    return pd.DataFrame(records, columns=pd.Index(["event", *ResultRow.__dataclass_fields__, *CONTEXT_COLUMNS]))
