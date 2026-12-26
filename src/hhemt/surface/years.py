"""The data-year check over the year-tracked surface inputs (DR-10).

``check_data_years`` is a pure function over ``SurfaceInput`` rows and the surface stanza. It reads only the
rows of the year-tracked roles, so a BC series, an initial-condition raster or a polygon layer never enters
the comparison. It refuses each row whose data year is absent, excludes each row whose data year is the
explicit value ``unknown`` with a printed warning naming it, and refuses a set of distinct calendar-year
intervals of more than one member unless ``acknowledged_data_year_intervals`` names that exact set.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

from hhemt.exceptions import ConfigurationError
from hhemt.surface.record import DataYears

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from hhemt.surface.config import SurfacePreparation
    from hhemt.surface.record import SurfaceInput

YEAR_TRACKED_ROLES = frozenset({"elevation", "footprints", "land_cover", "lookup"})
_FIELD = "surface_preparation.acknowledged_data_year_intervals"
_YEAR = re.compile(r"^\s*(\d{4})(?:-\d{2}(?:-\d{2})?(?:T[\d:.]+Z?)?)?\s*$")


def calendar_interval(data_year: str) -> str:
    """The calendar-year interval ``YYYY/YYYY`` an ISO 8601 date or interval falls in, or ``ValueError``."""
    parts = data_year.split("/")
    if len(parts) > 2:
        raise ValueError(f"{data_year!r} is not an ISO 8601 date or interval")
    years = []
    for part in parts:
        match = _YEAR.match(part)
        if match is None:
            raise ValueError(f"{data_year!r} is not an ISO 8601 date or interval")
        years.append(int(match.group(1)))
    start, end = years[0], years[-1]
    if start > end:
        raise ValueError(f"{data_year!r} ends before it starts")
    return f"{start:04d}/{end:04d}"


def year_tracked(rows: Iterable[SurfaceInput]) -> list[SurfaceInput]:
    """The rows of the year-tracked roles, in order."""
    return [row for row in rows if row.role in YEAR_TRACKED_ROLES]


def _describe(row: SurfaceInput, interval: str | None) -> str:
    return f"{row.name} ({row.path}): interval={interval or row.data_year}, origin={row.data_year_origin}"


def _acknowledging_stanza(observed: Sequence[str]) -> str:
    items = "\n".join(f"    - {interval}" for interval in observed)
    return f"surface_preparation:\n  acknowledged_data_year_intervals:\n{items}"


def check_data_years(rows: Iterable[SurfaceInput], stanza: SurfacePreparation) -> DataYears:
    """Decide the data years of the year-tracked ``rows`` against the stanza's acknowledgement.

    Returns the decision to record. Raises ``ConfigurationError`` for each absent data year (all named at
    once), for a data year that is not an ISO 8601 date or interval, for a mixed observed set the stanza does
    not acknowledge exactly, and for an acknowledgement that names a different set than a mixed observed set.
    """
    tracked = year_tracked(rows)
    absent = [row for row in tracked if row.data_year_origin == "absent"]
    if absent:
        raise ConfigurationError(
            field="surface_preparation",
            message=(
                "A year-tracked input has no data year, neither read from its data nor supplied nor `unknown`:\n"
                + "\n".join(f"  {_describe(row, None)}" for row in absent)
            ),
            fix_hint=(
                "Supply the data year of each input named (an ISO 8601 interval such as 2019/2019) in "
                "surface_preparation or the landuse data-year fields, or supply the explicit value `unknown`"
            ),
        )
    unknown = [row for row in tracked if row.data_year_origin == "unknown"]
    known: list[tuple[SurfaceInput, str]] = []
    for row in tracked:
        if row.data_year_origin == "unknown":
            continue
        try:
            assert row.data_year is not None  # an absent year was refused above
            known.append((row, calendar_interval(row.data_year)))
        except ValueError as exc:
            raise ConfigurationError(
                field="surface_preparation",
                message=f"Data year of input {row.name!r} ({row.path}): {exc}",
                fix_hint="Supply the data year as an ISO 8601 interval such as 2019/2019, or `unknown`",
            ) from exc
    unknown_names = list(dict.fromkeys(row.name for row in unknown))
    if unknown_names:
        print(
            "[Surface data years] WARNING: data year unknown, excluded from the data-year comparison: "
            + ", ".join(unknown_names),
            flush=True,
        )
    observed = sorted({interval for _, interval in known})
    try:
        acknowledged = sorted({calendar_interval(item) for item in stanza.acknowledged_data_year_intervals})
    except ValueError as exc:
        raise ConfigurationError(field=_FIELD, message=str(exc), fix_hint="List intervals as YYYY/YYYY") from exc
    if len(observed) > 1 and acknowledged != observed:
        listing = "\n".join(f"  {_describe(row, interval)}" for row, interval in known)
        if acknowledged:
            message = (
                "The acknowledged data-year intervals differ from the observed ones:\n"
                f"  observed:     {observed}\n  acknowledged: {acknowledged}\n"
                f"Inputs with a known data year:\n{listing}"
            )
        else:
            message = f"The year-tracked inputs span more than one data-year interval:\n{listing}"
        raise ConfigurationError(
            field=_FIELD,
            message=message,
            fix_hint=f"To acknowledge exactly this set, state:\n{_acknowledging_stanza(observed)}",
        )
    return DataYears(
        observed=observed,
        acknowledged=list(stanza.acknowledged_data_year_intervals),
        unknown=unknown_names,
        inputs=tracked,
    )
