"""M9: neutrality of a treatment, from two repeats of each of two treatments (DR-7).

For one event and one compared quantity, the within-treatment differences (off repeat 1 against off repeat 2, on
repeat 1 against on repeat 2) say how much the quantity moves with nothing changed. The between-treatment difference
(off against on) is the difference between the two treatments, taken between the mean of the two off repeats and the
mean of the two on repeats, so the repeat scatter is not counted as treatment effect. It is judged against them: all
four runs identical is ``VERIFIED``; a between-treatment difference larger than both within-treatment differences is
``NOT VERIFIED``; anything else is ``UNRESOLVED``, never ``VERIFIED``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .rows import NOT_VERIFIED, UNRESOLVED, VERIFIED, ResultRow, VerificationInputError

__all__ = ["NeutralityResult", "neutrality", "neutrality_from_digests", "neutrality_row"]


@dataclass(frozen=True)
class NeutralityResult:
    """One quantity's M9 outcome.

    Attributes
    ----------
    quantity : str
    within_off, within_on : float
        Largest absolute difference between the two repeats of the off and of the on treatment.
    between : float
        Largest absolute difference between the off treatment mean and the on treatment mean (for digests, 1 when the
        two treatments share no digest and 0 otherwise).
    verdict : str
    """

    quantity: str
    within_off: float
    within_on: float
    between: float
    verdict: str


def _verdict(within_off: float, within_on: float, between: float) -> str:
    if within_off == 0.0 and within_on == 0.0 and between == 0.0:
        return VERIFIED
    if between > within_off and between > within_on:
        return NOT_VERIFIED
    return UNRESOLVED


def _max_abs_difference(first: np.ndarray, second: np.ndarray) -> float:
    """Largest absolute difference; a NaN in one array where the other is finite, or differing NaN places, is inf."""
    if first.shape != second.shape:
        raise VerificationInputError(f"cannot compare arrays of shape {first.shape} and {second.shape}")
    nan_a, nan_b = np.isnan(first), np.isnan(second)
    if np.any(nan_a != nan_b):
        return float("inf")
    both = ~nan_a
    if not both.any():
        return 0.0
    return float(np.max(np.abs(first[both] - second[both])))


def neutrality(
    quantity: str,
    off_r1: np.ndarray,
    off_r2: np.ndarray,
    on_r1: np.ndarray,
    on_r2: np.ndarray,
) -> NeutralityResult:
    """Compute M9 for one quantity from its value in the four runs (arrays of one common shape).

    Raises
    ------
    VerificationInputError
        If the four arrays differ in shape.
    """
    a, b, c, d = (np.asarray(x, dtype="float64") for x in (off_r1, off_r2, on_r1, on_r2))
    within_off = _max_abs_difference(a, b)
    within_on = _max_abs_difference(c, d)
    nan_places = [np.isnan(x) for x in (a, b, c, d)]
    if any(np.any(nan_places[0] != m) for m in nan_places[1:]):
        between = float("inf")  # a NaN where another run is finite is a difference of any size
    else:
        between = _max_abs_difference((a + b) / 2.0, (c + d) / 2.0)
    return NeutralityResult(quantity, within_off, within_on, between, _verdict(within_off, within_on, between))


def neutrality_from_digests(quantity: str, off_r1: str, off_r2: str, on_r1: str, on_r2: str) -> NeutralityResult:
    """Compute M9 for a byte-identity quantity (a raster or ``.out`` file) from the four runs' content digests.

    A pair of equal digests differs by 0 and a pair of unequal digests by 1, so the same verdict rule applies.
    """
    within_off = float(off_r1 != off_r2)
    within_on = float(on_r1 != on_r2)
    between = float({off_r1, off_r2}.isdisjoint({on_r1, on_r2}))
    return NeutralityResult(quantity, within_off, within_on, between, _verdict(within_off, within_on, between))


def neutrality_row(result: NeutralityResult, evidence_path: str) -> ResultRow:
    """Return the M9 row of ``result``; the measured value is the between-treatment difference."""
    return ResultRow(
        measure="M9",
        quantity=f"neutrality of {result.quantity}",
        verdict=result.verdict,
        expectation="off and on agree exactly, or differ by no more than a repeat of either treatment differs",
        tolerance=(
            "VERIFIED needs all four runs identical; NOT VERIFIED needs the between-treatment difference to exceed "
            "both within-treatment differences"
        ),
        measured=result.between if math.isfinite(result.between) else "inf",
        evidence_path=evidence_path,
    )
