"""M6 and M7: step and convergence behaviour, and the Courant refinement reading (DR-5, DR-6).

M6 reads the realised time-step distribution and the cell that limited each step from the decoded
``dt_limiter.bin``, and the SWMM non-convergence record from the decoded ``swmm_step_diag.bin``.

M7 reports, for a scalar computed at the three Courant levels, the differences ``d1 = |x(0.25) - x(0.5)|`` and
``d2 = |x(0.125) - x(0.25)|`` and their ratio ``d1 / d2``. Coupling-interval members are an exchange-frequency
sensitivity, labelled so, and are refused by the convergence function.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
import xarray as xr

from ..coupling_diagnostics import DT_LIMITER_REASONS
from .rows import NOT_VERIFIED, UNRESOLVED, VERIFIED, ResultRow, VerificationInputError

__all__ = [
    "COURANT_LEVELS",
    "SENSITIVITY_LABEL",
    "ConvergenceResult",
    "LevelSeries",
    "Nonconvergence",
    "SensitivityResult",
    "StepSeries",
    "convergence_row",
    "coupling_interval_sensitivity",
    "courant_convergence",
    "nonconvergence",
    "step_series",
]

# The refinement sequence of DR-6, coarse to fine.
COURANT_LEVELS = (0.5, 0.25, 0.125)
SENSITIVITY_LABEL = "exchange-frequency sensitivity"


@dataclass(frozen=True)
class StepSeries:
    """M6: the realised TRITON step distribution and its limiting cells.

    Attributes
    ----------
    n_steps : int
    dt_min_s, dt_p05_s, dt_median_s, dt_mean_s, dt_p95_s, dt_max_s : float
        Step length statistics in seconds.
    reason_fraction : dict of str to float
        Share of steps per :data:`~hhemt.coupling_diagnostics.DT_LIMITER_REASONS` name.
    limiting_cells : pandas.DataFrame
        One row per ``(rank, row, col)`` that limited at least one cell-limited step, with ``n_steps`` and ``share`` (of
        the cell-limited steps), largest first.
    top_cell_share : float
        Share of the cell-limited steps taken by the most frequent limiting cell; ``nan`` with none cell-limited.
    """

    n_steps: int
    dt_min_s: float
    dt_p05_s: float
    dt_median_s: float
    dt_mean_s: float
    dt_p95_s: float
    dt_max_s: float
    reason_fraction: dict[str, float]
    limiting_cells: pd.DataFrame
    top_cell_share: float


def step_series(ds_dt_limiter: xr.Dataset) -> StepSeries:
    """Compute M6's step series from :func:`~hhemt.coupling_diagnostics.read_dt_limiter` output.

    Raises
    ------
    VerificationInputError
        If the Dataset holds no step.
    """
    dt = np.asarray(ds_dt_limiter["dt_limiter_dt"].values, dtype="float64")
    if dt.size == 0:
        raise VerificationInputError("the dt limiter record holds no step")
    reason = np.asarray(ds_dt_limiter["dt_limiter_reason"].values)
    fraction = {name: float(np.mean(reason == code)) for code, name in DT_LIMITER_REASONS.items()}
    limited = reason == 0
    cells = pd.DataFrame(
        {
            "rank": np.asarray(ds_dt_limiter["dt_limiter_rank"].values)[limited],
            "row": np.asarray(ds_dt_limiter["dt_limiter_row"].values)[limited],
            "col": np.asarray(ds_dt_limiter["dt_limiter_col"].values)[limited],
        }
    )
    if len(cells):
        counts = cells.groupby(["rank", "row", "col"]).size().rename("n_steps").reset_index()
        counts = counts.sort_values(["n_steps", "rank", "row", "col"], ascending=[False, True, True, True])
        counts["share"] = counts["n_steps"] / counts["n_steps"].sum()
        counts = counts.reset_index(drop=True)
    else:
        counts = pd.DataFrame({"rank": [], "row": [], "col": [], "n_steps": [], "share": []})
    p05, median, p95 = np.quantile(dt, [0.05, 0.5, 0.95])
    return StepSeries(
        n_steps=int(dt.size),
        dt_min_s=float(dt.min()),
        dt_p05_s=float(p05),
        dt_median_s=float(median),
        dt_mean_s=float(dt.mean()),
        dt_p95_s=float(p95),
        dt_max_s=float(dt.max()),
        reason_fraction=fraction,
        limiting_cells=counts,
        top_cell_share=float(counts["share"].iloc[0]) if len(counts) else math.nan,
    )


@dataclass(frozen=True)
class Nonconvergence:
    """M6: how often the SWMM solve left nodes non-converged."""

    n_steps: int
    n_nonconverged_steps: int
    fraction_nonconverged: float
    max_nonconverged_nodes: int
    total_nonconverged_entries: int
    mean_trials: float
    max_trials: int


def nonconvergence(ds_step: xr.Dataset) -> Nonconvergence:
    """Compute M6's non-convergence record from :func:`~hhemt.coupling_diagnostics.read_swmm_step_diag` output.

    Raises
    ------
    VerificationInputError
        If the Dataset holds no step.
    """
    bad = np.asarray(ds_step["swmm_step_nonconverged_nodes"].values, dtype="int64")
    trials = np.asarray(ds_step["swmm_step_trials"].values, dtype="int64")
    if bad.size == 0:
        raise VerificationInputError("the SWMM step record holds no step")
    n_bad_steps = int((bad > 0).sum())
    return Nonconvergence(
        n_steps=int(bad.size),
        n_nonconverged_steps=n_bad_steps,
        fraction_nonconverged=n_bad_steps / bad.size,
        max_nonconverged_nodes=int(bad.max()),
        total_nonconverged_entries=int(bad.sum()),
        mean_trials=float(trials.mean()),
        max_trials=int(trials.max()),
    )


@dataclass(frozen=True)
class LevelSeries:
    """One scalar computed at each level of a refinement or sensitivity sequence.

    Attributes
    ----------
    kind : {"courant", "coupling_interval"}
        ``courant`` levels are Courant numbers, a refinement sequence. ``coupling_interval`` levels are TRITON steps per
        SWMM step and are an exchange-frequency sensitivity, never a convergence sequence.
    quantity : str
    values : mapping of float to float
        The scalar at each level.
    """

    kind: Literal["courant", "coupling_interval"]
    quantity: str
    values: Mapping[float, float]


@dataclass(frozen=True)
class ConvergenceResult:
    """M7: ``d1 = |x(0.25) - x(0.5)|``, ``d2 = |x(0.125) - x(0.25)|`` and ``d1 / d2``.

    ``ratio`` is ``inf`` when ``d2`` is zero and ``d1`` is not, and ``nan`` when both are zero (nothing changed across
    the levels, so no ratio exists).
    """

    quantity: str
    d1: float
    d2: float
    ratio: float


def courant_convergence(series: LevelSeries) -> ConvergenceResult:
    """Compute M7's d1, d2 and d1/d2 for a Courant refinement sequence.

    Raises
    ------
    VerificationInputError
        If ``series`` is a coupling-interval (sensitivity) series, or lacks any of the Courant levels 0.5, 0.25 and
        0.125, or carries a level beyond them, or a value is not finite. No ratio is ever formed from a partial series.
    """
    if series.kind != "courant":
        raise VerificationInputError(
            f"a {series.kind!r} series is an {SENSITIVITY_LABEL} and cannot enter a convergence statement"
        )
    levels = {float(k): float(v) for k, v in series.values.items()}
    missing = [level for level in COURANT_LEVELS if level not in levels]
    if missing or set(levels) != set(COURANT_LEVELS):
        raise VerificationInputError(
            f"the Courant sequence for {series.quantity!r} must hold exactly the levels {COURANT_LEVELS}; "
            f"it holds {sorted(levels, reverse=True)}"
        )
    if not all(math.isfinite(v) for v in levels.values()):
        raise VerificationInputError(f"a Courant level value of {series.quantity!r} is not finite")
    d1 = abs(levels[0.25] - levels[0.5])
    d2 = abs(levels[0.125] - levels[0.25])
    if d2 == 0.0:
        ratio = math.nan if d1 == 0.0 else math.inf
    else:
        ratio = d1 / d2
    return ConvergenceResult(quantity=series.quantity, d1=d1, d2=d2, ratio=ratio)


@dataclass(frozen=True)
class SensitivityResult:
    """The spread of a scalar across coupling intervals, labelled as a sensitivity and never as convergence."""

    quantity: str
    label: str
    reference_interval: float
    difference_from_reference: dict[float, float]
    max_abs_difference: float


def coupling_interval_sensitivity(series: LevelSeries) -> SensitivityResult:
    """Report each coupling interval's difference from the smallest interval, labelled as a sensitivity.

    Raises
    ------
    VerificationInputError
        If ``series`` is not a coupling-interval series, holds fewer than two intervals, or a value is not finite.
    """
    if series.kind != "coupling_interval":
        raise VerificationInputError(f"a {series.kind!r} series is not a coupling-interval sensitivity series")
    levels = {float(k): float(v) for k, v in series.values.items()}
    if len(levels) < 2 or not all(math.isfinite(v) for v in levels.values()):
        raise VerificationInputError("a sensitivity needs two or more finite coupling intervals")
    reference = min(levels)
    diffs = {k: v - levels[reference] for k, v in sorted(levels.items())}
    return SensitivityResult(
        quantity=series.quantity,
        label=SENSITIVITY_LABEL,
        reference_interval=reference,
        difference_from_reference=diffs,
        max_abs_difference=max(abs(d) for d in diffs.values()),
    )


def convergence_row(result: ConvergenceResult, evidence_path: str) -> ResultRow:
    """Return the M7 row: ``VERIFIED`` when the differences shrink on refinement (``d1 / d2 > 1``).

    ``d1 / d2 <= 1`` is NOT VERIFIED. A series with ``d1 == d2 == 0`` has no ratio (DR-6 reports d1/d2 as the evidence
    of refinement, and a scalar that does not move gives it nothing to report: it may be insensitive to the Courant
    number or already saturated), so it decides nothing and is UNRESOLVED.
    """
    flat = result.d1 == 0.0 and result.d2 == 0.0
    if flat:
        verdict = UNRESOLVED
    else:
        verdict = VERIFIED if result.ratio > 1.0 else NOT_VERIFIED
    return ResultRow(
        measure="M7",
        quantity=f"Courant refinement d1/d2 of {result.quantity}",
        verdict=verdict,
        expectation="differences shrink as the Courant number is halved: d1/d2 > 1",
        tolerance="d1/d2 > 1 (strict); d1 = d2 = 0 gives no ratio and is UNRESOLVED",
        measured=0.0 if flat else result.ratio if math.isfinite(result.ratio) else "inf",
        evidence_path=evidence_path,
    )
