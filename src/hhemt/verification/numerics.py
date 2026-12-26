"""M6 and M7: step and convergence behaviour, and the Courant refinement reading (DR-5, DR-6).

M6 reads the realised time-step distribution and the cell that limited each step from the decoded
``dt_limiter.bin``, and the SWMM non-convergence record from the decoded ``swmm_step_diag.bin``. Its
non-convergence share and its co-location with the node local closure are DIAGNOSTIC rows, and the harm of
a declared intervention is graded per node over open-loop pairs (DR-13).

M7 reports, for a scalar computed at the three Courant levels, the differences ``d1 = |x(0.25) - x(0.5)|`` and
``d2 = |x(0.125) - x(0.25)|`` and their ratio ``d1 / d2``. Coupling-interval members are an exchange-frequency
sensitivity, labelled so, and are refused by the convergence function.

The flood measures are three further readings of a surface-flooding run: the change of the maximum-depth map over
the Courant levels (:func:`map_change`), the largest rise of the stored surface volume
(:func:`largest_surface_volume`) and the net exchange with the sewer (:func:`net_exchange`).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
import xarray as xr

from ..coupling_diagnostics import DT_LIMITER_REASONS
from .ledger import NodeClosureGrade
from .rows import (
    NOT_VERIFIED,
    UNRESOLVED,
    VERIFIED,
    ResultRow,
    VerificationInputError,
    diagnostic_row,
    not_checked_row,
)

__all__ = [
    "COURANT_LEVELS",
    "MAP_CHANGE_CELL_THRESHOLD_M",
    "SENSITIVITY_LABEL",
    "CoLocation",
    "ConvergenceResult",
    "InterventionPair",
    "LevelSeries",
    "MapChange",
    "Nonconvergence",
    "OpenLoopArm",
    "SensitivityResult",
    "StepSeries",
    "co_location",
    "co_location_row",
    "convergence_row",
    "coupling_interval_sensitivity",
    "courant_convergence",
    "intervention_harm_rows",
    "largest_surface_volume",
    "map_change",
    "missing_pair_rows",
    "net_exchange",
    "nonconvergence",
    "nonconvergence_diagnostic_row",
    "step_series",
]

# The refinement sequence of DR-6, coarse to fine.
COURANT_LEVELS = (0.5, 0.25, 0.125)
SENSITIVITY_LABEL = "exchange-frequency sensitivity"
#: A cell counts as changed by one halving of the Courant number when its maximum depth moves by more than this.
MAP_CHANGE_CELL_THRESHOLD_M = 0.05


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


def _refinement_ratio(d1: float, d2: float) -> float:
    """``d1 / d2``; ``inf`` when only ``d2`` is zero and ``nan`` when both are."""
    if d2 == 0.0:
        return math.nan if d1 == 0.0 else math.inf
    return d1 / d2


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
    return ConvergenceResult(quantity=series.quantity, d1=d1, d2=d2, ratio=_refinement_ratio(d1, d2))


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


@dataclass(frozen=True)
class MapChange:
    """The change of the maximum-depth map over the Courant levels 0.5, 0.25 and 0.125.

    Attributes
    ----------
    d1_m, d2_m : float
        Mean absolute change from 0.5 to 0.25 and from 0.25 to 0.125, over the same ``n_cells`` cells.
    ratio : float
        ``d1_m / d2_m``; ``inf`` when ``d2_m`` is zero and ``d1_m`` is not, ``nan`` when both are zero.
    n_cells : int
        Cells wet in at least one of the three maps.
    n_cells_over_d1, n_cells_over_d2 : int
        Cells among them that change by more than :data:`MAP_CHANGE_CELL_THRESHOLD_M` at each halving.
    """

    d1_m: float
    d2_m: float
    ratio: float
    n_cells: int
    n_cells_over_d1: int
    n_cells_over_d2: int


def map_change(
    max_depth_c050_m: np.ndarray,
    max_depth_c025_m: np.ndarray,
    max_depth_c0125_m: np.ndarray,
    *,
    wet_depth_m: float,
) -> MapChange:
    """Compare three maps of maximum depth, computed at Courant 0.5, 0.25 and 0.125.

    A cell is wet in a map when its depth is above ``wet_depth_m``. Both means are taken over the cells wet in at
    least one of the three maps.

    Raises
    ------
    VerificationInputError
        If the maps differ in shape, a depth or ``wet_depth_m`` is not finite, or no cell is wet in any map.
    """
    maps = [np.asarray(m, dtype="float64") for m in (max_depth_c050_m, max_depth_c025_m, max_depth_c0125_m)]
    coarse, middle, fine = maps
    if not coarse.shape == middle.shape == fine.shape:
        raise VerificationInputError(f"the three depth maps differ in shape: {[m.shape for m in maps]}")
    if not all(np.all(np.isfinite(m)) for m in maps):
        raise VerificationInputError("a depth map holds a value that is not finite")
    if not math.isfinite(wet_depth_m):
        raise VerificationInputError(f"the wet depth {wet_depth_m!r} is not finite")
    wet = (coarse > wet_depth_m) | (middle > wet_depth_m) | (fine > wet_depth_m)
    n_cells = int(wet.sum())
    if n_cells == 0:
        raise VerificationInputError(f"no cell is deeper than {wet_depth_m:g} m in any of the three depth maps")
    change1 = np.abs(middle[wet] - coarse[wet])
    change2 = np.abs(fine[wet] - middle[wet])
    d1 = float(change1.mean())
    d2 = float(change2.mean())
    return MapChange(
        d1_m=d1,
        d2_m=d2,
        ratio=_refinement_ratio(d1, d2),
        n_cells=n_cells,
        n_cells_over_d1=int((change1 > MAP_CHANGE_CELL_THRESHOLD_M).sum()),
        n_cells_over_d2=int((change2 > MAP_CHANGE_CELL_THRESHOLD_M).sum()),
    )


def _balance_series(ds_balance: xr.Dataset, name: str) -> np.ndarray:
    """The finite per-interval series ``name`` of a decoded ``domain_balance.csv``."""
    if name not in ds_balance.data_vars:
        raise VerificationInputError(f"the domain balance lacks the column {name!r}")
    values = np.asarray(ds_balance[name].values, dtype="float64")
    if values.size == 0:
        raise VerificationInputError("the domain balance holds no print interval")
    if not np.all(np.isfinite(values)):
        raise VerificationInputError(f"the domain balance column {name!r} holds a value that is not finite")
    return values


def largest_surface_volume(ds_balance: xr.Dataset) -> float:
    """The largest rise of the stored surface volume since the start, in m3, read at the print times.

    ``ds_balance`` is :func:`~hhemt.coupling_diagnostics.read_domain_balance` output. The value is the largest running
    sum of ``d_storage_m3``, and 0 when the storage never rises above its start.

    Raises
    ------
    VerificationInputError
        If ``d_storage_m3`` is absent, empty or not finite.
    """
    return max(0.0, float(np.cumsum(_balance_series(ds_balance, "d_storage_m3")).max()))


def net_exchange(ds_balance: xr.Dataset) -> float:
    """The net exchange of the run in m3, signed positive into the surface domain.

    The sum of ``swmm_exchange_m3``, plus the sum of ``swmm_spill_return_m3`` with its sign when the balance carries
    that column (a run with ``swmm_flood_head_cap`` on).

    Raises
    ------
    VerificationInputError
        If ``swmm_exchange_m3`` is absent, or a column read is empty or not finite.
    """
    total = float(_balance_series(ds_balance, "swmm_exchange_m3").sum())
    if "swmm_spill_return_m3" in ds_balance.data_vars:
        total += float(_balance_series(ds_balance, "swmm_spill_return_m3").sum())
    return total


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


# The two interventions DR-13 pairs, and the expectation every harm row states before its value is read.
INTERVENTIONS = ("MAX_TRIALS", "HEAD_TOLERANCE")

_HARM_EXPECTATION = (
    "the intervention only closes the node local closure as far as the node tolerance allows: within tolerance "
    "no error is attributable to it, above tolerance on the base arm it carries error, above tolerance on its "
    "own arm it leaves harm unexplained"
)


@dataclass(frozen=True)
class OpenLoopArm:
    """One arm of an open-loop intervention pair: what one run of a recorded series produced, per node.

    Attributes
    ----------
    label : str
        Names the arm, e.g. ``"MAX_TRIALS=8"``.
    closure_m3 : numpy.ndarray
        ``(node,)`` absolute local closure of the node over the run, in m3.
    nonconverged_steps : numpy.ndarray
        ``(node,)`` steps the node ended non-converged.
    """

    label: str
    closure_m3: np.ndarray
    nonconverged_steps: np.ndarray


@dataclass(frozen=True)
class InterventionPair:
    """DR-13: two open-loop arms on one recorded series that differ only in one declared intervention.

    The pair is ordered base arm first, so ``base`` is the run the intervention was applied to. DR-13 pairs
    only the direction that leaves a node more likely to converge: ``MAX_TRIALS`` raised, ``HEAD_TOLERANCE``
    lowered. A node whose non-converged step count the intervention does not lower decides nothing about harm
    there.
    """

    intervention: Literal["MAX_TRIALS", "HEAD_TOLERANCE"]
    base_value: float
    intervention_value: float
    base: OpenLoopArm
    intervention_arm: OpenLoopArm
    node_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        if self.intervention not in INTERVENTIONS:
            raise VerificationInputError(f"intervention {self.intervention!r} is not one of {INTERVENTIONS}")
        n = len(self.node_ids)
        if n == 0 or len(set(self.node_ids)) != n:
            raise VerificationInputError("an intervention pair needs a non-empty set of distinct node ids")
        if self.base_value == self.intervention_value:
            raise VerificationInputError(
                f"both arms carry {self.intervention} = {self.base_value:g}, so the pair declares no intervention"
            )
        if self.intervention == "MAX_TRIALS" and self.intervention_value < self.base_value:
            raise VerificationInputError(
                f"DR-13 pairs MAX_TRIALS raised, but this pair lowers it from {self.base_value:g} to "
                f"{self.intervention_value:g}"
            )
        if self.intervention == "HEAD_TOLERANCE" and self.intervention_value > self.base_value:
            raise VerificationInputError(
                f"DR-13 pairs HEAD_TOLERANCE lowered, but this pair raises it from {self.base_value:g} to "
                f"{self.intervention_value:g}"
            )
        for arm in (self.base, self.intervention_arm):
            closure = np.asarray(arm.closure_m3, dtype="float64")
            counts = np.asarray(arm.nonconverged_steps)
            if closure.shape != (n,) or counts.shape != (n,):
                raise VerificationInputError(
                    f"arm {arm.label!r} gives {closure.shape} closures and {counts.shape} counts for {n} nodes"
                )
            if not np.all(np.isfinite(closure)) or np.any(closure < 0):
                raise VerificationInputError(f"arm {arm.label!r} carries a closure that is not a finite magnitude")
            if counts.dtype.kind not in "iu" or np.any(counts < 0):
                raise VerificationInputError(
                    f"arm {arm.label!r} carries a non-converged count that is not a whole number"
                )
            object.__setattr__(arm, "closure_m3", closure)
            object.__setattr__(arm, "nonconverged_steps", counts)

    @property
    def name(self) -> str:
        """The intervention and its two values, as each row names them."""
        return f"{self.intervention} {self.base_value:g} -> {self.intervention_value:g}"


def intervention_harm_rows(
    pair: InterventionPair,
    *,
    tolerance_m3: np.ndarray | None,
    evidence_path: str,
) -> list[ResultRow]:
    """Grade M6 harm per node from ``pair`` against the DR-2 node tolerance ``tolerance_m3``.

    ``NOT VERIFIED`` when the base arm closure exceeds the intervention arm by more than the node tolerance
    (the base carries error the intervention removes), ``UNRESOLVED`` when the intervention arm exceeds the
    base (it leaves harm the pair does not explain), and ``VERIFIED`` when neither exceeds the other beyond
    tolerance. Every other node gets a ``NOT CHECKED`` row: the intervention does not lower its non-converged
    step count, or no tolerance was given at all. ``measured`` is the closure of the arm that decided.

    Raises
    ------
    VerificationInputError
        If ``tolerance_m3`` does not give one finite, non-negative tolerance per node.
    """
    n = len(pair.node_ids)
    tolerance = None if tolerance_m3 is None else np.asarray(tolerance_m3, dtype="float64")
    if tolerance is not None and (
        tolerance.shape != (n,) or not np.all(np.isfinite(tolerance)) or np.any(tolerance < 0)
    ):
        raise VerificationInputError(
            f"the node tolerances {tolerance.shape} must give one finite, non-negative value per node"
        )
    rows: list[ResultRow] = []
    for index, node in enumerate(pair.node_ids):
        quantity = f"M6 harm of {pair.name} at node {node}"
        base = float(pair.base.closure_m3[index])
        arm = float(pair.intervention_arm.closure_m3[index])
        if tolerance is None:
            rows.append(
                not_checked_row(
                    "M6",
                    quantity,
                    _HARM_EXPECTATION,
                    "not set: no node tolerance was given",
                    "DR-2 has set no node tolerance, so no harm is graded for this node",
                    evidence_path,
                )
            )
            continue
        tol = float(tolerance[index])
        base_steps = int(pair.base.nonconverged_steps[index])
        arm_steps = int(pair.intervention_arm.nonconverged_steps[index])
        tolerance_text = f"|base closure - intervention closure| <= {tol:g} m3 at the node"
        if arm_steps >= base_steps:
            rows.append(
                not_checked_row(
                    "M6",
                    quantity,
                    _HARM_EXPECTATION,
                    tolerance_text,
                    f"the intervention does not lower node {node} non-converged step count "
                    f"({base_steps} -> {arm_steps}), so the pair decides no harm there",
                    evidence_path,
                )
            )
            continue
        if base - arm > tol:
            verdict, measured = NOT_VERIFIED, base
        elif arm - base > tol:
            verdict, measured = UNRESOLVED, arm
        else:
            verdict, measured = VERIFIED, arm
        rows.append(ResultRow("M6", quantity, verdict, _HARM_EXPECTATION, tolerance_text, measured, evidence_path))
    return rows


def missing_pair_rows(
    pairs_by_event: Mapping[str, Sequence[InterventionPair]],
    *,
    events: Sequence[str],
    node_ids: Sequence[str],
    interventions: Sequence[str],
    evidence_path: str,
) -> list[ResultRow]:
    """Return one ``NOT CHECKED`` row for every event, node and intervention no open-loop pair covers.

    A pair is recorded per event and covers every node of the event it ran on, so a node reads NOT CHECKED
    when its event carries no pair of the intervention (DR-13).
    """
    declared = {(event, pair.intervention) for event, pairs in pairs_by_event.items() for pair in pairs}
    rows: list[ResultRow] = []
    for event in events:
        for intervention in interventions:
            if (event, intervention) in declared:
                continue
            for node in node_ids:
                rows.append(
                    not_checked_row(
                        "M6",
                        f"M6 harm of {intervention} at node {node} in event {event}",
                        _HARM_EXPECTATION,
                        "not set: no pair was recorded",
                        f"no open-loop {intervention} pair was recorded for event {event}, so node {node} "
                        "carries no harm grade",
                        evidence_path,
                    )
                )
    return rows


@dataclass(frozen=True)
class CoLocation:
    """M6 diagnostic: the nodes left non-converged against the nodes whose local closure misses tolerance.

    Attributes
    ----------
    n_nodes : int
    nonconverged_node_ids : tuple of str
        Nodes with at least one non-converged step.
    over_tolerance_node_ids : tuple of str
        Nodes with at least one interval whose absolute closure exceeds its own tolerance.
    """

    n_nodes: int
    nonconverged_node_ids: tuple[str, ...]
    over_tolerance_node_ids: tuple[str, ...]

    @property
    def n_both(self) -> int:
        """Nodes in both sets."""
        return len(set(self.nonconverged_node_ids) & set(self.over_tolerance_node_ids))

    @property
    def share_both(self) -> float:
        """``n_both`` as a share of the non-converged nodes; ``nan`` when none was left non-converged."""
        return self.n_both / len(self.nonconverged_node_ids) if self.nonconverged_node_ids else math.nan


def co_location(nonconverged_steps: np.ndarray, grade: NodeClosureGrade) -> CoLocation:
    """Cross the nodes left non-converged with the nodes whose local closure misses its tolerance (M6).

    ``nonconverged_steps`` is one count per node in ``grade.node_ids`` order, as
    :func:`~hhemt.coupling_diagnostics.nonconverged_steps_per_node` returns it for one print interval, or
    summed over the run. The result is reported as a diagnostic with no verdict.

    Raises
    ------
    VerificationInputError
        If the counts do not give one non-negative whole number per node.
    """
    counts = np.asarray(nonconverged_steps)
    if counts.shape != (len(grade.node_ids),) or counts.dtype.kind not in "iu" or np.any(counts < 0):
        raise VerificationInputError(
            f"the non-converged counts {counts.shape} must give one non-negative whole number per node"
        )
    over = np.any(np.abs(grade.closure_m3) > grade.tolerance_m3, axis=0)
    return CoLocation(
        n_nodes=len(grade.node_ids),
        nonconverged_node_ids=tuple(node for node, count in zip(grade.node_ids, counts, strict=True) if count > 0),
        over_tolerance_node_ids=tuple(node for node, missed in zip(grade.node_ids, over, strict=True) if missed),
    )


def nonconvergence_diagnostic_row(record: Nonconvergence, evidence_path: str) -> ResultRow:
    """Return M6 non-convergence share as a DIAGNOSTIC row: reported, with no verdict attached."""
    return diagnostic_row(
        "M6",
        "SWMM non-convergence share (share of steps with a node left non-converged)",
        "reported as a diagnostic: the harm of an intervention is graded on open-loop pairs, not on this share",
        record.fraction_nonconverged,
        evidence_path,
    )


def co_location_row(location: CoLocation, evidence_path: str) -> ResultRow:
    """Return M6 co-location as a DIAGNOSTIC row whose value is the count of nodes in both sets."""
    return diagnostic_row(
        "M6",
        "co-location of non-converged nodes with nodes whose local closure misses its tolerance",
        "reported as a diagnostic with no verdict: it says where the two readings coincide, not what either "
        "of them caused",
        location.n_both,
        evidence_path,
    )
