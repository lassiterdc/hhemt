"""M10: the known-answer checks K1, K2 and K3 (DR-8).

Each check computes its expectation from inputs captured independently of the quantity it checks, then compares.
Every tolerance is an argument the caller must state before it reads the value; none has a default.

Signs follow the solver. The exchange flow of the manhole kernel is positive into the surface cell (sewer to surface)
and negative out of it, in m3/s. The exchange side-file records ``exchange_q = -flow / FT3_TO_M3_FACTOR`` in ft3/s, so a
drainage of 1 m3/s is logged as +35.315 ft3/s; :func:`observed_exchange_flow_m3s` undoes that.

The weir and orifice formulas are those of ``coupled_node_flow`` and ``exchange_one_coupled_cell`` in the solver's
``swmm_triton.h`` (lines 3754-3760 and 3796-3819); the driven-outfall law is ``driven_outfall_backflow_cell`` and
``driven_outfall_stage`` (lines 1246-1309).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import xarray as xr

from ..coupling_exchange import FT3_TO_M3_FACTOR
from .rows import (
    NOT_CHECKED,
    UNRESOLVED,
    VERIFIED,
    ResultRow,
    VerificationInputError,
    not_checked_row,
    pass_fail,
)

__all__ = [
    "EPS12_DOUBLE",
    "EPS12_FLOAT",
    "GRAVITY",
    "K1Result",
    "K2BoundResult",
    "K2Result",
    "K2SharedResult",
    "K3IntervalResult",
    "K3Result",
    "k1_check",
    "k1_row",
    "k2_bound_check",
    "k2_bound_row",
    "k2_expected_flow",
    "k2_row",
    "k2_shared_cell_expected",
    "k2_check",
    "k2_check_shared",
    "k3_check",
    "k3_expected_applied",
    "k3_expected_stage",
    "k3_hold_from_boundary",
    "k3_interval_check",
    "k3_no_boundary_row",
    "k3_rows",
    "observed_exchange_flow_m3s",
    "print_aligned_mask",
]

GRAVITY = 9.81  # constants.h:132
EPS12_DOUBLE = 1e-12  # constants.h:43, a double build
EPS12_FLOAT = 1e-6  # constants.h:50, a float build


def _arr(name: str, values: object, *, like: np.ndarray | None = None) -> np.ndarray:
    out = np.asarray(values, dtype="float64")
    if like is not None and out.shape != like.shape:
        raise VerificationInputError(f"{name} has shape {out.shape} but {like.shape} was expected")
    if not np.all(np.isfinite(out)):
        raise VerificationInputError(f"{name} holds a value that is not finite")
    return out


def _within(observed: np.ndarray, expected: np.ndarray, abs_tol: float, rel_tol: float) -> np.ndarray:
    if abs_tol < 0 or rel_tol < 0:
        raise VerificationInputError("tolerances must not be negative")
    return np.abs(observed - expected) <= abs_tol + rel_tol * np.abs(expected)


# --------------------------------------------------------------------------------------------------------------------
# K1: a flat water surface stays at rest
# --------------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class K1Result:
    """K1: the largest velocity and depth change over a still surface, against the tolerances stated beforehand."""

    max_velocity_ms: float
    max_depth_change_m: float
    velocity_tolerance_ms: float
    depth_change_tolerance_m: float
    verdict: str


def k1_check(
    max_velocity_ms: np.ndarray,
    depth_change_m: np.ndarray,
    *,
    velocity_tolerance_ms: float,
    depth_change_tolerance_m: float,
) -> K1Result:
    """Check that a flat surface with held water level and no rain stays at rest.

    Parameters
    ----------
    max_velocity_ms : numpy.ndarray
        Raster of the maximum velocity over the run (m/s); ``NaN`` cells (no data) are ignored.
    depth_change_m : numpy.ndarray
        Raster of the depth change from the initial raster (m); the absolute value is judged.
    velocity_tolerance_ms, depth_change_tolerance_m : float
        Both maxima must stay strictly below these.

    Raises
    ------
    VerificationInputError
        If a raster has no finite cell, or a tolerance is not positive.
    """
    if not (velocity_tolerance_ms > 0 and depth_change_tolerance_m > 0):
        raise VerificationInputError("the K1 tolerances must be positive")
    velocity = np.asarray(max_velocity_ms, dtype="float64")
    change = np.abs(np.asarray(depth_change_m, dtype="float64"))
    if not np.isfinite(velocity).any() or not np.isfinite(change).any():
        raise VerificationInputError("a K1 raster holds no finite cell")
    v_max = float(np.nanmax(velocity))
    h_max = float(np.nanmax(change))
    return K1Result(
        max_velocity_ms=v_max,
        max_depth_change_m=h_max,
        velocity_tolerance_ms=float(velocity_tolerance_ms),
        depth_change_tolerance_m=float(depth_change_tolerance_m),
        verdict=pass_fail(v_max < velocity_tolerance_ms and h_max < depth_change_tolerance_m),
    )


def k1_row(result: K1Result, evidence_path: str) -> ResultRow:
    """Return the K1 row; the measured value is the larger of the two maxima over their tolerances."""
    return ResultRow(
        measure="M10",
        quantity="K1 flat water surface at rest (max velocity and max depth change)",
        verdict=result.verdict,
        expectation="a flat surface at the held water level with no rain does not move",
        tolerance=(
            f"max velocity < {result.velocity_tolerance_ms:g} m/s and max depth change < "
            f"{result.depth_change_tolerance_m:g} m"
        ),
        measured=max(
            result.max_velocity_ms / result.velocity_tolerance_ms,
            result.max_depth_change_m / result.depth_change_tolerance_m,
        ),
        evidence_path=evidence_path,
    )


# --------------------------------------------------------------------------------------------------------------------
# K2: the manhole exchange law
# --------------------------------------------------------------------------------------------------------------------


def observed_exchange_flow_m3s(exchange_q_cfs: np.ndarray) -> np.ndarray:
    """Convert side-file ``exchange_q`` (ft3/s, positive surface to sewer) to flow into the cell in m3/s."""
    return -np.asarray(exchange_q_cfs, dtype="float64") * FT3_TO_M3_FACTOR


def _node_cases(
    hold: np.ndarray, new_depth: np.ndarray, max_depth: float, loss: float, diameter: float
) -> tuple[np.ndarray, np.ndarray]:
    """The three cases of the single-node kernel; returns ``(flow_m3s, branch)`` with branch in weir, orifice,
    surcharge, none."""
    area = math.pi * 0.25 * diameter * diameter
    weir = (hold > 0.0) & (new_depth <= max_depth)
    orifice = (hold > 0.0) & (new_depth <= max_depth + hold) & ~weir
    surcharge = (new_depth > max_depth + hold) & ~weir & ~orifice
    safe_hold = np.maximum(hold, 0.0)
    weir_flow = -(2.0 / 3.0) * loss * math.pi * diameter * np.sqrt(2.0 * GRAVITY * safe_hold) * safe_hold
    orifice_flow = -loss * area * np.sqrt(np.maximum(2.0 * GRAVITY * (hold + max_depth - new_depth), 0.0))
    surcharge_flow = loss * area * np.sqrt(np.maximum(2.0 * GRAVITY * (new_depth - max_depth - hold), 0.0))
    flow = np.where(weir, weir_flow, np.where(orifice, orifice_flow, np.where(surcharge, surcharge_flow, 0.0)))
    branch = np.where(weir, "weir", np.where(orifice, "orifice", np.where(surcharge, "surcharge", "none")))
    return flow, branch


def k2_expected_flow(
    hold_m: np.ndarray,
    new_depth_m: np.ndarray,
    dt_s: np.ndarray,
    *,
    loss_coefficient: float,
    diameter_m: float,
    max_depth_m: float,
    dx_m: float,
    eps12: float = EPS12_DOUBLE,
) -> tuple[np.ndarray, np.ndarray]:
    """K2's expected exchange of a node whose cell holds it alone, per step.

    Returns ``(flow_m3s, branch)``: the signed flow into the cell (negative drains it) and the branch label, one of
    ``weir`` (``-(2/3) C pi D sqrt(2 g h) h``, for ``h > 0`` and ``new_depth <= max_depth``), ``orifice``,
    ``surcharge``, ``none`` and ``capped`` (``-h dx^2 / dt`` where ``h + flow dt / dx^2 < eps12``, so the cell is
    emptied and no more).

    Raises
    ------
    VerificationInputError
        If the arrays differ in shape, a value is not finite, a depth is negative or a step length is not positive.
    """
    hold = _arr("hold depth", hold_m)
    new_depth = _arr("node depth", new_depth_m, like=hold)
    dt = _arr("step length", dt_s, like=hold)
    if np.any(hold < 0.0) or np.any(dt <= 0.0):
        raise VerificationInputError("hold depths must not be negative and step lengths must be positive")
    flow, branch = _node_cases(hold, new_depth, max_depth_m, loss_coefficient, diameter_m)
    below_eps = hold + flow * dt / (dx_m * dx_m) < eps12
    capped = below_eps & (flow != 0.0)  # a dry cell under a low node has no flow to cap and keeps its label
    flow = np.where(below_eps, -hold * dx_m * dx_m / dt, flow)
    branch = np.where(capped, "capped", branch)
    return flow + 0.0, branch


@dataclass(frozen=True)
class K2Result:
    """K2: expected against observed exchange flow of a single-node cell, step by step."""

    expected_flow_m3s: np.ndarray
    observed_flow_m3s: np.ndarray
    branch: np.ndarray
    step_verified: np.ndarray
    abs_tol_m3s: float
    rel_tol: float
    verdict: str

    @property
    def n_capped(self) -> int:
        """Steps the cap that empties the cell applied to."""
        return int((self.branch == "capped").sum())


def k2_check(
    exchange_q_cfs: np.ndarray,
    hold_m: np.ndarray,
    new_depth_m: np.ndarray,
    dt_s: np.ndarray,
    *,
    loss_coefficient: float,
    diameter_m: float,
    max_depth_m: float,
    dx_m: float,
    abs_tol_m3s: float,
    rel_tol: float,
    eps12: float = EPS12_DOUBLE,
) -> K2Result:
    """Compare the side-file's ``exchange_q`` (ft3/s) with K2's expected flow, per step.

    A value with the wrong sign, or left in ft3/s, fails: the observed flow is ``-exchange_q * FT3_TO_M3_FACTOR`` and
    is compared with the signed expected flow within ``abs_tol_m3s + rel_tol * |expected|``.
    """
    expected, branch = k2_expected_flow(
        hold_m,
        new_depth_m,
        dt_s,
        loss_coefficient=loss_coefficient,
        diameter_m=diameter_m,
        max_depth_m=max_depth_m,
        dx_m=dx_m,
        eps12=eps12,
    )
    observed = observed_exchange_flow_m3s(_arr("exchange_q", exchange_q_cfs, like=expected))
    verified = _within(observed, expected, abs_tol_m3s, rel_tol)
    verdict = pass_fail(bool(verified.all()))
    if verdict == VERIFIED and not np.any(branch != "none"):
        verdict = UNRESOLVED  # every step was dry under a low node, so no law was exercised
    return K2Result(expected, observed, branch, verified, float(abs_tol_m3s), float(rel_tol), verdict)


@dataclass(frozen=True)
class K2SharedResult:
    """K2 for a cell holding several nodes: expected flows and the limiter scale against the captured ones."""

    expected_flow_m3s: np.ndarray
    observed_flow_m3s: np.ndarray
    expected_scale: np.ndarray
    scale_matches: np.ndarray | None
    step_verified: np.ndarray
    abs_tol_m3s: float
    rel_tol: float
    verdict: str


def k2_shared_cell_expected(
    hold_m: np.ndarray,
    new_depths_m: np.ndarray,
    dt_s: np.ndarray,
    *,
    loss_coefficients: np.ndarray,
    diameters_m: np.ndarray,
    max_depths_m: np.ndarray,
    dx_m: float,
) -> tuple[np.ndarray, np.ndarray]:
    """The shared-cell law (``swmm_triton.h:3830-3865``): returns ``(flows_m3s, scale)``.

    Every node's flow comes from the one cell depth ``hold``. If the cell would go below zero, the outflows are scaled
    together by ``clip((-(hold dx^2 / dt) - inflow_sum) / outflow_sum, 0, 1)`` so the cell ends at exactly zero, and an
    inflow is never scaled. ``hold_m`` and ``dt_s`` have shape ``(n_steps,)``; ``new_depths_m`` has ``(n_steps,
    n_nodes)``; the per-node parameters have ``(n_nodes,)``. The single-node EPS12 cap is not applied to a shared cell.
    """
    hold = _arr("hold depth", hold_m)
    dt = _arr("step length", dt_s, like=hold)
    depths = _arr("node depths", new_depths_m)
    if depths.ndim != 2 or depths.shape[0] != hold.size:
        raise VerificationInputError("node depths must have shape (n_steps, n_nodes)")
    n_nodes = depths.shape[1]
    loss, diam, max_depth = (
        _arr(n, v) for n, v in (("loss", loss_coefficients), ("diameter", diameters_m), ("max depth", max_depths_m))
    )
    if not (loss.shape == diam.shape == max_depth.shape == (n_nodes,)) or n_nodes < 2:
        raise VerificationInputError("a shared cell needs two or more nodes with one parameter each")
    flows = np.empty_like(depths)
    for k in range(n_nodes):
        flows[:, k], _ = _node_cases(hold, depths[:, k], float(max_depth[k]), float(loss[k]), float(diam[k]))
    in_sum = np.where(flows > 0.0, flows, 0.0).sum(axis=1)
    out_sum = np.where(flows < 0.0, flows, 0.0).sum(axis=1)
    below = hold + (in_sum + out_sum) * dt / (dx_m * dx_m) < 0.0
    with np.errstate(divide="ignore", invalid="ignore"):
        raw = (-(hold * dx_m * dx_m / dt) - in_sum) / out_sum
    scale = np.where(below & (out_sum < 0.0), np.clip(raw, 0.0, 1.0), 1.0)
    return np.where(flows < 0.0, flows * scale[:, None], flows), scale


def k2_check_shared(
    exchange_q_cfs: np.ndarray,
    hold_m: np.ndarray,
    new_depths_m: np.ndarray,
    dt_s: np.ndarray,
    *,
    loss_coefficients: np.ndarray,
    diameters_m: np.ndarray,
    max_depths_m: np.ndarray,
    dx_m: float,
    abs_tol_m3s: float,
    rel_tol: float,
    captured_scale: np.ndarray | None = None,
) -> K2SharedResult:
    """Compare each node's side-file exchange (``(n_steps, n_nodes)``, ft3/s) with the shared-cell law.

    When ``captured_scale`` (``(n_steps,)``) is given, the recomputed limiter scale must equal it within the same
    tolerance, and a step is verified only if its flows and its scale both match.
    """
    flows, scale = k2_shared_cell_expected(
        hold_m,
        new_depths_m,
        dt_s,
        loss_coefficients=loss_coefficients,
        diameters_m=diameters_m,
        max_depths_m=max_depths_m,
        dx_m=dx_m,
    )
    observed = observed_exchange_flow_m3s(_arr("exchange_q", exchange_q_cfs, like=flows))
    verified = _within(observed, flows, abs_tol_m3s, rel_tol).all(axis=1)
    scale_ok = None
    if captured_scale is not None:
        scale_ok = _within(_arr("captured scale", captured_scale, like=scale), scale, abs_tol_m3s, rel_tol)
        verified = verified & scale_ok
    verdict = pass_fail(bool(verified.all()))
    if verdict == VERIFIED and not np.any(flows != 0.0):
        verdict = UNRESOLVED  # no node moved water in any step, so nothing was decided
    return K2SharedResult(flows, observed, scale, scale_ok, verified, float(abs_tol_m3s), float(rel_tol), verdict)


@dataclass(frozen=True)
class K2BoundResult:
    """K2's baseline-pin rows, which are labelled bound and never law.

    With the cell's depth bounded by its start depth ``h0`` and the node staying at or below its maximum depth, each
    step's drainage lies in ``[0, (2/3) C pi D sqrt(2 g h0) h0]``; per print interval the side-file volume equals the
    negative of the ledger's ``swmm_exchange_m3``, and the total never exceeds ``h0 dx^2``. When the node's reported
    maximum depth exceeds its maximum depth the bound does not apply and the verdict is ``UNRESOLVED``.
    """

    step_in_bound: np.ndarray
    interval_imbalance_m3: np.ndarray
    interval_matches_ledger: np.ndarray
    total_drained_m3: float
    volume_limit_m3: float
    abs_tol_m3: float
    rel_tol: float
    node_within_max_depth: bool
    verdict: str


def k2_bound_check(
    exchange_q_cfs: np.ndarray,
    dt_s: np.ndarray,
    print_times_s: np.ndarray,
    ledger_exchange_m3: np.ndarray,
    *,
    h0_m: float,
    loss_coefficient: float,
    diameter_m: float,
    dx_m: float,
    abs_tol_m3: float,
    rel_tol: float,
    reported_max_node_depth_m: float,
    max_depth_m: float,
) -> K2BoundResult:
    """Evaluate the bound rows of A-K2 from the side-file records; ``print_times_s`` are interval ends.

    ``reported_max_node_depth_m`` (the node's maximum depth over all routing steps, from the SWMM report) and
    ``max_depth_m`` (the node's maximum depth from its SWMM input) are required: the bound holds only while the node
    stays at or below its maximum depth, so a run whose node depth is unknown cannot verify it. When the reported depth
    exceeds the maximum, the pin leaves its weir case and the verdict is ``UNRESOLVED``.
    """
    q = _arr("exchange_q", exchange_q_cfs)
    dt = _arr("step length", dt_s, like=q)
    ends = _arr("print times", print_times_s)
    ledger = _arr("ledger exchange", ledger_exchange_m3, like=ends)
    flow = -observed_exchange_flow_m3s(q)  # drainage, positive out of the cell
    upper = (2.0 / 3.0) * loss_coefficient * math.pi * diameter_m * math.sqrt(2.0 * GRAVITY * h0_m) * h0_m
    slack = abs_tol_m3 / np.maximum(dt, np.finfo("float64").tiny)
    in_bound = (flow >= -slack) & (flow <= upper * (1.0 + rel_tol) + slack)
    step_end = np.cumsum(dt)
    volume = _interval_sum(step_end, flow * dt, ends)
    imbalance = volume + ledger
    matches = np.abs(imbalance) <= abs_tol_m3 + rel_tol * (np.abs(volume) + np.abs(ledger))
    limit = h0_m * dx_m * dx_m
    total = float(volume.sum())
    ok = bool(in_bound.all() and matches.all() and total <= limit * (1.0 + rel_tol) + abs_tol_m3)
    within = bool(_arr("reported max node depth", reported_max_node_depth_m) <= max_depth_m)
    verdict = pass_fail(ok) if within else UNRESOLVED
    return K2BoundResult(
        in_bound,
        imbalance,
        matches,
        total,
        float(limit),
        float(abs_tol_m3),
        float(rel_tol),
        within,
        verdict,
    )


def k2_row(result: K2Result | K2SharedResult, evidence_path: str) -> ResultRow:
    """Return one K2 law row: the measured value is the largest absolute error in m3/s over the steps."""
    if isinstance(result, K2Result):
        tolerance = f"|observed - expected| <= {result.abs_tol_m3s:g} m3/s + {result.rel_tol:g} * |expected|"
    else:
        tolerance = (
            f"|observed - expected| <= {result.abs_tol_m3s:g} m3/s + {result.rel_tol:g} * |expected|, and the limiter "
            "scale equal within the same tolerance"
        )
    n_ok, n = int(result.step_verified.sum()), result.step_verified.size
    return ResultRow(
        measure="M10",
        quantity=f"K2 manhole exchange law ({n_ok} of {n} steps match)",
        verdict=result.verdict,
        expectation="each step's exchange equals the pin's weir, orifice or surcharge flow for the captured depths",
        tolerance=tolerance,
        measured=float(np.max(np.abs(result.observed_flow_m3s - result.expected_flow_m3s))),
        evidence_path=evidence_path,
    )


def k2_bound_row(result: K2BoundResult, evidence_path: str) -> ResultRow:
    """Return the K2 bound row, labelled bound and never law; the measured value is the total drained volume."""
    return ResultRow(
        measure="M10",
        quantity="K2 manhole exchange bound (not a law row)",
        verdict=result.verdict,
        expectation="drainage stays within the weir bound at the start depth, matches the ledger per interval, and "
        "totals no more than the start volume, while the node stays at or below its maximum depth",
        tolerance=(
            f"bound, ledger match and total each within {result.abs_tol_m3:g} m3 absolute and {result.rel_tol:g} "
            "relative; the node must stay at or below max depth, else UNRESOLVED"
        ),
        measured=result.total_drained_m3,
        evidence_path=evidence_path,
    )


# --------------------------------------------------------------------------------------------------------------------
# K3: the driven-outfall stage and backflow
# --------------------------------------------------------------------------------------------------------------------


def k3_expected_stage(hold_m: np.ndarray, z_cell_m: float, invert_m: float, hextra_m: float) -> np.ndarray:
    """The stage the pin hands SWMM: ``z_cell + hold`` where ``hold >= hextra``, the outfall invert otherwise."""
    hold = _arr("hold depth", hold_m)
    return np.where(hold >= hextra_m, z_cell_m + hold, invert_m)


def k3_expected_applied(
    requested_m3s: np.ndarray, hold_m: np.ndarray, dt_s: np.ndarray, *, dx_m: float, eps12: float = EPS12_DOUBLE
) -> tuple[np.ndarray, np.ndarray]:
    """K3's expected applied backflow and the supply-limited flag, per step.

    The applied rate is the request where ``hold - request dt / dx^2 >= eps12`` (ample supply) and
    ``hold dx^2 / dt`` otherwise (supply-limited, the cell gives what it has). A step with no request applies nothing
    and is never supply-limited.
    """
    request = _arr("requested backflow", requested_m3s)
    hold = _arr("hold depth", hold_m, like=request)
    dt = _arr("step length", dt_s, like=request)
    if np.any(request < 0.0) or np.any(hold < 0.0) or np.any(dt <= 0.0):
        raise VerificationInputError("requests and depths must not be negative and step lengths must be positive")
    active = request > 0.0
    limited = active & (hold - request * dt / (dx_m * dx_m) < eps12)
    applied = np.where(limited, hold * dx_m * dx_m / dt, np.where(active, request, 0.0))
    return applied, limited


def k3_hold_from_boundary(
    simtime_s: np.ndarray,
    dt_s: np.ndarray,
    boundary_time_s: np.ndarray,
    boundary_level_m: np.ndarray,
    z_cell_m: float,
) -> np.ndarray:
    """The cell depth before the backflow, ``max(WL(t) - z_cell, 0)``, at each step's midpoint ``simtime - dt / 2``.

    ``WL`` is the boundary file's water level interpolated linearly in time.

    Raises
    ------
    VerificationInputError
        If the boundary series is not strictly increasing or does not cover every step midpoint.
    """
    mid = _arr("simtime", simtime_s) - _arr("step length", dt_s) / 2.0
    t = _arr("boundary time", boundary_time_s)
    level = _arr("boundary level", boundary_level_m, like=t)
    if t.ndim != 1 or t.size < 2 or np.any(np.diff(t) <= 0):
        raise VerificationInputError("the boundary series needs two or more strictly increasing times")
    if mid.min() < t[0] or mid.max() > t[-1]:
        raise VerificationInputError("the boundary series does not cover every step midpoint")
    return np.maximum(np.interp(mid, t, level) - z_cell_m, 0.0)


def print_aligned_mask(
    simtime_s: np.ndarray, dt_s: np.ndarray, print_times_s: np.ndarray, *, tol_s: float
) -> np.ndarray:
    """True for the records whose step starts at a print time, ``simtime - dt`` within ``tol_s`` of one."""
    start = _arr("simtime", simtime_s) - _arr("step length", dt_s)
    prints = _arr("print times", print_times_s)
    return np.min(np.abs(start[:, None] - prints[None, :]), axis=1) <= tol_s


@dataclass(frozen=True)
class K3Result:
    """K3 for one driven outfall, per outfall-stage record.

    ``evaluated`` marks the records that carry a verdict (print-aligned ones for the baseline pin, every record where
    the hold depth is captured). Every other record is a consistency record: its depth comes from its own stage
    (``stage - z_cell``), it never carries a verdict, and it is ``consistency_checkable`` only where the stage can
    separate wet from dry (the stage differs from the invert and the invert lies below ``z_cell + hextra``).
    """

    node_id: str
    evaluated: np.ndarray
    requested_m3s: np.ndarray
    expected_stage_m: np.ndarray
    expected_applied_m3s: np.ndarray
    supply_limited: np.ndarray
    stage_ok: np.ndarray
    applied_ok: np.ndarray
    consistency_checkable: np.ndarray
    consistency_applied_agrees: np.ndarray
    n_evaluated: int
    n_requested: int
    n_supply_limited: int
    max_stage_error_m: float | None
    max_applied_error_m3s: float | None
    max_supply_limited_error_m3s: float | None
    stage_verdict: str
    backflow_verdict: str
    supply_limited_verdict: str


def k3_check(
    ds_stage: xr.Dataset,
    node_id: str,
    *,
    hold_m: np.ndarray,
    z_cell_m: float,
    invert_m: float,
    hextra_m: float,
    dx_m: float,
    evaluated: np.ndarray,
    stage_tol_m: float,
    applied_abs_tol_m3s: float,
    applied_rel_tol: float,
    eps12: float = EPS12_DOUBLE,
) -> K3Result:
    """Evaluate K3's stage and backflow expectations for one outfall of a decoded ``outfall_stage.bin``.

    ``hold_m`` is the cell depth before the backflow, per record, from the boundary file and the DEM
    (:func:`k3_hold_from_boundary`) or from the capture; wet and dry are decided by it and never by the stage. A request
    is ``max(-q_out, 0)`` from the record's outfall discharge. A ``NOT CHECKED`` verdict is given where no evaluated
    record carries a non-zero request (backflow) or where none was supply-limited (that branch), never ``VERIFIED``.

    Raises
    ------
    VerificationInputError
        If the node is absent, or an array does not have one value per record.
    """
    if node_id not in set(ds_stage["node_id"].values.tolist()):
        raise VerificationInputError(f"outfall {node_id!r} is not in the stage record")
    sel = ds_stage.sel(node_id=node_id)
    stage = _arr("stage", sel["outfall_stage_m"].values)
    applied = _arr("applied backflow", sel["outfall_backflow_applied_m3s"].values, like=stage)
    request = np.maximum(-_arr("outfall discharge", sel["outfall_discharge_m3s"].values, like=stage), 0.0)
    dt = _arr("step length", ds_stage["dt"].values, like=stage)
    hold = _arr("hold depth", hold_m, like=stage)
    mask = np.asarray(evaluated, dtype=bool)
    if mask.shape != stage.shape:
        raise VerificationInputError("the evaluated mask needs one value per record")
    expected_stage = k3_expected_stage(hold, z_cell_m, invert_m, hextra_m)
    expected_applied, limited = k3_expected_applied(request, hold, dt, dx_m=dx_m, eps12=eps12)
    stage_ok = np.abs(stage - expected_stage) <= stage_tol_m
    applied_ok = _within(applied, expected_applied, applied_abs_tol_m3s, applied_rel_tol)
    own_hold = np.maximum(stage - z_cell_m, 0.0)
    own_applied, _ = k3_expected_applied(request, own_hold, dt, dx_m=dx_m, eps12=eps12)
    checkable = ~mask & ~np.isclose(stage, invert_m) & (invert_m < z_cell_m + hextra_m)
    agrees = _within(applied, own_applied, applied_abs_tol_m3s, applied_rel_tol)
    n_request = int((mask & (request > 0.0)).sum())
    n_limited = int((mask & limited).sum())
    n_eval = int(mask.sum())
    return K3Result(
        node_id=str(node_id),
        evaluated=mask,
        requested_m3s=request,
        expected_stage_m=expected_stage,
        expected_applied_m3s=expected_applied,
        supply_limited=limited,
        stage_ok=stage_ok,
        applied_ok=applied_ok,
        consistency_checkable=checkable,
        consistency_applied_agrees=agrees,
        n_evaluated=n_eval,
        n_requested=n_request,
        n_supply_limited=n_limited,
        max_stage_error_m=_max_error(stage, expected_stage, mask),
        max_applied_error_m3s=_max_error(applied, expected_applied, mask & (request > 0.0)),
        max_supply_limited_error_m3s=_max_error(applied, expected_applied, mask & limited),
        stage_verdict=NOT_CHECKED if n_eval == 0 else pass_fail(bool(stage_ok[mask].all())),
        backflow_verdict=NOT_CHECKED if n_request == 0 else pass_fail(bool(applied_ok[mask].all())),
        supply_limited_verdict=NOT_CHECKED if n_limited == 0 else pass_fail(bool(applied_ok[mask & limited].all())),
    )


def _max_error(observed: np.ndarray, expected: np.ndarray, where: np.ndarray) -> float | None:
    return float(np.max(np.abs(observed - expected)[where])) if where.any() else None


def _interval_sum(end_s: np.ndarray, values: np.ndarray, print_times_s: np.ndarray) -> np.ndarray:
    """Sum ``values`` of records ending at ``end_s`` into print intervals ``(print[i-1], print[i]]`` (first from 0)."""
    ends = np.asarray(print_times_s, dtype="float64")
    if ends.ndim != 1 or ends.size == 0 or np.any(np.diff(ends) <= 0):
        raise VerificationInputError("print times must be one or more strictly increasing times")
    index = np.searchsorted(ends, np.asarray(end_s, dtype="float64") - 1e-9, side="left")
    if np.any(index >= ends.size):
        raise VerificationInputError("a record ends after the last print time")
    return np.bincount(index, weights=np.asarray(values, dtype="float64"), minlength=ends.size)


@dataclass(frozen=True)
class K3IntervalResult:
    """K3: the interval sums of applied and of unmet backflow against the ledger's backflow and deficit columns."""

    applied_volume_m3: np.ndarray
    deficit_volume_m3: np.ndarray
    applied_imbalance_m3: np.ndarray
    deficit_imbalance_m3: np.ndarray
    verdict: str


def k3_interval_check(
    simtime_s: np.ndarray,
    dt_s: np.ndarray,
    applied_m3s: np.ndarray,
    requested_m3s: np.ndarray,
    print_times_s: np.ndarray,
    ledger_backflow_m3: np.ndarray,
    ledger_deficit_m3: np.ndarray,
    *,
    abs_tol_m3: float,
    rel_tol: float,
) -> K3IntervalResult:
    """Compare ``sum(applied dt)`` with ``-outfall_backflow_m3`` and ``sum((requested - applied) dt)`` with the deficit.

    Pass the recorded applied rate for the baseline check, or the law's rate on the captured hold depth for the
    captured-depth check, which is the one that stands against the kernel's own accumulation.
    """
    end = _arr("simtime", simtime_s)
    dt = _arr("step length", dt_s, like=end)
    applied = _arr("applied backflow", applied_m3s, like=end)
    request = _arr("requested backflow", requested_m3s, like=end)
    applied_v = _interval_sum(end, applied * dt, print_times_s)
    deficit_v = _interval_sum(end, (request - applied) * dt, print_times_s)
    back = _arr("ledger backflow", ledger_backflow_m3, like=applied_v)
    deficit = _arr("ledger deficit", ledger_deficit_m3, like=applied_v)
    applied_gap = applied_v + back
    deficit_gap = deficit_v - deficit
    ok = bool(
        np.all(np.abs(applied_gap) <= abs_tol_m3 + rel_tol * (np.abs(applied_v) + np.abs(back)))
        and np.all(np.abs(deficit_gap) <= abs_tol_m3 + rel_tol * (np.abs(deficit_v) + np.abs(deficit)))
    )
    return K3IntervalResult(applied_v, deficit_v, applied_gap, deficit_gap, pass_fail(ok))


def k3_no_boundary_row(examined: Mapping[str, bool], evidence_path: str) -> ResultRow:
    """Return the K3 ``NOT CHECKED`` row for a run where no driven outfall's cell is a water-level boundary cell.

    ``examined`` maps each driven outfall to whether its cell is the inner cell of a bctype-1 boundary; the row names
    them all.
    """
    if any(examined.values()):
        raise VerificationInputError("a driven outfall is a boundary cell; K3 is not NOT CHECKED for want of one")
    names = ", ".join(sorted(examined)) or "none"
    return not_checked_row(
        "M10",
        "K3 driven-outfall stage and backflow",
        "the outfall cell is the inner cell of a water-level boundary, so its depth is known without the stage",
        "n/a, no outfall qualifies",
        f"no driven outfall's cell is the inner cell of a water-level boundary; examined: {names}",
        evidence_path,
    )


def k3_rows(result: K3Result, evidence_path: str, *, stage_tol_m: float, applied_tol_text: str) -> list[ResultRow]:
    """Return K3's stage, backflow and supply-limited rows for one outfall; a ``NOT CHECKED`` row names its reason."""
    specs = (
        (
            "stage",
            result.stage_verdict,
            "stage = z_cell + hold where hold >= hextra, else the outfall invert",
            f"|stage - expected| <= {stage_tol_m:g} m",
            result.max_stage_error_m,
            "no record is evaluated",
        ),
        (
            "applied backflow",
            result.backflow_verdict,
            "applied backflow equals the request with ample supply and hold dx^2 / dt when supply-limited",
            applied_tol_text,
            result.max_applied_error_m3s,
            "no evaluated record carries a non-zero request",
        ),
        (
            "supply-limited backflow",
            result.supply_limited_verdict,
            "applied backflow equals hold dx^2 / dt where the supply limits it",
            applied_tol_text,
            result.max_supply_limited_error_m3s,
            "no evaluated record was supply-limited",
        ),
    )
    rows: list[ResultRow] = []
    for name, verdict, expectation, tolerance, measured, reason in specs:
        quantity = f"K3 {name} at {result.node_id}"
        if verdict == NOT_CHECKED:
            rows.append(not_checked_row("M10", quantity, expectation, tolerance, reason, evidence_path))
        else:
            rows.append(ResultRow("M10", quantity, verdict, expectation, tolerance, measured, evidence_path))
    return rows
