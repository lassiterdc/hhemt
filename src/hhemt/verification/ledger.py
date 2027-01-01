"""M1, M2 and M3: the TRITON domain ledger, SWMM continuity and exchange conservation (DR-5).

Pure functions over the Datasets and arrays the :mod:`hhemt.coupling_diagnostics` and
:mod:`hhemt.coupling_exchange` readers return.

M1 keeps every term of ``domain_balance.csv`` separate. The terms inside the residual are the runoff,
inflow, external-boundary, clamp, SWMM exchange and driven-outfall backflow volumes, the volume the flood
head limit returned to the surface and the four edge fluxes, each signed positive into the domain; the
residual is the storage change minus their sum. The driven-outfall backflow deficit is reported beside the
residual and never enters it.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
import xarray as xr

from ..coupling_exchange import FT3_TO_M3_FACTOR
from .node_tolerance import (
    V2_RECORD_VERSION,
    NodeTolerance,
    U,
    legacy_e4ee1f5_tolerance,
)
from .rows import (
    NOT_CHECKED,
    NOT_VERIFIED,
    UNRESOLVED,
    VERIFIED,
    ResultRow,
    VerificationInputError,
    diagnostic_row,
    not_checked_row,
    pass_fail,
)

__all__ = [
    "NODE_BALANCE_FLOOR_M3",
    "NODE_BALANCE_FRACTION",
    "NODE_BALANCE_MIN_THROUGHPUT_M3",
    "NODE_BALANCE_RECORD_AGREEMENT_M3",
    "NODE_CARRIED_LEVEL_M",
    "NODE_INTERVAL_DEPTH_M",
    "NODE_INTERVAL_FLOOR_M3",
    "NOT_TRACED",
    "PLANTED_LEAK_FRACTION",
    "PLANTED_LEAK_MIN_SHARE",
    "ConduitAttributionGrade",
    "DomainLedger",
    "ExchangeConservation",
    "IntervalLocator",
    "NodeClosureGrade",
    "NodeIntervalStorage",
    "NodeRunningBalance",
    "NodeShaftWater",
    "NodeUpdateGrade",
    "P2Verdict",
    "Path3Volume",
    "PlantedLeakCoverage",
    "StoreLossCreationGrade",
    "SwmmContinuity",
    "SystemIdentity",
    "continuity_row",
    "conduit_attribution_grade",
    "conduit_attribution_row",
    "domain_ledger",
    "exchange_conservation",
    "exchange_row",
    "g_within_bound",
    "gap_verdict",
    "h_diagnostic_row",
    "interval_locator",
    "ledger_row",
    "m2_rows",
    "node_closure",
    "node_closure_row",
    "node_interval_storage",
    "node_running_balance",
    "node_running_balance_row",
    "node_shaft_water_balance",
    "node_uncaptured_row",
    "node_update_grade",
    "node_update_row",
    "node_volume_rows",
    "p2_falsified",
    "p2_reducer",
    "path3_volume",
    "planted_leak_coverage",
    "shaft_water_by_node",
    "store_loss_creation_grade",
    "store_loss_creation_row",
    "swmm_continuity",
    "system_identity",
    "system_identity_row",
]

# Terms inside the residual, in the solver's column order; each is a volume in m3 signed positive into the domain.
_ALWAYS_PRESENT_TERMS = (
    "runoff_m3",
    "inflow_m3",
    "extbc_m3",
    "clamp_m3",
    "swmm_exchange_m3",
    "edge_west_m3",
    "edge_east_m3",
    "edge_south_m3",
    "edge_north_m3",
)
_OUTFALL_TERMS = ("outfall_backflow_m3",)
_DEFICIT_TERM = "outfall_backflow_deficit_m3"
_SPILL_TERM = "swmm_spill_return_m3"
_STORAGE = "d_storage_m3"
_COUPLED = "coupled"
_TRITON_ONLY = "triton_only"
_FAMILIES = (_COUPLED, _TRITON_ONLY)


@dataclass(frozen=True)
class DomainLedger:
    """M1: the domain volume ledger over a run, every term separate.

    Attributes
    ----------
    family : {"coupled", "triton_only"}
    terms_m3 : dict of str to float
        The total of each term inside the residual over all intervals, keyed by its ``domain_balance.csv`` name. The
        clamp is one of them.
    storage_change_m3 : float
        Total storage change over all intervals.
    residual_m3 : float
        ``storage_change - sum(terms)`` over all intervals.
    interval_residual_m3 : numpy.ndarray
        The same, per print interval.
    interval_tolerance_m3 : numpy.ndarray
        ``abs_tol + rel_tol * scale`` per interval, where scale is the sum of the absolute terms and storage change.
    deficit_m3 : float or None
        Total outfall-backflow deficit, outside the residual; ``None`` when the ledger carries no driven outfall.
    verdict : str
        ``VERIFIED`` when every interval's residual is within its tolerance.
    """

    family: str
    terms_m3: dict[str, float]
    storage_change_m3: float
    residual_m3: float
    interval_residual_m3: np.ndarray
    interval_tolerance_m3: np.ndarray
    deficit_m3: float | None
    abs_tol_m3: float
    rel_tol: float
    verdict: str

    @property
    def clamp_m3(self) -> float:
        """Total of the clamp term, which is reported as a term of its own."""
        return self.terms_m3["clamp_m3"]

    @property
    def max_abs_interval_residual_m3(self) -> float:
        """Largest absolute per-interval residual."""
        return float(np.max(np.abs(self.interval_residual_m3)))


def domain_ledger(
    ds_balance: xr.Dataset,
    *,
    family: Literal["coupled", "triton_only"],
    abs_tol_m3: float,
    rel_tol: float,
) -> DomainLedger:
    """Compute the M1 ledger and residual from :func:`~hhemt.coupling_diagnostics.read_domain_balance` output.

    Parameters
    ----------
    ds_balance : xarray.Dataset
        The decoded ``domain_balance.csv``, on dim ``timestep``.
    family : {"coupled", "triton_only"}
        The run's family. A TRITON-only ledger has no sewer to exchange with, so a non-zero ``swmm_exchange_m3`` there
        is refused.
    abs_tol_m3, rel_tol : float
        The residual of each interval must satisfy ``|residual| <= abs_tol_m3 + rel_tol * scale``.

    Raises
    ------
    VerificationInputError
        If a required column is missing, the Dataset has no interval, only one of the two outfall columns is present,
        a value is not finite, or a TRITON-only ledger carries exchange.
    """
    if family not in _FAMILIES:
        raise VerificationInputError(f"ledger family {family!r} is neither 'coupled' nor 'triton_only'")
    if abs_tol_m3 < 0 or rel_tol < 0:
        raise VerificationInputError("ledger tolerances must not be negative")
    missing = [c for c in (_STORAGE, *_ALWAYS_PRESENT_TERMS) if c not in ds_balance.data_vars]
    if missing:
        raise VerificationInputError(f"the domain balance lacks the column(s) {missing}")
    has_backflow = _OUTFALL_TERMS[0] in ds_balance.data_vars
    if has_backflow != (_DEFICIT_TERM in ds_balance.data_vars):
        raise VerificationInputError("the domain balance carries only one of the two driven-outfall columns")
    term_names = (
        *_ALWAYS_PRESENT_TERMS,
        *(_OUTFALL_TERMS if has_backflow else ()),
        *((_SPILL_TERM,) if _SPILL_TERM in ds_balance.data_vars else ()),
    )
    columns = {name: np.asarray(ds_balance[name].values, dtype="float64") for name in (_STORAGE, *term_names)}
    if has_backflow:
        columns[_DEFICIT_TERM] = np.asarray(ds_balance[_DEFICIT_TERM].values, dtype="float64")
    n = columns[_STORAGE].size
    if n == 0:
        raise VerificationInputError("the domain balance holds no print interval")
    for name, values in columns.items():
        if values.shape != (n,) or not np.all(np.isfinite(values)):
            raise VerificationInputError(f"the domain balance column {name!r} is not a finite series of {n} intervals")
    if family == _TRITON_ONLY and np.any(columns["swmm_exchange_m3"] != 0.0):
        raise VerificationInputError("a TRITON-only ledger carries a non-zero swmm_exchange_m3")
    inflow_sum = np.sum([columns[name] for name in term_names], axis=0)
    residual = columns[_STORAGE] - inflow_sum
    scale = np.sum([np.abs(columns[name]) for name in term_names], axis=0) + np.abs(columns[_STORAGE])
    tolerance = abs_tol_m3 + rel_tol * scale
    return DomainLedger(
        family=family,
        terms_m3={name: float(columns[name].sum()) for name in term_names},
        storage_change_m3=float(columns[_STORAGE].sum()),
        residual_m3=float(residual.sum()),
        interval_residual_m3=residual,
        interval_tolerance_m3=tolerance,
        deficit_m3=float(columns[_DEFICIT_TERM].sum()) if has_backflow else None,
        abs_tol_m3=float(abs_tol_m3),
        rel_tol=float(rel_tol),
        verdict=pass_fail(bool(np.all(np.abs(residual) <= tolerance))),
    )


def ledger_row(ledger: DomainLedger, evidence_path: str) -> ResultRow:
    """Return the M1 residual row of ``ledger``; the tolerance is stated in the row before its value."""
    return ResultRow(
        measure="M1",
        quantity=f"domain volume residual ({ledger.family})",
        verdict=ledger.verdict,
        expectation=(
            "storage change equals the sum of runoff, inflow, extbc, clamp, exchange, backflow, spill-return and "
            "edge terms"
        ),
        tolerance=f"|interval residual| <= {ledger.abs_tol_m3:g} m3 + {ledger.rel_tol:g} * interval term scale",
        measured=ledger.residual_m3,
        evidence_path=evidence_path,
    )


@dataclass(frozen=True)
class SwmmContinuity:
    """M2: SWMM continuity errors from the ``.rpt`` continuity table and the node flow-balance errors.

    Attributes
    ----------
    scalars_percent : dict of str to float
        Each continuity error of the report, in percent.
    worst_scalar : str
        Name of the scalar with the largest absolute error.
    worst_scalar_percent : float
    n_nodes_checked : int
        Nodes with a finite percent flow-balance error.
    n_nodes_over : int
        Nodes whose absolute error exceeds the tolerance.
    worst_node : str or None
        Node id with the largest absolute error among those checked, ``None`` when none was checked.
    worst_node_percent : float or None
    tolerance_percent : float
    verdict : str
        ``VERIFIED`` when every continuity scalar is within tolerance. The node flow-balance errors are
        reported beside it and never set it: the per-node one-percent bound they used to decide is
        unreachable in the stock reference engine, so the node term is graded from the DR-1 record
        instead (:func:`node_closure`).
    """

    scalars_percent: dict[str, float]
    worst_scalar: str
    worst_scalar_percent: float
    n_nodes_checked: int
    n_nodes_over: int
    worst_node: str | None
    worst_node_percent: float | None
    tolerance_percent: float
    verdict: str

    @property
    def deciding_quantity(self) -> str:
        """The continuity scalar the verdict was decided by, named for the row to carry."""
        return f"continuity scalar {self.worst_scalar!r}"


def swmm_continuity(
    continuity_error_percent: Mapping[str, float],
    node_flow_balance_error_percent: pd.Series | None,
    *,
    tolerance_percent: float,
) -> SwmmContinuity:
    """Compute M2 from the report's continuity percentages and the nodes' flow-balance errors in percent.

    ``node_flow_balance_error_percent`` is indexed by node id; a ``NaN`` entry is a node the report gave in litres
    rather than percent and is not checked. Pass ``None`` when the run has no node table.

    The verdict is decided by the continuity scalars alone. The node flow-balance errors are reported for the
    node term to be read beside them and never set it, because the per-node one-percent bound they used to
    decide is unreachable in the stock reference engine; the node term is graded from the DR-1 record
    instead (:func:`node_closure`).

    Raises
    ------
    VerificationInputError
        If there is no continuity scalar, a scalar is not finite, or the tolerance is negative.
    """
    if tolerance_percent < 0:
        raise VerificationInputError("the continuity tolerance must not be negative")
    if not continuity_error_percent:
        raise VerificationInputError("no continuity error was given")
    scalars = {str(k): float(v) for k, v in continuity_error_percent.items()}
    if not all(np.isfinite(v) for v in scalars.values()):
        raise VerificationInputError("a continuity error is not finite")
    worst_scalar = max(scalars, key=lambda k: abs(scalars[k]))
    nodes = pd.Series(dtype="float64") if node_flow_balance_error_percent is None else node_flow_balance_error_percent
    nodes = nodes.astype("float64").dropna()
    n_over = int((nodes.abs() > tolerance_percent).sum())
    worst_node = str(nodes.abs().idxmax()) if len(nodes) else None
    scalars_ok = all(abs(v) <= tolerance_percent for v in scalars.values())
    return SwmmContinuity(
        scalars_percent=scalars,
        worst_scalar=worst_scalar,
        worst_scalar_percent=scalars[worst_scalar],
        n_nodes_checked=int(len(nodes)),
        n_nodes_over=n_over,
        worst_node=worst_node,
        worst_node_percent=float(nodes[worst_node]) if worst_node is not None else None,
        tolerance_percent=float(tolerance_percent),
        verdict=pass_fail(scalars_ok),
    )


@dataclass(frozen=True)
class ExchangeConservation:
    """M3: the exchange the SWMM side logged against the exchange the domain ledger booked.

    ``interval_imbalance_m3`` is, per print interval, the side-file volume (positive surface to sewer) plus the
    ledger's ``swmm_exchange_m3`` (positive into the domain); the two are the same water counted from either side, so
    the sum is zero when the exchange is conserved.
    """

    side_volume_m3: np.ndarray
    ledger_volume_m3: np.ndarray
    interval_imbalance_m3: np.ndarray
    interval_tolerance_m3: np.ndarray
    abs_tol_m3: float
    rel_tol: float
    verdict: str

    @property
    def max_abs_imbalance_m3(self) -> float:
        """Largest absolute per-interval imbalance."""
        return float(np.max(np.abs(self.interval_imbalance_m3)))


def exchange_conservation(
    exchange_mean_cms: np.ndarray,
    report_interval_s: float,
    ledger_exchange_m3: np.ndarray,
    *,
    abs_tol_m3: float,
    rel_tol: float,
) -> ExchangeConservation:
    """Compute M3 from the exchange averaged over the print intervals and the ledger's exchange term.

    Parameters
    ----------
    exchange_mean_cms : numpy.ndarray
        Shape ``(n_intervals, n_nodes)``, mean exchange in m3/s positive surface to sewer, as
        :class:`~hhemt.coupling_exchange.ReportingIntervalSeries` carries it.
    report_interval_s : float
        Length of each interval; must equal the ledger's print interval.
    ledger_exchange_m3 : numpy.ndarray
        Shape ``(n_intervals,)``, the ledger's ``swmm_exchange_m3``.

    Raises
    ------
    VerificationInputError
        If the interval counts differ, the interval length is not positive, or a value is not finite.
    """
    flows = np.asarray(exchange_mean_cms, dtype="float64")
    ledger = np.asarray(ledger_exchange_m3, dtype="float64")
    if flows.ndim != 2 or ledger.ndim != 1 or flows.shape[0] != ledger.shape[0] or ledger.size == 0:
        raise VerificationInputError(
            f"exchange of shape {flows.shape} cannot be compared with a ledger of {ledger.shape} intervals"
        )
    if not report_interval_s > 0 or not np.all(np.isfinite(flows)) or not np.all(np.isfinite(ledger)):
        raise VerificationInputError("the exchange conservation input needs a positive interval and finite values")
    side = flows.sum(axis=1) * float(report_interval_s)
    imbalance = side + ledger
    tolerance = abs_tol_m3 + rel_tol * (np.abs(side) + np.abs(ledger))
    return ExchangeConservation(
        side_volume_m3=side,
        ledger_volume_m3=ledger,
        interval_imbalance_m3=imbalance,
        interval_tolerance_m3=tolerance,
        abs_tol_m3=float(abs_tol_m3),
        rel_tol=float(rel_tol),
        verdict=pass_fail(bool(np.all(np.abs(imbalance) <= tolerance))),
    )


@dataclass(frozen=True)
class Path3Volume:
    """M3: the path-3 flooding volume of the SWMM steps, in m3 (domain sums of the positive and negative parts)."""

    n_steps: int
    positive_m3: float
    negative_m3: float

    @property
    def net_m3(self) -> float:
        """Positive plus negative part."""
        return self.positive_m3 + self.negative_m3


def path3_volume(ds_step: xr.Dataset) -> Path3Volume:
    """Total the path-3 volume of a :func:`~hhemt.coupling_diagnostics.read_swmm_step_diag` Dataset.

    Raises
    ------
    VerificationInputError
        If the Dataset lacks the path-3 variables or holds no step.
    """
    names = ("swmm_step_path3_volume_pos", "swmm_step_path3_volume_neg")
    missing = [n for n in names if n not in ds_step.data_vars]
    if missing:
        raise VerificationInputError(f"the step diagnostics lack {missing}")
    pos = np.asarray(ds_step[names[0]].values, dtype="float64")
    neg = np.asarray(ds_step[names[1]].values, dtype="float64")
    if pos.size == 0:
        raise VerificationInputError("the step diagnostics hold no step")
    return Path3Volume(n_steps=int(pos.size), positive_m3=float(pos.sum()), negative_m3=float(neg.sum()))


def continuity_row(continuity: SwmmContinuity, evidence_path: str) -> ResultRow:
    """Return the M2 row of ``continuity``; a run with no continuity scalar never reaches here (it is refused)."""
    return ResultRow(
        measure="M2",
        quantity=f"SWMM continuity error (deciding quantity: {continuity.deciding_quantity})",
        verdict=continuity.verdict,
        expectation="every continuity scalar of the report continuity table is within tolerance",
        tolerance=f"|error| <= {continuity.tolerance_percent:g} percent",
        measured=continuity.worst_scalar_percent,
        evidence_path=evidence_path,
    )


# The DR-1 terms the local closure is built from, and the gross inflow the DR-2 tolerance scales with.
_CLOSURE_TERMS = ("node_dv_m3", "node_volume_change_m3", "link_storage_m3")
_NODE_VOLUME_TERMS = (*_CLOSURE_TERMS, "inflow_volume_m3", "outflow_volume_m3")

_NODE_TERM_EXPECTATION = (
    "local closure = summed net inflow volume - node volume change - link-attributed storage stays within "
    "max(floor, k x gross inflow volume) at every node and print interval"
)


@dataclass(frozen=True)
class NodeClosureGrade:
    """M2 node term: the DR-1 local closure of each node and interval against the DR-2 tolerance.

    ``tolerance_m3`` is ``max(abs_floor_m3, k * gross inflow volume)`` for each node and interval, so a node
    whose throughput stays below the floor is graded on the floor alone.

    Attributes
    ----------
    node_ids : tuple of str
        Nodes in the column order of the record.
    closure_m3 : numpy.ndarray
        ``(interval, node)`` local closure, in m3.
    tolerance_m3 : numpy.ndarray
        ``(interval, node)`` tolerance the closure was judged against, in m3.
    n_over : int
        Node-interval pairs whose absolute closure exceeds their tolerance.
    worst_node : str
    worst_interval : int
    worst_closure_m3 : float
        Signed closure of the pair whose absolute closure is the largest fraction of its tolerance.
    worst_ratio : float
        That fraction.
    verdict : str
        ``VERIFIED`` when no pair exceeds its tolerance.
    """

    node_ids: tuple[str, ...]
    closure_m3: np.ndarray
    tolerance_m3: np.ndarray
    abs_floor_m3: float
    k: float
    n_over: int
    worst_node: str
    worst_interval: int
    worst_closure_m3: float
    worst_ratio: float
    verdict: str

    @property
    def deciding_quantity(self) -> str:
        """The node and interval whose closure decided the grade."""
        return f"node {self.worst_node!r} at interval {self.worst_interval}"

    @property
    def worst_tolerance_m3(self) -> float:
        """The tolerance the deciding pair was judged against, in m3."""
        return float(self.tolerance_m3[self.worst_interval, self.node_ids.index(self.worst_node)])


def node_closure(ds_node_volume: xr.Dataset, *, abs_floor_m3: float, k: float) -> NodeClosureGrade:
    """Grade M2 node term from :func:`~hhemt.coupling_diagnostics.read_swmm_node_volume` output.

    The closure is ``node_dv_m3 - node_volume_change_m3 - link_storage_m3``: the volume the steps summed
    into the node, less the volume its depth accounts for and the volume the solver attributes to its links.
    The tolerance is ``max(abs_floor_m3, k * inflow_volume_m3)`` for each node and interval (DR-2).

    Raises
    ------
    VerificationInputError
        If a floor or ``k`` is negative, a term the closure needs is absent, the terms disagree in shape, a
        term is not finite, or a gross volume is negative.
    """
    if abs_floor_m3 < 0 or k < 0:
        raise VerificationInputError("the node closure floor and k must not be negative")
    missing = [name for name in _NODE_VOLUME_TERMS if name not in ds_node_volume.data_vars]
    if missing:
        raise VerificationInputError(f"the node volume record lacks {missing}")
    terms = {name: np.asarray(ds_node_volume[name].values, dtype="float64") for name in _NODE_VOLUME_TERMS}
    shapes = {values.shape for values in terms.values()}
    if len(shapes) != 1 or terms["node_dv_m3"].ndim != 2 or terms["node_dv_m3"].size == 0:
        raise VerificationInputError(
            f"the node volume record terms have shapes {sorted(shapes)}; one (interval, node) shape is required"
        )
    for name, values in terms.items():
        if not np.all(np.isfinite(values)):
            raise VerificationInputError(f"the node volume record term {name!r} is not finite")
    for name in ("inflow_volume_m3", "outflow_volume_m3"):
        if np.any(terms[name] < 0):
            raise VerificationInputError(f"the node volume record term {name!r} carries a negative gross volume")
    node_ids = tuple(str(name) for name in ds_node_volume["node_id"].values)
    if len(node_ids) != terms["node_dv_m3"].shape[1]:
        raise VerificationInputError(f"{len(node_ids)} node ids name {terms['node_dv_m3'].shape[1]} columns")
    closure = terms["node_dv_m3"] - terms["node_volume_change_m3"] - terms["link_storage_m3"]
    tolerance = np.maximum(abs_floor_m3, k * terms["inflow_volume_m3"])
    magnitude = np.abs(closure)
    over = magnitude > tolerance
    ratio = np.full(magnitude.shape, np.inf)
    np.divide(magnitude, tolerance, out=ratio, where=tolerance > 0)
    ratio = np.where((tolerance == 0) & (magnitude == 0), 0.0, ratio)
    worst_interval, worst_index = divmod(int(np.argmax(ratio)), closure.shape[1])
    return NodeClosureGrade(
        node_ids=node_ids,
        closure_m3=closure,
        tolerance_m3=tolerance,
        abs_floor_m3=float(abs_floor_m3),
        k=float(k),
        n_over=int(over.sum()),
        worst_node=node_ids[worst_index],
        worst_interval=worst_interval,
        worst_closure_m3=float(closure[worst_interval, worst_index]),
        worst_ratio=float(ratio[worst_interval, worst_index]),
        verdict=pass_fail(not over.any()),
    )


def node_closure_row(grade: NodeClosureGrade, evidence_path: str) -> ResultRow:
    """Return the M2 node-term row of ``grade``."""
    return ResultRow(
        measure="M2",
        quantity="SWMM node local closure per print interval",
        verdict=grade.verdict,
        expectation=_NODE_TERM_EXPECTATION,
        tolerance=f"|closure| <= max({grade.abs_floor_m3:g} m3, {grade.k:g} x gross inflow volume)",
        measured=f"{grade.worst_closure_m3:g} m3 local closure at {grade.deciding_quantity}, "
        f"tolerance {grade.worst_tolerance_m3:g} m3",
        evidence_path=evidence_path,
    )


def node_uncaptured_row(evidence_path: str) -> ResultRow:
    """Return the M2 node-term row of a run that captured no ``swmm_node_volume.bin`` record."""
    return not_checked_row(
        "M2",
        "SWMM node local closure per print interval",
        _NODE_TERM_EXPECTATION,
        "not set: the run carries no node volume record",
        "the run carries no swmm_node_volume.bin record (cfg swmm_diag_node_volume=0), so the node term is "
        "NOT CHECKED rather than inferred from another run",
        evidence_path,
    )


def m2_rows(continuity: SwmmContinuity, grade: NodeClosureGrade | None, evidence_path: str) -> list[ResultRow]:
    """Return the two M2 rows: the system grade over the continuity scalars and the node term.

    The node term is graded from the DR-1 record when the run captured one and reads NOT CHECKED when it did
    not (DR-2); the system row is unaffected either way.
    """
    return [
        continuity_row(continuity, evidence_path),
        node_uncaptured_row(evidence_path) if grade is None else node_closure_row(grade, evidence_path),
    ]


def exchange_row(conservation: ExchangeConservation, evidence_path: str) -> ResultRow:
    """Return the M3 exchange-conservation row of ``conservation``."""
    return ResultRow(
        measure="M3",
        quantity="exchange conservation (side-file volume plus ledger exchange per print interval)",
        verdict=conservation.verdict,
        expectation="the side-file exchange volume equals the negative of the ledger's swmm_exchange_m3",
        tolerance=f"|imbalance| <= {conservation.abs_tol_m3:g} m3 + {conservation.rel_tol:g} * interval volumes",
        measured=conservation.max_abs_imbalance_m3,
        evidence_path=evidence_path,
    )


# ------------------------------------------------------------------------------------------------
# The node failure grades (M2 node control volume and conduit control volume, DR-6 / C04 / C09)


_VALID = "VALID"
_UNDECIDED = "UNDECIDED"
_SUPPORT = "SUPPORT"
_REJECT = "REJECT"
# bound_g = gamma(9) x (|h1_start| + |h1_end| + |h2_start| + |h2_end| + |v_start| + |v_end|) (C09)
_GAMMA_9 = 9.0 * U / (1.0 - 9.0 * U)

_NODE_UPDATE_TERMS = (
    "node_dv_m3",
    "node_volume_change_m3",
    "link_storage_m3",
    "q_lost_m3",
    "d_drop_m3",
    "c_floor_m3",
    "gind_link_m3",
    "gind_lateral_m3",
    "gind_exchange_m3",
)
_NODE_UPDATE_STEP_COUNTS = ("steps_normal", "steps_surcharged", "steps_flooded")
_CONDUIT_FIELDS = (
    "conduit_volume_start_m3",
    "conduit_volume_end_m3",
    "half_volume_end1_start_m3",
    "half_volume_end1_end_m3",
    "half_volume_end2_start_m3",
    "half_volume_end2_end_m3",
    "attribution_end1_m3",
    "attribution_end2_m3",
    "abs_q_dt_m3",
)


def _terms_2d(ds: xr.Dataset, names: Sequence[str], what: str) -> tuple[dict[str, np.ndarray], tuple[str, ...]]:
    """Return the named terms as finite float64 (interval, item) arrays and the item ids."""
    missing = [name for name in names if name not in ds.variables]
    if missing:
        raise VerificationInputError(f"{what} lacks {missing}")
    terms = {name: np.asarray(ds[name].values, dtype="float64") for name in names}
    shapes = {values.shape for values in terms.values()}
    if len(shapes) != 1 or terms[names[0]].ndim != 2 or terms[names[0]].size == 0:
        raise VerificationInputError(
            f"{what} terms have shapes {sorted(shapes)}; one non-empty (interval, item) shape is required"
        )
    for name, values in terms.items():
        if not np.all(np.isfinite(values)):
            raise VerificationInputError(f"{what} term {name!r} is not finite")
    dim_name = "node_id" if "node_id" in ds.coords else "link_id"
    ids = tuple(str(name) for name in ds[dim_name].values)
    if len(ids) != terms[names[0]].shape[1]:
        raise VerificationInputError(f"{len(ids)} {dim_name} names {terms[names[0]].shape[1]} columns")
    return terms, ids


def _ratio(magnitude: np.ndarray, tolerance: np.ndarray) -> np.ndarray:
    """Absolute value over its tolerance: an exact zero reads 0, a non-zero over a zero tolerance reads inf."""
    ratio = np.full(magnitude.shape, np.inf)
    np.divide(magnitude, tolerance, out=ratio, where=tolerance > 0)
    return np.where((tolerance == 0) & (magnitude == 0), 0.0, ratio)


def _gamma_over_steps(n_steps: np.ndarray) -> np.ndarray:
    """gamma(N - 1) per node-interval with N the step count; a zero or single step has gamma 0."""
    operations = np.maximum(np.asarray(n_steps, dtype="float64") - 1.0, 0.0)
    nu = operations * U
    return nu / (1.0 - nu)


@dataclass(frozen=True)
class NodeUpdateGrade:
    """M2 node control volume: the node update consistency grade R_node against max(floor, k x G_ind) (DR-6).

    ``r_node_m3 = dv - node volume change - link-attributed storage - q_lost``; ``h_m3 = R_node - d_drop + c_floor``
    is the node's attribution part; ``g_ind_m3`` is the sum of the three gross-inflow components.

    Attributes
    ----------
    node_ids : tuple of str
    r_node_m3, h_m3, d_drop_m3, c_floor_m3, g_ind_m3 : numpy.ndarray
        ``(interval, node)`` arrays in m3.
    tolerance_m3 : numpy.ndarray
        ``(interval, node)`` ``max(floor_m3, k x G_ind)``.
    floor_m3, k : float
        The tolerance values the grade used.
    n_over : int
        Node-interval pairs whose absolute R_node exceeds the tolerance.
    worst_node, worst_interval : str, int
        The deciding pair.
    worst_r_node_m3, worst_ratio : float
        Signed R_node of the deciding pair and its absolute value over its tolerance.
    verdict : str
        ``VERIFIED`` when no pair exceeds its tolerance, else ``NOT VERIFIED``.
    """

    node_ids: tuple[str, ...]
    r_node_m3: np.ndarray
    h_m3: np.ndarray
    d_drop_m3: np.ndarray
    c_floor_m3: np.ndarray
    g_ind_m3: np.ndarray
    tolerance_m3: np.ndarray
    floor_m3: float
    k: float
    n_over: int
    worst_node: str
    worst_interval: int
    worst_r_node_m3: float
    worst_ratio: float
    verdict: str

    @property
    def deciding_quantity(self) -> str:
        """The node and interval whose R_node decided the grade."""
        return f"node {self.worst_node!r} at interval {self.worst_interval}"

    @property
    def worst_tolerance_m3(self) -> float:
        """The tolerance the deciding pair was judged against, in m3."""
        return float(self.tolerance_m3[self.worst_interval, self.node_ids.index(self.worst_node)])


def node_update_grade(ds_node_volume: xr.Dataset, tolerance: NodeTolerance) -> NodeUpdateGrade:
    """Grade the DNV2 node control volume: R_node against max(floor, k x G_ind) (DR-6).

    ``R_node = node_dv_m3 - node_volume_change_m3 - link_storage_m3 - q_lost_m3``, evaluated in that order;
    ``H = R_node - d_drop_m3 + c_floor_m3``; ``G_ind = gind_link_m3 + gind_lateral_m3 + gind_exchange_m3``.
    The tolerance is ``max(floor_m3, k x G_ind)`` for each node and print interval.

    Raises
    ------
    VerificationInputError
        If the tolerance is not a V2 tolerance, a V2 term is absent, the terms disagree in shape, a term is
        not finite, a non-negative term is negative, or the dataset is a DNV1 record (grade that with
        :func:`node_closure` and the e4ee1f5 values).
    """
    if tolerance.record_version != V2_RECORD_VERSION:
        raise VerificationInputError(
            "a DNV2 node update grade needs the V2 node tolerance; the e4ee1f5 values grade DNV1 runs only"
        )
    if tolerance.floor_m3 < 0 or tolerance.k < 0:
        raise VerificationInputError("the node tolerance floor and k must not be negative")
    terms, node_ids = _terms_2d(ds_node_volume, _NODE_UPDATE_TERMS, "the DNV2 node volume record")
    for name in ("q_lost_m3", "d_drop_m3", "c_floor_m3", "gind_link_m3", "gind_lateral_m3", "gind_exchange_m3"):
        if np.any(terms[name] < 0):
            raise VerificationInputError(f"the DNV2 node volume record term {name!r} carries a negative volume")
    r_node = terms["node_dv_m3"] - terms["node_volume_change_m3"] - terms["link_storage_m3"] - terms["q_lost_m3"]
    h = r_node - terms["d_drop_m3"] + terms["c_floor_m3"]
    g_ind = terms["gind_link_m3"] + terms["gind_lateral_m3"] + terms["gind_exchange_m3"]
    tolerance_m3 = np.maximum(tolerance.floor_m3, tolerance.k * g_ind)
    magnitude = np.abs(r_node)
    over = magnitude > tolerance_m3
    ratio = _ratio(magnitude, tolerance_m3)
    worst_interval, worst_index = divmod(int(np.argmax(ratio)), r_node.shape[1])
    return NodeUpdateGrade(
        node_ids=node_ids,
        r_node_m3=r_node,
        h_m3=h,
        d_drop_m3=terms["d_drop_m3"],
        c_floor_m3=terms["c_floor_m3"],
        g_ind_m3=g_ind,
        tolerance_m3=tolerance_m3,
        floor_m3=float(tolerance.floor_m3),
        k=float(tolerance.k),
        n_over=int(over.sum()),
        worst_node=node_ids[worst_index],
        worst_interval=worst_interval,
        worst_r_node_m3=float(r_node[worst_interval, worst_index]),
        worst_ratio=float(ratio[worst_interval, worst_index]),
        verdict=pass_fail(not over.any()),
    )


def node_update_row(grade: NodeUpdateGrade, evidence_path: str) -> ResultRow:
    """Return the M2 node update consistency row of ``grade`` (R_node, DR-6)."""
    return ResultRow(
        measure="M2",
        quantity="node update consistency (R_node = dv - node volume change - link storage - q_lost)",
        verdict=grade.verdict,
        expectation=(
            "R_node = dv - node-volume change - link-attributed storage - q_lost stays within "
            "max(floor, k x G_ind) at every node and print interval"
        ),
        tolerance=f"|R_node| <= max({grade.floor_m3:g} m3, {grade.k:g} x G_ind)",
        measured=f"{grade.worst_r_node_m3:g} m3 R_node at {grade.deciding_quantity}, "
        f"tolerance {grade.worst_tolerance_m3:g} m3",
        evidence_path=evidence_path,
    )


@dataclass(frozen=True)
class StoreLossCreationGrade:
    """M2 zero-target terms: the store drop D and floor creation C against gamma(N - 1) x value (DR-6, C09).

    ``D = d_drop_m3`` and ``C = c_floor_m3`` are sequential binary64 sums of non-negative per-step increments, so
    |computed - exact| <= gamma(N - 1) x value with N = ``steps_normal + steps_surcharged + steps_flooded`` of the
    node-interval. The tolerance is relative to the computed value; a true zero passes exactly and any non-zero
    value with N <= 1 fails because gamma(0) = 0.
    """

    node_ids: tuple[str, ...]
    d_drop_m3: np.ndarray
    c_floor_m3: np.ndarray
    d_tolerance_m3: np.ndarray
    c_tolerance_m3: np.ndarray
    n_steps: np.ndarray
    n_over_d: int
    n_over_c: int
    worst_node: str
    worst_interval: int
    worst_term: str
    worst_value_m3: float
    worst_ratio: float
    verdict: str

    @property
    def deciding_quantity(self) -> str:
        """The node, interval and term that decided the grade."""
        return f"{self.worst_term} at node {self.worst_node!r} at interval {self.worst_interval}"

    @property
    def worst_tolerance_m3(self) -> float:
        """The precision tolerance of the deciding term, in m3."""
        index = self.node_ids.index(self.worst_node)
        if self.worst_term == "d_drop":
            return float(self.d_tolerance_m3[self.worst_interval, index])
        return float(self.c_tolerance_m3[self.worst_interval, index])


def store_loss_creation_grade(ds_node_volume: xr.Dataset) -> StoreLossCreationGrade:
    """Grade D (``d_drop_m3``) and C (``c_floor_m3``) against gamma(N - 1) x value (DR-6, C09).

    Raises
    ------
    VerificationInputError
        If D, C or a step count is absent, the terms disagree in shape, a term is not finite, D or C is
        negative, or a step count is negative.
    """
    terms, node_ids = _terms_2d(ds_node_volume, ("d_drop_m3", "c_floor_m3"), "the DNV2 node volume record")
    missing = [name for name in _NODE_UPDATE_STEP_COUNTS if name not in ds_node_volume.variables]
    if missing:
        raise VerificationInputError(f"the DNV2 node volume record lacks {missing}")
    counts = {}
    for name in _NODE_UPDATE_STEP_COUNTS:
        values = np.asarray(ds_node_volume[name].values)
        if values.shape != terms["d_drop_m3"].shape:
            raise VerificationInputError(f"the step count {name!r} disagrees in shape with the node terms")
        if np.any(values < 0):
            raise VerificationInputError(f"the step count {name!r} is negative")
        counts[name] = values.astype("float64")
    for name in ("d_drop_m3", "c_floor_m3"):
        if np.any(terms[name] < 0):
            raise VerificationInputError(f"the DNV2 node volume record term {name!r} carries a negative volume")
    n_steps = counts["steps_normal"] + counts["steps_surcharged"] + counts["steps_flooded"]
    gamma_values = _gamma_over_steps(n_steps)
    d_tol = gamma_values * terms["d_drop_m3"]
    c_tol = gamma_values * terms["c_floor_m3"]
    over_d = terms["d_drop_m3"] > d_tol
    over_c = terms["c_floor_m3"] > c_tol
    d_ratio = _ratio(terms["d_drop_m3"], d_tol)
    c_ratio = _ratio(terms["c_floor_m3"], c_tol)
    ratio = np.stack([d_ratio, c_ratio], axis=0)
    worst_term_index, worst_interval, worst_index = np.unravel_index(int(np.argmax(ratio)), ratio.shape)
    term_name = "d_drop" if int(worst_term_index) == 0 else "c_floor"
    worst_value = terms["d_drop_m3" if term_name == "d_drop" else "c_floor_m3"][worst_interval, worst_index]
    return StoreLossCreationGrade(
        node_ids=node_ids,
        d_drop_m3=terms["d_drop_m3"],
        c_floor_m3=terms["c_floor_m3"],
        d_tolerance_m3=d_tol,
        c_tolerance_m3=c_tol,
        n_steps=n_steps,
        n_over_d=int(over_d.sum()),
        n_over_c=int(over_c.sum()),
        worst_node=node_ids[worst_index],
        worst_interval=int(worst_interval),
        worst_term=term_name,
        worst_value_m3=float(worst_value),
        worst_ratio=float(ratio[worst_term_index, worst_interval, worst_index]),
        verdict=pass_fail(not (over_d.any() or over_c.any())),
    )


def store_loss_creation_row(grade: StoreLossCreationGrade, evidence_path: str) -> ResultRow:
    """Return the M2 physical store loss or creation row of ``grade`` (D and C, DR-6)."""
    return ResultRow(
        measure="M2",
        quantity="physical store loss or creation (d_drop and c_floor against capture precision)",
        verdict=grade.verdict,
        expectation=(
            "d_drop and c_floor are each within gamma(N - 1) x value at every node and print interval, with "
            "N = steps_normal + steps_surcharged + steps_flooded"
        ),
        tolerance="|D| <= gamma(N - 1) x D and |C| <= gamma(N - 1) x C (analytic binary64 capture precision)",
        measured=f"worst {grade.worst_value_m3:g} m3 {grade.deciding_quantity}, ratio {grade.worst_ratio:g}",
        evidence_path=evidence_path,
    )


def h_diagnostic_row(grade: NodeUpdateGrade, evidence_path: str) -> ResultRow:
    """Return the diagnostic row totalling the node attribution part H = R_node - d_drop + c_floor."""
    return diagnostic_row(
        "M2",
        "node attribution part H = R_node - d_drop + c_floor (total over the run)",
        "reported beside R_node and D, C; never a verdict of its own",
        float(np.sum(grade.h_m3)),
        evidence_path,
    )


def node_volume_rows(ds_node_volume: xr.Dataset, tolerance: NodeTolerance, evidence_path: str) -> list[ResultRow]:
    """Return the node-volume grade rows for either record version.

    A DNV2 record is graded with the supplied V2 tolerance: R_node, the D and C zero-target terms, and the
    diagnostic H row. A DNV1 record is still graded with the e4ee1f5 values (floor 0.18 m3, k 48) through
    :func:`node_closure`, and its D and C terms read NOT CHECKED because DNV1 carries neither.

    Raises
    ------
    VerificationInputError
        If the record is DNV2 and ``tolerance`` is not a V2 tolerance, or a required term is missing.
    """
    if "q_lost_m3" in ds_node_volume.variables:
        grade = node_update_grade(ds_node_volume, tolerance)
        store_grade = store_loss_creation_grade(ds_node_volume)
        return [
            node_update_row(grade, evidence_path),
            store_loss_creation_row(store_grade, evidence_path),
            h_diagnostic_row(grade, evidence_path),
        ]
    dnv1 = legacy_e4ee1f5_tolerance()
    legacy_grade = node_closure(ds_node_volume, abs_floor_m3=dnv1.floor_m3, k=dnv1.k)
    return [
        node_closure_row(legacy_grade, evidence_path),
        not_checked_row(
            "M2",
            "physical store loss or creation (d_drop and c_floor against capture precision)",
            "d_drop and c_floor are each within gamma(N - 1) x value at every node and print interval",
            "not set: a DNV1 record carries neither d_drop nor c_floor",
            "a DNV1 node volume record carries neither d_drop nor c_floor, so the physical store loss or "
            "creation term is NOT CHECKED rather than inferred from another record version",
            evidence_path,
        ),
    ]


def g_within_bound(gap: float | np.ndarray, bound_g: float | np.ndarray) -> bool | np.ndarray:
    """Magnitude gate ``|g| <= bound_g`` of the per-conduit discretization gap (DR-6, F1-15).

    A gap of either sign larger than its bound is a real gap: the end's ``e_end`` grade is UNDECIDED. Raises
    :class:`VerificationInputError` for a negative, non-finite or non-broadcastable bound or a non-finite gap.
    """
    gap_values = np.asarray(gap, dtype="float64")
    bound_values = np.asarray(bound_g, dtype="float64")
    if not np.all(np.isfinite(gap_values)):
        raise VerificationInputError("the discretization gap g is not finite")
    if np.any(bound_values < 0) or not np.all(np.isfinite(bound_values)):
        raise VerificationInputError("the discretization bound_g must be finite and non-negative")
    valid = np.abs(gap_values) <= bound_values
    if valid.ndim == 0:
        return bool(valid)
    return valid


def gap_verdict(gap: float | np.ndarray, bound_g: float | np.ndarray) -> str | np.ndarray:
    """Return ``VALID`` when ``|g| <= bound_g`` and ``UNDECIDED`` otherwise, elementwise for arrays."""
    valid = g_within_bound(gap, bound_g)
    if isinstance(valid, bool):
        return _VALID if valid else _UNDECIDED
    return np.where(valid, _VALID, _UNDECIDED)


@dataclass(frozen=True)
class ConduitAttributionGrade:
    """M2 conduit control volume: per-end attribution e_end, the gap g, and the conduit aggregate E_link (C04, C09).

    ``e_end = attribution - (half_volume_end - half_volume_start)`` for each end;
    ``g = ((h1_end - h1_start) + (h2_end - h2_start)) - (v_end - v_start)`` in that order;
    ``bound_g = gamma(9) * (|h1_start| + |h1_end| + |h2_start| + |h2_end| + |v_start| + |v_end|)``;
    ``E_link = (v_end - v_start) - attribution_end1 - attribution_end2`` (reported, not graded).
    ``e_end`` is graded ``|e_end| <= max(floor_link, k_link x abs_q_dt)`` only where ``gap_valid`` holds; where
    the gate fails the end is UNDECIDED and counts as NOT CHECKED.
    """

    link_ids: tuple[str, ...]
    e_end1_m3: np.ndarray
    e_end2_m3: np.ndarray
    gap_m3: np.ndarray
    bound_g_m3: np.ndarray
    gap_valid: np.ndarray
    tolerance_m3: np.ndarray
    e_link_m3: np.ndarray
    dvol_link_m3: np.ndarray
    floor_link_m3: float
    k_link: float
    n_ends: int
    n_undecided_ends: int
    n_over: int
    worst_link: str
    worst_interval: int
    worst_end: int
    worst_e_end_m3: float
    worst_tolerance_m3: float
    worst_ratio: float
    verdict: str

    @property
    def deciding_quantity(self) -> str:
        """The conduit, end and interval that decided the grade."""
        return f"conduit {self.worst_link!r} end {self.worst_end} at interval {self.worst_interval}"


def conduit_attribution_grade(ds_conduit_attribution: xr.Dataset, tolerance: NodeTolerance) -> ConduitAttributionGrade:
    """Grade the conduit control volume from :func:`~hhemt.coupling_diagnostics.read_swmm_conduit_attribution`.

    Raises
    ------
    VerificationInputError
        If the tolerance is not a V2 tolerance or sets no link values, a DCA1 column or ``n_steps`` is absent,
        the columns disagree in shape, a value is not finite, ``abs_q_dt`` or ``n_steps`` is negative, or the
        dataset holds no interval.
    """
    if tolerance.record_version != V2_RECORD_VERSION:
        raise VerificationInputError("a conduit attribution grade needs the V2 node tolerance")
    if tolerance.floor_link_m3 is None or tolerance.k_link is None:
        raise VerificationInputError("the V2 node tolerance sets no floor_link_m3 and k_link")
    if tolerance.floor_link_m3 < 0 or tolerance.k_link < 0:
        raise VerificationInputError("the conduit tolerance floor_link and k_link must not be negative")
    terms, link_ids = _terms_2d(ds_conduit_attribution, _CONDUIT_FIELDS, "the conduit attribution record")
    if np.any(terms["abs_q_dt_m3"] < 0):
        raise VerificationInputError("the conduit attribution record term 'abs_q_dt_m3' is negative")
    if "n_steps" not in ds_conduit_attribution.variables:
        raise VerificationInputError("the conduit attribution record lacks the interval n_steps")
    n_steps = np.asarray(ds_conduit_attribution["n_steps"].values)
    if n_steps.shape != (terms["abs_q_dt_m3"].shape[0],):
        raise VerificationInputError("the conduit attribution n_steps disagrees with the interval count")
    if np.any(n_steps < 0):
        raise VerificationInputError("the conduit attribution record carries a negative n_steps")
    h1_start = terms["half_volume_end1_start_m3"]
    h1_end = terms["half_volume_end1_end_m3"]
    h2_start = terms["half_volume_end2_start_m3"]
    h2_end = terms["half_volume_end2_end_m3"]
    v_start = terms["conduit_volume_start_m3"]
    v_end = terms["conduit_volume_end_m3"]
    attrib1 = terms["attribution_end1_m3"]
    attrib2 = terms["attribution_end2_m3"]
    dvol_link = v_end - v_start
    e_end1 = attrib1 - (h1_end - h1_start)
    e_end2 = attrib2 - (h2_end - h2_start)
    gap = ((h1_end - h1_start) + (h2_end - h2_start)) - (v_end - v_start)
    bound_g = _GAMMA_9 * (
        np.abs(h1_start) + np.abs(h1_end) + np.abs(h2_start) + np.abs(h2_end) + np.abs(v_start) + np.abs(v_end)
    )
    gap_valid = g_within_bound(gap, bound_g)
    tolerance_m3 = np.maximum(tolerance.floor_link_m3, tolerance.k_link * terms["abs_q_dt_m3"])
    over1 = gap_valid & (np.abs(e_end1) > tolerance_m3)
    over2 = gap_valid & (np.abs(e_end2) > tolerance_m3)
    e_link = dvol_link - attrib1 - attrib2
    ratio = np.full((2, *gap.shape), -np.inf)
    ratio[0] = np.where(gap_valid, _ratio(np.abs(e_end1), tolerance_m3), -np.inf)
    ratio[1] = np.where(gap_valid, _ratio(np.abs(e_end2), tolerance_m3), -np.inf)
    if np.any(gap_valid):
        end_index, worst_interval, worst_link_index = np.unravel_index(int(np.argmax(ratio)), ratio.shape)
        worst_ratio = float(ratio[end_index, worst_interval, worst_link_index])
    else:
        end_index, worst_interval, worst_link_index, worst_ratio = 0, 0, 0, math.inf
    worst_end = int(end_index) + 1
    n_undecided_ends = int(2 * np.count_nonzero(~gap_valid))
    n_over = int(over1.sum() + over2.sum())
    if n_over:
        verdict = NOT_VERIFIED
    elif n_undecided_ends:
        verdict = NOT_CHECKED
    else:
        verdict = VERIFIED
    chosen_e_end = e_end1 if worst_end == 1 else e_end2
    return ConduitAttributionGrade(
        link_ids=link_ids,
        e_end1_m3=e_end1,
        e_end2_m3=e_end2,
        gap_m3=gap,
        bound_g_m3=bound_g,
        gap_valid=np.asarray(gap_valid),
        tolerance_m3=tolerance_m3,
        e_link_m3=e_link,
        dvol_link_m3=dvol_link,
        floor_link_m3=float(tolerance.floor_link_m3),
        k_link=float(tolerance.k_link),
        n_ends=int(2 * gap.size),
        n_undecided_ends=n_undecided_ends,
        n_over=n_over,
        worst_link=link_ids[worst_link_index],
        worst_interval=int(worst_interval),
        worst_end=worst_end,
        worst_e_end_m3=float(chosen_e_end[worst_interval, worst_link_index]),
        worst_tolerance_m3=float(tolerance_m3[worst_interval, worst_link_index]),
        worst_ratio=worst_ratio,
        verdict=verdict,
    )


def conduit_attribution_row(grade: ConduitAttributionGrade, evidence_path: str) -> ResultRow:
    """Return the M2 conduit storage attribution row of ``grade``; an UNDECIDED end reads NOT CHECKED."""
    expectation = (
        "e_end = attribution - change in the end's geometric half-volume stays within max(floor_link, "
        "k_link x abs_q_dt) at every conduit end whose discretization gap satisfies |g| <= bound_g"
    )
    tolerance = (
        f"|e_end| <= max({grade.floor_link_m3:g} m3, {grade.k_link:g} x summed |q| dt), "
        "gated by |g| <= gamma(9) x the six snapshot magnitudes"
    )
    if grade.verdict == NOT_CHECKED:
        return not_checked_row(
            "M2",
            "conduit storage attribution (e_end = attribution - change in end half-volume)",
            expectation,
            tolerance,
            f"{grade.n_undecided_ends} of {grade.n_ends} conduit ends sit behind a discretization gap g above "
            "bound_g, so their e_end grade is UNDECIDED and counts NOT CHECKED",
            evidence_path,
        )
    return ResultRow(
        measure="M2",
        quantity="conduit storage attribution (e_end = attribution - change in end half-volume)",
        verdict=grade.verdict,
        expectation=expectation,
        tolerance=tolerance,
        measured=f"{grade.worst_e_end_m3:g} m3 e_end at {grade.deciding_quantity}, "
        f"tolerance {grade.worst_tolerance_m3:g} m3",
        evidence_path=evidence_path,
    )


@dataclass(frozen=True)
class SystemIdentity:
    """M2 system identity: S = sum over nodes of R_node - sum over conduits of E_link (U12, DR-6).

    The two control volumes share their boundaries, so their sum is the routing continuity residual and is
    graded against the system continuity tolerance.
    """

    interval_m3: np.ndarray
    total_m3: float
    tolerance_m3: float
    verdict: str

    @property
    def s_m3(self) -> float:
        """The whole-run S."""
        return self.total_m3


def system_identity(r_node_m3: np.ndarray, e_link_m3: np.ndarray, *, tolerance_m3: float) -> SystemIdentity:
    """Compute S = sum over nodes of R_node - sum over conduits of E_link and grade it against the system tolerance.

    Raises
    ------
    VerificationInputError
        If either array is not a non-empty finite 2-D ``(interval, item)`` array, their interval counts differ,
        or the tolerance is negative or not finite.
    """
    r_node = np.asarray(r_node_m3, dtype="float64")
    e_link = np.asarray(e_link_m3, dtype="float64")
    if r_node.ndim != 2 or e_link.ndim != 2 or r_node.size == 0 or e_link.size == 0:
        raise VerificationInputError("the system identity needs two non-empty (interval, item) arrays")
    if r_node.shape[0] != e_link.shape[0]:
        raise VerificationInputError(f"R_node holds {r_node.shape[0]} intervals but E_link holds {e_link.shape[0]}")
    if not np.all(np.isfinite(r_node)) or not np.all(np.isfinite(e_link)):
        raise VerificationInputError("the system identity inputs are not finite")
    tolerance = float(tolerance_m3)
    if not math.isfinite(tolerance) or tolerance < 0:
        raise VerificationInputError("the system identity tolerance must be finite and non-negative")
    interval_m3 = r_node.sum(axis=1) - e_link.sum(axis=1)
    total_m3 = float(np.sum(r_node) - np.sum(e_link))
    return SystemIdentity(
        interval_m3=interval_m3,
        total_m3=total_m3,
        tolerance_m3=tolerance,
        verdict=pass_fail(abs(total_m3) <= tolerance),
    )


def system_identity_row(identity: SystemIdentity, evidence_path: str) -> ResultRow:
    """Return the M2 system identity row of ``identity`` (S, DR-6)."""
    return ResultRow(
        measure="M2",
        quantity="system identity S = sum over nodes of R_node - sum over conduits of E_link",
        verdict=identity.verdict,
        expectation="the routing continuity residual S is zero within the system continuity tolerance",
        tolerance=f"|S| <= {identity.tolerance_m3:g} m3",
        measured=identity.total_m3,
        evidence_path=evidence_path,
    )


@dataclass(frozen=True)
class P2Verdict:
    """P2's two-channel reducer at one node-interval (iter-06 P2 falsifier).

    Attributes
    ----------
    attribution : {"SUPPORT", "REJECT", "UNDECIDED"}
        Gated by the reference check: UNDECIDED if any attached conduit's discretization gap g exceeds bound_g;
        otherwise SUPPORT when any attached end has |e_end| above its precision, REJECT otherwise.
    booked_loss : {"SUPPORT", "REJECT"}
        Independent of the gate: SUPPORT when Q_lost is above precision, REJECT otherwise.
    total : {"SUPPORT", "REJECT", "UNDECIDED"}
        SUPPORT if either channel supports; REJECT only if both reject; UNDECIDED otherwise.
    n_ends : int
        Number of attached conduit ends examined.
    n_ends_above_precision : int
        Ends whose |e_end| exceeds its precision.
    """

    attribution: str
    booked_loss: str
    total: str
    n_ends: int
    n_ends_above_precision: int


def _float_sequence(values: float | Sequence[float], name: str) -> tuple[float, ...]:
    if isinstance(values, bool):
        raise TypeError(f"{name} must be a number or a sequence of numbers, not a bool")
    items = (values,) if isinstance(values, (int, float)) else tuple(values)
    if not items:
        raise VerificationInputError(f"p2_reducer needs at least one {name}")
    result = []
    for item in items:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise VerificationInputError(f"p2_reducer {name} holds a non-number ({item!r})")
        number = float(item)
        if not math.isfinite(number):
            raise VerificationInputError(f"p2_reducer {name} is not finite ({item!r})")
        result.append(number)
    return tuple(result)


def _broadcast_float(values: float | Sequence[float], length: int, name: str) -> tuple[float, ...]:
    items = _float_sequence(values, name)
    if len(items) == 1 and length > 1:
        return items * length
    if len(items) != length:
        raise VerificationInputError(f"p2_reducer {name} holds {len(items)} values for {length} attached ends")
    return items


def p2_reducer(
    *,
    e_end_m3: float | Sequence[float],
    gap_m3: float | Sequence[float],
    bound_g_m3: float | Sequence[float],
    q_lost_m3: float,
    e_end_tolerance_m3: float | Sequence[float],
    q_lost_tolerance_m3: float,
) -> P2Verdict:
    """Classify one node-interval under P2's two-channel reducer (attribution gated by g, booked loss on Q_lost).

    All eight combinations of the three fields (``|e_end|`` above precision, ``|g|`` above ``bound_g``, Q_lost
    above precision) are classified; the stock-spill fixture (e_end 0, g 0, Q_lost 2) reads booked-loss SUPPORT
    and total SUPPORT. ``e_end_m3``, ``gap_m3`` and the bounds hold one entry per attached conduit end (a scalar
    is broadcast). Raises :class:`VerificationInputError` on empty or mismatched inputs, non-finite values or a
    negative tolerance or bound.
    """
    ends = _float_sequence(e_end_m3, "e_end_m3")
    gaps = _float_sequence(gap_m3, "gap_m3")
    if len(gaps) != len(ends):
        raise VerificationInputError(f"p2_reducer got {len(ends)} attached ends and {len(gaps)} gaps")
    bounds = _broadcast_float(bound_g_m3, len(ends), "bound_g_m3")
    tolerances = _broadcast_float(e_end_tolerance_m3, len(ends), "e_end_tolerance_m3")
    if any(bound < 0 for bound in bounds):
        raise VerificationInputError("p2_reducer bound_g_m3 must not be negative")
    if any(tolerance < 0 for tolerance in tolerances):
        raise VerificationInputError("p2_reducer e_end_tolerance_m3 must not be negative")
    q_lost = _float_sequence(q_lost_m3, "q_lost_m3")
    if len(q_lost) != 1:
        raise VerificationInputError("p2_reducer needs one q_lost_m3 value")
    q_lost_tolerance = _float_sequence(q_lost_tolerance_m3, "q_lost_tolerance_m3")
    if len(q_lost_tolerance) != 1 or q_lost_tolerance[0] < 0:
        raise VerificationInputError("p2_reducer q_lost_tolerance_m3 must be one non-negative number")
    above_precision = [abs(end) > tolerance for end, tolerance in zip(ends, tolerances, strict=True)]
    gate_valid = [g_within_bound(gap, bound) for gap, bound in zip(gaps, bounds, strict=True)]
    if not all(gate_valid):
        attribution = _UNDECIDED
    elif any(above_precision):
        attribution = _SUPPORT
    else:
        attribution = _REJECT
    booked_loss = _SUPPORT if abs(q_lost[0]) > q_lost_tolerance[0] else _REJECT
    if attribution == _SUPPORT or booked_loss == _SUPPORT:
        total = _SUPPORT
    elif attribution == _REJECT and booked_loss == _REJECT:
        total = _REJECT
    else:
        total = _UNDECIDED
    return P2Verdict(
        attribution=attribution,
        booked_loss=booked_loss,
        total=total,
        n_ends=len(ends),
        n_ends_above_precision=sum(1 for flag in above_precision if flag),
    )


def p2_falsified(verdicts: Sequence[P2Verdict]) -> bool:
    """Return True only when every failing node-interval reads total REJECT; UNDECIDED never falsifies."""
    if not verdicts:
        raise VerificationInputError("p2_falsified needs at least one node-interval verdict")
    return all(verdict.total == _REJECT for verdict in verdicts)


# ------------------------------------------------------------------------------------------------
# The node running balance over a whole event, its planted-leak check and the 120 s locator (DR-8 to DR-11)


NODE_BALANCE_FRACTION = 0.01  # a node fails above this share of its throughput ...
NODE_BALANCE_FLOOR_M3 = 1.0  # ... and above this volume
NODE_BALANCE_MIN_THROUGHPUT_M3 = 10.0  # at or below it a node that does not fail is NOT CHECKED
NODE_BALANCE_RECORD_AGREEMENT_M3 = 1e-6  # end charges against link_storage, per record
PLANTED_LEAK_FRACTION = 0.05
PLANTED_LEAK_MIN_SHARE = 0.95

_BALANCE_NODE_TERMS = (
    "node_dv_m3",
    "node_volume_change_m3",
    "q_lost_m3",
    "link_storage_m3",
    "gind_link_m3",
    "gind_lateral_m3",
    "gind_exchange_m3",
)
# The record version a run with swmm_node_volume_exact writes, and its limits in each print interval: the balance
# of a node may miss by this depth times its surface area (or the floor if larger), and no step may carry more
# water than this level.
_EXACT_RECORD_VERSION = "DNV4"
NODE_INTERVAL_DEPTH_M = 0.001
NODE_INTERVAL_FLOOR_M3 = 0.001
NODE_CARRIED_LEVEL_M = 0.01


_BALANCE_PIPE_TERMS = (
    "half_volume_end1_start_m3",
    "half_volume_end1_end_m3",
    "half_volume_end2_start_m3",
    "half_volume_end2_end_m3",
    "attribution_end1_m3",
    "attribution_end2_m3",
)


def _node_and_pipe_terms(
    ds_node_volume: xr.Dataset,
    ds_conduit_attribution: xr.Dataset,
    ends: Mapping[str, Sequence[tuple[str, int]]],
) -> tuple[dict[str, np.ndarray], tuple[str, ...], np.ndarray, np.ndarray, np.ndarray]:
    """Return the node terms, node ids, record end times, and per (record, node) the attached half-pipe change and
    the attached end charges.

    A conduit end of ``ends`` that the attribution record does not list (a DUMMY conduit, which the solver does not
    capture) contributes nothing; the end-charge agreement is what shows whether that was right.
    """
    terms, node_ids = _terms_2d(ds_node_volume, _BALANCE_NODE_TERMS, "the node volume record")
    pipes, link_ids = _terms_2d(ds_conduit_attribution, _BALANCE_PIPE_TERMS, "the conduit attribution record")
    for name in ("q_lost_m3", "gind_link_m3", "gind_lateral_m3", "gind_exchange_m3"):
        if np.any(terms[name] < 0):
            raise VerificationInputError(f"the node volume record term {name!r} carries a negative volume")
    time_s = np.asarray(ds_node_volume["time_s"].values, dtype="float64")
    if not np.array_equal(time_s, np.asarray(ds_conduit_attribution["time_s"].values, dtype="float64")):
        raise VerificationInputError(
            "the node volume record and the conduit attribution record do not cover the same print intervals"
        )
    changes = (
        pipes["half_volume_end1_end_m3"] - pipes["half_volume_end1_start_m3"],
        pipes["half_volume_end2_end_m3"] - pipes["half_volume_end2_start_m3"],
    )
    charges = (pipes["attribution_end1_m3"], pipes["attribution_end2_m3"])
    column = {name: k for k, name in enumerate(link_ids)}
    half = np.zeros_like(terms["node_dv_m3"])
    charge = np.zeros_like(half)
    for j, node in enumerate(node_ids):
        for end in (1, 2):
            attached = [column[c] for c, e in ends.get(node, ()) if e == end and c in column]
            if attached:
                half[:, j] += changes[end - 1][:, attached].sum(axis=1)
                charge[:, j] += charges[end - 1][:, attached].sum(axis=1)
    return terms, node_ids, time_s, half, charge


def _refuse_pipes_whose_charges_miss(ds_conduit_attribution: xr.Dataset) -> None:
    """Refuse a record in which the two end charges of a pipe do not add up to its volume change."""
    names = ("conduit_volume_start_m3", "conduit_volume_end_m3", "attribution_end1_m3", "attribution_end2_m3")
    pipes, link_ids = _terms_2d(ds_conduit_attribution, names, "the conduit attribution record")
    miss = np.abs(
        pipes["attribution_end1_m3"]
        + pipes["attribution_end2_m3"]
        - (pipes["conduit_volume_end_m3"] - pipes["conduit_volume_start_m3"])
    ).max(axis=0)
    bad = [link for link, value in zip(link_ids, miss, strict=True) if value > NODE_BALANCE_RECORD_AGREEMENT_M3]
    if bad:
        raise VerificationInputError(
            f"the two charges of {len(bad)} pipe(s) miss the volume change by more than "
            f"{NODE_BALANCE_RECORD_AGREEMENT_M3:g} m3: {', '.join(bad)}"
        )


@dataclass(frozen=True)
class NodeRunningBalance:
    """The running water balance of every node over one event (DR-8, DR-9).

    ``residual_m3 = node_dv - node_volume_change - q_lost - change of the attached half-pipe volumes`` per print
    interval and node, and ``balance_m3`` is its sum from the start of the event. A node fails when the absolute
    value of the last balance is above both 1 percent of its throughput and 1 m3. Its throughput is half the sum of
    ``gind_link``, ``gind_lateral`` and ``gind_exchange``.

    Attributes
    ----------
    node_ids : tuple of str
    time_s : numpy.ndarray
        End of each print interval.
    residual_m3, balance_m3 : numpy.ndarray
        ``(interval, node)`` arrays; the whole balance series is kept.
    throughput_m3, limit_m3 : numpy.ndarray
        Per node; ``limit_m3 = max(1 m3, 1 percent of throughput)``.
    record_disagreement_m3 : numpy.ndarray
        Per node, the largest ``|attached end charges - link_storage_m3|`` of any record. Above 1e-6 m3 the node is
        NOT CHECKED whatever its balance.
    verdicts : tuple of str
        Per node: ``VERIFIED``, ``NOT VERIFIED`` (fails) or ``NOT CHECKED``.
    """

    node_ids: tuple[str, ...]
    time_s: np.ndarray
    residual_m3: np.ndarray
    balance_m3: np.ndarray
    throughput_m3: np.ndarray
    limit_m3: np.ndarray
    record_disagreement_m3: np.ndarray
    verdicts: tuple[str, ...]

    def _nodes_with(self, verdict: str) -> tuple[str, ...]:
        return tuple(node for node, found in zip(self.node_ids, self.verdicts, strict=True) if found == verdict)

    @property
    def failing_nodes(self) -> tuple[str, ...]:
        return self._nodes_with(NOT_VERIFIED)

    @property
    def passing_nodes(self) -> tuple[str, ...]:
        return self._nodes_with(VERIFIED)

    @property
    def unchecked_nodes(self) -> tuple[str, ...]:
        """Every NOT CHECKED node: the disagreeing ones and those with too little water to grade."""
        return self._nodes_with(NOT_CHECKED)

    @property
    def disagreeing_nodes(self) -> tuple[str, ...]:
        """Nodes whose two pipe records disagree; they are NOT CHECKED."""
        return tuple(
            node
            for node, gap in zip(self.node_ids, self.record_disagreement_m3, strict=True)
            if gap > NODE_BALANCE_RECORD_AGREEMENT_M3
        )


def node_running_balance(
    ds_node_volume: xr.Dataset,
    ds_conduit_attribution: xr.Dataset,
    ends: Mapping[str, Sequence[tuple[str, int]]],
) -> NodeRunningBalance:
    """Compute the running balance of one event from a DNV2, DNV3 or DNV4 record and its DCA1 record (DR-8, DR-9).

    A DNV4 record is a run with ``swmm_node_volume_exact``: the node's store is its own volume (the shaft included)
    plus the pipe water charged to it, ``link_storage_m3``, in place of the half-pipe volumes. The carried water
    is never subtracted.

    Parameters
    ----------
    ds_node_volume : xarray.Dataset
        :func:`~hhemt.coupling_diagnostics.read_swmm_node_volume` output, DNV2, DNV3 or DNV4.
    ds_conduit_attribution : xarray.Dataset
        :func:`~hhemt.coupling_diagnostics.read_swmm_conduit_attribution` output of the same run.
    ends : mapping of node to sequence of (conduit, end)
        :func:`~hhemt.verification.model_ends.conduit_ends` of the model the run solved.

    Raises
    ------
    VerificationInputError
        If a term is absent (a DNV1 record), the terms disagree in shape or are not finite, a booked loss or a gross
        inflow is negative, the two records do not cover the same print intervals, or, for a DNV4 record, the two
        charges of a pipe miss its volume change.
    """
    terms, node_ids, time_s, half, charge = _node_and_pipe_terms(ds_node_volume, ds_conduit_attribution, ends)
    store = half
    if ds_node_volume.attrs.get("record_version") == _EXACT_RECORD_VERSION:
        _refuse_pipes_whose_charges_miss(ds_conduit_attribution)
        store = terms["link_storage_m3"]
    residual = terms["node_dv_m3"] - terms["node_volume_change_m3"] - terms["q_lost_m3"] - store
    balance = np.cumsum(residual, axis=0)
    throughput = 0.5 * (terms["gind_link_m3"] + terms["gind_lateral_m3"] + terms["gind_exchange_m3"]).sum(axis=0)
    limit = np.maximum(NODE_BALANCE_FLOOR_M3, NODE_BALANCE_FRACTION * throughput)
    disagreement = np.abs(charge - terms["link_storage_m3"]).max(axis=0)
    verdicts = []
    for gap, last, lim, through in zip(disagreement, balance[-1], limit, throughput, strict=True):
        if gap > NODE_BALANCE_RECORD_AGREEMENT_M3:
            verdicts.append(NOT_CHECKED)
        elif abs(last) > lim:
            verdicts.append(NOT_VERIFIED)
        elif through <= NODE_BALANCE_MIN_THROUGHPUT_M3:
            verdicts.append(NOT_CHECKED)
        else:
            verdicts.append(VERIFIED)
    return NodeRunningBalance(
        node_ids=node_ids,
        time_s=time_s,
        residual_m3=residual,
        balance_m3=balance,
        throughput_m3=throughput,
        limit_m3=limit,
        record_disagreement_m3=disagreement,
        verdicts=tuple(verdicts),
    )


@dataclass(frozen=True)
class PlantedLeakCoverage:
    """How many planted 5 percent leaks the running balance catches, per event and over all events (DR-10).

    ``planted`` counts the passing nodes of each event (above 10 m3 of throughput and not failing) and ``caught``
    those that fail once 5 percent of their throughput is added to the final balance.
    """

    planted: dict[str, int]
    caught: dict[str, int]

    @property
    def share_by_event(self) -> dict[str, float | None]:
        """Share caught per event; ``None`` for an event with no node to plant a leak in."""
        return {event: self.caught[event] / n if n else None for event, n in self.planted.items()}

    @property
    def share(self) -> float | None:
        """Share caught over all events together; ``None`` when no leak was planted."""
        n = sum(self.planted.values())
        return sum(self.caught.values()) / n if n else None

    @property
    def shown(self) -> bool:
        """True when the check is shown to work: at least 95 percent of the planted leaks are caught."""
        share = self.share
        return share is not None and share >= PLANTED_LEAK_MIN_SHARE


def planted_leak_coverage(balances: Mapping[str, NodeRunningBalance]) -> PlantedLeakCoverage:
    """Plant a leak of 5 percent of the throughput in every passing node of every event and count the catches.

    Raises
    ------
    VerificationInputError
        If no event is given.
    """
    if not balances:
        raise VerificationInputError("the planted-leak coverage needs at least one event")
    planted: dict[str, int] = {}
    caught: dict[str, int] = {}
    for event, balance in balances.items():
        passing = np.asarray([verdict == VERIFIED for verdict in balance.verdicts])
        leaked = balance.balance_m3[-1] + PLANTED_LEAK_FRACTION * balance.throughput_m3
        planted[event] = int(passing.sum())
        caught[event] = int(np.count_nonzero(passing & (np.abs(leaked) > balance.limit_m3)))
    return PlantedLeakCoverage(planted=planted, caught=caught)


def node_running_balance_row(
    balance: NodeRunningBalance, coverage: PlantedLeakCoverage, evidence_path: str
) -> ResultRow:
    """Return the M2 running-balance row of one event, naming the failing nodes.

    The row reads ``NOT VERIFIED`` when any node fails. Otherwise it reads ``NOT CHECKED`` when no node was graded,
    ``UNRESOLVED`` when the planted-leak coverage over all events is below 95 percent (the check is then not shown
    to work), and ``VERIFIED`` when it is not.
    """
    quantity = "SWMM node running balance over the event"
    expectation = "no node ends the event with a running balance above both 1 percent of its throughput and 1 m3"
    tolerance = (
        f"|balance at end| <= max({NODE_BALANCE_FLOOR_M3:g} m3, {NODE_BALANCE_FRACTION:.0%} of throughput); "
        f"planted {PLANTED_LEAK_FRACTION:.0%} leak caught at {PLANTED_LEAK_MIN_SHARE:.0%} or more"
    )
    failing = balance.failing_nodes
    unchecked = balance.unchecked_nodes
    disagreeing = balance.disagreeing_nodes
    if not failing and not balance.passing_nodes:
        return not_checked_row(
            "M2",
            quantity,
            expectation,
            tolerance,
            f"no node could be graded: pipe records disagree at {len(disagreeing)} node(s) "
            f"{list(disagreeing)}, and {len(unchecked) - len(disagreeing)} node(s) are at or below "
            f"{NODE_BALANCE_MIN_THROUGHPUT_M3:g} m3 of throughput",
            evidence_path,
        )
    if failing:
        verdict = NOT_VERIFIED
    elif coverage.shown:
        verdict = VERIFIED
    else:
        verdict = UNRESOLVED
    share = coverage.share
    per_event = ", ".join(
        f"{event} {'none planted' if value is None else format(value, '.1%')}"
        for event, value in coverage.share_by_event.items()
    )
    measured = f"{len(failing)} of {len(balance.node_ids)} nodes fail"
    if failing:
        measured += f": {', '.join(failing)}"
    measured += f"; {len(unchecked)} not checked"
    if disagreeing:
        measured += f" (pipe records disagree at {', '.join(disagreeing)})"
    measured += (
        f"; planted leak caught {'none planted' if share is None else format(share, '.1%')} over all events "
        f"({per_event})"
    )
    if not coverage.shown:
        measured += "; the check is not shown to work, so the nodes that did not fail are UNRESOLVED"
    return ResultRow(
        measure="M2",
        quantity=quantity,
        verdict=verdict,
        expectation=expectation,
        tolerance=tolerance,
        measured=measured,
        evidence_path=evidence_path,
    )


# ------------------------------------------------------------------------------------------------
# The storage of each node in each print interval of a run with swmm_node_volume_exact


@dataclass(frozen=True)
class NodeIntervalStorage:
    """Whether every node stored its net inflow in every print interval of a ``swmm_node_volume_exact`` run.

    ``residual_m3 = node_dv - node_volume_change - q_lost - link_storage`` per ``(interval, node)``: net inflow less
    what is really stored. The carried water is not subtracted, so water stored late or too early fails in its own
    interval also when a later interval makes the total zero. A node-interval is over when ``|residual_m3|`` is above
    ``limit_m3 = max(0.001 m3, 0.001 m x surface area)`` or a step carried more than 0.01 m.

    Attributes
    ----------
    node_ids : tuple of str
    time_s : numpy.ndarray
        End of each print interval.
    residual_m3, carried_level_max_m : numpy.ndarray
        ``(interval, node)``.
    limit_m3 : numpy.ndarray
        Per node.
    over : numpy.ndarray
        ``(interval, node)`` booleans.
    """

    node_ids: tuple[str, ...]
    time_s: np.ndarray
    residual_m3: np.ndarray
    carried_level_max_m: np.ndarray
    limit_m3: np.ndarray
    over: np.ndarray

    @property
    def failing_nodes(self) -> tuple[str, ...]:
        return tuple(node for node, bad in zip(self.node_ids, self.over.any(axis=0), strict=True) if bad)

    @property
    def verdict(self) -> str:
        return pass_fail(not self.over.any())


def node_interval_storage(ds_node_volume: xr.Dataset, surface_area_m2: float | np.ndarray) -> NodeIntervalStorage:
    """Grade each node and print interval of a DNV4 record.

    Parameters
    ----------
    ds_node_volume : xarray.Dataset
        :func:`~hhemt.coupling_diagnostics.read_swmm_node_volume` output, DNV4.
    surface_area_m2 : float or numpy.ndarray
        Surface area of the nodes in m2, one value for all or one per node in the order of the record. The record
        does not hold it.

    Raises
    ------
    VerificationInputError
        If the record is not DNV4, a term is absent or not finite, or an area is not a positive finite number of
        the node count.
    """
    if ds_node_volume.attrs.get("record_version") != _EXACT_RECORD_VERSION:
        raise VerificationInputError(f"the interval storage grade needs a {_EXACT_RECORD_VERSION} node volume record")
    names = ("node_dv_m3", "node_volume_change_m3", "q_lost_m3", "link_storage_m3", "carried_level_max_m")
    terms, node_ids = _terms_2d(ds_node_volume, names, "the node volume record")
    area = np.asarray(surface_area_m2, dtype="float64")
    if area.shape not in ((), (len(node_ids),)) or not np.all(np.isfinite(area)) or np.any(area <= 0):
        raise VerificationInputError(f"the surface area must be a positive number, or one per {len(node_ids)} nodes")
    limit = np.broadcast_to(np.maximum(NODE_INTERVAL_FLOOR_M3, NODE_INTERVAL_DEPTH_M * area), (len(node_ids),))
    residual = terms["node_dv_m3"] - terms["node_volume_change_m3"] - terms["q_lost_m3"] - terms["link_storage_m3"]
    carried = terms["carried_level_max_m"]
    return NodeIntervalStorage(
        node_ids=node_ids,
        time_s=np.asarray(ds_node_volume["time_s"].values, dtype="float64"),
        residual_m3=residual,
        carried_level_max_m=carried,
        limit_m3=limit,
        over=(np.abs(residual) > limit) | (np.abs(carried) > NODE_CARRIED_LEVEL_M),
    )


# ------------------------------------------------------------------------------------------------
# Shaft water as a second count over the step trace (DR-11)


NOT_TRACED = "not traced"
_PONDED_FLAG = 2  # bit 1 of node_flags: isPonded
_NORMAL_BRANCH = 0  # node_branch 0 normal, 1 surcharged, 2 flooded
_SHAFT_WATER_TRACE_FIELDS = (
    "node_branch",
    "node_flags",
    "node_depth_old",
    "node_depth_new",
    "node_surface_area",
    "node_new_surface_area",
)


def shaft_water_by_node(ds_node_trace: xr.Dataset) -> tuple[tuple[str, ...], np.ndarray]:
    """Return the traced node ids and the shaft water each one moved over the event, in m3 (DR-11).

    For each traced node, sum ``(node_surface_area - node_new_surface_area) * (node_depth_new - node_depth_old)``
    over the steps in the normal branch without ponded water, and convert ft3 to m3. The full-pipe branch of
    EXTRAN is left out because no area moves the level there.

    Raises
    ------
    VerificationInputError
        If a required trace variable or the node_id coordinate is absent, a variable has the wrong shape, or a
        used value is not finite.
    """
    missing = [name for name in _SHAFT_WATER_TRACE_FIELDS if name not in ds_node_trace.data_vars]
    if missing:
        raise VerificationInputError(f"the step trace lacks {missing}")
    if "node_id" not in ds_node_trace.coords:
        raise VerificationInputError("the step trace carries no node_id coordinate")
    node_ids = tuple(str(name) for name in np.asarray(ds_node_trace["node_id"].values))
    branch = np.asarray(ds_node_trace["node_branch"].values)
    flags = np.asarray(ds_node_trace["node_flags"].values)
    shape = branch.shape
    if branch.ndim != 2 or shape[1] != len(node_ids):
        raise VerificationInputError(
            f"the step trace variable 'node_branch' has shape {shape}, not (step, {len(node_ids)})"
        )
    for name, values in (("node_branch", branch), ("node_flags", flags)):
        if values.shape != shape:
            raise VerificationInputError(
                f"the step trace variable {name!r} has shape {values.shape}, not (step, {len(node_ids)})"
            )
        if not np.all(np.isfinite(values.astype("float64", copy=False))):
            raise VerificationInputError(f"the step trace variable {name!r} carries a non-finite value")
    terms = {}
    for name in ("node_depth_old", "node_depth_new", "node_surface_area", "node_new_surface_area"):
        values = np.asarray(ds_node_trace[name].values, dtype="float64")
        if values.shape != shape:
            raise VerificationInputError(
                f"the step trace variable {name!r} has shape {values.shape}, not (step, {len(node_ids)})"
            )
        if not np.all(np.isfinite(values)):
            raise VerificationInputError(f"the step trace variable {name!r} carries a non-finite value")
        terms[name] = values
    normal_without_ponded = (branch.astype("int64") == _NORMAL_BRANCH) & ((flags.astype("int64") & _PONDED_FLAG) == 0)
    excess_area = terms["node_surface_area"] - terms["node_new_surface_area"]
    level_change = terms["node_depth_new"] - terms["node_depth_old"]
    per_step = np.where(normal_without_ponded, excess_area * level_change, 0.0)
    return node_ids, per_step.sum(axis=0) * FT3_TO_M3_FACTOR


@dataclass(frozen=True)
class NodeShaftWater:
    """The node running balance with and without the shaft water that the step trace records (DR-11).

    The present balance, its limits and its stored verdicts do not change: they are ``balance``, its
    ``balance_m3`` and its ``verdicts``. The second count subtracts the shaft water from the final running
    balance. A node that the trace does not hold keeps no second count and reads ``not traced``.

    Attributes
    ----------
    balance : NodeRunningBalance
        The present running balance and its limits.
    traced : tuple of bool
        Per node, whether the step trace holds the node.
    shaft_water_m3 : numpy.ndarray
        Per node, the sum of shaft water in m3 over the event; NaN for an untraced node.
    balance_with_shaft_m3 : numpy.ndarray
        Per node, ``balance_without_shaft_m3 - shaft_water_m3``; NaN for an untraced node.
    verdicts_with_shaft_water : tuple of str
        Per node, the verdict under the same limits; ``not traced`` for an untraced node.
    """

    balance: NodeRunningBalance
    traced: tuple[bool, ...]
    shaft_water_m3: np.ndarray
    balance_with_shaft_m3: np.ndarray
    verdicts_with_shaft_water: tuple[str, ...]

    @property
    def node_ids(self) -> tuple[str, ...]:
        return self.balance.node_ids

    @property
    def balance_without_shaft_m3(self) -> np.ndarray:
        return self.balance.balance_m3[-1]

    @property
    def verdicts_without_shaft_water(self) -> tuple[str, ...]:
        return self.balance.verdicts

    @property
    def traced_nodes(self) -> tuple[str, ...]:
        return tuple(node for node, found in zip(self.node_ids, self.traced, strict=True) if found)

    @property
    def untraced_nodes(self) -> tuple[str, ...]:
        return tuple(node for node, found in zip(self.node_ids, self.traced, strict=True) if not found)

    @property
    def failing_nodes_with_shaft_water(self) -> tuple[str, ...]:
        return tuple(
            node
            for node, verdict in zip(self.node_ids, self.verdicts_with_shaft_water, strict=True)
            if verdict == NOT_VERIFIED
        )


def node_shaft_water_balance(
    ds_node_volume: xr.Dataset,
    ds_conduit_attribution: xr.Dataset,
    ends: Mapping[str, Sequence[tuple[str, int]]],
    ds_node_trace: xr.Dataset | None = None,
) -> NodeShaftWater:
    """Return the node running balance with and without the shaft water the step trace records (DR-11).

    Reads the step trace through :func:`shaft_water_by_node` and matches its traced nodes to the nodes of
    :func:`node_running_balance`. With no trace every node is marked ``not traced`` and only the present
    balance is returned. A node without a matching trace entry shows only the present balance and is marked
    ``not traced``.
    A DNV4 record already holds the shaft water in its node volume, so a trace given with one is refused.
    """
    if ds_node_trace is not None and ds_node_volume.attrs.get("record_version") == _EXACT_RECORD_VERSION:
        raise VerificationInputError(
            f"a {_EXACT_RECORD_VERSION} record already holds the shaft water; the trace must not count it again"
        )
    balance = node_running_balance(ds_node_volume, ds_conduit_attribution, ends)
    n_nodes = len(balance.node_ids)
    traced = [False] * n_nodes
    shaft = np.full(n_nodes, np.nan, dtype="float64")
    if ds_node_trace is not None:
        trace_ids, trace_shaft = shaft_water_by_node(ds_node_trace)
        column = {node: k for k, node in enumerate(trace_ids)}
        for j, node in enumerate(balance.node_ids):
            if node in column:
                traced[j] = True
                shaft[j] = float(trace_shaft[column[node]])
    final_without = balance.balance_m3[-1]
    with_shaft = np.full(n_nodes, np.nan, dtype="float64")
    verdicts_with = []
    for j, (_node, is_traced) in enumerate(zip(balance.node_ids, traced, strict=True)):
        if not is_traced:
            verdicts_with.append(NOT_TRACED)
            continue
        with_shaft[j] = final_without[j] - shaft[j]
        if balance.record_disagreement_m3[j] > NODE_BALANCE_RECORD_AGREEMENT_M3:
            verdicts_with.append(NOT_CHECKED)
        elif abs(with_shaft[j]) > balance.limit_m3[j]:
            verdicts_with.append(NOT_VERIFIED)
        elif balance.throughput_m3[j] <= NODE_BALANCE_MIN_THROUGHPUT_M3:
            verdicts_with.append(NOT_CHECKED)
        else:
            verdicts_with.append(VERIFIED)
    return NodeShaftWater(
        balance=balance,
        traced=tuple(traced),
        shaft_water_m3=shaft,
        balance_with_shaft_m3=with_shaft,
        verdicts_with_shaft_water=tuple(verdicts_with),
    )


@dataclass(frozen=True)
class IntervalLocator:
    """Where in time a node's balance moves: the print-interval residual with the pipe storage chosen per record
    (DR-11).

    It carries no verdict. ``residual_m3 = node_dv - node_volume_change - q_lost - storage`` per ``(interval,
    node)``, and ``storage_term`` names what ``storage`` was: ``link_storage`` when every step of the record was
    normal, ``none`` when every step was surcharged, and ``half_pipes`` (the change of the attached half-pipe
    volumes) otherwise.
    """

    node_ids: tuple[str, ...]
    time_s: np.ndarray
    residual_m3: np.ndarray
    storage_term: np.ndarray


def interval_locator(
    ds_node_volume: xr.Dataset,
    ds_conduit_attribution: xr.Dataset,
    ends: Mapping[str, Sequence[tuple[str, int]]],
) -> IntervalLocator:
    """Compute the per-record locator from the same inputs as :func:`node_running_balance`.

    It reads the EXTRAN branch marks of the record (``steps_surcharged``), so it is not to be produced for a run
    with the slot surcharge method, which never marks a step surcharged.

    Raises
    ------
    VerificationInputError
        As :func:`node_running_balance`, or if a step count is absent.
    """
    terms, node_ids, time_s, half, _ = _node_and_pipe_terms(ds_node_volume, ds_conduit_attribution, ends)
    missing = [name for name in _NODE_UPDATE_STEP_COUNTS if name not in ds_node_volume.variables]
    if missing:
        raise VerificationInputError(f"the node volume record lacks {missing}")
    normal, surcharged, flooded = (np.asarray(ds_node_volume[name].values) for name in _NODE_UPDATE_STEP_COUNTS)
    all_normal = (surcharged == 0) & (flooded == 0)
    all_surcharged = (surcharged > 0) & (normal == 0) & (flooded == 0)
    storage = np.where(all_normal, terms["link_storage_m3"], np.where(all_surcharged, 0.0, half))
    storage_term = np.where(all_normal, "link_storage", np.where(all_surcharged, "none", "half_pipes"))
    if ds_node_volume.attrs.get("record_version") == _EXACT_RECORD_VERSION:
        _refuse_pipes_whose_charges_miss(ds_conduit_attribution)
        storage = terms["link_storage_m3"]
        storage_term = np.full(storage.shape, "link_storage")
    return IntervalLocator(
        node_ids=node_ids,
        time_s=time_s,
        residual_m3=terms["node_dv_m3"] - terms["node_volume_change_m3"] - terms["q_lost_m3"] - storage,
        storage_term=storage_term,
    )
