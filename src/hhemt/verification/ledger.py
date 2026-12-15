"""M1, M2 and M3: the TRITON domain ledger, SWMM continuity and exchange conservation (DR-5).

Pure functions over the Datasets and arrays the :mod:`hhemt.coupling_diagnostics` and
:mod:`hhemt.coupling_exchange` readers return.

M1 keeps every term of ``domain_balance.csv`` separate. The terms inside the residual are the runoff,
inflow, external-boundary, clamp, SWMM exchange and driven-outfall backflow volumes and the four edge
fluxes, each signed positive into the domain; the residual is the storage change minus their sum. The
driven-outfall backflow deficit is reported beside the residual and never enters it.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
import xarray as xr

from .rows import ResultRow, VerificationInputError, not_checked_row, pass_fail

__all__ = [
    "DomainLedger",
    "ExchangeConservation",
    "NodeClosureGrade",
    "Path3Volume",
    "SwmmContinuity",
    "continuity_row",
    "domain_ledger",
    "exchange_conservation",
    "exchange_row",
    "ledger_row",
    "m2_rows",
    "node_closure",
    "node_closure_row",
    "node_uncaptured_row",
    "path3_volume",
    "swmm_continuity",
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
    term_names = (*_ALWAYS_PRESENT_TERMS, *(_OUTFALL_TERMS if has_backflow else ()))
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
        expectation="storage change equals the sum of runoff, inflow, extbc, clamp, exchange, backflow and edge terms",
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
