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

from .rows import ResultRow, VerificationInputError, pass_fail

__all__ = [
    "DomainLedger",
    "ExchangeConservation",
    "Path3Volume",
    "SwmmContinuity",
    "continuity_row",
    "domain_ledger",
    "exchange_conservation",
    "exchange_row",
    "ledger_row",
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
    if family not in ("coupled", "triton_only"):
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
    if family == "triton_only" and np.any(columns["swmm_exchange_m3"] != 0.0):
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
        ``VERIFIED`` when every scalar and every checked node is within tolerance.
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


def swmm_continuity(
    continuity_error_percent: Mapping[str, float],
    node_flow_balance_error_percent: pd.Series | None,
    *,
    tolerance_percent: float,
) -> SwmmContinuity:
    """Compute M2 from the report's continuity percentages and the nodes' flow-balance errors in percent.

    ``node_flow_balance_error_percent`` is indexed by node id; a ``NaN`` entry is a node the report gave in litres
    rather than percent and is not checked. Pass ``None`` when the run has no node table.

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
        verdict=pass_fail(scalars_ok and n_over == 0),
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
        quantity="SWMM continuity error (largest scalar and node flow-balance error)",
        verdict=continuity.verdict,
        expectation="every continuity error and every reported node flow-balance error is near zero",
        tolerance=f"|error| <= {continuity.tolerance_percent:g} percent",
        measured=continuity.worst_scalar_percent,
        evidence_path=evidence_path,
    )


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
