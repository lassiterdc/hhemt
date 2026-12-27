"""M4 and M5: model-to-model agreement and the two-hop outfall transfer (DR-5, DR-7).

M4 compares one run's fields and node values against another's (the coupled run against the TRITON-only run, and
against the SWMM-only run). The coupled-against-TRITON-only surface difference is graded twice and the two grades are
never merged (DR-7): a per-interval water budget showing the difference is accounted for by sewer exchange, outfall
backflow, boundary flow and rain, and a signed, time-ordered local grade showing each large-difference cell had
sign-matched exchange in its contributing area before it diverged. M5 follows the water level from the boundary
forcing to the SWMM stage in two separate hops: the forcing level against the surface of the outfall cell TRITON
computes, then that surface against the stage TRITON hands to SWMM. The forcing level is never compared with the SWMM
stage directly.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import xarray as xr

from .rows import NOT_CHECKED, NOT_VERIFIED, VERIFIED, ResultRow, VerificationInputError, not_checked_row, pass_fail

__all__ = [
    "ArrayDifference",
    "FieldAgreement",
    "LocalGrade",
    "OutfallTransfer",
    "SurfaceBudget",
    "d8_downstream",
    "difference_row",
    "difference_statistics",
    "field_agreement",
    "local_grade",
    "local_row",
    "m4_rows",
    "node_agreement",
    "outfall_levels_at_midpoints",
    "outfall_transfer",
    "surface_budget",
    "surface_budget_row",
    "upstream_event_summary",
]


@dataclass(frozen=True)
class ArrayDifference:
    """Difference statistics of ``other - reference`` over the pairs where both values are finite.

    Attributes
    ----------
    n : int
        Number of compared pairs.
    bias : float
        Mean of ``other - reference``.
    mae, rmse, max_abs : float
        Mean absolute, root-mean-square and largest absolute difference.
    sum_reference, sum_other : float
        Sums of the compared values, so a total (for example a flooded volume) can be compared too.
    """

    n: int
    bias: float
    mae: float
    rmse: float
    max_abs: float
    sum_reference: float
    sum_other: float


def difference_statistics(reference: np.ndarray, other: np.ndarray) -> ArrayDifference:
    """Return the :class:`ArrayDifference` of ``other`` against ``reference``.

    Raises
    ------
    VerificationInputError
        If the shapes differ or no pair of finite values exists.
    """
    ref = np.asarray(reference, dtype="float64")
    oth = np.asarray(other, dtype="float64")
    if ref.shape != oth.shape:
        raise VerificationInputError(f"cannot compare arrays of shape {ref.shape} and {oth.shape}")
    keep = np.isfinite(ref) & np.isfinite(oth)
    if not keep.any():
        raise VerificationInputError("no pair of finite values to compare")
    ref, oth = ref[keep], oth[keep]
    diff = oth - ref
    return ArrayDifference(
        n=int(diff.size),
        bias=float(diff.mean()),
        mae=float(np.abs(diff).mean()),
        rmse=float(np.sqrt(np.mean(diff**2))),
        max_abs=float(np.abs(diff).max()),
        sum_reference=float(ref.sum()),
        sum_other=float(oth.sum()),
    )


@dataclass(frozen=True)
class FieldAgreement:
    """M4 for a depth field: depth difference statistics and the wet-extent agreement.

    ``csi`` is the critical success index ``both_wet / (wet_reference + wet_other - both_wet)``; two fields with no wet
    cell at all agree exactly on extent and report 1.0.
    """

    depth: ArrayDifference
    wet_threshold_m: float
    wet_reference: int
    wet_other: int
    both_wet: int
    csi: float


def field_agreement(reference_depth: np.ndarray, other_depth: np.ndarray, *, wet_threshold_m: float) -> FieldAgreement:
    """Compare two depth fields (m) on the same grid: a cell is wet where its depth exceeds ``wet_threshold_m``.

    Cells that are not finite in either field are left out of every count.
    """
    ref = np.asarray(reference_depth, dtype="float64")
    oth = np.asarray(other_depth, dtype="float64")
    depth = difference_statistics(ref, oth)
    keep = np.isfinite(ref) & np.isfinite(oth)
    wet_ref = (ref > wet_threshold_m) & keep
    wet_oth = (oth > wet_threshold_m) & keep
    both = int((wet_ref & wet_oth).sum())
    union = int((wet_ref | wet_oth).sum())
    return FieldAgreement(
        depth=depth,
        wet_threshold_m=float(wet_threshold_m),
        wet_reference=int(wet_ref.sum()),
        wet_other=int(wet_oth.sum()),
        both_wet=both,
        csi=1.0 if union == 0 else both / union,
    )


def node_agreement(reference_values: np.ndarray, other_values: np.ndarray) -> ArrayDifference:
    """Compare a per-node quantity (flood volume, peak depth, node flooding) between two runs, node for node."""
    return difference_statistics(reference_values, other_values)


@dataclass(frozen=True)
class OutfallTransfer:
    """M5: the two hops of the water level at one driven outfall, evaluated at the midpoint of every SWMM step.

    ``forcing_to_surface`` is the outfall cell's water surface minus the boundary forcing level; ``surface_to_stage`` is
    the stage SWMM was given minus that surface. There is no forcing-against-stage field on purpose.
    """

    node_id: str
    n_records: int
    forcing_to_surface: ArrayDifference
    surface_to_stage: ArrayDifference


def _interp_at(name: str, t: np.ndarray, series_t: np.ndarray, series_v: np.ndarray) -> np.ndarray:
    series_t = np.asarray(series_t, dtype="float64")
    series_v = np.asarray(series_v, dtype="float64")
    if series_t.ndim != 1 or series_t.shape != series_v.shape or series_t.size < 2 or np.any(np.diff(series_t) <= 0):
        raise VerificationInputError(
            f"the {name} series needs two or more strictly increasing times with one value each"
        )
    if t.min() < series_t[0] or t.max() > series_t[-1]:
        raise VerificationInputError(
            f"the {name} series spans {series_t[0]:g} to {series_t[-1]:g} s but the stage records need "
            f"{t.min():g} to {t.max():g} s"
        )
    return np.interp(t, series_t, series_v)


def outfall_levels_at_midpoints(
    ds_stage: xr.Dataset,
    node_id: str,
    *,
    forcing_time_s: np.ndarray,
    forcing_level_m: np.ndarray,
    surface_time_s: np.ndarray,
    surface_m: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the forcing level, the outfall cell's surface and the stage given to SWMM at every SWMM step's midpoint.

    This is the one place the midpoint ``simtime - dt / 2`` and the linear interpolation of the two series are
    defined; :func:`outfall_transfer` and the M5 figure both read it, so their numbers cannot disagree.

    Parameters
    ----------
    ds_stage : xarray.Dataset
        The decoded ``outfall_stage.bin`` on ``(swmm_step, node_id)``; ``simtime`` is each step's end and ``dt`` its
        length.
    node_id : str
        The driven outfall to follow.
    forcing_time_s, forcing_level_m : numpy.ndarray
        The boundary water-level series driving the outfall's cell (s, m).
    surface_time_s, surface_m : numpy.ndarray
        The water-surface elevation (cell elevation plus depth, m) of the outfall cell, at its own sample times.

    Returns
    -------
    tuple of numpy.ndarray
        ``(forcing, surface, stage)``, one value per SWMM step.

    Raises
    ------
    VerificationInputError
        If the node is not in the Dataset, the Dataset holds no record, or a series does not cover the records.
    """
    if node_id not in set(ds_stage["node_id"].values.tolist()):
        raise VerificationInputError(f"outfall {node_id!r} is not in the stage record")
    stage = np.asarray(ds_stage["outfall_stage_m"].sel(node_id=node_id).values, dtype="float64")
    if stage.size == 0:
        raise VerificationInputError("the stage record holds no step")
    mid = (
        np.asarray(ds_stage["simtime"].values, dtype="float64") - np.asarray(ds_stage["dt"].values, dtype="float64") / 2
    )
    forcing = _interp_at("forcing", mid, forcing_time_s, forcing_level_m)
    surface = _interp_at("outfall cell surface", mid, surface_time_s, surface_m)
    return forcing, surface, stage


def outfall_transfer(
    ds_stage: xr.Dataset,
    node_id: str,
    *,
    forcing_time_s: np.ndarray,
    forcing_level_m: np.ndarray,
    surface_time_s: np.ndarray,
    surface_m: np.ndarray,
) -> OutfallTransfer:
    """Compute M5 for one driven outfall from :func:`~hhemt.coupling_diagnostics.read_outfall_stage` output.

    Parameters
    ----------
    ds_stage : xarray.Dataset
        The decoded ``outfall_stage.bin`` on ``(swmm_step, node_id)``; ``simtime`` is each step's end and ``dt`` its
        length.
    node_id : str
        The driven outfall to follow.
    forcing_time_s, forcing_level_m : numpy.ndarray
        The boundary water-level series driving the outfall's cell (s, m).
    surface_time_s, surface_m : numpy.ndarray
        The water-surface elevation (cell elevation plus depth, m) of the outfall cell, at its own sample times.

    Both series are interpolated linearly at each step's midpoint ``simtime - dt / 2``, by
    :func:`outfall_levels_at_midpoints`.

    Raises
    ------
    VerificationInputError
        If the node is not in the Dataset, the Dataset holds no record, or a series does not cover the records.
    """
    forcing, surface, stage = outfall_levels_at_midpoints(
        ds_stage,
        node_id,
        forcing_time_s=forcing_time_s,
        forcing_level_m=forcing_level_m,
        surface_time_s=surface_time_s,
        surface_m=surface_m,
    )
    return OutfallTransfer(
        node_id=str(node_id),
        n_records=int(stage.size),
        forcing_to_surface=difference_statistics(forcing, surface),
        surface_to_stage=difference_statistics(surface, stage),
    )


def difference_row(
    measure: str, quantity: str, difference: ArrayDifference, *, max_abs_tolerance: float, unit: str, evidence_path: str
) -> ResultRow:
    """Return an M4 or M5 row that passes when the largest absolute difference is within ``max_abs_tolerance``."""
    return ResultRow(
        measure=measure,
        quantity=quantity,
        verdict=pass_fail(difference.max_abs <= max_abs_tolerance),
        expectation="the two sides agree",
        tolerance=f"max |difference| <= {max_abs_tolerance:g} {unit}",
        measured=difference.max_abs,
        evidence_path=evidence_path,
    )


# --- M4, the coupled-against-TRITON-only surface difference graded twice (DR-7) ---------------------------------------

# The domain-balance terms (m3 per print interval, positive into the surface domain) that make up the boundary flow and
# the rain, and the sewer-side terms. A TRITON-only balance has no sewer, so its sewer terms default to zero.
_BOUNDARY_TERMS = ("inflow_m3", "extbc_m3", "edge_west_m3", "edge_east_m3", "edge_south_m3", "edge_north_m3")
_RAIN_TERMS = ("runoff_m3",)
_STORAGE = "d_storage_m3"
_SEWER_TERMS = ("swmm_exchange_m3", "outfall_backflow_m3", "swmm_spill_return_m3")
_CLAMP = "clamp_m3"


@dataclass(frozen=True)
class SurfaceBudget:
    """M4 budget grade: per print interval, the coupled-minus-TRITON-only surface volume change against its terms.

    Attributes
    ----------
    surface_difference_m3 : numpy.ndarray
        Per interval, the coupled storage change minus the TRITON-only storage change.
    terms_m3 : dict of str to numpy.ndarray
        Per interval, the coupled-minus-TRITON-only difference of each accounted term: ``swmm_exchange``,
        ``outfall_backflow``, ``swmm_spill_return`` (the volume the flood head limit returned to the surface),
        ``boundary`` (inflow, external boundary and the four edges), ``rain`` (runoff) and ``clamp``. The clamp is
        carried as a term of its own so a volume the solver added by clamping cannot hide inside the residual,
        exactly as in the M1 ledger.
    interval_residual_m3 : numpy.ndarray
        ``surface_difference - sum(terms)`` per interval.
    interval_tolerance_m3 : numpy.ndarray
        ``abs_tol + rel_tol * scale`` per interval, where scale is the sum of the absolute terms and the absolute
        surface difference, the M1 ledger's tolerance form.
    verdict : str
        ``VERIFIED`` when every interval's residual is within its tolerance.
    """

    surface_difference_m3: np.ndarray
    terms_m3: dict[str, np.ndarray]
    interval_residual_m3: np.ndarray
    interval_tolerance_m3: np.ndarray
    abs_tol_m3: float
    rel_tol: float
    verdict: str

    @property
    def max_abs_interval_residual_m3(self) -> float:
        """Largest absolute per-interval residual."""
        return float(np.max(np.abs(self.interval_residual_m3)))


def _balance_series(ds: xr.Dataset, name: str, n: int, *, required: bool, label: str) -> np.ndarray:
    if name not in ds.data_vars:
        if required:
            raise VerificationInputError(f"the {label} domain balance lacks the column {name!r}")
        return np.zeros(n, dtype="float64")
    values = np.asarray(ds[name].values, dtype="float64")
    if values.shape != (n,) or not np.all(np.isfinite(values)):
        raise VerificationInputError(
            f"the {label} domain balance column {name!r} is not a finite series of {n} intervals"
        )
    return values


def surface_budget(
    ds_coupled: xr.Dataset, ds_triton_only: xr.Dataset, *, abs_tol_m3: float, rel_tol: float
) -> SurfaceBudget:
    """Grade whether sewer exchange, outfall backflow, spill return, boundary flow and rain account for the
    surface difference.

    Both Datasets are :func:`~hhemt.coupling_diagnostics.read_domain_balance` output of runs with the same print
    intervals. Each interval's coupled-minus-TRITON-only storage change must equal the coupled-minus-TRITON-only
    differences of the exchange, backflow, spill-return, boundary, rain and clamp terms, within the M1 ledger
    tolerance form.

    Raises
    ------
    VerificationInputError
        If a tolerance is negative, the two runs hold different numbers of intervals or none, a needed column is
        missing or not finite, the interval end times differ, or the TRITON-only balance carries sewer exchange.
    """
    if abs_tol_m3 < 0 or rel_tol < 0:
        raise VerificationInputError("budget tolerances must not be negative")
    if _STORAGE not in ds_coupled.data_vars or _STORAGE not in ds_triton_only.data_vars:
        raise VerificationInputError(f"both domain balances need the column {_STORAGE!r}")
    n = int(np.asarray(ds_coupled[_STORAGE].values).size)
    if n == 0 or int(np.asarray(ds_triton_only[_STORAGE].values).size) != n:
        raise VerificationInputError("the two domain balances must hold the same, non-zero number of print intervals")
    if "t_end" in ds_coupled.data_vars and "t_end" in ds_triton_only.data_vars:
        if not np.array_equal(np.asarray(ds_coupled["t_end"].values), np.asarray(ds_triton_only["t_end"].values)):
            raise VerificationInputError("the two domain balances end their print intervals at different times")

    def series(ds: xr.Dataset, names: tuple[str, ...], label: str, *, required: bool) -> np.ndarray:
        return sum((_balance_series(ds, name, n, required=required, label=label) for name in names), np.zeros(n))

    tri_sewer = series(ds_triton_only, _SEWER_TERMS, "TRITON-only", required=False)
    if np.any(tri_sewer != 0.0):
        raise VerificationInputError(
            "a TRITON-only domain balance carries sewer exchange, outfall backflow or spill return"
        )
    difference = _balance_series(ds_coupled, _STORAGE, n, required=True, label="coupled") - _balance_series(
        ds_triton_only, _STORAGE, n, required=True, label="TRITON-only"
    )
    groups = {
        "swmm_exchange": ("swmm_exchange_m3",),
        "outfall_backflow": ("outfall_backflow_m3",),
        "swmm_spill_return": ("swmm_spill_return_m3",),
        "boundary": _BOUNDARY_TERMS,
        "rain": _RAIN_TERMS,
        "clamp": (_CLAMP,),
    }
    # The coupled balance must carry every term but the outfall backflow (only a run with a driven outfall has it) and
    # the spill return (only a run with the flood head limit has it); the TRITON-only balance has no sewer, so its
    # sewer terms may be absent and are then zero.
    optional = ("outfall_backflow", "swmm_spill_return")
    terms = {
        key: series(ds_coupled, names, "coupled", required=key not in optional)
        - series(ds_triton_only, names, "TRITON-only", required=key not in ("swmm_exchange", *optional))
        for key, names in groups.items()
    }
    residual = difference - np.sum(list(terms.values()), axis=0)
    scale = np.sum([np.abs(v) for v in terms.values()], axis=0) + np.abs(difference)
    tolerance = abs_tol_m3 + rel_tol * scale
    return SurfaceBudget(
        surface_difference_m3=difference,
        terms_m3=terms,
        interval_residual_m3=residual,
        interval_tolerance_m3=tolerance,
        abs_tol_m3=float(abs_tol_m3),
        rel_tol=float(rel_tol),
        verdict=pass_fail(bool(np.all(np.abs(residual) <= tolerance))),
    )


def surface_budget_row(budget: SurfaceBudget, evidence_path: str) -> ResultRow:
    """Return the M4 budget row; the tolerance is stated in the row before its value."""
    return ResultRow(
        measure="M4",
        quantity="coupled minus TRITON-only surface volume budget residual",
        verdict=budget.verdict,
        expectation=(
            "per print interval the surface volume difference equals the sewer exchange, outfall backflow, spill "
            "return, boundary flow, rain and clamp differences"
        ),
        tolerance=f"|interval residual| <= {budget.abs_tol_m3:g} m3 + {budget.rel_tol:g} * interval term scale",
        measured=budget.max_abs_interval_residual_m3,
        evidence_path=evidence_path,
    )


def d8_downstream(dem: np.ndarray, *, nodata: float = -9999.0) -> np.ndarray:
    """Return the flat downstream cell index of every cell of ``dem`` from D8 flow directions.

    The directions come from pyflwdir (Deltares), whose ``from_dem`` fills depressions before routing. A cell that
    drains nowhere (a pit, an outlet, or a cell outside the valid area) holds its own index. This is the only place
    pyflwdir is imported.

    Raises
    ------
    VerificationInputError
        If ``dem`` is not two-dimensional.
    """
    import pyflwdir

    dem = np.asarray(dem, dtype="float32")
    if dem.ndim != 2:
        raise VerificationInputError(f"a DEM must be two-dimensional, not shape {dem.shape}")
    flw = pyflwdir.from_dem(np.where(np.isfinite(dem), dem, nodata), nodata=nodata)
    return _normalise_downstream(np.asarray(flw.idxs_ds), dem.size)


def _normalise_downstream(idxs_ds: np.ndarray, size: int) -> np.ndarray:
    ds = np.asarray(idxs_ds).astype("int64").ravel()
    if ds.size != size:
        raise VerificationInputError(f"the downstream index has {ds.size} entries for {size} cells")
    own = np.arange(size, dtype="int64")
    bad = (ds < 0) | (ds >= size)
    return np.where(bad, own, ds)


def upstream_event_summary(downstream: np.ndarray, event_time_s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return, per cell, the earliest recorded event time and the count of unrecorded cells in its contributing area.

    The contributing area of a cell is the cell and every cell whose flow path reaches it. ``event_time_s`` holds the
    time of the first event at each cell, ``inf`` where the event was recorded and never happened there, and ``NaN``
    where it was not recorded; an unrecorded cell is never counted as a time.

    Parameters
    ----------
    downstream : numpy.ndarray
        Flat downstream cell index of every cell; a cell that drains nowhere holds its own index.
    event_time_s : numpy.ndarray
        First event time per cell, flat and as long as ``downstream``.

    Returns
    -------
    earliest_s, n_unrecorded : numpy.ndarray
        ``earliest_s`` is ``inf`` where no recorded cell of the area had an event.

    Raises
    ------
    VerificationInputError
        If the lengths differ or the downstream index contains a cycle.
    """
    ds = np.asarray(downstream, dtype="int64").ravel()
    t = np.asarray(event_time_s, dtype="float64").ravel()
    if ds.shape != t.shape:
        raise VerificationInputError(f"downstream has {ds.size} cells but the event times have {t.size}")
    n = ds.size
    if n and (ds.min() < 0 or ds.max() >= n):
        raise VerificationInputError("the downstream index points outside the grid")
    earliest = np.where(np.isnan(t), np.inf, t)
    unrecorded = np.isnan(t).astype("int64")
    drains = ds != np.arange(n)
    indegree = np.bincount(ds[drains], minlength=n).astype("int64")
    frontier = np.flatnonzero(drains & (indegree == 0))
    # Cells that never drain and receive nothing are finished; the rest are settled upstream first, one flow level
    # at a time, so a cell is passed on only once every cell above it has been added in.
    remaining = int(drains.sum())
    while frontier.size:
        remaining -= frontier.size
        target = ds[frontier]
        np.minimum.at(earliest, target, earliest[frontier])
        np.add.at(unrecorded, target, unrecorded[frontier])
        np.subtract.at(indegree, target, 1)
        candidates = np.unique(target)
        ready = candidates[indegree[candidates] == 0]
        frontier = ready[drains[ready]]
    if remaining:
        raise VerificationInputError("the downstream index contains a flow cycle, so it is not a D8 network")
    return earliest, unrecorded


@dataclass(frozen=True)
class LocalGrade:
    """M4 local grade: each large-difference cell against the exchange upstream of it, in time order.

    Attributes
    ----------
    cell_index : numpy.ndarray
        Flat indices of the graded cells, the ones with the largest absolute depth difference, largest first.
    cell_verdict : numpy.ndarray
        Per graded cell, ``VERIFIED``, ``NOT VERIFIED`` or ``NOT CHECKED``.
    n_passed, n_failed, n_not_checked : int
    top_fraction : float
        The share of finite cells graded.
    verdict : str
        ``NOT VERIFIED`` when any graded cell failed, else ``NOT CHECKED`` when any could not be checked, else
        ``VERIFIED``. A failing cell is a fact and is never offset by passing ones.
    reason : str or None
        Why the grade is ``NOT CHECKED``; ``None`` otherwise.
    """

    cell_index: np.ndarray
    cell_verdict: np.ndarray
    n_passed: int
    n_failed: int
    n_not_checked: int
    top_fraction: float
    verdict: str
    reason: str | None


def local_grade(
    depth_difference_m: np.ndarray,
    divergence_time_s: np.ndarray,
    flooding_time_s: np.ndarray,
    intake_time_s: np.ndarray,
    downstream: np.ndarray,
    *,
    top_fraction: float = 0.01,
) -> LocalGrade:
    """Grade the cells of largest max-depth difference against sign-matched exchange upstream, before they diverged.

    A deeper cell (coupled deeper than TRITON-only) passes only if sewer-to-surface flooding or outfall backflow
    happened in its contributing area strictly before its divergence time; a shallower cell passes only if
    surface-to-sewer intake did. A cell whose divergence time is not recorded, or whose area holds a cell with
    unrecorded exchange and no qualifying recorded event, is ``NOT CHECKED``: the missing record could have been the
    cause, so the cell neither passes nor fails.

    Parameters
    ----------
    depth_difference_m : numpy.ndarray
        Coupled minus TRITON-only max depth per cell, 2-D; non-finite cells are left out.
    divergence_time_s : numpy.ndarray
        Same shape; the time the cell's depth difference first exceeded the divergence threshold, ``NaN`` where the
        per-interval depth was not recorded.
    flooding_time_s, intake_time_s : numpy.ndarray
        Same shape; the first time of sewer-to-surface flooding or outfall backflow, and of surface-to-sewer intake,
        at the cell. ``inf`` means recorded and never; ``NaN`` means the signed exchange was not recorded.
    downstream : numpy.ndarray
        Flat D8 downstream index of every cell, as :func:`d8_downstream` returns.
    top_fraction : float
        Share of the finite, non-zero-difference cells to grade; at least one cell is always graded.

    Raises
    ------
    VerificationInputError
        If the shapes differ, ``top_fraction`` is outside ``(0, 1]``, or no cell has a non-zero finite difference.
    """
    if not 0.0 < top_fraction <= 1.0:
        raise VerificationInputError(f"top_fraction must be in (0, 1], not {top_fraction}")
    diff = np.asarray(depth_difference_m, dtype="float64")
    arrays = {
        name: np.asarray(a, dtype="float64")
        for name, a in (("divergence", divergence_time_s), ("flooding", flooding_time_s), ("intake", intake_time_s))
    }
    for name, a in arrays.items():
        if a.shape != diff.shape:
            raise VerificationInputError(f"the {name} times have shape {a.shape} but the depth difference {diff.shape}")
    flat_diff = diff.ravel()
    candidates = np.flatnonzero(np.isfinite(flat_diff) & (flat_diff != 0.0))
    if candidates.size == 0:
        raise VerificationInputError("no cell has a finite, non-zero depth difference to grade")
    n_finite = int(np.isfinite(flat_diff).sum())
    n_graded = min(candidates.size, max(1, int(np.ceil(top_fraction * n_finite))))
    order = candidates[np.argsort(-np.abs(flat_diff[candidates]), kind="stable")]
    graded = order[:n_graded]
    divergence = arrays["divergence"].ravel()
    summary = {
        "flooding": upstream_event_summary(downstream, arrays["flooding"].ravel()),
        "intake": upstream_event_summary(downstream, arrays["intake"].ravel()),
    }
    verdicts = np.empty(graded.size, dtype=object)
    for k, cell in enumerate(graded):
        t_div = divergence[cell]
        if np.isnan(t_div):
            verdicts[k] = NOT_CHECKED
            continue
        earliest, unrecorded = summary["flooding" if flat_diff[cell] > 0 else "intake"]
        if earliest[cell] < t_div:
            verdicts[k] = VERIFIED
        elif unrecorded[cell] > 0:
            verdicts[k] = NOT_CHECKED
        else:
            verdicts[k] = NOT_VERIFIED
    n_passed = int(np.sum(verdicts == VERIFIED))
    n_failed = int(np.sum(verdicts == NOT_VERIFIED))
    n_not_checked = int(np.sum(verdicts == NOT_CHECKED))
    reason = None
    if n_failed:
        verdict = NOT_VERIFIED
    elif n_not_checked:
        verdict = NOT_CHECKED
        reason = (
            f"{n_not_checked} of {graded.size} graded cells have no recorded divergence time or no recorded signed "
            "exchange in their contributing area"
        )
    else:
        verdict = VERIFIED
    return LocalGrade(
        cell_index=graded,
        cell_verdict=verdicts,
        n_passed=n_passed,
        n_failed=n_failed,
        n_not_checked=n_not_checked,
        top_fraction=float(top_fraction),
        verdict=verdict,
        reason=reason,
    )


_LOCAL_QUANTITY = "coupled minus TRITON-only large-difference cells: sign-matched exchange upstream before divergence"
_LOCAL_EXPECTATION = (
    "each graded cell had sewer flooding or outfall backflow (deeper) or surface-to-sewer intake (shallower) in its "
    "contributing area before its divergence time"
)


def local_row(grade: LocalGrade, evidence_path: str) -> ResultRow:
    """Return the M4 local-grade row; ``measured`` is the number of graded cells that failed."""
    tolerance = f"no failing cell among the {grade.top_fraction:g} largest-difference share of cells"
    if grade.verdict == NOT_CHECKED:
        return not_checked_row(
            "M4", _LOCAL_QUANTITY, _LOCAL_EXPECTATION, tolerance, grade.reason or "no recorded timing", evidence_path
        )
    return ResultRow(
        measure="M4",
        quantity=_LOCAL_QUANTITY,
        verdict=grade.verdict,
        expectation=_LOCAL_EXPECTATION,
        tolerance=tolerance,
        measured=grade.n_failed,
        evidence_path=evidence_path,
    )


def m4_rows(budget: SurfaceBudget, local: LocalGrade, evidence_path: str) -> list[ResultRow]:
    """Return the budget row then the local row, two separate grades that never stand in for one another."""
    return [surface_budget_row(budget, evidence_path), local_row(local, evidence_path)]
