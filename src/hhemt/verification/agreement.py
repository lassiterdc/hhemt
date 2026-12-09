"""M4 and M5: model-to-model agreement and the two-hop outfall transfer (DR-5).

M4 compares one run's fields and node values against another's (the coupled run against the TRITON-only run, and
against the SWMM-only run). M5 follows the water level from the boundary forcing to the SWMM stage in two separate
hops: the forcing level against the surface of the outfall cell TRITON computes, then that surface against the stage
TRITON hands to SWMM. The forcing level is never compared with the SWMM stage directly.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import xarray as xr

from .rows import ResultRow, VerificationInputError, pass_fail

__all__ = [
    "ArrayDifference",
    "FieldAgreement",
    "OutfallTransfer",
    "difference_row",
    "difference_statistics",
    "field_agreement",
    "node_agreement",
    "outfall_levels_at_midpoints",
    "outfall_transfer",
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
