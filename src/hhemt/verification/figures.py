"""Candidate figures of the stand-alone TRITON-SWMM verification campaign (design decision DR-11).

Every function takes the result objects of the sibling measure modules (or the plain arrays those measures were
computed from) and returns a :class:`matplotlib.figure.Figure`. Figures are built on the object-oriented API without
``pyplot``, so no global figure state is created and no backend is imposed; the caller saves or wraps the figure (a
later ``report_renderers`` page can do either). Nothing here reads a file or runs a solver.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd
import xarray as xr
from matplotlib.figure import Figure

from .agreement import outfall_levels_at_midpoints, outfall_transfer
from .ledger import DomainLedger
from .neutrality import NeutralityResult
from .numerics import SENSITIVITY_LABEL, ConvergenceResult, SensitivityResult, StepSeries
from .rows import VerificationInputError

__all__ = [
    "convergence_figure",
    "depth_difference_map",
    "event_table_figure",
    "interval_sensitivity_figure",
    "k_check_figure",
    "ledger_bar_figure",
    "neutrality_figure",
    "outfall_transfer_figure",
    "step_size_figure",
]

_VERDICT_COLOURS = {"VERIFIED": "tab:green", "NOT VERIFIED": "tab:red", "UNRESOLVED": "tab:orange"}


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise VerificationInputError(message)


def _tidy(fig: Figure) -> Figure:
    fig.tight_layout()
    return fig


def ledger_bar_figure(ledgers: Mapping[str, DomainLedger]) -> Figure:
    """M1: per-event bars of every ledger term and the storage change, with the residual beneath.

    Parameters
    ----------
    ledgers : mapping of str to DomainLedger
        The ledger of each event, keyed by event name, in plotting order.

    Returns
    -------
    matplotlib.figure.Figure
        Top panel: one bar per term and the storage change for each event (m3). Bottom panel: the total residual per
        event, with the largest absolute per-interval residual and its tolerance as whiskers, coloured by verdict.
    """
    _require(bool(ledgers), "the ledger figure needs at least one event")
    events = list(ledgers)
    names = list(next(iter(ledgers.values())).terms_m3) + ["storage change"]
    for event, ledger in ledgers.items():
        _require(
            list(ledger.terms_m3) + ["storage change"] == names,
            f"event {event!r} carries a different set of ledger terms from the first event",
        )
    fig = Figure(figsize=(max(6.0, 1.6 * len(events) + 4.0), 7.0))
    top, bottom = fig.subplots(2, 1, height_ratios=[3, 1.4], sharex=True)
    width = 0.8 / len(names)
    x = np.arange(len(events))
    for i, name in enumerate(names):
        values = [
            ledgers[e].storage_change_m3 if name == "storage change" else ledgers[e].terms_m3[name] for e in events
        ]
        top.bar(x + (i - (len(names) - 1) / 2) * width, values, width, label=name)
    top.axhline(0.0, color="k", lw=0.6)
    top.set_ylabel("volume (m$^3$)")
    top.set_title("Domain ledger: every term, separate")
    top.legend(fontsize=7, ncol=2)
    colours = [_VERDICT_COLOURS.get(ledgers[e].verdict, "tab:gray") for e in events]
    bottom.bar(x, [ledgers[e].residual_m3 for e in events], 0.5, color=colours)
    bottom.errorbar(
        x,
        [0.0] * len(events),
        yerr=[ledgers[e].max_abs_interval_residual_m3 for e in events],
        fmt="none",
        ecolor="k",
        capsize=3,
        label="largest per-interval |residual|",
    )
    bottom.plot(x, [float(np.max(ledgers[e].interval_tolerance_m3)) for e in events], "k_", ms=14, label="tolerance")
    bottom.plot(x, [-float(np.max(ledgers[e].interval_tolerance_m3)) for e in events], "k_", ms=14)
    bottom.axhline(0.0, color="k", lw=0.6)
    bottom.set_ylabel("residual (m$^3$)")
    bottom.set_xticks(x, events, rotation=30, ha="right")
    bottom.legend(fontsize=7)
    return _tidy(fig)


def step_size_figure(steps_by_courant: Mapping[float, StepSeries]) -> Figure:
    """M6: the realised TRITON step distribution at each Courant level.

    Each box spans the 5th to 95th percentile with the median as its line, the mean as a marker and the whiskers at
    the shortest and longest step, which is all the :class:`StepSeries` statistics carry.

    Parameters
    ----------
    steps_by_courant : mapping of float to StepSeries
        The step statistics at each Courant number.
    """
    _require(bool(steps_by_courant), "the step-size figure needs at least one Courant level")
    levels = sorted(steps_by_courant, reverse=True)
    stats = []
    for level in levels:
        s = steps_by_courant[level]
        stats.append(
            {
                "label": f"{level:g}",
                "whislo": s.dt_min_s,
                "q1": s.dt_p05_s,
                "med": s.dt_median_s,
                "q3": s.dt_p95_s,
                "whishi": s.dt_max_s,
                "mean": s.dt_mean_s,
                "fliers": [],
            }
        )
    fig = Figure(figsize=(6.0, 4.5))
    ax = fig.subplots()
    ax.bxp(stats, showmeans=True, showfliers=False)
    ax.set_yscale("log")
    ax.set_xlabel("Courant number")
    ax.set_ylabel("TRITON step (s)")
    ax.set_title("Step size per Courant level (box p05 to p95, whiskers min to max)")
    for i, level in enumerate(levels, start=1):
        ax.annotate(f"n={steps_by_courant[level].n_steps}", (i, stats[i - 1]["whishi"]), ha="center", fontsize=7)
    return _tidy(fig)


def convergence_figure(results: Sequence[ConvergenceResult]) -> Figure:
    """M7: ``d1`` and ``d2`` of each quantity, with the ratio ``d1 / d2`` written above the pair.

    Parameters
    ----------
    results : sequence of ConvergenceResult
        One result per quantity.
    """
    _require(bool(results), "the convergence figure needs at least one quantity")
    fig = Figure(figsize=(max(5.0, 1.8 * len(results) + 2.0), 4.5))
    ax = fig.subplots()
    x = np.arange(len(results))
    d1 = np.array([r.d1 for r in results], dtype="float64")
    d2 = np.array([r.d2 for r in results], dtype="float64")
    ax.bar(x - 0.2, d1, 0.4, label="d1 = |x(0.25) - x(0.5)|")
    ax.bar(x + 0.2, d2, 0.4, label="d2 = |x(0.125) - x(0.25)|")
    positive = np.concatenate([d1[d1 > 0], d2[d2 > 0]])
    if positive.size:
        ax.set_yscale("log")
    smallest = float(positive.min()) if positive.size else 1.0
    for i, r in enumerate(results):
        ratio = "no ratio" if math.isnan(r.ratio) else ("d2 = 0" if math.isinf(r.ratio) else f"d1/d2 = {r.ratio:.2f}")
        height = max(r.d1, r.d2)
        ax.annotate(ratio, (i, height if height > 0 else smallest), ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x, [r.quantity for r in results], rotation=20, ha="right")
    ax.set_ylabel("difference between Courant levels")
    ax.set_title("Courant refinement: d1, d2 and d1/d2")
    ax.legend(fontsize=8)
    return _tidy(fig)


def interval_sensitivity_figure(results: Sequence[SensitivityResult]) -> Figure:
    """The exchange-interval panel: each coupling interval's difference from the smallest, as a sensitivity.

    The title carries the word sensitivity and says this is not a convergence sequence, because the interval is an
    exchange frequency and not a refinement level.

    Parameters
    ----------
    results : sequence of SensitivityResult
        One result per quantity.
    """
    _require(bool(results), "the interval panel needs at least one quantity")
    fig = Figure(figsize=(6.5, 4.5))
    ax = fig.subplots()
    for r in results:
        intervals = sorted(r.difference_from_reference)
        ax.plot(intervals, [r.difference_from_reference[k] for k in intervals], "o-", label=r.quantity)
    ax.axhline(0.0, color="k", lw=0.6)
    ax.set_xscale("log")
    ax.set_xlabel("coupling interval (TRITON steps per SWMM step)")
    ax.set_ylabel("difference from the smallest interval")
    ax.set_title(f"Coupling-interval {SENSITIVITY_LABEL} (not a convergence sequence)")
    ax.legend(fontsize=8)
    return _tidy(fig)


def neutrality_figure(results: Sequence[NeutralityResult]) -> Figure:
    """M9: the within-treatment repeat differences against the between-treatment difference, per quantity.

    The treatment effect is readable only where the between bar clears both within bars.

    Parameters
    ----------
    results : sequence of NeutralityResult
    """
    _require(bool(results), "the neutrality figure needs at least one quantity")
    fig = Figure(figsize=(max(5.0, 1.8 * len(results) + 2.0), 4.5))
    ax = fig.subplots()
    x = np.arange(len(results))
    series = (
        ("within (off repeats)", [r.within_off for r in results]),
        ("within (on repeats)", [r.within_on for r in results]),
        ("between (off vs on)", [r.between for r in results]),
    )
    for i, (label, values) in enumerate(series):
        ax.bar(x + (i - 1) * 0.27, values, 0.27, label=label)
    ax.set_yscale("symlog", linthresh=1e-12)
    ax.set_xticks(x, [f"{r.quantity}\n{r.verdict}" for r in results], fontsize=8)
    ax.set_ylabel("largest absolute difference")
    ax.set_title("Neutrality: within-treatment versus between-treatment difference")
    ax.legend(fontsize=8)
    return _tidy(fig)


def outfall_transfer_figure(
    ds_stage: xr.Dataset,
    node_id: str,
    *,
    forcing_time_s: np.ndarray,
    forcing_level_m: np.ndarray,
    surface_time_s: np.ndarray,
    surface_m: np.ndarray,
) -> Figure:
    """M5: the two hops of the water level at one driven outfall, side by side.

    Takes the arguments of :func:`~hhemt.verification.agreement.outfall_transfer`. The printed bias and RMSE are the
    statistics that function returns, and the plotted points are the levels
    :func:`~hhemt.verification.agreement.outfall_levels_at_midpoints` returns, the very levels those statistics come
    from. Hop one plots the outfall cell's water surface against the boundary forcing level, hop two the stage SWMM was
    given against that surface. There is no forcing-against-stage panel on purpose.

    Parameters
    ----------
    ds_stage : xarray.Dataset
        The decoded ``outfall_stage.bin`` on ``(swmm_step, node_id)``.
    node_id : str
        The driven outfall to follow.
    forcing_time_s, forcing_level_m : numpy.ndarray
        The boundary water-level series driving the outfall's cell (s, m).
    surface_time_s, surface_m : numpy.ndarray
        The water-surface elevation of the outfall cell at its own sample times.

    Raises
    ------
    VerificationInputError
        Whatever :func:`~hhemt.verification.agreement.outfall_transfer` refuses; nothing is drawn then.
    """
    series = {
        "forcing_time_s": forcing_time_s,
        "forcing_level_m": forcing_level_m,
        "surface_time_s": surface_time_s,
        "surface_m": surface_m,
    }
    transfer = outfall_transfer(ds_stage, node_id, **series)
    forcing, surface, stage = outfall_levels_at_midpoints(ds_stage, node_id, **series)
    fig = Figure(figsize=(9.0, 4.5))
    ax1, ax2 = fig.subplots(1, 2)
    hops = (
        (ax1, forcing, surface, "boundary forcing level (m)", "outfall-cell water surface (m)"),
        (ax2, surface, stage, "outfall-cell water surface (m)", "stage given to SWMM (m)"),
    )
    stats = (transfer.forcing_to_surface, transfer.surface_to_stage)
    for (ax, x, y, xlabel, ylabel), stat in zip(hops, stats, strict=True):
        ax.scatter(x, y, s=8, alpha=0.6)
        finite = np.concatenate([x[np.isfinite(x)], y[np.isfinite(y)]])
        if finite.size:
            lo, hi = float(finite.min()), float(finite.max())
            ax.plot([lo, hi], [lo, hi], "k--", lw=0.8, label="1:1")
        ax.text(
            0.04,
            0.96,
            f"bias {stat.bias:.3g} m\nRMSE {stat.rmse:.3g} m",
            transform=ax.transAxes,
            va="top",
            fontsize=8,
        )
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.legend(fontsize=8, loc="lower right")
    fig.suptitle(f"Outfall transfer, hop 1 and hop 2 at {transfer.node_id}")
    return _tidy(fig)


def depth_difference_map(
    coupled_depth_m: np.ndarray, triton_only_depth_m: np.ndarray, *, title: str | None = None
) -> Figure:
    """M4: the coupled minus TRITON-only depth difference as a map on a symmetric diverging scale.

    Parameters
    ----------
    coupled_depth_m, triton_only_depth_m : numpy.ndarray
        Two depth rasters of one shape; a cell non-finite in either is left blank.
    title : str, optional
        Overrides the default title.
    """
    coupled = np.asarray(coupled_depth_m, dtype="float64")
    only = np.asarray(triton_only_depth_m, dtype="float64")
    _require(coupled.ndim == 2 and coupled.shape == only.shape, "the two depth rasters must be 2-D and of one shape")
    diff = np.where(np.isfinite(coupled) & np.isfinite(only), coupled - only, np.nan)
    finite = diff[np.isfinite(diff)]
    limit = float(np.max(np.abs(finite))) if finite.size else 0.0
    limit = limit if limit > 0 else 1.0
    fig = Figure(figsize=(6.5, 5.5))
    ax = fig.subplots()
    image = ax.imshow(diff, cmap="RdBu_r", vmin=-limit, vmax=limit, origin="upper", interpolation="nearest")
    fig.colorbar(image, ax=ax, label="coupled - TRITON-only depth (m)")
    ax.set_title(title or "Coupled minus TRITON-only depth")
    ax.set_xlabel("column")
    ax.set_ylabel("row")
    return _tidy(fig)


def event_table_figure(table: pd.DataFrame) -> Figure:
    """M8: each event's value of every M1-M7 scalar against the production distribution.

    One panel per scalar. The grey band is the production p05 to p95, the lighter band min to max and the line the
    median; a scalar without context says so on its panel instead of drawing a band. Points are coloured by verdict,
    and rows that carry no number (``NOT CHECKED``) are listed under the panel.

    Parameters
    ----------
    table : pandas.DataFrame
        The frame :func:`hhemt.verification.rows.event_table` returns.
    """
    from .rows import CONTEXT_COLUMNS, ResultRow

    needed = {"event", *ResultRow.__dataclass_fields__, *CONTEXT_COLUMNS}
    _require(needed <= set(table.columns), f"the event table lacks the column(s) {sorted(needed - set(table.columns))}")
    _require(len(table) > 0, "the event table figure needs at least one row")
    keys = list(dict.fromkeys(zip(table["measure"], table["quantity"], strict=True)))
    fig = Figure(figsize=(8.0, 1.9 * len(keys) + 1.0))
    axes = np.atleast_1d(fig.subplots(len(keys), 1, squeeze=False)[:, 0])
    for ax, (measure, quantity) in zip(axes, keys, strict=True):
        sub = table[(table["measure"] == measure) & (table["quantity"] == quantity)]
        first = sub.iloc[0]
        if bool(first["context_available"]):
            ax.axvspan(
                first["context_min"],
                first["context_max"],
                color="0.92",
                label=f"production min-max (n={int(first['context_n'])})",
            )
            ax.axvspan(first["context_p05"], first["context_p95"], color="0.78", label="production p05-p95")
            ax.axvline(first["context_median"], color="0.3", lw=1, label="production median")
            ax.legend(fontsize=6, loc="upper right", ncol=3)
        else:
            ax.text(
                0.99,
                0.9,
                "no production context",
                transform=ax.transAxes,
                ha="right",
                va="top",
                fontsize=7,
                color="0.4",
            )
        numeric = pd.to_numeric(sub["measured"], errors="coerce")
        skipped = []
        for y, (_, row) in enumerate(sub.iterrows()):
            value = numeric.iloc[y]
            if pd.isna(value):
                skipped.append(f"{row['event']}: {row['verdict']}")
                continue
            ax.plot(value, y, "o", color=_VERDICT_COLOURS.get(row["verdict"], "tab:gray"))
        ax.set_yticks(range(len(sub)), list(sub["event"]), fontsize=7)
        ax.set_title(f"{measure} {quantity}" + (f"  [{'; '.join(skipped)}]" if skipped else ""), fontsize=8)
        ax.invert_yaxis()
    fig.suptitle("Per-event scalars against the production distribution")
    return _tidy(fig)


def k_check_figure(checks: Mapping[str, tuple[np.ndarray, np.ndarray]]) -> Figure:
    """M10: expectation against measurement for each known-answer check, one panel per check.

    Parameters
    ----------
    checks : mapping of str to (expected, observed)
        For each check (for example ``K2 weir flow``), the expectation written beforehand and the measured values,
        equal-length arrays. Points on the dashed 1:1 line agree.
    """
    _require(bool(checks), "the K-check figure needs at least one check")
    fig = Figure(figsize=(4.5 * len(checks), 4.5))
    axes = np.atleast_1d(fig.subplots(1, len(checks), squeeze=False)[0])
    for ax, (name, (expected, observed)) in zip(axes, checks.items(), strict=True):
        e, o = np.asarray(expected, dtype="float64"), np.asarray(observed, dtype="float64")
        _require(
            e.shape == o.shape and e.ndim == 1, f"check {name!r}: expected and observed must be equal-length 1-D arrays"
        )
        ax.scatter(e, o, s=10, alpha=0.7)
        finite = np.concatenate([e[np.isfinite(e)], o[np.isfinite(o)]])
        if finite.size:
            lo, hi = float(finite.min()), float(finite.max())
            ax.plot([lo, hi], [lo, hi], "k--", lw=0.8, label="expectation = measured")
            ax.legend(fontsize=7)
        ax.set_xlabel("expected")
        ax.set_ylabel("measured")
        ax.set_title(name, fontsize=9)
    fig.suptitle("Known-answer checks: expectation versus measured")
    return _tidy(fig)
