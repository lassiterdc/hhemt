"""Reviewer's checks on the chunk 1b.2 verification figures (AC-C3-1, design decisions DR-6 and DR-11, C6's call).

Each test states what the chunk requires, not what the code currently does. No solver runs.
"""

from __future__ import annotations

import io
import warnings

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from matplotlib.figure import Figure

from hhemt.verification import figures
from hhemt.verification.agreement import outfall_transfer
from hhemt.verification.ledger import DomainLedger
from hhemt.verification.neutrality import NeutralityResult
from hhemt.verification.numerics import (
    ConvergenceResult,
    LevelSeries,
    StepSeries,
    coupling_interval_sensitivity,
)
from hhemt.verification.rows import (
    VERIFIED,
    ResultRow,
    VerificationInputError,
    event_table,
    not_checked_row,
)

TERMS = ("runoff_m3", "inflow_m3", "extbc_m3", "clamp_m3", "swmm_exchange_m3")


def _png(fig: Figure) -> None:
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png")
    assert buffer.getvalue().startswith(b"\x89PNG")


def _ledger() -> DomainLedger:
    terms = {name: (i + 1) * 100.0 for i, name in enumerate(TERMS)}
    return DomainLedger(
        family="coupled",
        terms_m3=terms,
        storage_change_m3=sum(terms.values()) + 0.5,
        residual_m3=0.5,
        interval_residual_m3=np.array([0.1, -0.2, 0.2]),
        interval_tolerance_m3=np.array([1.0, 1.0, 1.0]),
        deficit_m3=None,
        abs_tol_m3=1.0,
        rel_tol=1e-6,
        verdict=VERIFIED,
    )


def _step(dt: float) -> StepSeries:
    return StepSeries(
        n_steps=10,
        dt_min_s=dt / 4,
        dt_p05_s=dt / 2,
        dt_median_s=dt,
        dt_mean_s=dt * 1.1,
        dt_p95_s=dt * 2,
        dt_max_s=dt * 3,
        reason_fraction={},
        limiting_cells=pd.DataFrame(),
        top_cell_share=0.2,
    )


def _stage(stage, simtime=(10.0, 20.0, 30.0), dt=(10.0, 10.0, 10.0), node="OF1") -> xr.Dataset:
    stage = np.asarray(stage, dtype=float)[:, None]
    return xr.Dataset(
        {"outfall_stage_m": (("swmm_step", "node_id"), np.hstack([stage, stage + 100.0]))},
        coords={
            "swmm_step": np.arange(len(simtime)),
            "node_id": np.array([node, "OTHER"], dtype=object),
            "simtime": ("swmm_step", np.array(simtime)),
            "dt": ("swmm_step", np.array(dt)),
        },
    )


# Midpoints 5, 15, 25: forcing 1.25, 1.75, 2.25; surface 1.2, 1.65, 2.25; stage given 1.1, 1.7, 2.3.
M5_KWARGS = dict(
    forcing_time_s=np.array([0.0, 30.0]),
    forcing_level_m=np.array([1.0, 2.5]),
    surface_time_s=np.array([0.0, 10.0, 20.0, 30.0]),
    surface_m=np.array([1.0, 1.4, 1.9, 2.6]),
)


def _non_outfall_figures() -> list:
    sens = coupling_interval_sensitivity(LevelSeries("coupling_interval", "volume", {1: 10.0, 4: 10.5, 16: 11.0}))
    rows = {
        "ev1": [ResultRow("M1", "residual", VERIFIED, "e", "t", 0.1, "x/y")],
        "ev2": [ResultRow("M1", "residual", VERIFIED, "e", "t", 0.2, "x/y")],
    }
    table = event_table(rows, events=["ev1", "ev2"], scalars=[("M1", "residual")], context=None)
    e = np.linspace(0.0, 1.0, 5)
    return [
        lambda: figures.ledger_bar_figure({"a": _ledger(), "b": _ledger()}),
        lambda: figures.step_size_figure({0.5: _step(1.0), 0.25: _step(0.5)}),
        lambda: figures.convergence_figure([ConvergenceResult("q", 1.0, 0.5, 2.0)]),
        lambda: figures.interval_sensitivity_figure([sens]),
        lambda: figures.neutrality_figure([NeutralityResult("q", 0.0, 0.0, 0.5, VERIFIED)]),
        lambda: figures.depth_difference_map(np.ones((3, 3)), np.zeros((3, 3))),
        lambda: figures.event_table_figure(table),
        lambda: figures.k_check_figure({"K2": (e, e)}),
    ]


def test_no_figure_function_leaves_a_pyplot_figure_open():
    before = plt.get_fignums()
    for make in _non_outfall_figures():
        _png(make())
    assert plt.get_fignums() == before


def test_interval_panel_title_is_a_sensitivity_without_repeating_itself_or_reading_as_convergence():
    # DR-6: exchange-frequency sensitivity, never a convergence statement. The title carries the word once, names the
    # coupling interval and does not stutter "exchange" (the current "Exchange-interval exchange-frequency ...").
    # Required text: "Coupling-interval exchange-frequency sensitivity (not a convergence sequence)".
    sens = coupling_interval_sensitivity(LevelSeries("coupling_interval", "volume", {1: 10.0, 4: 10.5, 16: 11.0}))
    title = figures.interval_sensitivity_figure([sens]).axes[0].get_title().lower()
    assert "sensitivity" in title
    assert title.count("exchange") == 1
    assert "coupling" in title
    assert "not a convergence" in title and title.count("convergence") == 1


def test_convergence_figure_keeps_the_label_of_a_flat_quantity_beside_a_changing_one():
    # d1 = d2 = 0 next to positive differences: the axis is logarithmic, so an annotation placed at height zero is
    # off the axis and its "no ratio" text is lost.
    fig = figures.convergence_figure(
        [ConvergenceResult("flat", 0.0, 0.0, float("nan")), ConvergenceResult("moving", 1.0, 0.5, 2.0)]
    )
    _png(fig)
    ax = fig.axes[0]
    texts = {a.get_text(): a.xy for a in ax.texts}
    assert "no ratio" in texts
    if ax.get_yscale() == "log":
        assert all(xy[1] > 0 for xy in texts.values())


def _six_event_table(context):
    events = [f"ev{i}" for i in range(1, 7)]
    scalars = [("M1", "residual"), ("M6", "median step"), ("M7", "d1")]
    rows = {}
    for i, event in enumerate(events):
        m7 = (
            not_checked_row("M7", "d1", "e", "t", "no capture", "x/y")
            if i == 3
            else ResultRow("M7", "d1", VERIFIED, "e", "t", 0.01 * i, "x/y")
        )
        rows[event] = [
            ResultRow("M1", "residual", VERIFIED, "e", "t", 0.1 * i, "x/y"),
            ResultRow("M6", "median step", VERIFIED, "e", "t", 1.0 + i, "x/y"),
            m7,
        ]
    return events, event_table(rows, events=events, scalars=scalars, context=context)


def test_event_table_figure_explains_the_context_band_on_every_panel_that_draws_one():
    # The first scalar has no production context; the other two have 71 events of it.
    rng = np.random.default_rng(1)
    context = {("M6", "median step"): rng.uniform(0.5, 8.0, 71), ("M7", "d1"): rng.uniform(0.0, 0.1, 71)}
    _, table = _six_event_table(context)
    fig = figures.event_table_figure(table)
    _png(fig)
    assert len(fig.axes) == 3
    for ax in fig.axes[1:]:
        legend = ax.get_legend()
        assert legend is not None, f"panel {ax.get_title()!r} draws a production band but explains none"
        text = " ".join(t.get_text() for t in legend.get_texts())
        assert "n=71" in text and "p05" in text and "median" in text
    assert "no production context" in [t.get_text() for t in fig.axes[0].texts]
    assert "NOT CHECKED" in fig.axes[2].get_title()


def test_event_table_figure_without_any_context_renders_without_warnings():
    _, table = _six_event_table(None)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fig = figures.event_table_figure(table)
        _png(fig)
    assert all("no production context" in [t.get_text() for t in ax.texts] for ax in fig.axes)


def test_event_table_figure_puts_each_event_on_its_own_row_in_table_order():
    events, table = _six_event_table(None)
    first = figures.event_table_figure(table).axes[0]
    assert [t.get_text() for t in first.get_yticklabels()] == events
    assert first.yaxis_inverted()


def test_event_table_figure_does_not_plot_a_not_checked_row_as_a_value():
    _, table = _six_event_table(None)
    m7 = figures.event_table_figure(table).axes[2]
    points = [line for line in m7.lines if len(line.get_xdata()) == 1]
    assert len(points) == 5  # six events, one NOT CHECKED


def test_outfall_transfer_figure_takes_the_inputs_of_the_m5_measure():
    # C3 takes C2's outputs. outfall_transfer() interpolates the forcing and the surface to each SWMM step's midpoint
    # internally and returns only statistics, so a plain-array figure makes C6 repeat (and keep in step with) that
    # interpolation and lets the printed bias and RMSE disagree with the plotted points. The figure therefore takes
    # the arguments of outfall_transfer and derives both the points and the printed statistics from them.
    ds = _stage([1.1, 1.7, 2.3])
    fig = figures.outfall_transfer_figure(ds, "OF1", **M5_KWARGS)
    _png(fig)
    assert len(fig.axes) == 2
    assert "OF1" in fig._suptitle.get_text()
    hop1, hop2 = (ax.collections[0].get_offsets() for ax in fig.axes)
    np.testing.assert_allclose(hop1, np.column_stack([[1.25, 1.75, 2.25], [1.2, 1.65, 2.25]]))
    np.testing.assert_allclose(hop2, np.column_stack([[1.2, 1.65, 2.25], [1.1, 1.7, 2.3]]))
    measured = outfall_transfer(ds, "OF1", **M5_KWARGS)
    assert f"bias {measured.forcing_to_surface.bias:.3g} m" in " ".join(t.get_text() for t in fig.axes[0].texts)
    assert f"bias {measured.surface_to_stage.bias:.3g} m" in " ".join(t.get_text() for t in fig.axes[1].texts)


def test_outfall_transfer_figure_follows_the_named_node_refuses_what_the_measure_refuses_and_leaves_no_figure():
    ds = _stage([1.1, 1.7, 2.3])
    other = figures.outfall_transfer_figure(ds, "OTHER", **M5_KWARGS)
    np.testing.assert_allclose(other.axes[1].collections[0].get_offsets()[:, 1], [101.1, 101.7, 102.3])
    with pytest.raises(VerificationInputError):
        figures.outfall_transfer_figure(ds, "NOPE", **M5_KWARGS)
    with pytest.raises(VerificationInputError):
        figures.outfall_transfer_figure(_stage([1.1, 1.7, 2.3], simtime=(10.0, 20.0, 40.0)), "OF1", **M5_KWARGS)
    before = plt.get_fignums()
    _png(figures.outfall_transfer_figure(ds, "OF1", **M5_KWARGS))
    assert plt.get_fignums() == before
