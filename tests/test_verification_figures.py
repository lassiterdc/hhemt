"""Every verification figure renders headlessly on synthetic inputs (AC-C3-1). No solver runs."""

from __future__ import annotations

import io

import matplotlib

matplotlib.use("Agg")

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
    NOT_CHECKED,
    VERIFIED,
    ResultRow,
    VerificationInputError,
    event_table,
    not_checked_row,
)

TERMS = ("runoff_m3", "inflow_m3", "extbc_m3", "clamp_m3", "swmm_exchange_m3")


def render(fig: Figure) -> bytes:
    assert isinstance(fig, Figure)
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png")
    data = buffer.getvalue()
    assert data.startswith(b"\x89PNG") and len(data) > 1000
    return data


def ledger(scale: float = 1.0) -> DomainLedger:
    terms = {name: scale * (i + 1) * 100.0 for i, name in enumerate(TERMS)}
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


def test_ledger_bar_figure_renders_one_group_per_event():
    fig = figures.ledger_bar_figure({"ev1": ledger(), "ev2": ledger(2.0)})
    render(fig)
    assert [t.get_text() for t in fig.axes[1].get_xticklabels()] == ["ev1", "ev2"]


def test_ledger_bar_figure_refuses_events_with_different_terms():
    odd = ledger()
    odd = DomainLedger(**{**odd.__dict__, "terms_m3": {"runoff_m3": 1.0}})
    with pytest.raises(VerificationInputError):
        figures.ledger_bar_figure({"a": ledger(), "b": odd})


def step(dt: float) -> StepSeries:
    return StepSeries(
        n_steps=100,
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


def test_step_size_figure_has_one_box_per_courant_level():
    fig = figures.step_size_figure({0.5: step(1.0), 0.25: step(0.5), 0.125: step(0.25)})
    render(fig)
    assert [t.get_text() for t in fig.axes[0].get_xticklabels()] == ["0.5", "0.25", "0.125"]


def test_convergence_figure_renders_finite_infinite_and_undefined_ratios():
    results = [
        ConvergenceResult("volume", 0.4, 0.1, 4.0),
        ConvergenceResult("peak", 0.4, 0.0, float("inf")),
        ConvergenceResult("flat", 0.0, 0.0, float("nan")),
    ]
    render(figures.convergence_figure(results))


def test_convergence_figure_renders_when_nothing_changed_at_all():
    render(figures.convergence_figure([ConvergenceResult("flat", 0.0, 0.0, float("nan"))]))


def test_interval_panel_title_carries_the_word_sensitivity():
    result = coupling_interval_sensitivity(LevelSeries("coupling_interval", "volume", {1: 10.0, 4: 10.5, 16: 11.0}))
    fig = figures.interval_sensitivity_figure([result])
    render(fig)
    assert "sensitivity" in fig.axes[0].get_title()
    assert "not a convergence" in fig.axes[0].get_title()


def test_neutrality_figure_renders_including_exact_zero_differences():
    results = [
        NeutralityResult("max depth", 0.0, 0.0, 0.0, VERIFIED),
        NeutralityResult("volume", 0.01, 0.02, 0.5, "NOT VERIFIED"),
    ]
    render(figures.neutrality_figure(results))


def _stage_dataset(n: int = 40) -> tuple[xr.Dataset, dict[str, np.ndarray]]:
    rng = np.random.default_rng(0)
    simtime = np.arange(1, n + 1) * 10.0
    series_t = np.linspace(0.0, simtime[-1], 17)
    forcing = 1.0 + 0.01 * series_t
    surface = forcing + 0.05 + rng.normal(0, 0.01, series_t.size)
    stage = np.interp(simtime - 5.0, series_t, surface) + rng.normal(0, 0.01, n)
    ds = xr.Dataset(
        {"outfall_stage_m": (("swmm_step", "node_id"), stage[:, None])},
        coords={
            "swmm_step": np.arange(n),
            "node_id": np.array(["OF1"], dtype=object),
            "simtime": ("swmm_step", simtime),
            "dt": ("swmm_step", np.full(n, 10.0)),
        },
    )
    series = {"forcing_time_s": series_t, "forcing_level_m": forcing, "surface_time_s": series_t, "surface_m": surface}
    return ds, series


def test_outfall_transfer_figure_has_two_hops_and_no_forcing_against_stage_panel():
    ds, series = _stage_dataset()
    fig = figures.outfall_transfer_figure(ds, "OF1", **series)
    render(fig)
    assert len(fig.axes) == 2
    assert "OF1" in fig._suptitle.get_text()


def test_outfall_transfer_figure_plotted_points_reproduce_the_measure_statistics():
    ds, series = _stage_dataset()
    fig = figures.outfall_transfer_figure(ds, "OF1", **series)
    measured = outfall_transfer(ds, "OF1", **series)
    for ax, stat in zip(fig.axes, (measured.forcing_to_surface, measured.surface_to_stage), strict=True):
        points = ax.collections[0].get_offsets()
        diff = points[:, 1] - points[:, 0]
        assert len(points) == measured.n_records
        assert diff.mean() == pytest.approx(stat.bias)
        assert np.sqrt((diff**2).mean()) == pytest.approx(stat.rmse)


def test_outfall_transfer_figure_refuses_a_series_that_does_not_cover_the_records():
    ds, series = _stage_dataset()
    short = {
        **series,
        "forcing_time_s": series["forcing_time_s"][:-5],
        "forcing_level_m": series["forcing_level_m"][:-5],
    }
    with pytest.raises(VerificationInputError):
        figures.outfall_transfer_figure(ds, "OF1", **short)


def test_depth_difference_map_is_symmetric_about_zero_and_blanks_non_finite_cells():
    coupled = np.array([[1.0, 2.0], [np.nan, 0.5]])
    only = np.array([[0.5, 2.5], [1.0, 0.5]])
    fig = figures.depth_difference_map(coupled, only)
    render(fig)
    image = fig.axes[0].images[0]
    assert image.get_clim() == (-0.5, 0.5)
    assert np.isnan(np.ma.filled(image.get_array().astype(float), np.nan)[1, 0])


def test_depth_difference_map_renders_identical_fields():
    depth = np.ones((3, 3))
    render(figures.depth_difference_map(depth, depth.copy()))


def _row(measure: str, quantity: str, value: float | None) -> ResultRow:
    if value is None:
        return not_checked_row(measure, quantity, "e", "t", "no capture", "x/y")
    return ResultRow(measure, quantity, VERIFIED, "e", "t", value, "x/y")


def test_event_table_figure_draws_context_band_and_lists_unchecked_rows():
    scalars = [("M1", "residual"), ("M6", "median step")]
    rows = {
        "ev1": [_row("M1", "residual", 0.1), _row("M6", "median step", 0.5)],
        "ev2": [_row("M1", "residual", 0.2), _row("M6", "median step", None)],
    }
    context = {("M1", "residual"): np.linspace(0.0, 1.0, 71)}
    table = event_table(rows, events=["ev1", "ev2"], scalars=scalars, context=context)
    assert (table["verdict"] == NOT_CHECKED).sum() == 1
    fig = figures.event_table_figure(table)
    render(fig)
    assert len(fig.axes) == 2
    assert "n=71" in fig.axes[0].get_legend().get_texts()[0].get_text()
    assert "no production context" in [t.get_text() for t in fig.axes[1].texts]
    assert "NOT CHECKED" in fig.axes[1].get_title()


def test_event_table_figure_refuses_a_frame_that_is_not_the_event_table():
    with pytest.raises(VerificationInputError):
        figures.event_table_figure(pd.DataFrame({"event": ["a"]}))


def test_k_check_figure_has_one_panel_per_check():
    e = np.linspace(0.0, 1.0, 10)
    fig = figures.k_check_figure({"K2 weir": (e, e * 1.001), "K3 stage": (e, e)})
    render(fig)
    assert [ax.get_title() for ax in fig.axes] == ["K2 weir", "K3 stage"]


def test_k_check_figure_refuses_mismatched_arrays():
    with pytest.raises(VerificationInputError):
        figures.k_check_figure({"K2": (np.zeros(3), np.zeros(4))})
