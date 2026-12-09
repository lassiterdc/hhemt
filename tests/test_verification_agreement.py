"""M4 agreement statistics and M5 two-hop outfall transfer on synthetic fields. No solver runs."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest
import xarray as xr

from hhemt.verification.agreement import (
    OutfallTransfer,
    difference_statistics,
    field_agreement,
    node_agreement,
    outfall_transfer,
)
from hhemt.verification.rows import VerificationInputError

REFERENCE = np.array([[0.0, 0.5], [1.0, 0.02]])
OTHER = np.array([[0.3, 0.5], [0.8, 0.0]])


def test_field_agreement_returns_the_stated_difference_statistics_of_other_minus_reference():
    a = field_agreement(REFERENCE, OTHER, wet_threshold_m=0.05)
    # other - reference = [[0.3, 0], [-0.2, -0.02]]
    assert a.depth.n == 4
    assert a.depth.bias == pytest.approx(0.02)
    assert a.depth.mae == pytest.approx(0.13)
    assert a.depth.rmse == pytest.approx(np.sqrt((0.09 + 0.0 + 0.04 + 0.0004) / 4))
    assert a.depth.max_abs == pytest.approx(0.3)
    assert (a.depth.sum_reference, a.depth.sum_other) == (pytest.approx(1.52), pytest.approx(1.6))


def test_field_agreement_extent_counts_cells_above_the_wet_threshold():
    a = field_agreement(REFERENCE, OTHER, wet_threshold_m=0.05)
    # reference wet: 0.5 and 1.0; other wet: 0.3, 0.5 and 0.8; both wet: 0.5 and the 1.0/0.8 cell
    assert (a.wet_reference, a.wet_other, a.both_wet) == (2, 3, 2)
    assert a.csi == pytest.approx(2 / 3)
    dry = field_agreement(np.zeros((2, 2)), np.zeros((2, 2)), wet_threshold_m=0.05)
    assert dry.csi == 1.0 and dry.depth.max_abs == 0.0


def test_non_finite_cells_are_left_out_of_every_count_and_a_bad_pair_is_refused():
    ref = np.array([0.5, np.nan, 1.0])
    oth = np.array([0.5, 9.0, 0.0])
    a = field_agreement(ref, oth, wet_threshold_m=0.1)
    assert a.depth.n == 2 and a.depth.max_abs == 1.0
    assert (a.wet_reference, a.wet_other, a.both_wet) == (2, 1, 1)
    with pytest.raises(VerificationInputError, match="shape"):
        field_agreement(np.zeros((2, 2)), np.zeros(3), wet_threshold_m=0.1)
    with pytest.raises(VerificationInputError, match="finite"):
        difference_statistics([np.nan], [1.0])


def test_node_agreement_compares_node_for_node_and_totals():
    d = node_agreement([0.0, 10.0, 4.0], [1.0, 7.0, 4.0])
    assert d.bias == pytest.approx(-2 / 3)
    assert (d.max_abs, d.sum_reference, d.sum_other) == (3.0, 14.0, 12.0)


def _stage(stage, simtime=(10.0, 20.0, 30.0), dt=(10.0, 10.0, 10.0), node="OF1"):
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


FORCING_T = np.array([0.0, 30.0])
FORCING = np.array([1.0, 2.5])  # WL(t) = 1 + 0.05 t -> 1.25, 1.75, 2.25 at the step midpoints 5, 15, 25
SURFACE_T = np.array([0.0, 10.0, 20.0, 30.0])
SURFACE = np.array([1.0, 1.4, 1.9, 2.6])  # interpolated at 5, 15, 25: 1.2, 1.65, 2.25


def test_outfall_transfer_compares_forcing_with_the_cell_surface_and_the_surface_with_the_stage():
    t = outfall_transfer(
        _stage([1.1, 1.7, 2.3]),
        "OF1",
        forcing_time_s=FORCING_T,
        forcing_level_m=FORCING,
        surface_time_s=SURFACE_T,
        surface_m=SURFACE,
    )
    assert t.n_records == 3 and t.node_id == "OF1"
    # hop 1: surface - forcing = [-0.05, -0.10, 0.0]
    assert t.forcing_to_surface.bias == pytest.approx(-0.05)
    assert t.forcing_to_surface.max_abs == pytest.approx(0.10)
    assert (t.forcing_to_surface.sum_reference, t.forcing_to_surface.sum_other) == (
        pytest.approx(5.25),
        pytest.approx(5.1),
    )
    # hop 2: stage - surface = [-0.10, 0.05, 0.05]
    assert t.surface_to_stage.bias == pytest.approx(0.0, abs=1e-12)
    assert t.surface_to_stage.max_abs == pytest.approx(0.10)
    assert (t.surface_to_stage.sum_reference, t.surface_to_stage.sum_other) == (pytest.approx(5.1), pytest.approx(5.1))


def test_outfall_transfer_never_compares_the_forcing_level_with_the_stage_directly():
    assert {f.name for f in dataclasses.fields(OutfallTransfer)} == {
        "node_id",
        "n_records",
        "forcing_to_surface",
        "surface_to_stage",
    }
    # forcing against stage would be [-0.15, -0.05, 0.05], max 0.15 and bias -0.05; neither hop reports a 0.15 maximum
    t = outfall_transfer(
        _stage([1.1, 1.7, 2.3]),
        "OF1",
        forcing_time_s=FORCING_T,
        forcing_level_m=FORCING,
        surface_time_s=SURFACE_T,
        surface_m=SURFACE,
    )
    assert t.forcing_to_surface.max_abs == pytest.approx(0.10) and t.surface_to_stage.max_abs == pytest.approx(0.10)


def test_outfall_transfer_picks_the_named_node_and_refuses_uncovered_records_and_unknown_nodes():
    kwargs = dict(forcing_time_s=FORCING_T, forcing_level_m=FORCING, surface_time_s=SURFACE_T, surface_m=SURFACE)
    other = outfall_transfer(_stage([1.1, 1.7, 2.3]), "OTHER", **kwargs)
    assert other.surface_to_stage.bias == pytest.approx(100.0)
    with pytest.raises(VerificationInputError, match="not in the stage record"):
        outfall_transfer(_stage([1.1, 1.7, 2.3]), "NOPE", **kwargs)
    late = _stage([1.1, 1.7, 2.3], simtime=(10.0, 20.0, 40.0))
    with pytest.raises(VerificationInputError, match="forcing"):
        outfall_transfer(late, "OF1", **kwargs)
    with pytest.raises(VerificationInputError, match="strictly increasing"):
        outfall_transfer(
            _stage([1.1, 1.7, 2.3]), "OF1", **{**kwargs, "surface_time_s": np.array([0.0, 0.0, 20.0, 30.0])}
        )
