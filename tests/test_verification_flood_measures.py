"""The three flood measures of ``hhemt.verification.numerics``, on cases worked by hand."""

from __future__ import annotations

import math

import numpy as np
import pytest
import xarray as xr

from hhemt.verification.numerics import largest_surface_volume, map_change, net_exchange
from hhemt.verification.rows import VerificationInputError


def test_map_change_averages_over_the_cells_wet_in_any_map():
    # Wet above 0.01 m. Cell 0 is wet in all maps, cell 1 dries in the middle run, cell 2 is wet only in the
    # finest, cell 3 is never wet (its depth changes, at or below the wet depth, and is left out).
    c050 = np.array([[1.00, 0.30], [0.00, 0.010]])
    c025 = np.array([[1.10, 0.00], [0.00, 0.000]])
    c0125 = np.array([[1.12, 0.00], [0.06, 0.005]])
    out = map_change(c050, c025, c0125, wet_depth_m=0.01)
    assert out.n_cells == 3
    assert out.d1_m == pytest.approx((0.10 + 0.30 + 0.0) / 3)
    assert out.d2_m == pytest.approx((0.02 + 0.0 + 0.06) / 3)
    assert out.ratio == pytest.approx(0.40 / 0.08)
    assert (out.n_cells_over_d1, out.n_cells_over_d2) == (2, 1)


def test_map_change_of_equal_maps():
    a, b = np.array([1.0, 0.0]), np.array([1.5, 0.0])
    same = map_change(a, a, a, wet_depth_m=0.01)
    assert (same.d1_m, same.d2_m, same.n_cells) == (0.0, 0.0, 1) and math.isnan(same.ratio)
    settled = map_change(a, b, b, wet_depth_m=0.01)
    assert settled.d2_m == 0.0 and settled.ratio == math.inf


@pytest.mark.parametrize(
    "maps",
    [
        (np.zeros(2), np.zeros(2), np.zeros(2)),
        (np.ones(2), np.ones(3), np.ones(2)),
        (np.ones(2), np.array([1.0, np.nan]), np.ones(2)),
    ],
)
def test_map_change_refuses_maps_it_cannot_measure(maps):
    with pytest.raises(VerificationInputError):
        map_change(*maps, wet_depth_m=0.01)


def _balance(**columns) -> xr.Dataset:
    return xr.Dataset({name: ("timestep", np.asarray(v, dtype=float)) for name, v in columns.items()})


def test_largest_surface_volume_is_the_peak_running_sum_never_below_0():
    assert largest_surface_volume(_balance(d_storage_m3=[5.0, 3.0, -6.0, 4.0])) == 8.0
    assert largest_surface_volume(_balance(d_storage_m3=[-2.0, -1.0])) == 0.0


def test_net_exchange_adds_the_returned_water_when_the_balance_carries_it():
    without = _balance(swmm_exchange_m3=[-10.0, 4.0])
    assert net_exchange(without) == -6.0
    assert net_exchange(without.assign(swmm_spill_return_m3=("timestep", [2.5, 0.5]))) == -3.0


@pytest.mark.parametrize("measure", [largest_surface_volume, net_exchange])
def test_balance_measures_refuse_a_missing_or_non_finite_column(measure):
    with pytest.raises(VerificationInputError):
        measure(_balance(residual_m3=[0.0]))
    with pytest.raises(VerificationInputError):
        measure(_balance(d_storage_m3=[np.nan], swmm_exchange_m3=[np.nan]))
