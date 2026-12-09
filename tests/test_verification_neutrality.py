"""M9 neutrality verdict (DR-7) on synthetic arrays. No solver runs."""

from __future__ import annotations

import numpy as np
import pytest

from hhemt.verification.neutrality import neutrality, neutrality_from_digests, neutrality_row
from hhemt.verification.rows import NOT_VERIFIED, UNRESOLVED, VERIFIED, VerificationInputError

BASE = np.array([[0.0, 0.5], [1.25, 2.0]])


def test_identical_arrays_in_all_four_runs_are_verified_exactly():
    r = neutrality("max depth", BASE, BASE.copy(), BASE.copy(), BASE.copy())
    assert (r.within_off, r.within_on, r.between) == (0.0, 0.0, 0.0)
    assert r.verdict == VERIFIED


def test_a_between_difference_above_both_repeat_differences_is_not_verified():
    on = BASE + 0.1
    # repeats differ by 0.01 (off) and 0.02 (on); off against on differs by about 0.1, above both
    r = neutrality("max depth", BASE, BASE + 0.01, on, on + 0.02)
    assert r.within_off == pytest.approx(0.01) and r.within_on == pytest.approx(0.02)
    assert r.between == pytest.approx(0.105)  # the treatment means differ by 0.11 - 0.005
    assert r.verdict == NOT_VERIFIED


def test_a_between_difference_that_repeats_already_show_is_unresolved_not_verified():
    # the off repeats move by 0.5, more than off against on (0.4): the repeat noise hides any treatment effect
    r = neutrality("max depth", BASE, BASE + 0.5, BASE + 0.1, BASE + 0.1)
    assert r.verdict == UNRESOLVED


def test_a_between_difference_equal_to_the_repeat_differences_is_unresolved():
    tie = neutrality("q", np.array([1.0]), np.array([3.0]), np.array([1.0]), np.array([3.0]))
    assert (tie.within_off, tie.within_on, tie.between) == (2.0, 2.0, 0.0)
    assert tie.verdict == UNRESOLVED


def test_repeats_that_differ_with_identical_treatments_are_unresolved_never_verified():
    r = neutrality("q", np.array([1.0]), np.array([1.0 + 1e-12]), np.array([1.0]), np.array([1.0]))
    assert r.verdict == UNRESOLVED


def test_nan_places_must_agree_and_a_shape_mismatch_is_refused():
    a = np.array([1.0, np.nan])
    assert neutrality("q", a, a.copy(), a.copy(), a.copy()).verdict == VERIFIED
    moved = neutrality("q", a, a.copy(), np.array([np.nan, 1.0]), np.array([np.nan, 1.0]))
    assert moved.between == np.inf and moved.verdict == NOT_VERIFIED
    with pytest.raises(VerificationInputError):
        neutrality("q", a, a, np.array([1.0]), a)


def test_byte_identity_uses_the_same_verdict_rule_on_digests():
    same = neutrality_from_digests("H raster", "ab", "ab", "ab", "ab")
    assert same.verdict == VERIFIED
    treated = neutrality_from_digests("H raster", "ab", "ab", "cd", "cd")
    assert (treated.within_off, treated.within_on, treated.between) == (0.0, 0.0, 1.0)
    assert treated.verdict == NOT_VERIFIED
    noisy = neutrality_from_digests("H raster", "ab", "xx", "cd", "cd")
    assert noisy.verdict == UNRESOLVED


def test_neutrality_row_carries_the_verdict_and_states_the_rule_without_the_value():
    r = neutrality("max depth", BASE, BASE.copy(), BASE + 1.0, BASE + 1.0)
    row = neutrality_row(r, "A-NEUT/max_depth.nc")
    assert row.measure == "M9" and row.verdict == NOT_VERIFIED and row.measured == pytest.approx(1.0)
    assert "1.0" not in row.tolerance
