"""Controls for the block-flip two-sample battery (AC-H5-1)."""

from __future__ import annotations

import itertools
import warnings

import numpy as np
import pytest
from scipy import stats

from hhemt.eda import two_sample as ts_module
from hhemt.eda.two_sample import TWO_SAMPLE_TESTS, two_sample

LOCATION_ROWS = ("mean_diff", "median_diff", "signed_rank", "sign")


def _rows(frame):
    return frame.set_index("test")


def test_six_one_event_blocks_exact_tails():
    b = np.array([0.3, 1.1, 2.4, 0.7, 1.9, 3.2])
    rows = _rows(two_sample(b + 1.0, b, np.arange(6), unit="event"))
    for t in ("mean_diff", "signed_rank", "sign"):
        assert rows.loc[t, "p_value"] == pytest.approx(2 / 64), t
    assert rows.loc["median_diff", "p_value"] == pytest.approx(44 / 64)
    assert (rows["method"] == "exact").all()
    assert not rows["descriptive"].any()


def test_marginal_rows_match_brute_force_exact_null():
    rng = np.random.default_rng(3)
    a = rng.normal(1.0, 1.0, 6)
    b = rng.normal(0.0, 1.0, 6)
    rows = _rows(two_sample(a, b, np.arange(6), unit="event"))

    def tail(stat):
        obs = stat(a, b)
        null = []
        for flips in itertools.product([False, True], repeat=6):
            f = np.array(flips)
            null.append(stat(np.where(f, b, a), np.where(f, a, b)))
        return np.mean(np.array(null) >= obs - 1e-9 * max(1.0, abs(obs)))

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert rows.loc["ks", "p_value"] == pytest.approx(tail(lambda x, y: stats.ks_2samp(x, y).statistic))
        assert rows.loc["cvm", "p_value"] == pytest.approx(
            tail(lambda x, y: stats.cramervonmises_2samp(x, y).statistic)
        )
        assert rows.loc["ad", "p_value"] == pytest.approx(tail(lambda x, y: stats.anderson_ksamp([x, y]).statistic))


def test_single_block_is_descriptive_without_p_values():
    b = np.arange(6, dtype=float)
    out = two_sample(b + 1.0, b, np.zeros(6, dtype=int), unit="year")
    assert out["descriptive"].all()
    assert (out["method"] == "descriptive").all()
    assert out["p_value"].isna().all()
    assert list(out["test"]) == list(TWO_SAMPLE_TESTS)


def test_five_one_sided_blocks_never_reach_pooled_label_p():
    b = np.array([0.5, 1.5, 2.5, 3.5, 4.5])
    out = two_sample(b + 10.0, b, np.arange(5), unit="event")
    assert out["descriptive"].all()  # 2^5 = 32 < 40
    assert out["p_value"].isna().all()
    forced = two_sample(b + 10.0, b, np.arange(5), unit="event", min_flip_assignments=1)
    p = forced["p_value"]
    assert (p >= 0.0625 - 1e-12).all()
    assert not np.isclose(p, 2 / 252).any()
    assert _rows(forced).loc["sign", "p_value"] == pytest.approx(2 / 32)


def test_exchangeable_blocks_hold_size():
    rng = np.random.default_rng(20260101)
    n_blocks, per = 12, 3
    blocks = np.repeat(np.arange(n_blocks), per)
    reps = 200
    rejects = dict.fromkeys(TWO_SAMPLE_TESTS, 0)
    for _ in range(reps):
        level = rng.normal(0, 1, n_blocks)[blocks]  # shared block dependence
        a = level + rng.normal(0, 0.5, blocks.size)
        b = level + rng.normal(0, 0.5, blocks.size)
        # Randomise each pair's order so the null of exchangeability holds within every block.
        swap = rng.integers(0, 2, blocks.size).astype(bool)
        a, b = np.where(swap, b, a), np.where(swap, a, b)
        out = two_sample(a, b, blocks, unit="year", seed=1)
        for t, p in zip(out["test"], out["p_value"], strict=True):
            rejects[t] += p <= 0.05
    for t, k in rejects.items():
        assert k / reps <= 0.10, (t, k / reps)


def test_consistent_shift_over_40_blocks_rejects_location_rows():
    rng = np.random.default_rng(11)
    blocks = np.repeat(np.arange(40), 2)
    level = rng.normal(0, 1, 40)[blocks]
    b = level + rng.normal(0, 0.3, blocks.size)
    a = b + 0.8 + rng.normal(0, 0.1, blocks.size)
    out = _rows(two_sample(a, b, blocks, unit="year", seed=2, n_resamples=4000))
    assert out.loc[list(LOCATION_ROWS), "p_value"].max() <= 0.01
    assert (out["method"] == "monte_carlo").all()
    assert (out["n_blocks"] == 40).all()
    assert (out["n_events"] == 80).all()
    assert (out["unit"] == "year").all()


def test_ties_and_zero_differences():
    a = np.array([1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0])
    out = _rows(two_sample(a, a.copy(), np.arange(8), unit="event"))
    assert out.loc["ks", "statistic"] == 0.0
    assert out.loc["sign", "statistic"] == 0.0
    assert out.loc["signed_rank", "p_value"] == 1.0
    assert out.loc["mean_diff", "p_value"] == 1.0


def test_marginal_statistics_with_ties_match_scipy():
    a = np.array([1.0, 2.0, 2.0, 3.0, 5.0, 5.0])
    b = np.array([2.0, 2.0, 4.0, 5.0, 6.0, 7.0])
    out = _rows(two_sample(a, b, np.arange(6), unit="event"))
    assert out.loc["ks", "statistic"] == pytest.approx(stats.ks_2samp(a, b).statistic)


def test_monte_carlo_is_seeded():
    rng = np.random.default_rng(5)
    blocks = np.repeat(np.arange(30), 2)
    a = rng.normal(0.2, 1, 60)
    b = rng.normal(0, 1, 60)
    one = two_sample(a, b, blocks, unit="year", n_resamples=500, seed=9)
    again = two_sample(a, b, blocks, unit="year", n_resamples=500, seed=9)
    other = two_sample(a, b, blocks, unit="year", n_resamples=500, seed=10)
    assert one.equals(again)
    assert not one["p_value"].equals(other["p_value"])
    assert (one["p_value"] >= 1 / 500).all()


@pytest.mark.parametrize(
    "override",
    [{"values_b": [1.0, 2.0]}, {"blocks": [0, 1]}, {"values_a": [np.nan, 1.0, 2.0]}, {"unit": ""}],
)
def test_input_validation(override):
    args = {"values_a": [1.0, 2.0, 3.0], "values_b": [0.0, 1.0, 2.0], "blocks": [0, 1, 2], "unit": "event"}
    args.update(override)
    with pytest.raises(ValueError):
        two_sample(args.pop("values_a"), args.pop("values_b"), args.pop("blocks"), **args)


def test_no_independent_sample_test_is_exposed():
    names = {n for n in dir(ts_module) if not n.startswith("_")}
    assert not {"ks_2samp", "mannwhitneyu", "cramervonmises_2samp", "anderson_ksamp"} & names
