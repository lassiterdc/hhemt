"""Block-flip two-sample battery over per-event scalar metrics of two matched models.

Both models run the same events, so their values are matched by event and the independent-sample
tests (``ks_2samp``, ``cramervonmises_2samp``, ``anderson_ksamp``, ``mannwhitneyu``) are NOT offered:
this module exposes no independent-sample test. On five fully one-sided pairs the exact paired null
gives p = 2/32 = 0.0625, where the pooled-label null gives 2/252.

EXCHANGEABILITY UNIT. The null is that the two models' values are exchangeable within each BLOCK and
that blocks flip independently of one another. A block is a set of events assumed to share any
dependence (the calendar year for the Norfolk deck). The caller states the unit explicitly through
``blocks`` and ``unit``; one block per event is correct only where the caller asserts that events are
independent. Flipping a block swaps the model labels of every event in it.

ROWS. Every inferential row draws its null from block flips: exact over all 2^B assignments when
2^B <= ``max_exact_flips``, else a seeded Monte Carlo sample of ``n_resamples`` assignments (the
observed assignment counts as one draw).

- ``ks``, ``cvm``, ``ad``: two-sample Kolmogorov-Smirnov, Cramer-von Mises and Anderson-Darling
  statistics of the two marginals, upper tail.
- ``mean_diff``, ``median_diff``: mean and median of the event differences ``a - b``, two-sided on
  the magnitude.
- ``signed_rank``, ``sign``: Wilcoxon signed-rank and sign tests on the block sums of the event
  differences, so each block contributes one sign and one rank; two-sided on the magnitude.

DESCRIPTIVE ROWS. When 2^B < ``min_flip_assignments`` (40), no flip assignment can reach p <= 0.05
(the smallest two-sided p is 2/2^B), so every row reports its statistic with no p-value and
``descriptive=True``.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

__all__ = ["TWO_SAMPLE_TESTS", "two_sample"]

TWO_SAMPLE_TESTS: tuple[str, ...] = ("ks", "cvm", "ad", "mean_diff", "median_diff", "signed_rank", "sign")

_MIN_FLIP_ASSIGNMENTS = 40
_MAX_EXACT_FLIPS = 100_000
_N_RESAMPLES = 20_000
_CHUNK_ELEMENTS = 4_000_000  # bound on (flips x events) cells held at once
_RTOL = 1e-9


def _flip_chunks(n_blocks: int, exact: bool, n_resamples: int, rng: np.random.Generator, chunk: int):
    """Yield (k, B) boolean flip matrices; ``exact`` enumerates every assignment, else Monte Carlo draws."""
    if exact:
        total = 1 << n_blocks
        bits = np.arange(n_blocks, dtype=np.uint64)
        for start in range(0, total, chunk):
            ints = np.arange(start, min(start + chunk, total), dtype=np.uint64)
            yield ((ints[:, None] >> bits) & np.uint64(1)).astype(bool)
    else:
        remaining = n_resamples
        while remaining > 0:
            k = min(chunk, remaining)
            yield rng.integers(0, 2, size=(k, n_blocks), dtype=np.int8).astype(bool)
            remaining -= k


def _marginal_stats(member: np.ndarray, grp_end: np.ndarray, grp_size: np.ndarray, n: int) -> np.ndarray:
    """KS, CvM and AD statistics, shape (k, 3), for sample 1 = ``member`` over pooled sorted order.

    ``member`` is (k, 2n) bool: pooled observations in ascending value order, True where the observation
    belongs to sample 1. Both samples have size n. ``grp_end`` indexes the last member of each tie group
    and ``grp_size`` is its multiplicity, so ties are evaluated at the group end.
    """
    big_n = 2 * n
    m1 = np.cumsum(member, axis=1, dtype=np.int64)[:, grp_end]  # sample-1 count <= group
    cum = (grp_end + 1).astype(np.int64)  # pooled count <= group
    f1 = m1 / n
    f2 = (cum[None, :] - m1) / n
    diff = f1 - f2
    ks = np.abs(diff).max(axis=1)
    cvm = (n * n / big_n**2) * (diff**2 * grp_size[None, :]).sum(axis=1)
    inner = cum < big_n
    num = (big_n * m1[:, inner] - n * cum[None, inner]) ** 2
    den = cum[inner] * (big_n - cum[inner])
    ad = (grp_size[inner][None, :] * num / den[None, :]).sum(axis=1) / (n * n)
    return np.stack([ks, cvm, ad], axis=1)


def _tail_p(null: np.ndarray, observed: float, exact: bool) -> float:
    """Share of null draws at least as extreme as the observed (finite-sample-corrected under Monte Carlo)."""
    tol = _RTOL * max(1.0, abs(observed))
    hits = int(np.count_nonzero(null >= observed - tol))
    if exact:
        return hits / null.size
    return (hits + 1) / (null.size + 1)


def two_sample(
    values_a: Sequence[float] | np.ndarray,
    values_b: Sequence[float] | np.ndarray,
    blocks: Sequence | np.ndarray,
    *,
    unit: str,
    seed: int = 0,
    n_resamples: int = _N_RESAMPLES,
    max_exact_flips: int = _MAX_EXACT_FLIPS,
    min_flip_assignments: int = _MIN_FLIP_ASSIGNMENTS,
) -> pd.DataFrame:
    """Run the block-flip battery on per-event metrics of two models matched by event.

    Parameters
    ----------
    values_a, values_b
        Per-event scalar metric of model A and model B, aligned by event (same length, finite).
    blocks
        One block label per event; events sharing a label flip together. Required: the exchangeability
        unit is the caller's explicit statement, never inferred.
    unit
        Name of the exchangeability unit (e.g. ``"calendar_year"``), recorded on every row.
    seed
        Seed of the Monte Carlo draw, used only when 2^B exceeds ``max_exact_flips``.
    n_resamples
        Monte Carlo sample size when 2^B exceeds ``max_exact_flips``.
    max_exact_flips
        Largest 2^B enumerated exactly.
    min_flip_assignments
        Rows are descriptive when 2^B is below this.

    Returns
    -------
    pandas.DataFrame
        One row per test in ``TWO_SAMPLE_TESTS`` with columns ``test``, ``statistic``, ``p_value``
        (NaN on a descriptive row), ``descriptive``, ``method`` (``exact``, ``monte_carlo`` or
        ``descriptive``), ``n_blocks``, ``n_events`` and ``unit``.
    """
    a = np.asarray(values_a, dtype=float)
    b = np.asarray(values_b, dtype=float)
    if a.ndim != 1 or a.shape != b.shape:
        raise ValueError(f"values_a and values_b must be 1-D and the same length, got {a.shape} and {b.shape}")
    labels = np.asarray(blocks)
    if labels.shape != a.shape:
        raise ValueError(f"blocks must hold one label per event ({a.shape[0]}), got shape {labels.shape}")
    if a.size == 0:
        raise ValueError("two_sample needs at least one event")
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("values_a and values_b must be finite; drop or fill missing events before testing")
    if not unit:
        raise ValueError("unit must name the exchangeability unit")

    n = a.size
    _, block_idx = np.unique(labels, return_inverse=True)
    block_idx = block_idx.reshape(-1)
    n_blocks = int(block_idx.max()) + 1
    diff = a - b

    block_sums = np.bincount(block_idx, weights=diff, minlength=n_blocks)
    nonzero = block_sums != 0
    sign_obs = np.sign(block_sums)
    ranks = np.zeros(n_blocks)
    if nonzero.any():
        ranks[nonzero] = pd.Series(np.abs(block_sums[nonzero])).rank(method="average").to_numpy()

    # Pooled sorted order of the 2n observations; sample 1 = A on an unflipped event, B on a flipped one.
    pooled = np.concatenate([a, b])
    order = np.argsort(pooled, kind="stable")
    sorted_vals = pooled[order]
    last = np.append(sorted_vals[1:] != sorted_vals[:-1], True)
    grp_end = np.flatnonzero(last)
    grp_size = np.diff(np.concatenate([[-1], grp_end])).astype(float)

    def marginals(flip_events: np.ndarray) -> np.ndarray:
        member = np.concatenate([~flip_events, flip_events], axis=1)[:, order]
        return _marginal_stats(member, grp_end, grp_size, n)

    observed = {
        "mean_diff": float(diff.mean()),
        "median_diff": float(np.median(diff)),
        "signed_rank": float((sign_obs * ranks).sum()),
        "sign": float(sign_obs.sum()),
    }
    obs_marg = marginals(np.zeros((1, n), dtype=bool))[0]
    observed.update({"ks": float(obs_marg[0]), "cvm": float(obs_marg[1]), "ad": float(obs_marg[2])})

    n_assign = 1 << n_blocks if n_blocks < 62 else None
    descriptive = n_assign is not None and n_assign < min_flip_assignments
    exact = n_assign is not None and n_assign <= max_exact_flips

    p_values = dict.fromkeys(TWO_SAMPLE_TESTS, float("nan"))
    if not descriptive:
        rng = np.random.default_rng(seed)
        chunk = max(1, _CHUNK_ELEMENTS // (2 * n))
        nulls: dict[str, list[np.ndarray]] = {t: [] for t in TWO_SAMPLE_TESTS}
        # Monte Carlo counts the observed assignment as the (+1) of its p-value, so it draws one fewer.
        draws = _flip_chunks(n_blocks, exact, max(n_resamples - 1, 1), rng, chunk)
        for flips in draws:
            fe = flips[:, block_idx]  # (k, n)
            signs = np.where(fe, -1.0, 1.0)
            d = signs * diff[None, :]
            nulls["mean_diff"].append(np.abs(d.mean(axis=1)))
            nulls["median_diff"].append(np.abs(np.median(d, axis=1)))
            bsign = np.where(flips, -1.0, 1.0)
            nulls["signed_rank"].append(np.abs(bsign @ (sign_obs * ranks)))
            nulls["sign"].append(np.abs(bsign @ sign_obs))
            marg = marginals(fe)
            nulls["ks"].append(marg[:, 0])
            nulls["cvm"].append(marg[:, 1])
            nulls["ad"].append(marg[:, 2])
        for t in TWO_SAMPLE_TESTS:
            null = np.concatenate(nulls[t])
            obs = abs(observed[t]) if t in ("mean_diff", "median_diff", "signed_rank", "sign") else observed[t]
            p_values[t] = _tail_p(null, obs, exact)

    method = "descriptive" if descriptive else ("exact" if exact else "monte_carlo")
    return pd.DataFrame(
        {
            "test": list(TWO_SAMPLE_TESTS),
            "statistic": [observed[t] for t in TWO_SAMPLE_TESTS],
            "p_value": [p_values[t] for t in TWO_SAMPLE_TESTS],
            "descriptive": descriptive,
            "method": method,
            "n_blocks": n_blocks,
            "n_events": n,
            "unit": unit,
        }
    )
