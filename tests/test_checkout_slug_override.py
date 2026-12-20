"""The cache-tier address override of the test fixtures: `HHEMT_CHECKOUT_SLUG` pins the address (G28 Q1).

A measuring job runs the tests in temporary copies of one checkout. Each copy would derive its own address and so
compile its own solver; the variable lets the job pin one address for all of them. These tests read the address
function and the run-dir reaper only: no solver is compiled or run.
"""

from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path

import pytest

from hhemt.cache.paths import tier_address_for
from tests.fixtures._run_dir_reaper import collect_live_signals
from tests.fixtures._triton_source_cache import checkout_slug

pytestmark = pytest.mark.contract("checkout-slug-override")

_VAR = "HHEMT_CHECKOUT_SLUG"
_DAY = 86400


def test_unset_or_blank_keeps_the_derived_address(tmp_path, monkeypatch):
    """Property: with the variable unset, or blank after stripping, the address is the digest of the checkout path.

    Class: the unset and blank inputs; the address of a path outside `.claude/worktrees/` is `path-` and 16 hex digits.
    Kills it: an override that applies a blank value, or that changes the unset result; the opening control (a set
    value pins the address) fails on code without the override, so the unset arm cannot pass vacuously.
    """
    checkout = (tmp_path / "plain").resolve()
    checkout.mkdir()
    monkeypatch.setenv(_VAR, "pinned-x")
    assert checkout_slug(checkout) == "pinned-x", "the control: a set value pins the address"
    monkeypatch.delenv(_VAR)
    derived = checkout_slug(checkout)
    assert derived == tier_address_for(checkout)
    assert derived.startswith("path-") and len(derived) == 21
    monkeypatch.setenv(_VAR, "   ")
    assert checkout_slug(checkout) == derived
    monkeypatch.setenv(_VAR, "")
    assert checkout_slug(checkout) == derived


def test_a_set_value_is_returned_verbatim_for_every_checkout(tmp_path, monkeypatch):
    """Property: a valid value is the address, whatever checkout is asked about, and surrounding blanks are stripped.

    Class: valid values of the allowed alphabet, at the 21-character limit and with `.`, `_`, `-` inside.
    Kills it: an override that ignores the variable, or that still mixes the checkout path in.
    """
    one, two = (tmp_path / "one").resolve(), (tmp_path / "two").resolve()
    one.mkdir()
    two.mkdir()
    for value in ("kill-matrix", "a.b_c-d", "x" * 21, "9"):
        monkeypatch.setenv(_VAR, value)
        assert checkout_slug(one) == value == checkout_slug(two)
    monkeypatch.setenv(_VAR, "  pinned  ")
    assert checkout_slug(one) == "pinned"


@pytest.mark.parametrize(
    "bad",
    ["a/b", "../x", ".hidden", "x" * 22, "a b", "a\\b", "..", "tier:1", "é"],
    ids=["slash", "parent", "leading-dot", "too-long", "space", "backslash", "dots", "colon", "non-ascii"],
)
def test_an_invalid_value_is_refused_naming_the_variable(bad, tmp_path, monkeypatch):
    """Property: a value that is not one plain segment of at most 21 allowed characters raises `ValueError`.

    Class: path separators, a leading dot, an overlong value, a space and characters outside the alphabet.
    Why: the address becomes one segment of every simulation's run path and the reaper keys on it.
    Kills it: an override that returns the value unchecked.
    """
    monkeypatch.setenv(_VAR, bad)
    with pytest.raises(ValueError, match=_VAR):
        checkout_slug(tmp_path.resolve())


def _repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    return repo


def test_the_reaper_keeps_the_tier_the_variable_names_even_when_its_origin_is_gone(tmp_path, monkeypatch):
    """Property: a tier named by the variable is live, although its breadcrumb names a deleted copy; an unrelated
    tier with the same gone breadcrumb is not.

    Class: the gone-origin arm of `collect_live_signals`. The pinned tier's `.origin` names the copy that built it
    first, and a measuring job's copies are deleted while the job runs.
    Kills it: a reaper that does not know the pinned address (the tier would be listed as gone-origin and reaped).
    """
    runs_root = tmp_path / "runs"
    old = time.time() - 60 * _DAY
    for slug in ("pinned-tier", "other-tier"):
        (runs_root / slug).mkdir(parents=True)
        (runs_root / slug / ".origin").write_text(str(tmp_path / "deleted-copy"), encoding="utf-8")
        os.utime(runs_root / slug, (old, old))
    candidates = frozenset({"pinned-tier", "other-tier"})
    repo = _repo(tmp_path)
    monkeypatch.setenv(_VAR, "pinned-tier")
    signals = collect_live_signals(repo, runs_root=runs_root, candidate_slugs=candidates)
    assert "pinned-tier" in signals.live_path_slugs
    assert "pinned-tier" not in signals.gone_origin_slugs
    assert "other-tier" in signals.gone_origin_slugs
    monkeypatch.delenv(_VAR)
    unpinned = collect_live_signals(repo, runs_root=runs_root, candidate_slugs=candidates)
    assert "pinned-tier" in unpinned.gone_origin_slugs
