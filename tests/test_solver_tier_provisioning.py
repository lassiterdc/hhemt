"""A suite chunk never provisions the shared solver tier; a session outside a chunk clones it and checks out the pin.

LOCAL-WORKSTATION-SAFE: nothing here clones a solver, compiles or runs one. The canonical store and every git command
of `provision_borrower` are stubbed, and every path is a temporary directory.
"""

from __future__ import annotations

import pytest

from tests.fixtures import _triton_source_cache as tsc

pytestmark = pytest.mark.contract("solver-pin-registration")


def test_a_chunk_refuses_an_absent_tier_and_a_session_outside_a_chunk_clones_it_at_the_pin(tmp_path, monkeypatch):
    """Property: with the tier absent, a chunk clones nothing and raises; outside a chunk one clone is made at the pin.

    Plausible wrong implementations: a provisioner that bypasses the role gate, which would let N chunks clone into
    one path; one that never provisions; one that checks out another commit.
    """
    monkeypatch.delenv("CI", raising=False)
    monkeypatch.delenv(tsc._DISABLE_ENV, raising=False)
    monkeypatch.setattr(tsc, "ensure_canonical", lambda *, pin=tsc.TRITON_PIN: tmp_path / "canonical")
    commands: list[list[str]] = []
    monkeypatch.setattr(tsc.subprocess, "run", lambda cmd, **_kwargs: commands.append([str(word) for word in cmd]))
    dest = tmp_path / "software" / "triton"

    monkeypatch.setenv(tsc._SUITE_ROLE_ENV, "chunk")
    with pytest.raises(RuntimeError, match="refusing to provision"):
        tsc.provision_borrower(dest)
    assert commands == [] and not dest.exists()

    monkeypatch.delenv(tsc._SUITE_ROLE_ENV)
    assert tsc.provision_borrower(dest) == dest
    clone = [c for c in commands if c[:2] == ["git", "clone"]]
    assert len(clone) == 1 and clone[0][-1] == str(dest), commands
    assert ["git", "-C", str(dest), "checkout", tsc.TRITON_PIN] in commands, commands
