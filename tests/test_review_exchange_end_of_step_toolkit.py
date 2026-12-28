"""Review of chunk 1d.1: the remedy a user is given when ``swmm_exchange_end_of_step`` is refused."""

from __future__ import annotations

import re
from types import SimpleNamespace

import pytest

from tests.test_coupling_diagnostics_config import _analysis, _result

pytestmark = pytest.mark.contract("swmm-exchange-end-of-step-field")

FIELD = "swmm_exchange_end_of_step"
RETRIES = "hpc_restart_times_simulate"


def _refusals(cfg) -> list:
    from hhemt import validation

    result = _result()
    validation._validate_coupling_diagnostics(SimpleNamespace(), cfg, result)
    return [e for e in result.errors if e.field == f"analysis.{FIELD}"]


def test_the_restart_refusal_names_0_because_the_default_is_itself_refused(tmp_path) -> None:
    """A config that only turns the key on keeps the default retries, so "return to the default" cures nothing."""
    cfg = _analysis(tmp_path, **{FIELD: 1})
    assert getattr(cfg, RETRIES) > 0

    (refusal,) = _refusals(cfg)

    assert RETRIES in refusal.message
    assert re.search(rf"{RETRIES}\s*(=|:|to)\s*0\b", refusal.fix_hint), refusal.fix_hint
    assert _refusals(_analysis(tmp_path, **{FIELD: 1, RETRIES: 0})) == []
