"""Chunk 2a.3 review probes (DR-8, DR-9): the TRITON runoff unit and the commit refusal, at their seams."""

from __future__ import annotations

from types import SimpleNamespace

from hhemt.adapters import _triton_family
from hhemt.validation import ValidationResult, _validate_runoff_source


def test_swmm_hydrographs_is_never_refused_for_an_unconfirmed_commit() -> None:
    cfg_system = SimpleNamespace(TRITONSWMM_branch_key="develop")
    cfg_analysis = SimpleNamespace(runoff_source="swmm_hydrographs", adapter_keys=["triton", "tritonswmm"])
    result = ValidationResult(context="test")
    _validate_runoff_source(cfg_system, cfg_analysis, result)
    assert result.is_valid


def test_the_commit_refusal_does_not_name_an_adapter_the_triton_family_does_not_declare(monkeypatch) -> None:
    monkeypatch.setattr(_triton_family, "CONFIRMED_RAIN_ON_GRID_COMMITS", frozenset())
    cfg_system = SimpleNamespace(
        subcatchment_raingage_mapping="m.csv",
        rain_on_grid_outside_rate_mm_per_hr=0.0,
        TRITONSWMM_branch_key="e" * 40,
    )
    cfg_analysis = SimpleNamespace(runoff_source="rain_on_grid", adapter_keys=["triton", "swmm"])
    result = ValidationResult(context="test")
    _validate_runoff_source(cfg_system, cfg_analysis, result)
    commit_errors = [e for e in result.errors if e.field == "system.TRITONSWMM_branch_key"]
    assert len(commit_errors) == 1
    assert "'triton'" in commit_errors[0].message and "'swmm'" not in commit_errors[0].message
