"""Reviewer probes for chunk 2.1 (DR-6, DR-9, AC-C-1, G24): mode tables, _mode_model, the hydrology predicate.

No solver is compiled or run; every check reads class tables or stand-in analyses.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from hhemt.adapters import _triton_family
from hhemt.cf_conventions import _CF_VARIABLE_OVERRIDES_BY_MODE
from hhemt.processing_analysis import TRITONSWMM_analysis_post_processing as P

TABLES = (
    "_MODE_CONFIG",
    "_MODE_TO_TREE_PATH",
    "_MODE_STEM",
    "_TIMESERIES_MODE_CONFIG",
    "_TIMESERIES_MODE_TO_TREE_PATH",
    "_TIMESERIES_MODE_MODEL",
    "_TIMESERIES_CLEARED_FIELDS",
    "_PERFORMANCE_BY_RANK_GROUPS",
)


def test_mode_model_maps_each_surface_family_to_its_own_key() -> None:
    assert P._mode_model("triton_only") == "triton"
    assert P._mode_model("triton_only_performance") == "triton"
    assert P._mode_model("triton_loose") == "tritonloose"
    assert P._mode_model("triton_loose_performance") == "tritonloose"
    assert P._mode_model("tritonswmm") == "tritonswmm"
    assert P._mode_model("swmm_only_system") == "swmm"


def test_every_loose_row_mirrors_a_triton_only_row_with_the_family_names_swapped() -> None:
    assert P._MODE_TO_TREE_PATH["triton_loose"] == "triton_loose/surface/summary"
    assert P._MODE_TO_TREE_PATH["triton_loose_performance"] == "triton_loose/performance/summary"
    for table in TABLES:
        rows = getattr(P, table)
        only = {m for m in rows if m.startswith("triton_only")}
        loose = {m for m in rows if m.startswith("triton_loose")}
        assert {m.replace("triton_only", "triton_loose", 1) for m in only} == loose, table


def test_the_helper_table_equals_the_family_records() -> None:
    from hhemt.processing_analysis import _SURFACE_TRITON_FAMILIES

    for entry in _SURFACE_TRITON_FAMILIES:
        family = _triton_family.family_for(entry["key"])
        assert family.mode == entry["mode"]
        assert family.series_attr == entry["series"]
        assert family.summary_attr == entry["summary"]
        assert family.performance_attr == entry["performance_series"]
        assert family.performance_summary_attr == entry["performance_summary"]


def test_loose_modes_resolve_to_real_scenario_path_fields() -> None:
    import dataclasses

    from hhemt.paths import ScenarioPaths

    fields = {f.name for f in dataclasses.fields(ScenarioPaths)}
    for attr, *_ in (v if isinstance(v, tuple) else (v,) for v in P._MODE_CONFIG.values()):
        assert attr in fields, attr
    for attr in P._TIMESERIES_MODE_CONFIG.values():
        assert attr in fields, attr


def test_the_loose_cf_modes_are_the_triton_only_entries() -> None:
    for suffix in ("performance", "performance_by_rank", "performance_tseries"):
        assert (
            _CF_VARIABLE_OVERRIDES_BY_MODE[f"triton_loose_{suffix}"]
            is _CF_VARIABLE_OVERRIDES_BY_MODE[f"triton_only_{suffix}"]
        )


def _family(enabled, hydrology=True):
    analysis = SimpleNamespace(
        _system=SimpleNamespace(cfg_system=SimpleNamespace(toggle_use_swmm_for_hydrology=hydrology)),
        _get_enabled_model_types=lambda: list(enabled),
    )
    return P._hydrology_family(SimpleNamespace(_analysis=analysis))


@pytest.mark.parametrize(
    ("enabled", "hydrology", "expected"),
    [
        (("swmm",), True, None),
        (("tritonloose",), True, None),
        (("triton", "tritonloose"), True, "triton_only"),
        (("tritonloose", "swmm"), True, None),
        (("tritonswmm", "tritonloose"), True, "tritonswmm"),
        (("triton",), False, None),
        (("triton", "tritonloose"), False, None),
    ],
)
def test_the_hydrology_home_follows_the_runoff_predicate(enabled, hydrology, expected) -> None:
    assert _family(enabled, hydrology) == expected


def test_the_hydrology_home_follows_runoff_sources_for_not_a_copy(monkeypatch) -> None:
    from hhemt import runoff

    monkeypatch.setattr(runoff, "runoff_sources_for", lambda stage: ())
    assert _family(("triton",), True) is None
    monkeypatch.setattr(runoff, "runoff_sources_for", lambda stage: (runoff.SWMMHydrologyRunoff(stage),))
    assert _family(("swmm",), True) == "swmm_only"
