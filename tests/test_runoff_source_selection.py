"""AC-C1-1 (DR-6, DR-9): the runoff source an analysis selects is read through the adapter descriptors.

``runoff.runoff_sources_for`` picks each enabled surface adapter's source from its descriptor's ``runoff_sources``
mapping under the analysis's ``runoff_source``, and preflight refuses a ``rain_on_grid`` analysis the adapters or
the system config cannot serve. Stand-in scenarios and configs only: no SWMM run and no solver.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from types import SimpleNamespace

import pytest

from hhemt import runoff
from hhemt.adapters import _triton_family, registry
from hhemt.exceptions import ProcessingError
from hhemt.validation import ValidationResult, _validate_runoff_source

BASE_FOUR = ("triton", "tritonswmm", "swmm", "tritonloose")
CONFIRMED_SHA = "a" * 40


@pytest.fixture(autouse=True)
def _confirmed_triton_commit(monkeypatch) -> None:
    """DR-9's commit refusal is tested in ``test_triton_rain_on_grid.py``; here the system's commit is confirmed."""
    monkeypatch.setattr(_triton_family, "CONFIRMED_RAIN_ON_GRID_COMMITS", frozenset({CONFIRMED_SHA}))


def _scenario(enabled, selection, *, hydrology=True):
    return SimpleNamespace(
        _system=SimpleNamespace(
            cfg_system=SimpleNamespace(toggle_use_swmm_for_hydrology=hydrology), enabled_adapter_keys=enabled
        ),
        _analysis=SimpleNamespace(cfg_analysis=SimpleNamespace(runoff_source=selection)),
    )


def _kinds(scenario):
    return [type(source) for source in runoff.runoff_sources_for(scenario)]


def test_swmm_hydrographs_selects_hydrology_for_triton_and_flooding_for_tritonloose() -> None:
    assert _kinds(_scenario(("triton",), "swmm_hydrographs")) == [runoff.SWMMHydrologyRunoff]
    assert _kinds(_scenario(("tritonloose",), "swmm_hydrographs")) == [runoff.SWMMFloodingRunoff]


def test_rain_on_grid_routes_each_adapter_through_its_own_mapping_and_not_hydrology(monkeypatch) -> None:
    class _Source:
        def __init__(self, scenario) -> None:
            self.scenario = scenario

    monkeypatch.setitem(runoff._SOURCES, "rain_on_grid", _Source)
    assert _kinds(_scenario(("triton", "tritonswmm"), "rain_on_grid")) == [_Source]


def test_an_enabled_surface_adapter_without_the_selection_is_refused_naming_it() -> None:
    with pytest.raises(ProcessingError, match="tritonloose"):
        runoff.runoff_sources_for(_scenario(("triton", "tritonloose"), "rain_on_grid"))


def test_the_source_name_the_analysis_selects_decides_the_role_a_class_digest_reads(monkeypatch) -> None:
    """``role_digests`` adds the full role only for a flooding source, and none for rain_on_grid."""
    from hhemt import swmm_utils
    from hhemt.sensitivity_classes import role_digests

    monkeypatch.setattr(swmm_utils, "swmm_role_text", lambda cfg_system, role, *a, **k: f"text-{role}")
    monkeypatch.setattr(swmm_utils, "role_text_with_effective_threads", lambda text, cfg, role: (text, None))
    cfg_system = SimpleNamespace(toggle_use_swmm_for_hydrology=True)

    def roles(key, selection):
        cfg_analysis = SimpleNamespace(
            runoff_source=selection, dem_rim_resolution=None, model_copy=lambda update: cfg_analysis
        )
        return [role for role, _digest, _dem in role_digests(cfg_system, cfg_analysis, registry.descriptor(key))]

    assert roles("tritonloose", "swmm_hydrographs") == ["full"]
    assert roles("triton", "swmm_hydrographs") == ["hydrology"]
    assert roles("triton", "rain_on_grid") == []


def _preflight(selection, keys, *, mapping: Path | None = Path("mapping.csv"), outside_rate: float | None = 0.0):
    cfg_system = SimpleNamespace(
        subcatchment_raingage_mapping=mapping,
        rain_on_grid_outside_rate_mm_per_hr=outside_rate,
        TRITONSWMM_branch_key=CONFIRMED_SHA,
    )
    cfg_analysis = SimpleNamespace(runoff_source=selection, adapter_keys=list(keys))
    result = ValidationResult(context="test")
    _validate_runoff_source(cfg_system, cfg_analysis, result)
    return result


def test_swmm_hydrographs_needs_none_of_the_rain_on_grid_inputs() -> None:
    assert _preflight("swmm_hydrographs", BASE_FOUR, mapping=None, outside_rate=None).is_valid


def test_rain_on_grid_is_refused_for_each_adapter_that_does_not_declare_it_naming_each() -> None:
    messages = [issue.message for issue in _preflight("rain_on_grid", BASE_FOUR).errors]
    assert len(messages) == 2
    assert any("'swmm'" in m for m in messages) and any("'tritonloose'" in m for m in messages)


def test_rain_on_grid_for_the_triton_family_passes_with_the_mapping_and_the_rate_set() -> None:
    assert _preflight("rain_on_grid", ("triton", "tritonswmm")).is_valid


@pytest.mark.parametrize(
    ("mapping", "outside_rate", "field"),
    [
        (None, 0.0, "system.subcatchment_raingage_mapping"),
        (Path("mapping.csv"), None, "system.rain_on_grid_outside_rate_mm_per_hr"),
    ],
)
def test_rain_on_grid_is_refused_while_the_mapping_or_the_outside_rate_is_unset(mapping, outside_rate, field) -> None:
    result = _preflight("rain_on_grid", ("triton",), mapping=mapping, outside_rate=outside_rate)
    assert [issue.field for issue in result.errors] == [field]


def test_an_outside_rate_of_zero_is_a_set_rate() -> None:
    assert _preflight("rain_on_grid", ("triton",), outside_rate=0.0).is_valid


def test_a_coupled_adapter_whose_role_carries_subcatchment_loading_is_refused(monkeypatch) -> None:
    real = registry.descriptor
    loading = dataclasses.replace(
        real("tritonswmm"), translated_swmm_sections={"hydrology": frozenset({"SUBCATCHMENTS", "JUNCTIONS"})}
    )
    monkeypatch.setattr(registry, "descriptor", lambda key: loading if key == "tritonswmm" else real(key))
    result = _preflight("rain_on_grid", ("tritonswmm",))
    assert len(result.errors) == 1
    assert "'tritonswmm'" in result.errors[0].message and "subcatchment loading" in result.errors[0].message
