"""AC-A-1 (chunk A1): the tritonloose ScenarioPaths fields, the pinned unset adapter default, the Globus exclude.

No solver, no compilation and no simulation: every check here is an import or a path-field check.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from types import SimpleNamespace

import pytest

from hhemt.adapters import registry
from hhemt.adapters.registry import DEFAULT_ADAPTER_KEYS
from hhemt.config.analysis import ordered_adapter_keys
from hhemt.config.globus import DEFAULT_EXCLUDE_PATTERNS
from hhemt.paths import ScenarioPaths

#: The twelve fields DR-5 adds to ScenarioPaths.
TRITONLOOSE_FIELDS = (
    "out_tritonloose",
    "tritonloose_cfg",
    "sim_tritonloose_executable",
    "output_tritonloose_timeseries",
    "output_tritonloose_summary",
    "output_tritonloose_performance_timeseries",
    "output_tritonloose_performance_summary",
    "swmm_loose_inp",
    "swmm_loose_rpt_file",
    "swmm_loose_out_file",
    "hyg_loose_timeseries",
    "hyg_loose_locs",
)

EXISTING_DEFAULT = ["triton", "tritonswmm", "swmm"]


def test_scenario_paths_declares_the_twelve_fields_defaulting_to_none() -> None:
    fields = {f.name: f for f in dataclasses.fields(ScenarioPaths)}
    assert len(TRITONLOOSE_FIELDS) == 12
    for name in TRITONLOOSE_FIELDS:
        assert name in fields, name
        assert fields[name].default is None, name


def test_scenario_paths_builds_without_the_loose_fields() -> None:
    p = Path("x")
    sp = ScenarioPaths(
        scenario_prep_log=p,
        sim_folder=p,
        weather_timeseries=p,
        dir_weather_datfiles=p,
        swmm_hydro_inp=p,
        swmm_hydraulics_inp=p,
        swmm_hydraulics_rpt=None,
        swmm_full_inp=p,
        swmm_full_rpt_file=None,
        swmm_full_out_file=None,
        extbc_dir=p,
        extbc_loc=p,
        hyg_timeseries=p,
        hyg_locs=p,
        triton_swmm_cfg=p,
    )
    for name in TRITONLOOSE_FIELDS:
        assert getattr(sp, name) is None, name


def test_unset_adapter_keys_orders_the_three_existing_keys() -> None:
    assert ordered_adapter_keys(SimpleNamespace(adapter_keys=None)) == EXISTING_DEFAULT
    assert list(DEFAULT_ADAPTER_KEYS) == EXISTING_DEFAULT


def test_unset_default_does_not_grow_when_a_key_is_registered(monkeypatch: pytest.MonkeyPatch) -> None:
    """SR-1: appending a key to ADAPTER_MODULES leaves the unset default at the three existing keys."""
    grown = {**registry.ADAPTER_MODULES, "tritonloose": "hhemt.adapters.tritonloose"}
    monkeypatch.setattr(registry, "ADAPTER_MODULES", grown)
    assert ordered_adapter_keys(SimpleNamespace(adapter_keys=None)) == EXISTING_DEFAULT
    # An explicit list still opts in, in registration order.
    assert ordered_adapter_keys(SimpleNamespace(adapter_keys=["tritonloose", "triton"])) == ["triton", "tritonloose"]


def test_globus_default_excludes_out_tritonloose() -> None:
    assert "out_tritonloose" in DEFAULT_EXCLUDE_PATTERNS
    assert DEFAULT_EXCLUDE_PATTERNS.index("out_tritonloose") > DEFAULT_EXCLUDE_PATTERNS.index("out_swmm")
