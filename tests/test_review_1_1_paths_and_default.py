"""Reviewer probes for chunk 1.1 (DR-5, DR-7, AC-A-1): names and None defaults, the pinned default, the Globus exclude.

Import and path checks only; no solver is compiled or run.
"""

from __future__ import annotations

import dataclasses
import inspect
from types import SimpleNamespace

from hhemt.adapters.registry import ADAPTER_MODULES
from hhemt.config import analysis as analysis_mod
from hhemt.config.analysis import ordered_adapter_keys
from hhemt.config.globus import DEFAULT_EXCLUDE_PATTERNS
from hhemt.paths import ScenarioPaths

DR5_FIELDS = [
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
]
EXISTING_THREE = ["triton", "tritonswmm", "swmm"]


def _fields() -> dict[str, dataclasses.Field]:
    return {f.name: f for f in dataclasses.fields(ScenarioPaths)}


def test_each_dr5_field_exists_with_none_default() -> None:
    fields = _fields()
    for name in DR5_FIELDS:
        assert name in fields, f"missing ScenarioPaths field {name}"
        assert fields[name].default is None, f"{name} default is not None"
        assert fields[name].default_factory is dataclasses.MISSING, name


def test_each_dr5_field_is_annotated_path_or_none() -> None:
    types = {f.name: str(f.type) for f in dataclasses.fields(ScenarioPaths)}
    for name in DR5_FIELDS:
        assert "Path" in types[name] and "None" in types[name], (name, types[name])


def test_only_the_dr5_loose_fields_carry_a_loose_name() -> None:
    loose = [n for n in _fields() if "tritonloose" in n or "_loose_" in n or n.endswith("_loose")]
    assert sorted(loose) == sorted(DR5_FIELDS)


def test_unset_adapter_keys_is_the_three_keys_not_the_registry_list() -> None:
    got = ordered_adapter_keys(SimpleNamespace(adapter_keys=None))
    assert got == EXISTING_THREE
    assert isinstance(got, list)
    assert "list(ADAPTER_MODULES)" not in inspect.getsource(analysis_mod.ordered_adapter_keys)
    assert got == [k for k in ADAPTER_MODULES if k in set(EXISTING_THREE)]


def test_unset_default_is_a_fresh_list_each_call() -> None:
    first = ordered_adapter_keys(SimpleNamespace(adapter_keys=None))
    first.append("tritonloose")
    assert ordered_adapter_keys(SimpleNamespace(adapter_keys=None)) == EXISTING_THREE


def test_absent_adapter_keys_attribute_takes_the_pinned_default() -> None:
    assert ordered_adapter_keys(SimpleNamespace()) == EXISTING_THREE


def test_out_tritonloose_is_a_dir_name_pattern_in_the_globus_exclude_list() -> None:
    assert DEFAULT_EXCLUDE_PATTERNS.count("out_tritonloose") == 1
    for pattern in DEFAULT_EXCLUDE_PATTERNS:
        assert not any(ch in pattern for ch in "/\\*"), pattern
    assert DEFAULT_EXCLUDE_PATTERNS[:4] == ["members", "out_triton", "out_tritonswmm", "out_swmm"]
    assert DEFAULT_EXCLUDE_PATTERNS[-1] == "out_tritonloose"
