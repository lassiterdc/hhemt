"""Chunk 2a.4 review probes (DR-11): the reader's edges and the gate's reach."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from hhemt.adapters import base, registry
from hhemt.supplementary_inputs import section_element_names, swmm_section_rows
from hhemt.validation import ValidationResult, _validate_supplementary_inputs
from tests.adapter_double import double_adapter


def test_the_selector_narrows_a_section_and_comments_and_repeated_sections_are_read(tmp_path) -> None:
    inp = tmp_path / "m.inp"
    inp.write_text("[junctions]\nA 0 ; trailing comment\n;B 0\n[OPTIONS]\nX 1\n[JUNCTIONS]\nC 0\nD 1\n")
    assert swmm_section_rows(inp, "JUNCTIONS") == [("A", "0"), ("C", "0"), ("D", "1")]
    kind = base.SupplementaryElementKind(
        name="k", value_kinds=("v",), swmm_section="JUNCTIONS", row_selector=lambda row: row[1] == "0"
    )
    assert section_element_names(inp, kind) == ["A", "C"]


def test_an_adapter_declaring_no_input_is_never_refused(tmp_path) -> None:
    cfg_system = SimpleNamespace(SWMM_model=tmp_path / "absent.inp", supplementary_inputs={})
    declaring_none = [key for key in registry.ADAPTER_MODULES if not registry.descriptor(key).supplementary_inputs]
    assert "hecras2dpipe" not in declaring_none and declaring_none
    cfg_analysis = SimpleNamespace(adapter_keys=declaring_none)
    result = ValidationResult(context="test")
    _validate_supplementary_inputs(cfg_system, cfg_analysis, result)
    assert result.is_valid


@pytest.mark.contract("adapter-registry-leak")
@pytest.mark.usefixtures("registered_double")
def test_an_unreadable_swmm_model_is_refused_for_a_keyed_kind(tmp_path) -> None:
    csv_path = tmp_path / "n.csv"
    csv_path.write_text("name,rim_elevation,area\nN1,1,1\n")
    boundary = tmp_path / "b.csv"
    boundary.write_text("stage_offset\n1\n")
    entries = {"double": {double_adapter.SUPPLEMENTARY_INPUT_NAME: {"node": csv_path, "boundary": boundary}}}
    cfg_system = SimpleNamespace(SWMM_model=tmp_path / "absent.inp", supplementary_inputs=entries)
    result = ValidationResult(context="test")
    _validate_supplementary_inputs(cfg_system, SimpleNamespace(adapter_keys=["double"]), result)
    assert len(result.errors) == 1 and "not a readable file" in result.errors[0].message
