"""AC-D1-1: preflight's supplementary-input gate (DR-11), driven through the seam double (DR-12)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from hhemt.adapters.base import SupplementaryElementKind, SupplementaryInput
from hhemt.supplementary_inputs import supplementary_input_findings
from hhemt.validation import ValidationResult, _validate_supplementary_inputs
from tests.adapter_double import double_adapter

pytestmark = pytest.mark.usefixtures("registered_double")

INP = """[JUNCTIONS]
;;Name Elevation
N1 0 1 0 0 0
N2 0 1 0 0 0

[OUTFALLS]
O1 0 FREE NO
"""


@pytest.fixture
def files(tmp_path):
    inp = tmp_path / "m.inp"
    inp.write_text(INP)
    node = tmp_path / "node.csv"
    boundary = tmp_path / "boundary.csv"
    node.write_text("name,rim_elevation,area\nN1,1.5,2\nN2,1.6,3\n")
    boundary.write_text("stage_offset\n0.1\n")
    return SimpleNamespace(inp=inp, node=node, boundary=boundary)


def _refusals(files, entries="default") -> list[str]:
    if entries == "default":
        entries = {
            "double": {double_adapter.SUPPLEMENTARY_INPUT_NAME: {"node": files.node, "boundary": files.boundary}}
        }
    cfg_system = SimpleNamespace(SWMM_model=files.inp, supplementary_inputs=entries)
    cfg_analysis = SimpleNamespace(adapter_keys=[double_adapter.DOUBLE_KEY])
    result = ValidationResult(context="test")
    _validate_supplementary_inputs(cfg_system, cfg_analysis, result)
    return [error.message for error in result.errors]


def test_a_complete_set_passes(files):
    assert _refusals(files) == []


def test_an_absent_entry_is_refused_naming_the_kind(files):
    refusals = _refusals(files, {})
    assert len(refusals) == 2
    assert any("'node'" in message for message in refusals) and any("'boundary'" in message for message in refusals)


def test_a_missing_file_is_refused(files):
    files.node.unlink()
    (refusal,) = _refusals(files)
    assert "does not exist" in refusal


def test_a_missing_column_is_refused_naming_it(files):
    files.node.write_text("name,rim_elevation\nN1,1.5\nN2,1.6\n")
    (refusal,) = _refusals(files)
    assert "'area'" in refusal


def test_a_node_with_no_row_is_refused_naming_it(files):
    files.node.write_text("name,rim_elevation,area\nN1,1.5,2\n")
    (refusal,) = _refusals(files)
    assert "'N2'" in refusal and "no row" in refusal


def test_a_row_naming_no_node_is_refused_naming_it(files):
    files.node.write_text("name,rim_elevation,area\nN1,1.5,2\nN2,1.6,3\nO1,0,1\n")
    (refusal,) = _refusals(files)
    assert "'O1'" in refusal


def test_a_blank_cell_is_refused_naming_row_and_column(files):
    files.node.write_text("name,rim_elevation,area\nN1,1.5,\nN2,1.6,3\n")
    (refusal,) = _refusals(files)
    assert "'N1'" in refusal and "'area'" in refusal


def test_an_unkeyed_kind_with_a_blank_cell_is_refused(files):
    files.boundary.write_text("stage_offset\n \n0.1\n")
    # A whitespace-only row is not a data row; a row with an empty cell among several columns is.
    assert _refusals(files) == []
    files.boundary.write_text("stage_offset,other\n,1\n")
    (refusal,) = _refusals(files)
    assert "'stage_offset'" in refusal and "blank" in refusal


def test_an_unkeyed_kind_with_no_row_is_refused(files):
    files.boundary.write_text("stage_offset\n")
    (refusal,) = _refusals(files)
    assert "no data row" in refusal


def test_every_refusal_is_reported_together(files):
    files.node.write_text("name,rim_elevation\nN1,\nZZ,1\n")
    files.boundary.unlink()
    assert len(_refusals(files)) == 5  # missing column, N1 blank rim, N2 no row, ZZ unknown, boundary file


# AC-C1-1: a kind that sets may_be_empty (DR-5) is optional; every other refusal stands.
def _optional_findings(tmp_path, entry, *, may_be_empty=True, keyed=False) -> list[str]:
    kind = SupplementaryElementKind(
        name="top_inlet",
        value_kinds=("area", "coefficient"),
        swmm_section="JUNCTIONS" if keyed else None,
        may_be_empty=may_be_empty,
    )
    descriptor = SimpleNamespace(supplementary_inputs=(SupplementaryInput(name="inlets", element_kinds=(kind,)),))
    inp = tmp_path / "m.inp"
    inp.write_text(INP)
    cfg_system = SimpleNamespace(
        SWMM_model=inp,
        supplementary_inputs={"k": {"inlets": entry}} if entry is not None else {},
    )
    return [finding.message for finding in supplementary_input_findings([("k", descriptor)], cfg_system)]


def test_an_optional_kind_accepts_an_absent_entry(tmp_path):
    assert _optional_findings(tmp_path, None) == []


def test_a_kind_without_the_flag_still_refuses_an_absent_entry(tmp_path):
    assert len(_optional_findings(tmp_path, None, may_be_empty=False)) == 1


def test_an_optional_kind_accepts_a_header_only_csv(tmp_path):
    csv_path = tmp_path / "inlets.csv"
    csv_path.write_text("area,coefficient\n")
    assert _optional_findings(tmp_path, {"top_inlet": csv_path}) == []


def test_a_kind_without_the_flag_still_refuses_a_header_only_csv(tmp_path):
    csv_path = tmp_path / "inlets.csv"
    csv_path.write_text("area,coefficient\n")
    (refusal,) = _optional_findings(tmp_path, {"top_inlet": csv_path}, may_be_empty=False)
    assert "no data row" in refusal


def test_an_optional_kind_still_refuses_a_blank_cell_in_a_supplied_row(tmp_path):
    csv_path = tmp_path / "inlets.csv"
    csv_path.write_text("area,coefficient\n2,\n")
    (refusal,) = _optional_findings(tmp_path, {"top_inlet": csv_path})
    assert "'coefficient'" in refusal and "blank" in refusal


def test_an_optional_kind_still_refuses_a_missing_column_when_rows_exist(tmp_path):
    csv_path = tmp_path / "inlets.csv"
    csv_path.write_text("area\n2\n")
    (refusal,) = _optional_findings(tmp_path, {"top_inlet": csv_path})
    assert "'coefficient'" in refusal


def test_an_optional_kind_still_refuses_a_missing_file(tmp_path):
    (refusal,) = _optional_findings(tmp_path, {"top_inlet": tmp_path / "absent.csv"})
    assert "does not exist" in refusal


def test_an_optional_keyed_kind_still_refuses_a_row_naming_no_element(tmp_path):
    csv_path = tmp_path / "inlets.csv"
    csv_path.write_text("name,area,coefficient\nZZ,1,2\n")
    findings = _optional_findings(tmp_path, {"top_inlet": csv_path}, keyed=True)
    assert any("'ZZ'" in message for message in findings)
