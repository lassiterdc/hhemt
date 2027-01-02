"""The per-adapter open-edge value, and the capability refusals that read a descriptor (DR-3, DR-8, DR-14).

Pure config and preflight logic, local workstation tier. A descriptor that declares a capability the shipped adapters do
not (no open edge, a restricted boundary-kind set, a mesh mode) stands in for the registered ``triton`` key through
``_licensed_adapter_descriptors``, the one function the capability checks read descriptors through.
"""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

import hhemt.system  # noqa: F401
from hhemt import validation, water_level_boundary
from hhemt.adapters import registry
from hhemt.adapters.base import EXTERNAL_BOUNDARY_KINDS, MESH_MODES
from hhemt.config.analysis import effective_open_boundaries
from hhemt.config.system import HecrasMesh
from hhemt.validation import ValidationResult, _validate_adapter_capabilities
from tests.test_triton_cfg_render import _analysis

GRID_MATCHED = SimpleNamespace(hecras_mesh=SimpleNamespace(mode="grid_matched"))


def _restricted_descriptor():
    """TRITON's descriptor made one that cannot give an open edge, translates two kinds and reads one mesh mode."""
    return replace(
        registry.descriptor("triton"),
        gives_open_edge=False,
        external_boundary_kinds=frozenset({"water_level", "normal_slope"}),
        mesh_modes=frozenset({"grid_matched"}),
    )


def _preflight(tmp_path, monkeypatch, descriptor, *, system=GRID_MATCHED, records=(), **analysis_over):
    cfg = _analysis(tmp_path, adapter_keys=["triton"], hecras_equation_set="swe_elm", **analysis_over)
    monkeypatch.setattr(validation, "_licensed_adapter_descriptors", lambda _cfg: iter([("triton", descriptor)]))
    monkeypatch.setattr(water_level_boundary, "boundary_records_for", lambda _a, _s: (tuple(records), ()))
    result = ValidationResult()
    _validate_adapter_capabilities(system, cfg, result)
    return result


def test_the_effective_value_is_the_adapter_entry_else_the_base_value(tmp_path):
    """Class: DR-14's one function. An entry wins for its key only; an empty mapping changes nothing."""
    plain = _analysis(tmp_path, open_boundaries=1)
    assert plain.open_boundaries_by_adapter == {}
    assert effective_open_boundaries(plain, "triton") == 1
    mixed = _analysis(tmp_path, open_boundaries=1, open_boundaries_by_adapter={"hecras2d": 0})
    assert (effective_open_boundaries(mixed, "hecras2d"), effective_open_boundaries(mixed, "triton")) == (0, 1)
    opened = _analysis(tmp_path, open_boundaries=0, open_boundaries_by_adapter={"triton": 1})
    assert (effective_open_boundaries(opened, "triton"), effective_open_boundaries(opened, "tritonswmm")) == (1, 0)


def test_an_entry_other_than_zero_or_one_is_refused_at_load(tmp_path):
    with pytest.raises(ValidationError, match="open_boundaries_by_adapter"):
        _analysis(tmp_path, open_boundaries_by_adapter={"triton": 2})


def test_preflight_refuses_an_adapter_that_cannot_give_an_open_edge_only_when_its_value_is_open(tmp_path, monkeypatch):
    """Class: DR-14's refusal. The base value reaches it, a per-adapter 1 reaches it, a per-adapter 0 clears it."""
    descriptor = _restricted_descriptor()
    base = _preflight(tmp_path, monkeypatch, descriptor, open_boundaries=1)
    assert [error.field for error in base.errors] == ["analysis.open_boundaries"]
    assert "'triton'" in base.errors[0].message
    entry = _preflight(tmp_path, monkeypatch, descriptor, open_boundaries=0, open_boundaries_by_adapter={"triton": 1})
    assert [error.field for error in entry.errors] == ["analysis.open_boundaries_by_adapter"]
    cleared = _preflight(tmp_path, monkeypatch, descriptor, open_boundaries=1, open_boundaries_by_adapter={"triton": 0})
    assert cleared.errors == []
    shipped = _preflight(tmp_path, monkeypatch, registry.descriptor("triton"), open_boundaries=1)
    assert shipped.errors == []


def test_preflight_refuses_a_boundary_record_of_a_kind_the_adapter_does_not_translate(tmp_path, monkeypatch):
    """Class: DR-8's refusal, naming the adapter, the record index and the kind; a translated kind refuses nothing."""
    records = [
        water_level_boundary.BoundaryRecord(0, "water_level", None, ("O1",), ((0.0, 0.0), (1.0, 0.0))),
        water_level_boundary.BoundaryRecord(1, "free_outflow", None, (), ((0.0, 0.0), (0.0, 1.0))),
        water_level_boundary.BoundaryRecord(2, "normal_slope", 0.01, (), ((1.0, 0.0), (1.0, 1.0))),
    ]
    refused = _preflight(tmp_path, monkeypatch, _restricted_descriptor(), records=records, open_boundaries=0)
    assert [error.field for error in refused.errors] == ["analysis.external_boundary_type_attribute"]
    assert refused.errors[0].current_value == [(1, "free_outflow")]
    assert "'triton'" in refused.errors[0].message
    allowed = _preflight(tmp_path, monkeypatch, registry.descriptor("triton"), records=records, open_boundaries=0)
    assert allowed.errors == []


def test_preflight_requires_the_mesh_stanza_and_a_mode_the_adapter_reads(tmp_path, monkeypatch):
    """Class: DR-3's refusal. An adapter that declares mesh modes refuses an unset stanza and an unread mode."""
    descriptor = _restricted_descriptor()
    unset = _preflight(tmp_path, monkeypatch, descriptor, system=SimpleNamespace(hecras_mesh=None), open_boundaries=0)
    assert [error.field for error in unset.errors] == ["system.hecras_mesh"]
    variable = SimpleNamespace(hecras_mesh=SimpleNamespace(mode="variable"))
    wrong = _preflight(tmp_path, monkeypatch, descriptor, system=variable, open_boundaries=0)
    assert [error.field for error in wrong.errors] == ["system.hecras_mesh.mode"]
    assert _preflight(tmp_path, monkeypatch, descriptor, open_boundaries=0).errors == []
    shipped = _preflight(
        tmp_path,
        monkeypatch,
        registry.descriptor("triton"),
        system=SimpleNamespace(hecras_mesh=None),
        open_boundaries=0,
    )
    assert shipped.errors == []


def test_an_entry_naming_no_registered_adapter_is_refused(tmp_path, monkeypatch):
    result = _preflight(
        tmp_path,
        monkeypatch,
        registry.descriptor("triton"),
        open_boundaries=0,
        open_boundaries_by_adapter={"hecras2D": 0},
    )
    assert [error.field for error in result.errors] == ["analysis.open_boundaries_by_adapter"]
    assert "hecras2D" in result.errors[0].message


def test_the_descriptor_vocabularies_match_the_modules_they_mirror():
    """Class: the constants base.py cannot import. A drift would let a descriptor declare a kind nothing reads."""
    assert EXTERNAL_BOUNDARY_KINDS == frozenset(water_level_boundary.BOUNDARY_TYPES)
    assert MESH_MODES == frozenset(HecrasMesh.model_fields["mode"].annotation.__args__)
    assert registry.descriptor("triton").external_boundary_kinds == EXTERNAL_BOUNDARY_KINDS
    assert registry.descriptor("triton").gives_open_edge is True
    assert registry.descriptor("triton").mesh_modes == frozenset()


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"mode": "variable"}, "nominal_cell_size_m is required"),
        ({"mode": "grid_matched", "nominal_cell_size_m": 5.0}, "apply only to mode 'variable'"),
        ({"mode": "variable", "nominal_cell_size_m": -1.0}, "nominal_cell_size_m"),
        ({"mode": "cells"}, "mode"),
    ],
)
def test_the_mesh_stanza_refuses_inputs_its_mode_does_not_take(kwargs, message):
    """Class: DR-3's stanza. Variable needs a nominal size; grid-matched takes none of the variable inputs."""
    with pytest.raises(ValidationError, match=message):
        HecrasMesh(**kwargs)


def test_a_variable_mesh_carries_its_files_each_with_a_cell_size(tmp_path):
    line = tmp_path / "bl.shp"
    mesh = HecrasMesh(mode="variable", nominal_cell_size_m=10.0, breaklines=[{"path": line, "cell_size_m": 2.0}])
    assert mesh.breaklines[0].cell_size_m == 2.0
    assert HecrasMesh(mode="grid_matched").refinement_regions == []
    with pytest.raises(ValidationError, match="cell_size_m"):
        HecrasMesh(mode="variable", nominal_cell_size_m=10.0, breaklines=[{"path": line, "cell_size_m": 0}])
