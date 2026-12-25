"""The descriptor capability fields: defaults change no shipped adapter, and the vocabularies hold (DR-3 to DR-14).

Pure declaration logic, local workstation tier. Acceptance criterion AC-C2-1: a defaulted field adds no behaviour to an
adapter that never declared it, so only the initial-water cutover differs from the earlier declarations.
"""

from __future__ import annotations

import dataclasses

import pytest

from hhemt.adapters import registry
from hhemt.adapters.base import (
    EXTERNAL_BOUNDARY_KINDS,
    INITIAL_WATER_SOURCES,
    MESH_MODES,
    Descriptor,
    LaunchCapabilities,
)

SHIPPED = ("triton", "tritonswmm", "tritonloose", "swmm")


def _bare(**over) -> Descriptor:
    return Descriptor("x", "X", LaunchCapabilities(frozenset({"serial"})), **over)


@pytest.mark.parametrize("key", SHIPPED)
def test_a_shipped_adapter_declares_none_of_the_defaulted_capabilities(key):
    """Class: no adapter edit. Every shipped adapter translates every boundary kind, can give an open edge and reads no
    mesh setting, because none of them states those fields."""
    descriptor = registry.descriptor(key)
    assert descriptor.external_boundary_kinds == EXTERNAL_BOUNDARY_KINDS
    assert descriptor.gives_open_edge is True
    assert descriptor.mesh_modes == frozenset()


def test_an_unstated_descriptor_allows_edges_and_kinds_and_claims_no_sources_or_meshes():
    """Class: the default direction. Boundary kinds and the open edge default to allowed (nothing existing is refused);
    initial-water sources, discharge and mesh modes default to none (an adapter must claim them)."""
    bare = _bare()
    assert bare.external_boundary_kinds == EXTERNAL_BOUNDARY_KINDS
    assert bare.gives_open_edge is True
    assert bare.initial_water_sources == frozenset()
    assert bare.reads_initial_discharge is False
    assert bare.mesh_modes == frozenset()


def test_the_old_initial_water_flag_is_gone_from_the_descriptor():
    """Class: clean cutover. The replaced field is no longer a descriptor field, so no caller can still pass it."""
    names = {field.name for field in dataclasses.fields(Descriptor)}
    assert "reads_initial_water_surface" not in names
    assert {"initial_water_sources", "reads_initial_discharge"} <= names
    with pytest.raises(TypeError):
        _bare(reads_initial_water_surface=True)


@pytest.mark.parametrize(
    ("field", "allowed"),
    [
        ("initial_water_sources", INITIAL_WATER_SOURCES),
        ("external_boundary_kinds", EXTERNAL_BOUNDARY_KINDS),
        ("mesh_modes", MESH_MODES),
    ],
)
def test_a_set_valued_capability_refuses_a_value_outside_its_vocabulary_and_a_non_frozenset(field, allowed):
    """Class: the vocabulary gate. A misspelt member is named in the refusal, and a mutable set is refused, since a
    shared mutable declaration would let one adapter's edit change another's."""
    with pytest.raises(ValueError, match=f"{field} carries unknown value"):
        _bare(**{field: frozenset({"not_a_member"})})
    with pytest.raises(ValueError, match=f"{field} must be a frozenset"):
        _bare(**{field: set(sorted(allowed)[:1])})
    assert getattr(_bare(**{field: frozenset(allowed)}), field) == frozenset(allowed)


@pytest.mark.parametrize("flag", ["reads_initial_discharge", "gives_open_edge"])
def test_a_boolean_capability_refuses_a_non_bool(flag):
    """Class: a truthy string or integer must not read as a declaration."""
    for value in ("yes", 1):
        with pytest.raises(ValueError, match=f"{flag} must be a bool"):
            _bare(**{flag: value})
