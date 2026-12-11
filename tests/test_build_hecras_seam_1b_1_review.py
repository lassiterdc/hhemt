"""Chunk 1b.1: the new seam types, descriptor fields and configuration fields (DR-1, DR-4, DR-6, DR-7, DR-11)."""

from __future__ import annotations

import pytest
from pydantic import TypeAdapter, ValidationError

from hhemt import runoff
from hhemt.adapters import base, registry
from hhemt.config.analysis import analysis_config
from hhemt.config.system import SolverImageEntry, system_config

_CAPABILITIES = base.LaunchCapabilities(frozenset({base.ParallelForm.SERIAL}))


def _descriptor(**fields) -> base.Descriptor:
    return base.Descriptor(key="probe", label="Probe", launch_capabilities=_CAPABILITIES, **fields)


def test_descriptor_refuses_a_runoff_sources_key_outside_the_two_selections() -> None:
    with pytest.raises(ValueError, match="unknown runoff_source"):
        _descriptor(runoff_sources={"swmm_hydrographs": "hydrology", "snowmelt": "hydrology"})


def test_descriptor_refuses_an_empty_runoff_source_name() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        _descriptor(runoff_sources={"swmm_hydrographs": ""})


@pytest.mark.parametrize("value", [1, "yes", None])
def test_descriptor_refuses_a_non_bool_applies_rainfall_losses(value) -> None:
    with pytest.raises(ValueError, match="applies_rainfall_losses must be a bool"):
        _descriptor(applies_rainfall_losses=value)


def test_supplementary_element_kind_refuses_no_value_kind() -> None:
    with pytest.raises(ValueError, match="at least one value kind"):
        base.SupplementaryElementKind(name="nodes", value_kinds=())


def test_supplementary_input_refuses_no_element_kind_and_repeated_kinds() -> None:
    with pytest.raises(ValueError, match="non-empty tuple"):
        base.SupplementaryInput(name="x", element_kinds=())
    kind = base.SupplementaryElementKind(name="nodes", value_kinds=("area",), swmm_section="JUNCTIONS")
    with pytest.raises(ValueError, match="unique"):
        base.SupplementaryInput(name="x", element_kinds=(kind, kind))


def test_supplementary_element_kind_refuses_an_unknown_section_and_a_selector_without_one() -> None:
    with pytest.raises(ValueError, match="unknown SWMM section"):
        base.SupplementaryElementKind(name="nodes", value_kinds=("area",), swmm_section="NOT_A_SECTION")
    with pytest.raises(ValueError, match="no SWMM section"):
        base.SupplementaryElementKind(name="nodes", value_kinds=("area",), row_selector=lambda row: True)


def test_descriptor_accepts_a_keyed_and_an_unkeyed_supplementary_input_and_refuses_a_repeated_name() -> None:
    keyed = base.SupplementaryElementKind(name="nodes", value_kinds=("area",), swmm_section="JUNCTIONS")
    unkeyed = base.SupplementaryElementKind(name="domain", value_kinds=("roughness",))
    item = base.SupplementaryInput(name="hec", element_kinds=(keyed, unkeyed))
    assert _descriptor(supplementary_inputs=(item,)).supplementary_inputs == (item,)
    with pytest.raises(ValueError, match="names must be unique"):
        _descriptor(supplementary_inputs=(item, item))


def test_launch_stage_refuses_an_empty_name_and_an_empty_image() -> None:
    with pytest.raises(ValueError, match="LaunchStage.name"):
        base.LaunchStage(name=" ", executable="x")
    with pytest.raises(ValueError, match="LaunchStage.image"):
        base.LaunchStage(name="solve", executable="x", image="")
    assert base.LaunchStage(name="solve", executable="x").image is None


def test_stage_chain_must_be_non_empty_with_unique_names() -> None:
    first = base.LaunchStage(name="mesh", executable="mesh")
    second = base.LaunchStage(name="solve", executable="solve", image="a" * 64)
    assert base.validate_stage_chain((first, second)) == (first, second)
    with pytest.raises(ValueError, match="non-empty"):
        base.validate_stage_chain(())
    with pytest.raises(ValueError, match="repeated"):
        base.validate_stage_chain((first, first))


def test_registered_adapters_declare_their_runoff_sources_and_losses() -> None:
    declared = {key: registry.descriptor(key) for key in registry.ADAPTER_MODULES}
    assert declared["triton"].runoff_sources == {"swmm_hydrographs": "hydrology", "rain_on_grid": "rain_on_grid"}
    assert declared["tritonswmm"].runoff_sources == {"swmm_hydrographs": "hydrology", "rain_on_grid": "rain_on_grid"}
    assert declared["tritonloose"].runoff_sources == {"swmm_hydrographs": "flooding"}
    assert declared["swmm"].runoff_sources == {"swmm_hydrographs": "hydrology"}
    assert [key for key, d in declared.items() if d.applies_rainfall_losses] == ["swmm"]


def test_runoff_source_name_reads_the_descriptor_and_the_module_attribute_is_gone() -> None:
    import hhemt.adapters.tritonloose as loose

    assert runoff.runoff_source_name("tritonloose") == "flooding"
    assert runoff.runoff_source_name("triton") == "hydrology"
    assert not hasattr(loose, "RUNOFF_SOURCE")


def test_analysis_runoff_source_defaults_to_swmm_hydrographs_and_refuses_another_value() -> None:
    field = analysis_config.model_fields["runoff_source"]
    assert field.default == "swmm_hydrographs"
    with pytest.raises(ValidationError):
        TypeAdapter(field.annotation).validate_python("snowmelt")


def test_system_config_new_fields_default_to_unset_with_no_hydraulic_default() -> None:
    fields = system_config.model_fields
    assert fields["rain_on_grid_outside_rate_mm_per_hr"].default is None
    assert fields["solver_images"].get_default(call_default_factory=True) == {}
    assert fields["supplementary_inputs"].get_default(call_default_factory=True) == {}


def test_solver_image_entry_is_a_digest_alone_or_an_engine_with_all_three_fields(tmp_path) -> None:
    digest = "0123456789abcdef" * 4
    assert SolverImageEntry(sha256=digest).engine_dir is None
    engine = SolverImageEntry(sha256=digest, engine_dir=tmp_path, executable="solver")
    assert engine.executable == "solver"
    with pytest.raises(ValidationError, match="together or not at all"):
        SolverImageEntry(sha256=digest, engine_dir=tmp_path)
    with pytest.raises(ValidationError):
        SolverImageEntry(sha256="ABC")
    with pytest.raises(ValidationError):
        SolverImageEntry(sha256=digest, image_path="x.sif")
