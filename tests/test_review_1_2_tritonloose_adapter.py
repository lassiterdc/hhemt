"""Reviewer probes for chunk 1.2 (DR-1, DR-2, DR-8, DR-9 row, AC-A-2..4): what the coder's tests do not pin.

No solver is compiled or run; every check is a registry, descriptor, path or stand-in check.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from types import SimpleNamespace

import pytest

from hhemt.adapters import base, registry
from hhemt.adapters.triton import TritonAdapter
from hhemt.adapters.tritonloose import TritonLooseAdapter
from hhemt.paths import ScenarioPaths
from hhemt.report_renderers.cross_experiment_disk_utilization import _MODEL_TIERS, model_from_groups
from hhemt.scenario import build_scenario_paths
from hhemt.system import build_needed

BUILD_ATTR = "compilation_triton_only_successful"


def test_the_subclass_copies_no_act() -> None:
    own = {name for name in vars(TritonLooseAdapter) if not name.startswith("__")}
    assert own == {"CFG_FIELD", "EXECUTABLE_FIELD", "declare", "build_inputs"}, own


def test_the_parent_keeps_its_own_field_names() -> None:
    assert TritonAdapter.CFG_FIELD == "triton_cfg"
    assert TritonAdapter.EXECUTABLE_FIELD == "sim_triton_executable"
    assert TritonLooseAdapter.CFG_FIELD == "tritonloose_cfg"
    assert TritonLooseAdapter.EXECUTABLE_FIELD == "sim_tritonloose_executable"


def test_the_loose_descriptor_is_a_distinct_object_sharing_only_the_build() -> None:
    loose = registry.descriptor("tritonloose")
    triton = registry.descriptor("triton")
    assert loose is not triton
    assert loose.key == "tritonloose" and loose.label == "TRITON (loose)"
    assert loose.compilation_success_attr == triton.compilation_success_attr == BUILD_ATTR
    assert loose.output_dir != triton.output_dir
    assert registry.family_for("tritonloose") != registry.family_for("triton") == "triton_only"
    assert loose.performance_summary_path in {f.name for f in dataclasses.fields(ScenarioPaths)}
    assert loose.is_coupled is False
    assert registry.family_for("tritonloose") == "triton_loose"


def test_the_three_existing_keys_keep_their_registration_order() -> None:
    assert list(registry.ADAPTER_MODULES)[:3] == ["triton", "tritonswmm", "swmm"]
    assert list(registry.ADAPTER_MODULES)[3] == "tritonloose"


def test_no_scenario_path_field_has_two_owners(tmp_path: Path) -> None:
    kwargs = dict(sim_folder=tmp_path / "s", processed_output_folder=tmp_path / "p", out_type="zarr", system=None)
    owner: dict[str, str] = {}
    for key in registry.ADAPTER_MODULES:
        if key == "swmm":
            continue  # declares its paths through a system this probe does not build
        declared = registry.scenario_paths(key, enabled=True, **kwargs)
        for name, value in declared.fields.items():
            if value is None:
                continue
            assert name not in owner, f"{name} declared by {owner[name]} and {key}"
            owner[name] = key


def test_loose_paths_are_under_the_scenario_folder_and_distinct(tmp_path: Path) -> None:
    kwargs = dict(sim_folder=tmp_path / "s", processed_output_folder=tmp_path / "p", out_type="zarr", system=None)
    on = registry.scenario_paths("tritonloose", enabled=True, **kwargs)
    values = list(on.fields.values())
    assert len(set(values)) == len(values)
    assert (
        on.fields["tritonloose_cfg"] != registry.scenario_paths("triton", enabled=True, **kwargs).fields["triton_cfg"]
    )
    # The three SWMM files are the flooding source's, which the core spells for a listed flooding adapter (DR-15).
    system = SimpleNamespace(enabled_adapter_keys=("tritonloose",), swmm_executable=tmp_path / "swmm")
    core, _directories = build_scenario_paths(
        sim_folder=tmp_path / "s", out_type="zarr", system=system, enabled_keys=("tritonloose",)
    )
    for name in ("swmm_loose_inp", "swmm_loose_rpt_file", "swmm_loose_out_file"):
        assert name not in on.fields
        assert getattr(core, name).parent == tmp_path / "s" / "swmm_loose"
    assert (
        on.fields["sim_tritonloose_executable"].parent
        != registry.scenario_paths("triton", enabled=True, **kwargs).fields["sim_triton_executable"].parent
    )


@pytest.mark.parametrize(
    ("enabled", "expected"),
    [
        (("swmm",), False),
        (("tritonswmm", "swmm"), False),
        (("tritonloose", "swmm"), True),
        (("triton", "tritonswmm", "swmm"), True),
    ],
)
def test_build_needed_for_the_triton_only_build(enabled: tuple[str, ...], expected: bool) -> None:
    assert build_needed(SimpleNamespace(enabled_adapter_keys=enabled), BUILD_ATTR) is expected


def test_the_renderer_row_is_the_one_dr9_names_and_is_last() -> None:
    assert _MODEL_TIERS[-1] == ("TRITON (loose)", "triton_loose/surface")
    assert _MODEL_TIERS[:3] == (
        ("TRITON", "triton_only/surface"),
        ("TRITON-SWMM", "tritonswmm/surface"),
        ("SWMM", "swmm_only"),
    )
    assert _MODEL_TIERS[-1][0] == registry.descriptor("tritonloose").label
    assert _MODEL_TIERS[-1][1] == f"{registry.family_for('tritonloose')}/surface"


def test_the_renderer_labels_a_loose_member_and_orders_it_after_the_others() -> None:
    groups = {
        "/member_1",
        "/member_1/triton_loose",
        "/member_1/triton_loose/surface",
        "/member_1/triton_loose/surface/summary",
        "/member_1/swmm_only",
        "/member_1/triton_only/surface",
    }
    assert model_from_groups(groups) == "TRITON + SWMM + TRITON (loose)"
    assert model_from_groups({"/member_1", "/member_1/triton_loose/surface"}) == "TRITON (loose)"


def test_the_base_descriptors_gain_no_loose_launch_forms_difference() -> None:
    loose = registry.descriptor("tritonloose").launch_capabilities
    triton = registry.descriptor("triton").launch_capabilities
    assert loose.parallel_forms == triton.parallel_forms
    assert base.ParallelForm.GPU in loose.parallel_forms
