"""AC-A-2, AC-A-3, AC-A-4 (chunk A2): the tritonloose adapter, its shared TRITON-only build, its launch.

No solver is compiled or run: every check is an import, registry, descriptor, build-gate or launch-stage check
against stand-ins.
"""

from __future__ import annotations

import inspect
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from hhemt import setup_workflow
from hhemt.adapters import _triton_family, base, registry
from hhemt.adapters import triton as triton_module
from hhemt.adapters import tritonloose as tritonloose_module
from hhemt.paths import ScenarioPaths
from hhemt.system import build_needed
from tests.test_prebuilt_model_entry import analysis_cfg, entry, preflight

BUILD_ATTR = "compilation_triton_only_successful"

#: The flooding runoff source's five paths: the core spells them for any listed adapter that declares the source.
FLOODING_FIELDS = frozenset(
    {"swmm_loose_inp", "swmm_loose_rpt_file", "swmm_loose_out_file", "hyg_loose_timeseries", "hyg_loose_locs"}
)


# --- AC-A-2: registration, descriptor, license -------------------------------------------------------------------


def test_tritonloose_registers_last_and_registry_get_raises_no_license_error():
    assert list(registry.ADAPTER_MODULES) == [
        "triton",
        "tritonswmm",
        "swmm",
        "tritonloose",
        "hecras2d",
        "hecras2dloose",
        "hecras2dpipe",
    ]
    assert registry.get("tritonloose").declare().key == "tritonloose"


def test_the_descriptor_is_a_non_coupled_surface_adapter_in_its_own_family():
    declared = registry.descriptor("tritonloose")
    assert declared.label == "TRITON (loose)"
    assert declared.is_coupled is False
    assert declared.accepted_scenario_inputs == frozenset({base.ScenarioInput.SURFACE_PRODUCTS})
    assert registry.family_for("tritonloose") == "triton_loose"
    assert declared.consolidated_groups == {"peak_flood_depth": "/triton_loose/surface/summary"}
    assert declared.output_dir == "out_tritonloose"


def test_the_descriptor_states_the_four_license_gate_fields_itself():
    declared = registry.descriptor("tritonloose")
    assert tuple(p.program for p in declared.license_declaration.programs) == ("TRITON", "EPA SWMM")
    assert declared.realizes_masked_cells is False
    assert declared.footprint_treatments == _triton_family.FOOTPRINT_TREATMENTS
    assert declared.prebuilt_contents == frozenset()


def test_the_existing_triton_descriptor_is_unchanged_by_the_subclass():
    declared = registry.descriptor("triton")
    assert declared.prebuilt_contents == {"surface_products"}
    assert declared.output_dir == "out_triton"
    assert registry.family_for("triton") == "triton_only"


def test_preflight_refuses_a_prebuilt_directory_entry_for_tritonloose(tmp_path):
    result = preflight(analysis_cfg({"tritonloose": entry(tmp_path)}, "tritonloose"))
    assert [error.field for error in result.errors] == ["analysis.prebuilt_model_directories[tritonloose]"]


def test_the_family_record_names_path_fields_that_exist():
    family = _triton_family.family_for("tritonloose")
    fields = set(ScenarioPaths.__dataclass_fields__)
    for attr in (
        family.raw_out_dir_attr,
        family.series_attr,
        family.summary_attr,
        family.performance_attr,
        family.performance_summary_attr,
        registry.descriptor("tritonloose").performance_summary_path,
    ):
        assert attr in fields, attr
    assert family.mode == "triton_loose"


def test_scenario_paths_declares_the_seven_adapter_owned_fields_and_none_when_disabled(tmp_path):
    """The flooding source's five paths are the core's (DR-15), so tritonloose declares the other seven."""
    kwargs = dict(sim_folder=tmp_path / "sim", processed_output_folder=tmp_path / "proc", out_type="zarr", system=None)
    on = registry.scenario_paths("tritonloose", enabled=True, **kwargs)
    off = registry.scenario_paths("tritonloose", enabled=False, **kwargs)
    assert set(on.fields) == set(off.fields)
    assert len(on.fields) == 7
    assert set(on.fields) <= set(ScenarioPaths.__dataclass_fields__)
    assert all(value is None for value in off.fields.values())
    assert all(value is not None for value in on.fields.values())
    assert on.fields["tritonloose_cfg"] == tmp_path / "sim" / "TRITON_loose.cfg"
    assert on.fields["out_tritonloose"] == tmp_path / "sim" / "out_tritonloose"
    assert on.directories == (tmp_path / "sim" / "out_tritonloose",)
    assert not FLOODING_FIELDS & set(on.fields)


# --- AC-A-3: the shared TRITON-only build ------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("enabled", "attr", "expected"),
    [
        (("tritonloose",), BUILD_ATTR, True),
        (("triton",), BUILD_ATTR, True),
        (("triton", "tritonloose"), BUILD_ATTR, True),
        (("swmm",), BUILD_ATTR, False),
        (("tritonswmm",), BUILD_ATTR, False),
        (("swmm",), "compilation_swmm_successful", True),
        (None, BUILD_ATTR, True),
    ],
)
def test_build_needed_reads_the_enabled_descriptors(enabled, attr, expected):
    assert build_needed(SimpleNamespace(enabled_adapter_keys=enabled), attr) is expected


def test_compile_flag_is_shared_by_triton_and_tritonloose():
    flag = setup_workflow._compile_flag
    assert flag("tritonloose") == flag("triton") == "--compile-triton-only"
    args = SimpleNamespace(compile_triton_only=True, compile_triton_swmm=False, compile_swmm=False)
    assert setup_workflow._requested_builds(args) == frozenset({"triton", "tritonloose"})


def test_compile_flag_parser_builds_with_tritonloose_registered(monkeypatch, capsys):
    """argparse refuses a repeated flag at build time, so a clean ``--help`` is the check.

    ``main`` turns the help exit into a return of 2 after printing the help text.
    """
    monkeypatch.setattr(sys, "argv", ["setup_workflow", "--help"])
    assert setup_workflow.main() == 2
    listed = [line for line in capsys.readouterr().out.splitlines() if line.strip().startswith("--compile-triton-only")]
    assert len(listed) == 1


class _System(SimpleNamespace):
    """A stand-in that carries only the compile surface the provision acts read."""

    def __init__(self, enabled):
        super().__init__(
            enabled_adapter_keys=enabled,
            compile_calls=[],
            compilation_triton_only_successful=True,
            compilation_triton_only_cpu_successful=True,
            compilation_triton_only_gpu_successful=True,
            gpu_compilation_backend=None,
        )

    def compile_TRITON_only(self, **kwargs):
        self.compile_calls.append(kwargs)


def _args(**overrides):
    values = dict(
        compile_triton_only=True,
        compile_triton_swmm=False,
        compile_swmm=False,
        recompile_if_already_done=False,
        hpc_system_config=None,
    )
    return SimpleNamespace(**{**values, **overrides})


def test_compile_flag_builds_for_a_tritonloose_only_system():
    system = _System(("tritonloose",))
    assert setup_workflow._provision(system, _args()) == 0
    assert len(system.compile_calls) == 1


def test_compile_flag_builds_once_when_triton_and_tritonloose_share_the_build():
    system = _System(("triton", "tritonloose"))
    assert setup_workflow._provision(system, _args(recompile_if_already_done=True)) == 0
    assert len(system.compile_calls) == 1
    assert system.compile_calls[0]["recompile_if_already_done_successfully"] is True
    assert "triton" not in system.requested_builds
    assert "tritonloose" not in system.requested_builds


def test_compile_flag_leaves_an_unrelated_requested_build_in_place():
    """Only the keys that share the finished build leave ``requested_builds``."""
    system = _System(("triton", "tritonloose"))
    setup_workflow._provision(system, _args(compile_swmm=True))
    assert system.requested_builds == frozenset({"swmm"})


def test_a_tritonloose_provision_asserts_the_tier_when_not_requested():
    system = _System(("tritonloose",))
    registry.get("tritonloose").provision(system)
    assert system.compile_calls == []
    system.compilation_triton_only_successful = False
    with pytest.raises(ValueError, match="TRITON-only has not been compiled"):
        registry.get("tritonloose").provision(system)


# --- AC-A-4: the launch ------------------------------------------------------------------------------------------


class _Field:
    def __init__(self, value=None):
        self.value = value

    def get(self):
        return self.value

    def set(self, value):
        self.value = value


def _run(tmp_path):
    logs: dict[str, SimpleNamespace] = {}

    def get_log(key):
        return logs.setdefault(key, SimpleNamespace(force_rerun_pending=_Field(False), triton_launch_settings=_Field()))

    paths = SimpleNamespace(
        sim_folder=tmp_path,
        triton_cfg=tmp_path / "TRITON.cfg",
        tritonloose_cfg=tmp_path / "TRITON_loose.cfg",
        sim_triton_executable=tmp_path / "build_triton" / "triton.exe",
        sim_tritonloose_executable=tmp_path / "build_tritonloose" / "triton.exe",
    )
    run = SimpleNamespace(
        _scenario=SimpleNamespace(scen_paths=paths, get_log=get_log),
        _analysis=SimpleNamespace(cfg_analysis=SimpleNamespace(run_mode="serial"), cfg_hpc_system=None),
    )
    return run, logs


@pytest.fixture
def launch_env(monkeypatch):
    import hhemt.run_simulation as run_simulation

    monkeypatch.setattr(
        run_simulation, "triton_launch_env", lambda *a, **k: ({"OMP_NUM_THREADS": 1}, {"mode": "serial"})
    )
    monkeypatch.setattr(triton_module, "_cray_abi_module", lambda analysis: None)


def test_tritonloose_compose_launch_runs_its_own_cfg_under_its_own_key(tmp_path, launch_env):
    run, logs = _run(tmp_path)
    (description,) = tritonloose_module.TritonLooseAdapter().compose_launch(
        run, pickup_where_leftoff=False, executable="exe"
    )
    assert description.arguments == (str(tmp_path / "TRITON_loose.cfg"),)
    assert description.gpu_guard_record_key == "tritonloose"
    assert logs["tritonloose"].triton_launch_settings.get() == {
        "cfg": {"mode": "serial"},
        "env": {"OMP_NUM_THREADS": 1},
    }
    assert "triton" not in logs


def test_triton_compose_launch_still_runs_the_triton_cfg_under_the_triton_key(tmp_path, launch_env):
    run, logs = _run(tmp_path)
    (description,) = triton_module.TritonAdapter().compose_launch(run, pickup_where_leftoff=False, executable="exe")
    assert description.arguments == (str(tmp_path / "TRITON.cfg"),)
    assert description.gpu_guard_record_key == "triton"
    assert "tritonloose" not in logs


@pytest.mark.parametrize("key", ["triton", "tritonloose", "tritonswmm", "swmm"])
def test_each_registered_adapter_returns_exactly_one_named_stage(tmp_path, launch_env, key):
    """DR-1: the four registered adapters return a one-stage chain, and judge_completion ignores the index."""
    run, _logs = _run(tmp_path)
    paths = run._scenario.scen_paths
    paths.triton_swmm_cfg = tmp_path / "TRITON_SWMM.cfg"
    paths.swmm_full_inp = tmp_path / "full.inp"
    paths.swmm_full_rpt_file = tmp_path / "full.rpt"
    paths.swmm_full_out_file = tmp_path / "full.out"
    adapter = registry.get(key)
    stages = adapter.compose_launch(run, pickup_where_leftoff=False, executable="exe")
    assert base.validate_stage_chain(stages) is stages
    assert len(stages) == 1
    assert stages[0].executable == "exe"
    assert stages[0].image is None
    assert tuple(inspect.signature(adapter.judge_completion).parameters) == ("run", "stage")


def test_host_executable_reads_the_adapters_own_executable_field(tmp_path):
    run, _ = _run(tmp_path)
    assert tritonloose_module.TritonLooseAdapter().host_executable(run) == tmp_path / "build_tritonloose" / "triton.exe"
    assert triton_module.TritonAdapter().host_executable(run) == tmp_path / "build_triton" / "triton.exe"


def test_the_loose_adapter_reads_its_output_directory_from_its_descriptor(tmp_path):
    run, _ = _run(tmp_path)
    run._scenario.scen_paths.out_tritonloose = tmp_path / "out_tritonloose"
    adapter = tritonloose_module.TritonLooseAdapter()
    assert adapter.output_dir(run) == tmp_path / "out_tritonloose"
    assert Path(adapter.hotstart_cfg_dir(run)) == tmp_path / "out_tritonloose" / "cfg"
