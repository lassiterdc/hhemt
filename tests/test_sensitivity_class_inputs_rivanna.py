"""RC2: run explicitly on Rivanna scratch, never in the local workstation acceptance selection.

Each counterfactual is prepared at the SAME private destination, sequentially, so
this is a byte comparison of solver inputs, not a comparison of output-location
spelling. Both configurations are frozen before either preparation. No paths or
input lines are normalized, and no solver-input difference is excluded.
"""

from types import SimpleNamespace

import pytest
import yaml

from hhemt.adapters import registry
from hhemt.adapters.base import ScenarioInput
from hhemt.scenario import TRITONSWMM_scenario
from hhemt.sensitivity_classes import build_class_table
from hhemt.swmm_runnable import _parse, _render, _tokens
from tests._failing_fixture_helpers import clone_analysis_to_tmp


def _runoff_source_name(key):
    """The runoff source ``key`` reads under the default ``swmm_hydrographs`` selection."""
    return registry.descriptor(key).runoff_sources["swmm_hydrographs"]


def _outfall_only_through_hydrology(key):
    """True for an adapter whose only outfall-sensitive input is the hydrology runoff source (no translated role)."""
    descriptor = registry.descriptor(key)
    return (
        descriptor.accepts_input(ScenarioInput.SURFACE_PRODUCTS)
        and not descriptor.translated_swmm_sections
        and _runoff_source_name(key) == "hydrology"
    )


def _snapshot(analysis, key):
    paths = TRITONSWMM_scenario(0, analysis).scen_paths
    descriptor = registry.descriptor(key)
    selected = []
    if descriptor.accepts_input(ScenarioInput.SURFACE_PRODUCTS):
        if _runoff_source_name(key) == "flooding":
            selected.extend(
                [paths.tritonloose_cfg, paths.hyg_loose_timeseries, paths.hyg_loose_locs, paths.swmm_loose_inp]
            )
        else:
            selected.extend(
                [
                    paths.triton_swmm_cfg if descriptor.is_coupled else paths.triton_cfg,
                    paths.hyg_timeseries,
                    paths.hyg_locs,
                ]
            )
        for directory in (paths.extbc_dir, paths.dir_weather_datfiles):
            selected.extend(sorted(directory.rglob("*")))
    if descriptor.accepts_input(ScenarioInput.SWMM_NETWORK):
        selected.append(paths.swmm_hydraulics_inp if descriptor.is_coupled else paths.swmm_full_inp)
        selected.extend(sorted(paths.dir_weather_datfiles.rglob("*")))
    files = [p for p in selected if p is not None and p.is_file()]
    assert files, f"{key} produced no prepared inputs"
    return {str(p.relative_to(paths.sim_folder)): p.read_bytes() for p in files}


def _frozen_member(analysis):
    return SimpleNamespace(
        cfg_analysis=analysis.cfg_analysis.model_copy(deep=True),
        _system=SimpleNamespace(cfg_system=analysis._system.cfg_system.model_copy(deep=True)),
    )


def _prepare(analysis):
    analysis.analysis_config_yaml.write_text(yaml.safe_dump(analysis.cfg_analysis.model_dump(mode="json")))
    analysis._system.system_config_yaml.write_text(yaml.safe_dump(analysis._system.cfg_system.model_dump(mode="json")))
    analysis._system.process_system_level_inputs(overwrite_outputs_if_already_created=True)
    for launcher in analysis.retrieve_prepare_scenario_launchers(
        overwrite_scenario_if_already_set_up=True,
        rerun_swmm_hydro_if_outputs_exist=True,
    ):
        launcher()


@pytest.mark.parametrize("axis", ["surface", "coupling", "role-text", "outfalls"])
def test_class_rule_matches_prepared_inputs(
    axis,
    synth_all_models_analysis_cached,
    tritonswmm_cpu_compiled,
    triton_only_cpu_compiled,
    tmp_path,
):
    """Simulation-bearing because: it prepares real scenarios on compiled builds and compares their input files."""
    analysis = clone_analysis_to_tmp(synth_all_models_analysis_cached, tmp_path)
    analysis.cfg_analysis.adapter_keys = list(registry.keys())
    analysis.cfg_analysis.run_mode = "serial"
    analysis.cfg_analysis.n_mpi_procs = 1
    analysis.cfg_analysis.n_omp_threads = 1
    analysis.cfg_analysis.n_gpus = 0
    analysis.cfg_analysis.swmm_threads = 1
    analysis.cfg_analysis.swmm_standalone_threads = None
    analysis._system.cfg_system.toggle_use_constant_mannings = True
    analysis._system.cfg_system.constant_mannings = 0.03
    first = _frozen_member(analysis)
    if axis == "surface":
        analysis._system.cfg_system.constant_mannings = 0.06
    elif axis == "coupling":
        analysis.cfg_analysis.swmm_coupling_lag += 1
    elif axis == "role-text":
        source = analysis._system.cfg_system.SWMM_model
        sections = _parse(source.read_text())
        changed = False
        for section in sections:
            if section.name == "XSECTIONS":
                for i, line in enumerate(section.lines):
                    fields = _tokens(line)
                    if fields and not line.lstrip().startswith(";"):
                        fields[2] = str(float(fields[2]) * 1.1)
                        section.lines[i] = " ".join(fields) + "\n"
                        changed = True
                        break
                if changed:
                    break
        assert changed, "synthetic network has no cross-section to vary"
        variant = tmp_path / "network_detail.inp"
        variant.write_text(_render(sections))
        analysis._system.cfg_system.SWMM_model = variant
    else:
        sections = _parse(analysis._system.cfg_system.SWMM_model.read_text())
        outfalls = [
            fields[0]
            for section in sections
            if section.name == "OUTFALLS"
            for line in section.lines
            if (fields := _tokens(line)) and not line.lstrip().startswith(";")
        ]
        assert outfalls, "synthetic fixture has no outfall for the required counterfactual"
        analysis._system.cfg_system.swmm_outfalls_to_couple = [outfalls[0]]
    second = _frozen_member(analysis)
    table = build_class_table({"first": first, "second": second}, analysis.cfg_analysis)
    snapshots = []
    for member in (first, second):
        analysis.cfg_analysis = member.cfg_analysis.model_copy(deep=True)
        analysis._system.cfg_system = member._system.cfg_system.model_copy(deep=True)
        _prepare(analysis)
        snapshots.append({key: _snapshot(analysis, key) for key in table.adapter_keys})
    # DR-13: a shared pair must have identical prepared inputs (soundness); a head is only a conservative split.
    # The hydrology role converts the listed outfall to a junction and drops conduits, and the hyg inputs skip only
    # nodes still listed as outfalls, so triton's inputs can differ only when a subcatchment drains into the
    # converted outfall. Without such a subcatchment the split is conservative and the inputs must be identical.
    converted = {name.lower() for name in analysis._system.cfg_system.swmm_outfalls_to_couple}
    drains_to_converted = any(
        (fields := _tokens(line)) and len(fields) > 2 and fields[2].lower() in converted
        for section in _parse(first._system.cfg_system.SWMM_model.read_text())
        if section.name == "SUBCATCHMENTS"
        for line in section.lines
        if not line.lstrip().startswith(";")
    )
    for key in table.adapter_keys:
        pair = table.pair("second", key)
        assert pair.status != "skipped"
        equal = snapshots[0][key] == snapshots[1][key]
        if pair.status == "shared":
            assert equal, (axis, key, pair)
        elif axis == "outfalls" and _outfall_only_through_hydrology(key):
            assert equal or drains_to_converted, (axis, key, pair)
        else:
            assert equal == (pair.status == "shared"), (axis, key, pair)
    if axis == "outfalls":
        assert table.pair("second", "triton").status == "head"
