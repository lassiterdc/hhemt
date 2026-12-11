"""AC-C3-2 / DR-8 confirmation: TRITON and TRITON-SWMM read ``runoff_map`` and ``runoff_filename`` of a real zone map,
complete, and leave non-zero surface depth.

VENUE: Rivanna scratch only (``rivanna_only``; it executes the solver). Each run prepares one scenario of the
synthetic case under ``runoff_source=rain_on_grid``, asserts the cfg it wrote carries the three runoff keys as one
unit, runs the solver, requires its log to report completion and requires the raw maximum-depth output to hold a
positive cell. A pass at a commit is the evidence for adding that full SHA to
``_triton_family.CONFIRMED_RAIN_ON_GRID_COMMITS``; the test prints the SHA and does not add it.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
import pytest

from hhemt.scenario import TRITONSWMM_scenario
from hhemt.sif.pins import resolve_full_sha
from tests._failing_fixture_helpers import clone_analysis_to_tmp

pytestmark = pytest.mark.rivanna_only

#: key -> (ScenarioPaths cfg attribute, ScenarioPaths raw output folder attribute)
_ARMS = {"triton": ("triton_cfg", "out_triton"), "tritonswmm": ("triton_swmm_cfg", "out_tritonswmm")}


def _max_depth(raw_out_dir) -> float:
    files = sorted(raw_out_dir.rglob("MH_*"))
    assert files, f"no maximum-depth output under {raw_out_dir}"
    return max(float(np.nanmax(np.loadtxt(f, ndmin=2))) for f in files)


@pytest.mark.parametrize("key", sorted(_ARMS))
def test_solver_reads_the_zone_map_completes_with_non_zero_depth(
    key, synth_all_models_analysis_cached, tritonswmm_cpu_compiled, triton_only_cpu_compiled, tmp_path, capsys
) -> None:
    cfg_attr, out_attr = _ARMS[key]
    analysis = clone_analysis_to_tmp(synth_all_models_analysis_cached, tmp_path)
    cfg_analysis, cfg_system = analysis.cfg_analysis, analysis._system.cfg_system
    cfg_analysis.adapter_keys = [key]
    cfg_analysis.runoff_source = "rain_on_grid"
    cfg_analysis.run_mode = "serial"
    cfg_analysis.n_mpi_procs = 1
    cfg_analysis.n_omp_threads = 1
    cfg_analysis.n_gpus = 0
    cfg_system.rain_on_grid_outside_rate_mm_per_hr = 0.0
    assert cfg_system.subcatchment_raingage_mapping is not None, "the synthetic case must map subcatchments to gauges"
    gauges = pd.read_csv(cfg_system.subcatchment_raingage_mapping)[
        cfg_system.subcatchment_raingage_mapping_gage_id_colname
    ].nunique()

    analysis._system.process_system_level_inputs(overwrite_outputs_if_already_created=True)
    for launcher in analysis.retrieve_prepare_scenario_launchers(
        overwrite_scenario_if_already_set_up=True, rerun_swmm_hydro_if_outputs_exist=True
    ):
        launcher()

    scenario = TRITONSWMM_scenario(0, analysis)
    cfg_text = getattr(scenario.scen_paths, cfg_attr).read_text()
    assert re.search(rf"^num_runoffs={gauges + 1}$", cfg_text, flags=re.MULTILINE)
    assert re.search(r'^runoff_filename=".+rain_rates\.txt"$', cfg_text, flags=re.MULTILINE)
    zone_map = re.search(r'^runoff_map="(.+)"$', cfg_text, flags=re.MULTILINE)
    assert zone_map is not None
    assert zone_map.group(1).endswith("zones.asc")

    analysis._run_sim(0, False, False, "TRITON", 0, model_type=key)
    assert scenario.model_run_completed(key)
    assert _max_depth(getattr(scenario.scen_paths, out_attr)) > 0, f"{key} left no surface depth under rain_on_grid"

    sha = resolve_full_sha(cfg_system.TRITONSWMM_software_directory, str(cfg_system.TRITONSWMM_branch_key))
    with capsys.disabled():
        print(f"\n{key}: rain_on_grid confirmed at {sha}; add it to CONFIRMED_RAIN_ON_GRID_COMMITS")
