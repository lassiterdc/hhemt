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
import yaml

from hhemt.scenario import TRITONSWMM_scenario
from hhemt.sif.pins import resolve_full_sha
from tests._failing_fixture_helpers import construct_analysis_from_paths, prepare_clone_dir

pytestmark = pytest.mark.rivanna_only

#: key -> (ScenarioPaths cfg attribute, ScenarioPaths raw output folder attribute)
_ARMS = {"triton": ("triton_cfg", "out_triton"), "tritonswmm": ("triton_swmm_cfg", "out_tritonswmm")}


def _max_depth(raw_out_dir) -> float:
    files = sorted(raw_out_dir.rglob("MH_*"))
    assert files, f"no maximum-depth output under {raw_out_dir}"
    depths = []
    for f in files:
        # output_format=BIN: float64 values, the first two the grid dimensions (y, x), the rest the cells
        data = np.fromfile(f, dtype=np.float64)
        assert data.size == 2 + int(data[0]) * int(data[1]), f"{f} is not a (y, x) binary grid"
        depths.append(float(np.nanmax(data[2:])))
    return max(depths)


@pytest.mark.parametrize("key", sorted(_ARMS))
def test_solver_reads_the_zone_map_completes_with_non_zero_depth(
    key, synth_all_models_analysis_cached, tritonswmm_cpu_compiled, triton_only_cpu_compiled, tmp_path, capsys
) -> None:
    """Simulation-bearing because: only the real solver shows it reads the zone map and computes non-zero depth."""
    cfg_attr, out_attr = _ARMS[key]
    # The settings go into the cloned YAMLs BEFORE the analysis is constructed: scenario preparation runs in a
    # subprocess that reloads configuration from disk, so an in-memory assignment never reaches the cfg writer.
    # fresh_run: an earlier test's completion record on the shared case would make the run below skip the solver.
    paths = prepare_clone_dir(synth_all_models_analysis_cached, tmp_path, fresh_run=True)
    ana = yaml.safe_load(paths["analysis_yaml"].read_text())
    ana.update(
        adapter_keys=[key], runoff_source="rain_on_grid", run_mode="serial", n_mpi_procs=1, n_omp_threads=1, n_gpus=0
    )
    paths["analysis_yaml"].write_text(yaml.safe_dump(ana, sort_keys=False))
    sysc = yaml.safe_load(paths["system_yaml"].read_text())
    sysc["rain_on_grid_outside_rate_mm_per_hr"] = 0.0
    paths["system_yaml"].write_text(yaml.safe_dump(sysc, sort_keys=False))
    analysis = construct_analysis_from_paths(paths)
    cfg_system = analysis._system.cfg_system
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
