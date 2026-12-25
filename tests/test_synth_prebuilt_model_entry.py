"""AC-L5-2: a prebuilt model directory copied unchanged from a prepared run's TRITON inputs reproduces that run (DR-15).

Runs the compiled TRITON binary twice, so it belongs to the compile tier (Rivanna scratch); it is not run on the
local workstation. The first run is the reference: its system-level ``elevation_{res}.dem`` and ``mannings_{res}.dem``
are the prepared TRITON inputs. The prebuilt directory holds byte copies of exactly those files, and the second analysis
names it for ``triton``. The test then requires, for every scenario of the second run:

- the cfg's ``dem_filename`` (and ``n_infile``, unless Manning's is constant) names a file under the scenario's
  ``prebuilt_surface`` folder, so the run read the copy and not the system file;
- those copies are byte-identical to the reference run's prepared files;
- the consolidated depth arrays of the second run equal the reference run's, group by group.
"""

from pathlib import Path

import pytest
import xarray as xr

import tests.utils_for_testing as tst_ut
from hhemt.adapters import registry
from tests.fixtures.synthetic_model import DEFAULT_PARAMS, get_or_build_synthetic_case
from tests.fixtures.test_case_builder import _TEST_RUNS_ROOT_OVERRIDE_ENV, retrieve_synth_TRITON_SWMM_test_case

pytestmark = [
    pytest.mark.requires_snakemake_subprocess,
    pytest.mark.slow,
    pytest.mark.compile_tier,
    # The run executes TRITON-only. Skips without cmake+mpic++; HARD-FAILS under HHEMT_REQUIRE_COMPILE_TIER=1.
    pytest.mark.usefixtures("tritonswmm_cpu_compiled", "triton_only_cpu_compiled"),
]


def _cfg_value(path: Path, key: str) -> str:
    """The value of the one active ``key=value`` line of a TRITON cfg, one pair of quotes removed."""
    for line in Path(path).read_text().splitlines():
        text = line.strip()
        if text.startswith(f"{key}=") or text.startswith(f"{key} ="):
            return text.partition("=")[2].strip().strip('"')
    raise AssertionError(f"{path} has no {key} line")


def _depth_groups(analysis) -> dict[str, xr.Dataset]:
    """The consolidated peak-flood-depth group of the adapter ``triton``, loaded, keyed by its tree path."""
    group = registry.descriptor("triton").consolidated_groups["peak_flood_depth"]
    tree = xr.open_datatree(analysis.analysis_paths.analysis_datatree_zarr, engine="zarr", consolidated=True)
    dataset = tree[group].to_dataset().load()
    assert dataset.data_vars, f"control: {group} holds the consolidated depth arrays"
    return {group: dataset}


def test_a_prebuilt_copy_of_a_prepared_runs_triton_inputs_reproduces_that_run(tmp_path, monkeypatch):
    """Simulation-bearing because: it runs real TRITON analyses and compares their prepared inputs and results."""
    monkeypatch.setenv(_TEST_RUNS_ROOT_OVERRIDE_ENV, str(tmp_path))
    get_or_build_synthetic_case(DEFAULT_PARAMS, source_raster=None)

    reference = retrieve_synth_TRITON_SWMM_test_case(
        analysis_name="synth_prebuilt_reference", adapter_keys=("triton",), start_from_scratch=True
    ).analysis
    reference.run()
    tst_ut.assert_analysis_workflow_completed_successfully(reference)
    system = reference._system
    prepared = [Path(system.sys_paths.dem_processed)]
    if not system.cfg_system.toggle_use_constant_mannings:
        prepared.append(Path(system.sys_paths.mannings_processed))
    assert all(path.is_file() for path in prepared), "control: the reference run prepared the TRITON inputs"
    reference_bytes = {path.name: path.read_bytes() for path in prepared}
    reference_depth = _depth_groups(reference)

    prebuilt = tmp_path / "prebuilt"
    prebuilt.mkdir()
    for path in prepared:
        (prebuilt / path.name).write_bytes(reference_bytes[path.name])

    # The entry is written into analysis_config.yaml: the scenario-preparation rule loads that file in its own
    # process, so an attribute set on the in-memory config never reaches the cfg the solver reads.
    candidate = retrieve_synth_TRITON_SWMM_test_case(
        analysis_name="synth_prebuilt_model_entry",
        adapter_keys=("triton",),
        start_from_scratch=True,
        additional_analysis_configs={
            "prebuilt_model_directories": {
                "triton": {
                    "path": str(prebuilt),
                    "dataset_licenses": [{"dataset": "synthetic terrain", "license": "CC0-1.0"}],
                }
            }
        },
    ).analysis
    candidate.run()
    tst_ut.assert_analysis_workflow_completed_successfully(candidate)

    assert list(candidate.df_sims.index) == list(reference.df_sims.index)
    for event_iloc in candidate.df_sims.index:
        cfg = candidate._retrieve_sim_runs(event_iloc)._scenario.scen_paths.triton_cfg
        copies = cfg.parent / "prebuilt_surface"
        assert Path(_cfg_value(cfg, "dem_filename")).parent == copies
        if len(prepared) > 1:
            assert Path(_cfg_value(cfg, "n_infile")).parent == copies
        for name, content in reference_bytes.items():
            assert (copies / name).read_bytes() == content, f"{name} was not copied unchanged"

    candidate_depth = _depth_groups(candidate)
    assert candidate_depth.keys() == reference_depth.keys()
    for group, dataset in reference_depth.items():
        xr.testing.assert_allclose(candidate_depth[group], dataset, rtol=0, atol=0)
