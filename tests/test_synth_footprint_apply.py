"""AC-F2-2: a synthetic TRITON analysis with a footprint layer and ``raise_by_height`` completes, and its run reads the
adapter-owned DEM.

Runs the compiled TRITON binary, so it belongs to the compile tier (Rivanna scratch). The footprint is a 3 x 3 block of
target cells in the high north-west corner of the synthetic DEM, aligned to the 10 m cells so that exactly nine cells
reach the area fraction 1.0.
"""

from pathlib import Path

import geopandas as gpd
import numpy as np
import pytest
import rasterio
from shapely.geometry import box

import tests.utils_for_testing as tst_ut
from tests.fixtures.surface_stanza import surface_stanza
from tests.fixtures.synthetic_model import DEFAULT_PARAMS, get_or_build_synthetic_case
from tests.fixtures.test_case_builder import _TEST_RUNS_ROOT_OVERRIDE_ENV, retrieve_synth_TRITON_SWMM_test_case

pytestmark = [
    pytest.mark.requires_snakemake_subprocess,
    pytest.mark.slow,
    pytest.mark.compile_tier,
    # The run executes TRITON-only. Skips without cmake+mpic++; HARD-FAILS under HHEMT_REQUIRE_COMPILE_TIER=1.
    pytest.mark.usefixtures("tritonswmm_cpu_compiled", "triton_only_cpu_compiled"),
]

HEIGHT_M = 5.0
COVERED_CELLS = 9


def _grid(path: Path) -> np.ndarray:
    """The cell values of an ESRI-ASCII DEM, header skipped."""
    return np.loadtxt(path, skiprows=6)


def _cfg_value(path: Path, key: str) -> str:
    """The value of the one active ``key=value`` line of a TRITON cfg, one pair of quotes removed."""
    for line in Path(path).read_text().splitlines():
        text = line.strip()
        if text.startswith(f"{key}=") or text.startswith(f"{key} ="):
            return text.partition("=")[2].strip().strip('"')
    raise AssertionError(f"{path} has no {key} line")


def test_a_triton_run_reads_the_adapter_owned_treated_dem(tmp_path, monkeypatch):
    """Simulation-bearing because: only a real TRITON run shows the solver reads the adapter-owned treated DEM."""
    monkeypatch.setenv(_TEST_RUNS_ROOT_OVERRIDE_ENV, str(tmp_path))
    artifacts = get_or_build_synthetic_case(DEFAULT_PARAMS, source_raster=None)
    with rasterio.open(artifacts.dem) as dem:
        left, top = dem.bounds.left, dem.bounds.top
    buildings = tmp_path / "buildings.gpkg"
    cell = DEFAULT_PARAMS.cell_size_m
    gpd.GeoDataFrame(
        geometry=[box(left, top - 3 * cell, left + 3 * cell, top)], crs=f"EPSG:{DEFAULT_PARAMS.epsg}"
    ).to_file(buildings)
    # additional_system_configs replaces the builder's whole stanza, and the builder's default system configures a
    # land cover raster, so the replacement states the roughness policy the builder stated for it.
    stanza = surface_stanza(
        artifacts.dem, horizontal_epsg=DEFAULT_PARAMS.epsg, roughness_unsupported={"method": "refuse"}
    )
    stanza["footprints"] = {"path": str(buildings), "data_year": "2019/2019"}

    analysis = retrieve_synth_TRITON_SWMM_test_case(
        analysis_name="synth_footprint_apply",
        adapter_keys=("triton",),
        start_from_scratch=True,
        additional_system_configs={"surface_preparation": stanza},
        additional_analysis_configs={
            "footprint_treatment": {"kind": "raise_by_height", "height_m": HEIGHT_M, "area_fraction_threshold": 0.5}
        },
    ).analysis

    analysis.run()
    tst_ut.assert_analysis_workflow_completed_successfully(analysis)

    system_file = Path(analysis._system.sys_paths.dem_processed)
    adapter_file = Path(analysis.analysis_paths.analysis_dir) / "adapter_inputs" / "triton" / system_file.name
    assert adapter_file.exists()
    difference = _grid(adapter_file) - _grid(system_file)
    assert np.count_nonzero(difference) == COVERED_CELLS
    np.testing.assert_allclose(difference[difference != 0], HEIGHT_M)

    for event_iloc in analysis.df_sims.index:
        cfg = analysis._retrieve_sim_runs(event_iloc)._scenario.scen_paths.triton_cfg
        assert Path(_cfg_value(cfg, "dem_filename")) == adapter_file
