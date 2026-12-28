"""System-setup validation reads each sensitivity member's own system rasters.

A sensitivity master whose rows overlay ``system.target_dem_resolution`` runs on systems
whose processed DEM and Manning's rasters carry those rows' resolutions. The master's own
``analysis._system`` may name a resolution no member uses (a 3.5 m master with 1.75 m
members, as in the verification grid runs), so ``check_system_setup`` must not open the
master's raster paths. Before the fix it read ``analysis._system`` and raised a raster
read error for the never-written master DEM, failing the ``export_scenario_status`` rule
after every simulation had finished.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from hhemt.analysis_validation import check_system_setup
from hhemt.system import TRITONSWMM_system

pytestmark = pytest.mark.contract("member-system-setup-check")


def _system_yaml(analysis, tmp_path: Path, resolution: float) -> Path:
    """Copy the synth system config into ``tmp_path`` at one target resolution."""
    src = Path(analysis._system.system_config_yaml)
    cfg = yaml.safe_load(src.read_text())
    cfg["system_directory"] = str(tmp_path / "system")
    cfg["TRITONSWMM_software_directory"] = str(tmp_path / "software")
    cfg["target_dem_resolution"] = resolution
    dst = tmp_path / f"system_{resolution}.yaml"
    dst.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return dst


def _write_raster_pair(system) -> None:
    """Write the member's processed DEM and Manning's raster in the TRITON ASCII layout."""
    dem_path = Path(system.sys_paths.dem_processed)
    mannings_path = Path(system.sys_paths.mannings_processed)
    dem_path.parent.mkdir(parents=True, exist_ok=True)
    rows = "\n".join(" ".join("1" for _ in range(4)) for _ in range(4))
    header = (
        "ncols 4\n"
        "nrows 4\n"
        "xllcorner 0.0\n"
        "yllcorner 0.0\n"
        f"cellsize {system.cfg_system.target_dem_resolution}\n"
        "NODATA_value -9999\n"
    )
    dem_path.write_text(header + rows + "\n")
    # The processed Manning's grid ships without a spatial header; the toolkit splices the DEM's on.
    mannings_path.write_text(rows + "\n")


def _sweep(master_system, member_system) -> SimpleNamespace:
    """A master whose one row runs on ``member_system`` and whose member directory is already removed."""
    target = SimpleNamespace(system=member_system, member_systems={}, analysis_ids=["dorian_1p75m"])
    return SimpleNamespace(
        cfg_analysis=SimpleNamespace(toggle_sensitivity_analysis=True, execution_environment="container"),
        _system=master_system,
        sensitivity=SimpleNamespace(members={}, unique_system_targets=[target]),
    )


def test_system_setup_reads_the_member_resolution_when_the_master_raster_is_absent(
    synth_multi_sim_builder, tmp_path
) -> None:
    """A 3.5 m master with a 1.75 m only member passes system setup, reading the member's rasters."""
    master_system = TRITONSWMM_system(_system_yaml(synth_multi_sim_builder, tmp_path, 3.5))
    member_system = TRITONSWMM_system(_system_yaml(synth_multi_sim_builder, tmp_path, 1.75))
    assert not Path(master_system.sys_paths.dem_processed).exists()
    assert not Path(master_system.sys_paths.mannings_processed).exists()
    _write_raster_pair(member_system)

    result = check_system_setup(_sweep(master_system, member_system))

    assert result.passed, result.details
    assert result.summary == "System setup OK"


def test_system_setup_still_judges_the_systems_of_removed_members(synth_multi_sim_builder, tmp_path) -> None:
    """With every member removed after consolidation, a missing member raster still fails the check."""
    master_system = TRITONSWMM_system(_system_yaml(synth_multi_sim_builder, tmp_path, 3.5))
    member_system = TRITONSWMM_system(_system_yaml(synth_multi_sim_builder, tmp_path, 1.75))

    result = check_system_setup(_sweep(master_system, member_system))

    assert not result.passed
    assert {"detail": "member_dorian_1p75m: DEM not created"} in result.details
