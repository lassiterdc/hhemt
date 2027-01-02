"""AC-K2-1 review: a runner's process must read the same terrain as the setup that built the geometry."""

import pytest
import yaml

from hhemt import analysis as analysis_module
from hhemt.adapters import _hecras_family as family
from hhemt.adapters import registry
from hhemt.analysis import TRITONSWMM_analysis
from hhemt.surface.config import RaiseByHeight
from hhemt.validation import RunningIdentity
from tests.test_hecras_adapter_terrain import prepared  # noqa: F401
from tests.test_surface_storage_fill import _system, terrain  # noqa: F401

pytestmark = pytest.mark.contract("hecras-adapter-terrain")


def _analysis_yaml(tmp_path):
    """A minimal analysis config that raises footprints 2 m, as the `prepared` fixture's setup does."""
    events = tmp_path / "events.csv"
    events.write_text("event_index\n0\n")
    weather = tmp_path / "weather.nc"
    weather.write_bytes(b"")
    path = tmp_path / "analysis.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "analysis_id": "analysis",
                "adapter_keys": ["hecras2d"],
                "weather_event_indices": ["event_index"],
                "weather_events_to_simulate": str(events),
                "weather_timeseries": str(weather),
                "weather_time_series_timestep_dimension_name": "time",
                "rainfall_units": "mm/hr",
                "run_mode": "serial",
                "toggle_sensitivity_analysis": False,
                "toggle_external_boundaries": False,
                "hydraulic_timestep_s": 1.0,
                "TRITON_reporting_timestep_s": 10,
                "open_boundaries": 0,
                "weather_time_series_spatial_mean_rainfall_datavar": "rain",
                "multi_sim_run_method": "local",
                "local_cpu_cores_for_workflow": 1,
                "footprint_treatment": RaiseByHeight(
                    kind="raise_by_height", area_fraction_threshold=0.5, height_m=2
                ).model_dump(),
                "manhole_diameter": 1.2,
                "manhole_loss_coefficient": 0.1,
                "TRITON_courant_number": 0.5,
                "TRITON_hextra_m": 0.001,
                "report": {},
                "hhemt_sha": "a" * 40,
                "toggle_consolidate_timeseries": False,
                "timeseries_keep_triton_gridded": None,
            }
        )
    )
    return path


def test_a_runner_process_names_the_same_shared_build_as_setup(prepared, tmp_path, monkeypatch):  # noqa: F811
    identity = RunningIdentity(sha="a" * 40, shape="checkout", dirty=False)
    monkeypatch.setattr(analysis_module, "running_identity", lambda: identity)
    setup_system, _ = prepared
    adapter = registry.get("hecras2d")
    built = adapter.shared_stamp_extra(setup_system)

    # The prepare, simulate, process and consolidate runners construct the system, then the analysis, and no more.
    system = _system(tmp_path, setup_system.cfg_system, ("hecras2d",))
    TRITONSWMM_analysis(_analysis_yaml(tmp_path), system, skip_log_update=True)

    assert adapter.shared_stamp_extra(system) == built
    assert family.adapter_terrain(system, "hecras2d").values[0, 0] == 10
