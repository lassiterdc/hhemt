"""Tests for the F2-introduced `analysis_config.report` field (R7, R12)."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from hhemt.config.analysis import analysis_config
from hhemt.config.loaders import yaml_to_model


def _minimum_valid_cfg_analysis_dict(stub_root: Path) -> dict:
    """Return the smallest dict that satisfies analysis_config's required
    fields. Paths point at stub files under `stub_root` that the caller has
    already created. Mirrors the structure of
    `tests/fixtures/bundles/multi_sim/cfg_analysis.yaml` minus the report block.
    """
    return {
        "analysis_id": "single_sim_test",
        # The model selection is the analysis's adapter list (layout 35, ADR-4); schema-shape tests
        # only need a non-empty list, and the historical default is every registered adapter.
        "adapter_keys": ["triton", "tritonswmm", "swmm"],
        "weather_event_indices": ["event_index"],
        "weather_timeseries": str(stub_root / "weather.nc"),
        "weather_time_series_timestep_dimension_name": "time",
        "weather_time_series_spatial_mean_rainfall_datavar": "RG",
        "rainfall_units": "mm/hr",
        "run_mode": "serial",
        "n_mpi_procs": 1,
        "n_omp_threads": 1,
        "n_gpus": 0,
        "n_nodes": 1,
        "multi_sim_run_method": "local",
        "local_cpu_cores_for_workflow": 2,
        "mem_gb_per_cpu": 2,
        "hpc_mem_allocation_for_sim_output_processing_mb": 12000,
        "hpc_mem_allocation_for_analysis_output_consolidation_mb": 12000,
        "toggle_sensitivity_analysis": False,
        "toggle_external_boundaries": False,
        "weather_events_to_simulate": str(stub_root / "events.csv"),
        "target_processed_output_type": "zarr",
        "TRITON_raw_output_type": "bin",
        "manhole_diameter": 1.2,
        "manhole_loss_coefficient": 0.1,
        "hydraulic_timestep_s": 1.0,
        "TRITON_courant_number": 0.5,
        "TRITON_hextra_m": 0.001,
        "TRITON_reporting_timestep_s": 10.0,
        "open_boundaries": 1,
        "toggle_consolidate_timeseries": True,
        "timeseries_keep_triton_gridded": None,
        "analysis_dir": str(stub_root),
        "is_experiment_member": False,
        "hhemt_sha": "0" * 40,  # schema-only tests; never compared to a running identity
    }


@pytest.fixture
def stubbed_paths(tmp_path: Path) -> Path:
    (tmp_path / "weather.nc").touch()
    (tmp_path / "events.csv").touch()
    return tmp_path


def test_analysis_config_accepts_inline_report(tmp_path, stubbed_paths):
    """R7: cfg_analysis.yaml with a `report:` block round-trips through
    yaml_to_model and exposes
    analysis.cfg_analysis.report.interactive.static_backend == 'matplotlib'."""
    base = _minimum_valid_cfg_analysis_dict(stubbed_paths)
    base["report"] = {"interactive": {"static_backend": "matplotlib"}}
    cfg_path = tmp_path / "cfg_analysis.yaml"
    cfg_path.write_text(yaml.safe_dump(base))
    cfg = yaml_to_model(cfg_path, analysis_config)
    assert cfg.report is not None
    assert cfg.report.interactive.static_backend == "matplotlib"


def test_analysis_config_rejects_missing_report(tmp_path, stubbed_paths):
    """R12 (rev v2): A cfg_analysis.yaml without a `report:` key does not load:
    yaml_to_model raises ConfigurationError wrapping pydantic's ValidationError
    (`__cause__`). The field is required-no-default; pre-F2 yaml files do not load
    post-F2."""
    base = _minimum_valid_cfg_analysis_dict(stubbed_paths)
    # Intentionally omit `report:` from base.
    cfg_path = tmp_path / "cfg_analysis.yaml"
    cfg_path.write_text(yaml.safe_dump(base))
    from hhemt.exceptions import ConfigurationError

    with pytest.raises(ConfigurationError) as excinfo:
        yaml_to_model(cfg_path, analysis_config)
    assert excinfo.value.config_path == cfg_path
    cause = excinfo.value.__cause__
    assert isinstance(cause, ValidationError)
    missing = {e["loc"][0] for e in cause.errors() if e["type"] == "missing"}
    assert "report" in missing


def test_analysis_config_rejects_unknown_report_subkey(tmp_path, stubbed_paths):
    """extra='forbid' on cfgBaseModel propagates into the nested report
    model: unknown keys do not load (ConfigurationError wrapping pydantic's error)."""
    base = _minimum_valid_cfg_analysis_dict(stubbed_paths)
    base["report"] = {
        "interactive": {"static_backend": "plotly"},
        "bogus_key": True,
    }
    cfg_path = tmp_path / "cfg_analysis.yaml"
    cfg_path.write_text(yaml.safe_dump(base))
    from hhemt.exceptions import ConfigurationError

    with pytest.raises(ConfigurationError) as excinfo:
        yaml_to_model(cfg_path, analysis_config)
    # Discriminate, rather than accept ANY ValidationError: a bare `raises` over this
    # hand-enumerated dict is satisfied by any unrelated failure -- measured 2026-09-12,
    # when `hhemt_sha` became required this test stayed green while checking nothing about
    # `extra='forbid'`. Narrowing keeps it discriminating the next time the required-field
    # set moves. FIRST-and-LAST rather than the whole loc tuple, which buys both directions:
    # it still REJECTS a top-level `bogus_key` (loc ('bogus_key',) -- loc[0] is not 'report'),
    # which a bare loc[-1] test would have accepted on an input where the NESTED propagation
    # this test is about was never exercised; and it TOLERATES an interposed model name if
    # `report` is ever union-ized (loc ('report','report_config','bogus_key')), which an
    # exact-tuple test would red on without the contract having changed.
    # WHAT IT GIVES UP, stated here because this comment is what a future reader trusts: it
    # does NOT distinguish a bogus key nested DEEPER than `report` itself. Measured --
    # `report: {interactive: {static_backend: ..., bogus_key: True}}` yields loc
    # ('report','interactive','bogus_key'), which the exact-tuple form REJECTS and this form
    # ACCEPTS, so `report_config` could stop forbidding while a grandchild still forbids and
    # this assertion would still pass. Unreachable without editing this test's own literal
    # payload (nothing parametrizes it), which is why it is disclosed rather than closed.
    forbidden = {e["loc"] for e in excinfo.value.__cause__.errors() if e["type"] == "extra_forbidden"}
    assert any(loc[0] == "report" and loc[-1] == "bogus_key" for loc in forbidden)
