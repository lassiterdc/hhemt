"""Second set of Rivanna launch patches of the Norfolk HEC-RAS ensemble, upstreamed: the computation-interval floor,
the native-build check of an analysis that lists only HEC-RAS adapters, and the configurable prepare runtime.

Every check runs on stand-ins or a generated Snakefile; no Wine, image or solver runs.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

import hhemt.system  # noqa: F401
from hhemt.adapters import _hecras_project as hp
from hhemt.adapters.hecras2d import _computation_interval_s
from hhemt.config.analysis import analysis_config
from hhemt.exceptions import ConfigurationError
from hhemt.scenario import TRITONSWMM_scenario

# --- computation interval ----------------------------------------------------------------------------------------


def test_triton_initial_step_is_floored_at_one_second_and_the_writer_accepts_it():
    # 0.01 truncated to 0, which the writer refuses; the floor is what makes the plan writable.
    interval = _computation_interval_s(SimpleNamespace(hydraulic_timestep_s=0.01))
    assert interval == 1
    settings = hp.UnsteadySettings(hydrograph_interval_s=300, computation_interval_s=interval, output_interval_s=600)
    assert settings.computation_interval_s == 1


@pytest.mark.parametrize(("step", "expected"), [(1, 1), (2.0, 2), (5, 5), (30.0, 30), (0.4, 1), (0, 1)])
def test_a_normal_hydraulic_timestep_is_kept_in_whole_seconds(step, expected):
    assert _computation_interval_s(SimpleNamespace(hydraulic_timestep_s=step)) == expected


# --- native-build check ------------------------------------------------------------------------------------------


def _scenario_stub(enabled_keys):
    system = SimpleNamespace(
        enabled_adapter_keys=frozenset(enabled_keys),
        compilation_triton_only_cpu_successful=False,
        sys_paths=SimpleNamespace(compilation_logfile_cpu=None),
        system_config_yaml="system.yaml",
    )
    analysis = SimpleNamespace(cfg_analysis=SimpleNamespace(execution_environment="native"))
    return SimpleNamespace(_system=system, _analysis=analysis, backend="cpu")


def test_a_hecras_only_analysis_demands_no_triton_build():
    stub = _scenario_stub({"hecras2d", "hecras2dpipe"})
    assert TRITONSWMM_scenario._verify_native_build_or_skip_in_container(stub) is None


def test_an_analysis_listing_triton_still_demands_its_build():
    stub = _scenario_stub({"hecras2d", "triton"})
    with pytest.raises(ConfigurationError, match="No triton_only CPU build is present"):
        TRITONSWMM_scenario._verify_native_build_or_skip_in_container(stub)


# --- prepare runtime ---------------------------------------------------------------------------------------------


def _rule_block(snakefile: str, header: str) -> str:
    start = snakefile.index(header)
    end = snakefile.find("\nrule ", start + 1)
    return snakefile[start : end if end != -1 else len(snakefile)]


def _prepare_block(analysis) -> str:
    sf = analysis._workflow_builder.generate_snakefile_content(
        process_system_level_inputs=True,
        run_setup_phase=True,
        prepare_scenarios=True,
        process_timeseries=True,
    )
    return _rule_block(sf, "rule prepare_scenario:")


def test_the_prepare_rule_carries_the_configured_runtime(synth_multi_sim_analysis):
    analysis = synth_multi_sim_analysis
    analysis.cfg_analysis.prepare_runtime_min = 95
    assert "runtime=95" in _prepare_block(analysis)


def test_the_prepare_runtime_defaults_to_the_former_literal(synth_multi_sim_analysis):
    analysis = synth_multi_sim_analysis
    assert analysis.cfg_analysis.prepare_runtime_min == 30
    assert "runtime=30" in _prepare_block(analysis)


def test_the_prepare_runtime_field_refuses_less_than_one_minute():
    field = analysis_config.model_fields["prepare_runtime_min"]
    assert any(getattr(meta, "ge", None) == 1 for meta in field.metadata)


def _preflight_prepare_errors(prepare_runtime_min: int, cap: int, tmp_path):
    import sys
    from pathlib import Path

    from hhemt.config.hpc_system import hpc_system_config
    from hhemt.validation import ValidationResult, _validate_hpc_configuration

    sys.path.insert(0, str(Path(__file__).parent))
    from test_config_validation import _minimal_analysis_config_dict

    d = analysis_config.model_validate(_minimal_analysis_config_dict(tmp_path)).model_dump(mode="json")
    d.update(
        multi_sim_run_method="batch_job",
        hpc_total_job_duration_min=4320,
        hpc_ensemble_partition="standard",
        hpc_setup_and_analysis_processing_partition="standard",
        prepare_runtime_min=prepare_runtime_min,
    )
    cfg_hpc = hpc_system_config.model_validate(
        {
            "hpc_name": "probe",
            "default_account": "acct",
            "login_node": "login",
            "partitions": {"standard": {"max_runtime": cap}},
        }
    )
    result = ValidationResult()
    _validate_hpc_configuration(analysis_config.model_validate(d), result, cfg_hpc_system=cfg_hpc)
    return [e for e in result.errors if "scenario preparation" in str(e.message)]


def test_preflight_checks_the_configured_prepare_runtime_against_the_partition_cap(tmp_path):
    assert len(_preflight_prepare_errors(120, 60, tmp_path)) == 1
    assert _preflight_prepare_errors(45, 60, tmp_path) == []
