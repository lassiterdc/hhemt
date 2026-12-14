"""Reviewer's test for chunk 1i.1: the HPC preflight's per-rule runtime table must mirror the emitted prepare runtime.

validation.py carries a mirror row for the ``prepare_scenario`` rule, and its own comment says an emitter runtime edit
must update both. The emitter now reads ``prepare_runtime_min``; a mirror left at a literal 30 lets a partition capped
below the configured value pass preflight and then reject the prepare jobs at submit.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from hhemt.config.analysis import analysis_config
from hhemt.config.hpc_system import hpc_system_config
from hhemt.validation import ValidationResult, _validate_hpc_configuration


def _preflight_prepare_hits(prepare_runtime_min: int, cap: int, tmp_path):
    sys.path.insert(0, str(Path(__file__).parent))
    from test_config_validation import _minimal_analysis_config_dict

    d = analysis_config.model_validate(_minimal_analysis_config_dict(tmp_path)).model_dump(mode="json")
    d["multi_sim_run_method"] = "batch_job"
    d["hpc_total_job_duration_min"] = 4320
    d["hpc_ensemble_partition"] = "standard"
    d["hpc_setup_and_analysis_processing_partition"] = "standard"
    d["prepare_runtime_min"] = prepare_runtime_min
    cfg = analysis_config.model_validate(d)
    cfg_hpc = hpc_system_config.model_validate(
        {
            "hpc_name": "probe",
            "default_account": "acct",
            "login_node": "login",
            "partitions": {"standard": {"max_runtime": cap}},
        }
    )
    result = ValidationResult()
    _validate_hpc_configuration(cfg, result, cfg_hpc_system=cfg_hpc)
    return [i for i in result.errors if "scenario preparation" in str(i.message)]


def test_preflight_rejects_a_prepare_runtime_above_the_partition_cap(tmp_path):
    hits = _preflight_prepare_hits(prepare_runtime_min=120, cap=60, tmp_path=tmp_path)
    assert len(hits) == 1, "a 120-min prepare request must be rejected by a 60-min cap"
    assert "120" in str(hits[0].message)


@pytest.mark.parametrize("cap", [60, 120])
def test_preflight_accepts_a_prepare_runtime_within_the_cap(cap, tmp_path):
    assert _preflight_prepare_hits(prepare_runtime_min=60, cap=cap, tmp_path=tmp_path) == []
