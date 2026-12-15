"""Fifth set of Rivanna launch patches of the Norfolk HEC-RAS ensemble, upstreamed: a HEC-RAS adapter consolidates its
own outputs through the process runner, outside the TRITON/SWMM processing scope.

Every check runs on stand-ins; no Wine, image or solver runs.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

import hhemt.analysis
import hhemt.process_simulation
import hhemt.scenario
import hhemt.system
from hhemt import process_timeseries_runner as ptr
from hhemt.adapters._hecras_family import HecrasAdapter


class _FakeHecras(HecrasAdapter):
    KEY = "fakeras"

    def __init__(self) -> None:
        self.consolidate = MagicMock()


@pytest.fixture
def runner_env(tmp_path: Path, monkeypatch):
    """Drive ptr.main() with the config, system, analysis and scenario classes replaced by stand-ins."""
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text("x: 1\n")
    flag = tmp_path / "out.flag"

    model_log = MagicMock()
    scenario = MagicMock()
    scenario.run.model_types_enabled = ["fakeras", "plainmodel"]
    scenario.model_run_completed.return_value = True
    scenario.get_log.return_value = model_log
    post = MagicMock()

    monkeypatch.setattr(hhemt.system, "TRITONSWMM_system", MagicMock())
    monkeypatch.setattr(hhemt.analysis, "TRITONSWMM_analysis", MagicMock())
    monkeypatch.setattr(hhemt.scenario, "TRITONSWMM_scenario", MagicMock(return_value=scenario))
    monkeypatch.setattr(hhemt.process_simulation, "TRITONSWMM_sim_post_processing", MagicMock(return_value=post))

    hecras = _FakeHecras()
    adapters = {"fakeras": hecras, "plainmodel": object()}
    monkeypatch.setattr(ptr.registry, "get", adapters.__getitem__)
    monkeypatch.setattr(ptr.registry, "keys", lambda: list(adapters))
    emitted = MagicMock()
    monkeypatch.setattr(ptr, "_emit_runner_flag", emitted)

    def run(model_type: str) -> int:
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "ptr",
                "--event-iloc",
                "0",
                "--analysis-config",
                str(cfg),
                "--system-config",
                str(cfg),
                "--model-type",
                model_type,
                "--flag-output",
                str(flag),
            ],
        )
        return ptr.main()

    return SimpleNamespace(run=run, hecras=hecras, model_log=model_log, post=post, emitted=emitted)


def test_a_hecras_adapter_consolidates_without_entering_triton_swmm_processing(runner_env):
    assert runner_env.run("fakeras") == 0
    runner_env.hecras.consolidate.assert_called_once()
    runner_env.model_log.write.assert_called_once()
    runner_env.emitted.assert_called_once()
    runner_env.post.write_timeseries_outputs.assert_not_called()
    runner_env.post.write_summary_outputs.assert_not_called()


def test_a_non_hecras_model_still_takes_the_triton_swmm_processing_path(runner_env):
    runner_env.run("plainmodel")
    runner_env.hecras.consolidate.assert_not_called()
    runner_env.post.write_timeseries_outputs.assert_called_once()
