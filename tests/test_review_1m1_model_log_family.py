"""Reviewer probe: ``run_simulation_runner.main`` without ``SLURM_JOB_ID`` launches and writes the wall-time ledger.

The system, analysis and scenario objects and the stage loop are stand-ins, so nothing is compiled or started.
"""

from __future__ import annotations

import contextlib
import json
import sys
from types import SimpleNamespace

import pytest

from hhemt import run_simulation_runner as runner

pytestmark = pytest.mark.contract("model-log-family")


class _Field:
    def __init__(self, value):
        self.value = value

    def get(self):
        return self.value

    def set(self, value):
        self.value = value


def test_a_local_run_reaches_the_launch_and_appends_to_its_logs_walltime_ledger(tmp_path, monkeypatch):
    logfile = tmp_path / "logs" / "sims" / "model_triton_evt-event.0.log"
    logfile.parent.mkdir(parents=True)
    logfile.write_text("Simulation ends\n")

    model_log = SimpleNamespace(
        n_resumes=_Field(0),
        force_rerun_pending=_Field(False),
        simulation_completed=_Field(False),
        sim_run_time_minutes=_Field(None),
        consecutive_terminal_failures=_Field(0),
        deferred_writes=contextlib.nullcontext,
    )
    run = SimpleNamespace(model_run_completed=lambda model_type: True)
    scenario = SimpleNamespace(
        log=SimpleNamespace(refresh=lambda: None, scenario_creation_complete=_Field(True)),
        scen_paths=SimpleNamespace(sim_folder=tmp_path / "sims" / "event.0"),
        event_id="event.0",
        run=run,
        get_log=lambda model_type: model_log,
    )
    analysis = SimpleNamespace(
        cfg_analysis=SimpleNamespace(
            execution_environment="container",
            hpc_consecutive_failure_budget_simulate=3,
            resume_interruption_schedule=None,
            n_gpus=0,
        )
    )

    def launch(run, model_type, *, before_launch, **kwargs):
        before_launch(0, ["solver"], logfile)
        stage = SimpleNamespace(
            cmd=["solver"],
            env={},
            logfile=logfile,
            sim_start_reporting_tstep=0,
            returncode=0,
            watchdog_fired=False,
        )
        return SimpleNamespace(last=stage, stages=[stage])

    monkeypatch.setattr("hhemt.system.TRITONSWMM_system", lambda *a, **k: object())
    monkeypatch.setattr("hhemt.analysis.TRITONSWMM_analysis", lambda **k: analysis)
    monkeypatch.setattr("hhemt.scenario.TRITONSWMM_scenario", lambda *a: scenario)
    monkeypatch.setattr("hhemt.run_simulation.run_launch_stages", launch)
    monkeypatch.setattr(runner, "_consecutive_failure_budget_refusal", lambda *a: None)
    monkeypatch.setattr("hhemt.run_simulation.probe_slurm_planned_seconds", lambda jobid: None)
    monkeypatch.setattr("hhemt.run_simulation_runner._read_launched_step_id", lambda analysis, model_type: None)
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    config = tmp_path / "config.yaml"
    config.write_text("{}\n")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_simulation_runner",
            "--event-iloc=0",
            f"--system-config={config}",
            f"--analysis-config={config}",
            "--model-type=triton",
        ],
    )

    assert runner.main() == 0

    ledger = logfile.parent / "_walltime" / f"{logfile.stem}.jsonl"
    (row,) = [json.loads(line) for line in ledger.read_text().splitlines()]
    assert row["completed"] is True
    assert row["attempt"] == 0
