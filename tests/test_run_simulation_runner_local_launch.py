"""The simulation runner reaches its launch outside a SLURM job and records the attempt.

No solver starts and no scheduler is queried: the runner runs over the committed multi-sim golden, with the stage loop
and the runner's two SLURM queries replaced.
"""

from __future__ import annotations

import json
import sys
from types import SimpleNamespace

import pytest

from tests.fixtures.golden_trees import construct_golden_analysis


@pytest.mark.contract("local-runner-launch")
def test_a_runner_started_outside_a_slurm_job_reaches_the_launch(golden_extractor, monkeypatch, tmp_path):
    """Property: with no ``SLURM_JOB_ID`` (a local or serial run) ``run_simulation_runner.main`` hands the scenario's
    run to the core stage loop. It returns 0 both when the loop reports the simulation already complete and when a
    stage ran, and in the second case appends the attempt to the wall-time ledger beside the stage's log.

    Kills it: a name the launch needs that is bound only inside the SLURM-only block, which exits the runner 1 before
    any launch (``UnboundLocalError``) while the same code passes inside an allocation.

    Simulation-bearing because: the name binding under test is local to the runner's own main, whose route ends at the
    solver launch stages.
    """
    import hhemt.run_simulation as run_simulation
    from hhemt import run_simulation_runner

    system_dir = golden_extractor("multisim")
    analysis = construct_golden_analysis(system_dir)
    model_type = analysis._get_enabled_model_types()[0]
    launched: list[str] = []

    logfile = tmp_path / "stage_logs" / "model.log"
    logfile.parent.mkdir()
    logfile.write_text("Simulation ends\n")

    def one_stage(run, model, *, before_launch, **_kwargs):
        launched.append(model)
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

    def no_scheduler_query(*_args, **_kwargs):
        raise AssertionError("a runner outside a SLURM job queried the scheduler")

    def already_complete(run, model, **_kwargs):
        launched.append(model)

    monkeypatch.setattr(run_simulation, "run_launch_stages", already_complete)
    monkeypatch.setattr(run_simulation, "probe_slurm_planned_seconds", no_scheduler_query)
    monkeypatch.setattr(run_simulation_runner, "_read_launched_step_id", no_scheduler_query)
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_simulation_runner",
            "--event-iloc",
            "0",
            "--model-type",
            model_type,
            "--system-config",
            str(system_dir / "system_config.yaml"),
            "--analysis-config",
            str(system_dir / "analysis_config.yaml"),
        ],
    )

    assert run_simulation_runner.main() == 0
    assert launched == [model_type]

    # A stage that ran: the ledger write asks for the launched step id, which is None outside a SLURM job.
    monkeypatch.setattr(run_simulation, "run_launch_stages", one_stage)
    monkeypatch.setattr(run_simulation_runner, "_read_launched_step_id", lambda analysis, model_type: None)
    assert run_simulation_runner.main() == 0
    assert launched == [model_type, model_type]
    (row,) = [json.loads(line) for line in (logfile.parent / "_walltime" / "model.jsonl").read_text().splitlines()]
    assert row["completed"] is True
    assert row["attempt"] == 0
