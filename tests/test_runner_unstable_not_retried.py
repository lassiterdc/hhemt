"""An unstable HEC-RAS solve spends the whole consecutive-failure budget; every other incomplete attempt counts once.

No solver is compiled or started. ``run_simulation_runner.main`` runs the real ``run_launch_stages`` and adapter judge
over a real model log, with stand-ins for the system, analysis and scenario objects and a fake stage process.
"""

from __future__ import annotations

import json
import sys
from types import SimpleNamespace

import pytest

from hhemt import run_simulation
from hhemt import run_simulation_runner as runner
from hhemt.adapters import registry
from hhemt.adapters.base import incomplete_reason_of
from hhemt.log import TRITONSWMM_model_log
from tests.test_srun_command_construction import _make_run

pytestmark = pytest.mark.contract("unstable-solve-not-retried")

KEY = "hecras2dpipe"
BUDGET = 3
UNSTABLE_LINE = "Pipe Flow Solution went unstable in system: Norfolk"
FINISH_LINE = "Finished Unsteady Flow Simulation"


@pytest.mark.parametrize("key", registry.keys())
def test_an_incomplete_attempt_without_an_instability_counts_once(key, tmp_path, monkeypatch):
    log_path = tmp_path / "log.json"
    TRITONSWMM_model_log(logfile=str(log_path)).consecutive_terminal_failures.set(0)
    scenario = SimpleNamespace(get_log=lambda model_type: TRITONSWMM_model_log.from_json(log_path))
    model_logfile = tmp_path / "model.log"
    model_logfile.write_text("solver stopped\n")
    run = SimpleNamespace(
        _scenario=SimpleNamespace(scen_paths=SimpleNamespace(sim_folder=tmp_path / "sim")),
        _analysis_level_model_logfile=lambda model_type: model_logfile,
        fall_back_from_exchange_replay_refusal=lambda *args, **kwargs: None,
    )
    analysis = SimpleNamespace(cfg_analysis=SimpleNamespace(hpc_consecutive_failure_budget_simulate=BUDGET))
    monkeypatch.setattr(runner, "_write_failed_marker", lambda ctx: None)

    runner._account_for_incomplete_run(
        scenario,
        run,
        analysis,
        model_logfile,
        event_iloc=0,
        model_type=key,
        resumed_step=0,
        marker_ctx=None,
        reason=incomplete_reason_of(registry.get(key), run, 1),
    )

    assert scenario.get_log(key).consecutive_terminal_failures.get() == 1
    assert runner._consecutive_failure_budget_refusal(scenario, key, BUDGET, 0) is None


class _Proc:
    def wait(self):
        return 0


@pytest.fixture
def storm(tmp_path, monkeypatch):
    """A prepared storm whose runner ``main`` starts a fake solve stage.

    ``attempt("unstable")`` leaves the instability line and publishes nothing; ``attempt("finish")`` leaves the finish
    line and a published result. ``launches`` holds the failure counter as each solve stage started.
    """
    monkeypatch.setattr(run_simulation, "image_stage_executable", lambda run, stage, model_type: stage.executable)
    # No scheduler is queried, whatever the environment of the test process holds.
    monkeypatch.setattr("hhemt.run_simulation.probe_slurm_planned_seconds", lambda jobid: None)
    monkeypatch.setattr("hhemt.run_simulation_runner._read_launched_step_id", lambda analysis, model_type: None)
    sim_folder = tmp_path / "sim"
    folder = sim_folder / "out_hecras2dpipe"
    folder.mkdir(parents=True)
    (folder / "prepare_result.json").write_text(json.dumps({"steps": [{"ok": True}]}))
    for name in ("proj.p01.tmp.hdf", "proj.b01", "proj.x01", "launch_inputs.sha256"):
        (folder / name).write_bytes(b"x")

    log_path = tmp_path / "log_hecras2dpipe.json"
    TRITONSWMM_model_log(logfile=str(log_path)).consecutive_terminal_failures.set(0)

    def get_log(model_type):
        return TRITONSWMM_model_log.from_json(log_path)

    run = _make_run("serial", n_mpi_procs=1, n_omp_threads=1)
    cfg = run._analysis.cfg_analysis
    cfg.multi_sim_run_method = "local"
    cfg.execution_environment = "native"
    cfg.hecras_threads = None
    cfg.hecras_solve_requires_launch_manifest = False
    run._analysis.cfg_hpc_system.container = None
    system = run._analysis._system.cfg_system
    system.solver_images = {
        KEY: {stage: SimpleNamespace(sha256="a" * 64, engine_dir=None) for stage in ("prepare", "solve")}
    }
    system.hecras2dpipe_route = "native"
    run._scenario.scen_paths.sim_folder = sim_folder
    run._scenario.get_log = get_log
    run._scenario.model_run_completed.side_effect = run.model_run_completed
    logfile = tmp_path / "logs" / "sims" / "model.log"
    monkeypatch.setattr(run, "_analysis_level_model_logfile", lambda key: logfile)

    scenario = SimpleNamespace(
        log=SimpleNamespace(refresh=lambda: None, scenario_creation_complete=SimpleNamespace(get=lambda: True)),
        scen_paths=SimpleNamespace(sim_folder=sim_folder),
        event_id="event.0",
        run=run,
        get_log=get_log,
    )
    analysis = SimpleNamespace(
        cfg_analysis=SimpleNamespace(
            execution_environment="container",
            hpc_consecutive_failure_budget_simulate=BUDGET,
            resume_interruption_schedule=None,
            n_gpus=0,
        )
    )
    mode: list[str] = []
    launches: list[int] = []

    def popen(cmd, *, stdout, **kwargs):
        if "RasUnsteady" in " ".join(cmd):
            launches.append(get_log(KEY).consecutive_terminal_failures.get())
            if mode[-1] == "finish":
                (folder / "proj.p01.solved.hdf").write_bytes(b"solved")
                stdout.write(f"{FINISH_LINE}\n")
            else:
                stdout.write(f"{UNSTABLE_LINE}\n")
        return _Proc()

    monkeypatch.setattr(runner, "subprocess", SimpleNamespace(Popen=popen, STDOUT=None))
    monkeypatch.setattr(runner, "wait_with_bind_watchdog", lambda proc, logfile, window_s: (proc.wait(), False))
    monkeypatch.setattr("hhemt.system.TRITONSWMM_system", lambda *a, **k: object())
    monkeypatch.setattr("hhemt.analysis.TRITONSWMM_analysis", lambda **k: analysis)
    monkeypatch.setattr("hhemt.scenario.TRITONSWMM_scenario", lambda *a: scenario)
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
            f"--model-type={KEY}",
        ],
    )

    def attempt(solve_mode, *, budget=BUDGET):
        mode.append(solve_mode)
        analysis.cfg_analysis.hpc_consecutive_failure_budget_simulate = budget
        return runner.main()

    return attempt, launches, lambda: get_log(KEY)


def test_one_unstable_attempt_spends_the_budget_until_a_forced_rerun(storm):
    attempt, launches, model_log = storm

    assert attempt("unstable") == 1
    assert model_log().consecutive_terminal_failures.get() == BUDGET

    refusal = runner._consecutive_failure_budget_refusal(
        SimpleNamespace(get_log=lambda model_type: model_log()), KEY, BUDGET, 0
    )
    assert f"{BUDGET} consecutive terminal failures" not in refusal, "one attempt ran, not the whole budget"
    assert "forced re-run (override_force_rerun)" in refusal

    assert attempt("unstable") == 1
    assert launches == [0], "the spent budget did not stop the second launch"
    assert model_log().consecutive_terminal_failures.get() == BUDGET

    model_log().force_rerun_pending.set(True)
    assert attempt("finish") == 0
    assert launches == [0, 0], "the forced re-run must launch with a reset counter"
    assert model_log().consecutive_terminal_failures.get() == 0


def test_a_budget_of_zero_counts_the_unstable_attempt_once_and_refuses_nothing(storm):
    attempt, launches, model_log = storm

    assert attempt("unstable", budget=0) == 1
    assert model_log().consecutive_terminal_failures.get() == 1

    assert attempt("unstable", budget=0) == 1
    assert len(launches) == 2
