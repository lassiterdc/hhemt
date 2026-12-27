"""The model log holds one launch attempt; earlier attempts are kept as ``{name}.attempt{N}`` siblings.

No solver is compiled or started: each stage's process is an injected spawn that writes the lines a solver would write
into the log handle the stage loop opens. ``prepare_simulation_command``, the adapters' stage chains and their
judge-completion acts run for real.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from hhemt import run_simulation
from hhemt.adapters import registry
from hhemt.adapters._hecras_solve import SOLVE_FINISHED_MARKER
from hhemt.adapters.base import CompletionVerdict
from hhemt.run_simulation import run_launch_stages
from tests.test_srun_command_construction import _make_run

pytestmark = pytest.mark.contract("model-log-attempts")

PIPE_KEY = "hecras2dpipe"


def _attempt(run, key, stage_lines, **kwargs):
    """Launch one call of the stage loop; ``stage_lines`` maps a stage position to (log line, on_start)."""
    stages_started: list[int] = []

    class Proc:
        def wait(self):
            return 0

    def before_launch(index, cmd, logfile):
        stages_started.append(index)

    def spawn(cmd, env, log_handle):
        line, on_start = stage_lines[stages_started[-1]]
        on_start()
        log_handle.write(line)
        log_handle.flush()
        return Proc()

    return run_launch_stages(
        run,
        key,
        wait=lambda proc, logfile, index: (proc.wait(), False),
        before_launch=before_launch,
        spawn=spawn,
        verbose=False,
        **kwargs,
    )


def _nothing():
    pass


@pytest.fixture
def pipe_run(tmp_path, monkeypatch):
    """A hecras2dpipe run; ``publish`` leaves the result a finished solve publishes."""
    monkeypatch.setattr(run_simulation, "image_stage_executable", lambda run, stage, model_type: stage.executable)
    run = _make_run("serial", n_mpi_procs=1, n_omp_threads=1)
    cfg = run._analysis.cfg_analysis
    cfg.execution_environment = "native"
    cfg.hecras_solve_requires_launch_manifest = False
    cfg.hecras_threads = None
    run._analysis.cfg_hpc_system.container = None
    run._analysis._system.cfg_system.solver_images = {
        PIPE_KEY: {
            "prepare": SimpleNamespace(sha256="a" * 64, engine_dir=None, executable=None),
            "solve": SimpleNamespace(sha256="b" * 64, engine_dir=None, executable=None),
        }
    }
    run._scenario.scen_paths.sim_folder = tmp_path / "sim"
    run._scenario.model_run_completed.side_effect = run.model_run_completed
    logfile = tmp_path / "logs" / "model.log"
    monkeypatch.setattr(run, "_analysis_level_model_logfile", lambda key: logfile)
    folder = tmp_path / "sim" / "out_hecras2dpipe"
    folder.mkdir(parents=True)

    def prepared():
        (folder / "prepare_result.json").write_text('{"steps": [{"ok": true}]}')
        for name in ("proj.p01.tmp.hdf", "proj.b01", "proj.x01", "launch_inputs.sha256"):
            (folder / name).write_bytes(b"x")

    def publish():
        (folder / "proj.p01.solved.hdf").write_bytes(b"x")

    return run, logfile, prepared, publish


def _attempt_log(logfile, n):
    return logfile.with_name(f"{logfile.name}.attempt{n}")


def test_a_retry_that_starts_at_the_solve_stage_keeps_the_earlier_attempt_apart(pipe_run):
    run, logfile, prepared, publish = pipe_run
    # Attempt 1 prepares and then fails to solve, although the solver printed its finish line.
    first = _attempt(
        run,
        PIPE_KEY,
        {0: ("prepare one\n", prepared), 1: (f"{SOLVE_FINISHED_MARKER} attempt one\n", _nothing)},
    )
    assert [s.index for s in first.stages] == [0, 1]
    assert first.last.verdict is CompletionVerdict.INCOMPLETE
    first_text = logfile.read_text()

    # Attempt 2 starts at stage 1 and publishes nothing: attempt 1's finish line must not complete it.
    second = _attempt(run, PIPE_KEY, {1: ("solve two\n", _nothing)})

    assert [s.index for s in second.stages] == [1]
    assert logfile.read_text() == "solve two\n"
    assert _attempt_log(logfile, 1).read_text() == first_text
    assert second.last.verdict is CompletionVerdict.INCOMPLETE
    assert registry.get(PIPE_KEY).judge_completion(run, 1) is CompletionVerdict.INCOMPLETE

    third = _attempt(run, PIPE_KEY, {1: ("solve three\n", publish)})

    assert third.completed
    assert logfile.read_text() == "solve three\n"
    assert _attempt_log(logfile, 1).read_text() == first_text
    assert _attempt_log(logfile, 2).read_text() == "solve two\n"


def test_a_prepare_call_and_its_first_solve_call_are_one_attempt(pipe_run):
    run, logfile, prepared, _ = pipe_run
    _attempt(run, PIPE_KEY, {0: ("prepare\n", prepared)}, stop_after_stage=0)
    _attempt(run, PIPE_KEY, {1: ("solve\n", _nothing)})

    assert logfile.read_text() == "prepare\nsolve\n"
    assert not _attempt_log(logfile, 1).exists()


def test_a_log_with_no_record_of_its_launches_is_kept_as_an_earlier_attempt(pipe_run):
    run, logfile, prepared, _ = pipe_run
    prepared()
    logfile.parent.mkdir(parents=True)
    logfile.write_text("written before attempts were recorded\n")

    _attempt(run, PIPE_KEY, {1: ("solve\n", _nothing)})

    assert logfile.read_text() == "solve\n"
    assert _attempt_log(logfile, 1).read_text() == "written before attempts were recorded\n"


def test_consecutive_tritonswmm_launches_keep_every_earlier_log(tmp_path, monkeypatch):
    run = _make_run("serial", n_mpi_procs=1, n_omp_threads=1)
    run._analysis.cfg_hpc_system.container = None
    logfile = tmp_path / "model.log"
    monkeypatch.setattr(run, "_analysis_level_model_logfile", lambda key: logfile)
    report = {"finalized": False}
    monkeypatch.setattr(run, "_coupled_swmm_report_finalized", lambda key: report["finalized"])
    monkeypatch.setattr(registry.get("tritonswmm"), "retrieve_hotstart_cfg", lambda *args, **kwargs: None)

    _attempt(run, "tritonswmm", {0: ("Simulation ends attempt one\n", _nothing)})
    report["finalized"] = True
    # Attempt 2 writes no finish line: attempt 1's line must not complete it.
    second = _attempt(run, "tritonswmm", {0: ("launch two\n", _nothing)})

    assert second.last.verdict is not CompletionVerdict.COMPLETE
    assert logfile.read_text() == "launch two\n"
    assert _attempt_log(logfile, 1).read_text() == "Simulation ends attempt one\n"

    _attempt(run, "tritonswmm", {0: ("launch three\n", _nothing)})

    assert logfile.read_text() == "launch three\n"
    assert _attempt_log(logfile, 1).read_text() == "Simulation ends attempt one\n"
    assert _attempt_log(logfile, 2).read_text() == "launch two\n"
