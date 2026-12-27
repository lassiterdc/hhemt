"""The core stage loop over the seam double's two-stage chain (DR-2, AC-B3-1).

No solver is compiled or started: the double's stages run the session's Python on a script under ``tests/``. The run is
the stub run the launch-form tests use, so ``prepare_simulation_command`` assembles each stage for real and
``run_launch_stages`` starts it. The double states its chain length through the optional ``stage_count`` act the
completion read uses, which this module adds to the class for its own duration.
"""

from __future__ import annotations

import logging
from pathlib import Path
from unittest.mock import patch

import pytest

from hhemt import run_simulation
from hhemt.adapters import base
from hhemt.exceptions import SimulationError
from hhemt.run_simulation import run_launch_stages
from tests.adapter_double import double_adapter
from tests.test_srun_command_construction import _make_run

DOUBLE = double_adapter.DOUBLE_KEY
COMPLETE = base.CompletionVerdict.COMPLETE
FAILED = base.CompletionVerdict.FAILED

pytestmark = pytest.mark.usefixtures("registered_double")


def _plain_wait(proc, _logfile, _stage_index):
    return proc.wait(), False


def _logging_wait(proc, logfile, stage_index):
    """The plain wait, after writing one line per stage to the model log the stage's process shares."""
    with open(logfile, "a") as handle:
        handle.write(f"output of stage {stage_index}\n")
    return proc.wait(), False


@pytest.fixture
def chain_run(tmp_path, monkeypatch):
    """A stub run over a double scenario, plus the verdict overrides a test sets per stage position."""
    monkeypatch.setattr(double_adapter.DoubleAdapter, "stage_count", lambda self, run: 2, raising=False)
    overrides: dict[int, base.CompletionVerdict] = {}
    real_judge = double_adapter.DoubleAdapter.judge_completion

    def judge(self, run, stage):
        return overrides.get(stage, real_judge(self, run, stage))

    monkeypatch.setattr(double_adapter.DoubleAdapter, "judge_completion", judge)

    # The double's second stage names an image (DR-1) that no container holds here; DR-5's wrap needs a real one,
    # so the chain tests run that stage's executable as composed, with no cluster container.
    monkeypatch.setattr(run_simulation, "image_stage_executable", lambda run, stage, model_type: stage.executable)
    run = _make_run("serial", n_mpi_procs=1, n_omp_threads=1)
    run._analysis.cfg_hpc_system.container = None
    run.scenario = double_adapter.DoubleScenario(root=tmp_path / "scenario")
    run.scenario.root.mkdir()
    double_adapter.DoubleAdapter().build_inputs(run.scenario)
    run._scenario.model_run_completed.side_effect = run.model_run_completed
    logfile = tmp_path / "model.log"
    with patch.object(run, "_analysis_level_model_logfile", return_value=logfile):
        yield run, overrides


def test_a_failed_first_stage_stops_the_chain_and_the_log_names_it(chain_run, caplog):
    run, overrides = chain_run
    overrides[0] = FAILED
    with caplog.at_level(logging.ERROR, logger="hhemt.run_simulation"):
        result = run_launch_stages(run, DOUBLE, wait=_plain_wait, verbose=False)

    assert [s.name for s in result.stages] == ["prepare"]
    assert result.last.verdict is FAILED
    assert not result.completed
    assert not run.scenario.done_marker.exists(), "stage 2 started after stage 1 was judged FAILED"
    assert any("(prepare)" in r.getMessage() and "FAILED" in r.getMessage() for r in caplog.records)


@pytest.mark.contract("model-log-family")
def test_a_resume_after_a_second_stage_failure_starts_at_the_second_stage(chain_run):
    run, overrides = chain_run
    overrides[1] = FAILED
    first = run_launch_stages(run, DOUBLE, wait=_logging_wait, verbose=False)
    assert [s.name for s in first.stages] == ["prepare", "solve"]
    assert first.last.verdict is FAILED

    # The failure leaves no outputs: the stage-2 files go, stage 1's marker stays.
    overrides.clear()
    run.scenario.done_marker.unlink()
    run.scenario.depth_file.unlink()
    prepared_before = run.scenario.prepared_marker.stat().st_mtime_ns

    resumed = run_launch_stages(run, DOUBLE, wait=_logging_wait, verbose=False)

    assert [s.name for s in resumed.stages] == ["solve"]
    assert resumed.completed
    log_text = resumed.last.logfile.read_text()
    assert log_text == "output of stage 1\n", "the retry kept the failed attempt's text in the current log"
    set_aside = resumed.last.logfile.with_name(resumed.last.logfile.name + ".attempt1")
    assert set_aside.read_text() == "output of stage 0\noutput of stage 1\n"
    assert run.scenario.prepared_marker.stat().st_mtime_ns == prepared_before


def test_the_model_log_keeps_every_stage_s_output_and_the_chain_completes(chain_run):
    run, _ = chain_run
    result = run_launch_stages(run, DOUBLE, wait=_logging_wait, verbose=False)

    assert result.completed
    assert [s.index for s in result.stages] == [0, 1]
    assert result.last.logfile.read_text() == "output of stage 0\noutput of stage 1\n"
    assert run_launch_stages(run, DOUBLE, wait=_plain_wait, verbose=False) is None


def test_model_run_completed_is_false_until_both_stages_are_complete(chain_run):
    run, _ = chain_run
    assert run.model_run_completed(DOUBLE) is False

    run.scenario.prepared_marker.write_text("prepared\n")
    assert run.model_run_completed(DOUBLE) is False, "stage 1 alone completed the chain"

    run_launch_stages(run, DOUBLE, wait=_plain_wait, verbose=False)
    assert run.model_run_completed(DOUBLE) is True


def test_an_adapter_without_a_stage_count_has_a_one_stage_chain():
    from hhemt.run_simulation import launch_stage_count

    assert launch_stage_count(object(), run=None) == 1


def test_a_missing_logfile_refuses_the_launch(chain_run):
    run, _ = chain_run
    with patch.object(run, "_analysis_level_model_logfile", return_value=None):
        with pytest.raises(SimulationError):
            run_launch_stages(run, DOUBLE, wait=_plain_wait, verbose=False)
    assert not Path(run.scenario.prepared_marker).exists()


def _launcher_for(run, tmp_path):
    """The real local launcher over the chain run, with the scenario facts it reads."""
    run._scenario.event_iloc = 3
    run._scenario.log.logfile = tmp_path / "scenario.log"
    return run._create_subprocess_sim_run_launcher(pickup_where_leftoff=False, verbose=False, model_type=DOUBLE)


def test_the_local_launcher_runs_the_whole_chain_and_reports_completion(chain_run, tmp_path):
    run, _ = chain_run
    launcher, finalize = _launcher_for(run, tmp_path)

    handle, start, sim_log, lf = launcher()
    assert handle.wait() == 0
    finalize(handle, start, sim_log, lf)

    assert run.scenario.done_marker.exists()
    assert run.model_run_completed(DOUBLE) is True


def test_the_local_launcher_stops_at_a_failed_stage_and_reports_failure(chain_run, tmp_path):
    run, overrides = chain_run
    overrides[0] = FAILED
    launcher, finalize = _launcher_for(run, tmp_path)

    handle, start, sim_log, lf = launcher()
    assert handle.wait() == 1
    finalize(handle, start, sim_log, lf)

    assert not run.scenario.done_marker.exists(), "the launcher started stage 2 after stage 1 failed"
    assert run.model_run_completed(DOUBLE) is False
