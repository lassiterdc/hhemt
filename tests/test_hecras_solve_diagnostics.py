"""The reason an INCOMPLETE HEC-RAS solve stage reports: the solver's own words for a blow-up.

No solver is compiled or started. The plan HDF and the model log are written by the test, the spawn is a fake, and
``run_launch_stages`` runs the real adapter judge over them.
"""

from __future__ import annotations

import json
import logging
from types import SimpleNamespace

import pytest

from hhemt import run_simulation
from hhemt.adapters.base import CompletionVerdict
from hhemt.run_simulation import run_launch_stages
from tests.test_srun_command_construction import _make_run

pytestmark = pytest.mark.contract("hecras-published-result")

KEY = "hecras2dpipe"
UNSTABLE_LINE = "Pipe Flow Solution went unstable in system: Norfolk"
FINISH_LINE = "Finished Unsteady Flow Simulation"


class _Proc:
    def wait(self):
        return 0


@pytest.fixture
def solve_run(tmp_path, monkeypatch):
    """A run whose preparation is already COMPLETE, so the chain starts at the solve stage."""
    monkeypatch.setattr(run_simulation, "image_stage_executable", lambda run, stage, model_type: stage.executable)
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
    run._scenario.scen_paths.sim_folder = tmp_path / "sim"
    run._scenario.model_run_completed.side_effect = run.model_run_completed
    logfile = tmp_path / "model.log"
    monkeypatch.setattr(run, "_analysis_level_model_logfile", lambda key: logfile)
    folder = tmp_path / "sim" / "out_hecras2dpipe"
    folder.mkdir(parents=True)
    (folder / "prepare_result.json").write_text(json.dumps({"steps": [{"ok": True}]}))
    for name in ("proj.p01.tmp.hdf", "proj.b01", "proj.x01", "launch_inputs.sha256"):
        (folder / name).write_bytes(b"x")
    return run, folder


def _solve(run, folder, *, log_text, publish=False):
    """Run the chain with a fake solver that leaves the given model-log text and, when told, a published result."""

    def spawn(cmd, env, log_handle):
        if publish:
            (folder / "proj.p01.solved.hdf").write_bytes(b"solved")
        log_handle.write(log_text)
        return _Proc()

    return run_launch_stages(
        run, KEY, wait=lambda proc, logfile, index: (proc.wait(), False), spawn=spawn, verbose=False
    )


def test_a_blown_up_solve_reports_the_solver_reason_in_the_record_and_the_error_line(solve_run, caplog):
    run, folder = solve_run

    with caplog.at_level(logging.ERROR, logger="hhemt.run_simulation"):
        result = _solve(
            run,
            folder,
            log_text=f"{UNSTABLE_LINE}\n  ABSDATE= 31AUG2025\n  ABSTIME= 00:00:01\n",
        )

    assert [stage.name for stage in result.stages] == ["solve"]
    assert result.last.verdict is CompletionVerdict.INCOMPLETE
    reason = result.last.reason.text
    assert UNSTABLE_LINE in reason
    assert "31AUG2025" in reason and "00:00:01" in reason
    assert any("INCOMPLETE" in r.getMessage() and reason in r.getMessage() for r in caplog.records)


def test_a_solve_that_printed_no_finish_line_says_so(solve_run):
    run, folder = solve_run

    result = _solve(run, folder, log_text="solver stopped\n")

    assert result.last.verdict is CompletionVerdict.INCOMPLETE
    assert f"no {FINISH_LINE!r} line" in result.last.reason.text


def test_a_solved_run_is_complete_with_no_reason(solve_run):
    run, folder = solve_run

    result = _solve(run, folder, log_text=f"{FINISH_LINE}\n", publish=True)

    assert result.completed
    assert result.last.reason is None
