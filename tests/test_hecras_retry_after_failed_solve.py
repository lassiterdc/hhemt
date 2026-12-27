"""A failed HEC-RAS solve never writes into the prepared plan HDF, so a retry under a launch manifest is not refused.

No solver is compiled. The composed solve stage runs in a real subprocess, ``sha256sum -c`` included, against a fake
``RasUnsteady`` under the engine directory; the preparation is already COMPLETE, so no preparation stage starts.
"""

from __future__ import annotations

import sys

import pytest

from hhemt import run_simulation
from hhemt.adapters.base import CompletionVerdict
from hhemt.run_simulation import run_launch_stages
from tests.test_hecras_launch_phases import _hecras_launch_run, _manifest, _sha256

pytestmark = pytest.mark.contract("hecras-launch-phases")

UNSTABLE_LINE = "Pipe Flow Solution went unstable in system: Norfolk"
FINISH_LINE = "Finished Unsteady Flow Simulation"

# Reads its behaviour from `mode` beside itself and records every start in `starts`.
FAKE_SOLVER = f"""#!{sys.executable}
import sys
from pathlib import Path

here = Path(sys.argv[0]).parent
with (here / "starts").open("a") as starts:
    starts.write("started\\n")
mode = (here / "mode").read_text()
if mode != "silent":
    with open(sys.argv[1], "a") as plan:
        plan.write(mode)
    if mode == "unstable":
        print("{UNSTABLE_LINE}")
        print("  ABSDATE= 31AUG2025")
        print("  ABSTIME= 00:00:01")
        print("  Unsteady Flow Simulation Terminated")
    else:
        print("{FINISH_LINE}")
"""


@pytest.fixture
def released_storm(tmp_path, monkeypatch):
    """A prepared storm with a matching launch manifest and a fake native solver."""
    monkeypatch.setattr(run_simulation, "image_stage_executable", lambda run, stage, model_type: stage.executable)
    engine = tmp_path / "engine"
    engine.mkdir()
    solver = engine / "RasUnsteady"
    solver.write_text(FAKE_SOLVER)
    solver.chmod(0o755)
    run, folder, _ = _hecras_launch_run(tmp_path, monkeypatch, flag=True, prepared=True, engine_dir=engine)
    _manifest(folder, ["proj.u01", "prepare_result.json", "proj.p01.tmp.hdf"])

    def attempt(mode):
        (engine / "mode").write_text(mode)
        return run_launch_stages(run, "hecras2d", wait=lambda proc, logfile, index: (proc.wait(), False), verbose=False)

    def starts():
        record = engine / "starts"
        return len(record.read_text().splitlines()) if record.exists() else 0

    return attempt, starts, folder


def test_a_retry_after_a_blown_up_solve_starts_the_solver_and_reads_only_its_own_attempt(released_storm):
    attempt, starts, folder = released_storm
    plan = folder / "proj.p01.tmp.hdf"
    published = folder / "proj.p01.solved.hdf"
    prepared = _sha256(plan)

    first = attempt("unstable")

    assert first.last.verdict is not CompletionVerdict.COMPLETE
    assert UNSTABLE_LINE in first.last.reason.text
    assert "ABSDATE= 31AUG2025 ABSTIME= 00:00:01" in first.last.reason.text
    assert "Unsteady Flow Simulation Terminated" in first.last.reason.text
    assert first.last.reason.retry_repeats
    assert _sha256(plan) == prepared
    assert not published.exists()
    assert (folder / "solve_attempts" / "attempt1" / plan.name).is_file()

    # The model log still holds the first attempt's instability line; the second attempt's reason must not.
    second = attempt("silent")

    assert starts() == 2
    assert [stage.name for stage in second.stages] == ["solve"]
    assert f"holds no {FINISH_LINE!r} line" in second.last.reason.text
    assert "unstable" not in second.last.reason.text
    assert not second.last.reason.retry_repeats
    assert _sha256(plan) == prepared

    third = attempt("finish")

    assert starts() == 3
    assert third.completed
    assert published.is_file()
    assert [path.name for path in (folder / "solve_attempts" / "attempt3").iterdir()] == ["solve.log"]
    assert [path.name for path in (folder / "solve_attempts" / "attempt1").iterdir()] == ["solve.log"]
    assert UNSTABLE_LINE in (folder / "solve_attempts" / "attempt1" / "solve.log").read_text()


def test_a_changed_prepared_input_still_refuses_and_names_no_earlier_solver_result(released_storm):
    attempt, starts, folder = released_storm
    attempt("unstable")
    (folder / "proj.u01").write_bytes(b"changed after the launch gate")

    refused = attempt("finish")

    assert starts() == 1
    assert refused.last.verdict is not CompletionVerdict.COMPLETE
    assert UNSTABLE_LINE not in refused.last.reason.text
    assert not refused.last.reason.retry_repeats
    assert not (folder / "solve_attempts" / "attempt2").exists()
