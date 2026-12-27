"""Reviewer probes of the per-attempt HEC-RAS solve directory, executed in a real subprocess."""

from __future__ import annotations

import sys

import pytest

from hhemt import run_simulation
from hhemt.run_simulation import run_launch_stages
from tests.test_hecras_launch_phases import _hecras_launch_run, _manifest

pytestmark = pytest.mark.contract("hecras-launch-phases")

# Reads `mode` beside itself. Both modes write into the plan HDF; only "finish" prints the finish line.
FAKE_SOLVER = f"""#!{sys.executable}
import sys
from pathlib import Path

with open(sys.argv[1], "a") as plan:
    plan.write("solved")
if (Path(sys.argv[0]).parent / "mode").read_text() == "finish":
    print("Finished Unsteady Flow Simulation")
"""


@pytest.fixture
def storm(tmp_path, monkeypatch):
    monkeypatch.setattr(run_simulation, "image_stage_executable", lambda run, stage, model_type: stage.executable)
    engine = tmp_path / "engine"
    engine.mkdir()
    (engine / "RasUnsteady").write_text(FAKE_SOLVER)
    (engine / "RasUnsteady").chmod(0o755)
    run, folder, _ = _hecras_launch_run(tmp_path, monkeypatch, flag=True, prepared=True, engine_dir=engine)
    (folder / "Terrain").mkdir()
    (folder / "Terrain" / "terrain.tif").write_bytes(b"terrain")

    def attempt(mode):
        (engine / "mode").write_text(mode)
        return run_launch_stages(run, "hecras2d", wait=lambda proc, logfile, index: (proc.wait(), False), verbose=False)

    return attempt, folder


def test_a_retry_keeps_the_text_of_a_failed_attempt_and_drops_its_copies(storm):
    attempt, folder = storm
    _manifest(folder, ["proj.p01.tmp.hdf", "Terrain/terrain.tif"])
    assert not attempt("blow up").completed
    first = folder / "solve_attempts" / "attempt1"
    assert (first / "proj.p01.tmp.hdf").is_file()
    text = (first / "solve.log").read_bytes()

    second = attempt("blow up")
    third = attempt("finish")

    assert [stage.name for stage in second.stages] == ["solve"]
    assert third.completed
    assert [p.name for p in first.iterdir()] == ["solve.log"]
    assert (first / "solve.log").read_bytes() == text


def test_dropping_a_finished_attempts_copies_leaves_the_linked_subdirectory_intact(storm):
    """The attempt directory links the event folder's subdirectories; its clean-up must not delete through them."""
    attempt, folder = storm
    _manifest(folder, ["proj.p01.tmp.hdf", "Terrain/terrain.tif"])

    assert attempt("finish").completed

    assert (folder / "Terrain" / "terrain.tif").read_bytes() == b"terrain"
    assert [p.name for p in (folder / "solve_attempts" / "attempt1").iterdir()] == ["solve.log"]
