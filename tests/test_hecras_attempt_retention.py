"""Starting a HEC-RAS solve attempt reduces every earlier attempt directory to its ``solve.log``.

No solver is compiled. The composed solve stage runs in a real subprocess against a fake ``RasUnsteady`` that writes
into its plan HDF and never prints the finish line, so every attempt fails.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from hhemt import run_simulation
from hhemt.run_simulation import run_launch_stages
from tests.test_hecras_launch_phases import _hecras_launch_run, _manifest

pytestmark = pytest.mark.contract("hecras-published-result")

FAKE_SOLVER = f"""#!{sys.executable}
import sys

with open(sys.argv[1], "a") as plan:
    plan.write("partial")
print("Unsteady Flow Simulation Terminated")
"""


def _tree(folder: Path) -> dict[str, bytes | None]:
    """Every entry under ``folder``: a file's bytes, or ``None`` for a directory or a link."""
    return {
        path.relative_to(folder).as_posix(): path.read_bytes() if path.is_file() and not path.is_symlink() else None
        for path in folder.rglob("*")
    }


def test_only_the_newest_failed_attempt_is_whole_and_a_refused_launch_removes_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(run_simulation, "image_stage_executable", lambda run, stage, model_type: stage.executable)
    engine = tmp_path / "engine"
    engine.mkdir()
    (engine / "RasUnsteady").write_text(FAKE_SOLVER)
    (engine / "RasUnsteady").chmod(0o755)
    run, folder, _ = _hecras_launch_run(tmp_path, monkeypatch, flag=True, prepared=True, engine_dir=engine)
    (folder / "Terrain").mkdir()
    (folder / "Terrain" / "terrain.tif").write_bytes(b"terrain")
    _manifest(folder, ["proj.p01.tmp.hdf", "Terrain/terrain.tif"])

    def attempt():
        return run_launch_stages(run, "hecras2d", wait=lambda proc, logfile, index: (proc.wait(), False), verbose=False)

    attempts = folder / "solve_attempts"
    for _ in range(3):
        assert not attempt().completed

    for reduced in ("attempt1", "attempt2"):
        assert [path.name for path in (attempts / reduced).iterdir()] == ["solve.log"]
        assert "Unsteady Flow Simulation Terminated" in (attempts / reduced / "solve.log").read_text()
    newest = attempts / "attempt3"
    assert (newest / "proj.p01.tmp.hdf").read_bytes() == (folder / "proj.p01.tmp.hdf").read_bytes() + b"partial"
    assert (newest / "Terrain").is_symlink()
    assert (newest / "solve.log").is_file()
    assert (folder / "Terrain" / "terrain.tif").read_bytes() == b"terrain"

    before = _tree(attempts)
    (folder / "Terrain" / "terrain.tif").write_bytes(b"changed after the launch gate")

    refused = attempt()

    assert not refused.completed
    assert _tree(attempts) == before
