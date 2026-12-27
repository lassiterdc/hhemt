"""Reviewer probe of the earlier-attempt reduction, executed in a real subprocess without a manifest."""

from __future__ import annotations

import subprocess

import pytest

from hhemt.adapters import _hecras_solve as solve

pytestmark = pytest.mark.contract("hecras-published-result")


def test_the_reduction_survives_awkward_entries_without_a_manifest_and_never_reuses_a_number(tmp_path):
    engine = tmp_path / "engine"
    engine.mkdir()
    (engine / "RasUnsteady").write_text("#!/bin/sh\necho stub failed\nexit 3\n")
    (engine / "RasUnsteady").chmod(0o755)
    folder = tmp_path / "event folder"
    folder.mkdir()
    (folder / "proj.p01.tmp.hdf").write_bytes(b"plan")
    outside = tmp_path / "linked"
    outside.mkdir()
    (outside / "keep.tif").write_bytes(b"terrain")
    attempts = folder / "solve_attempts"
    (attempts / "attempt1").mkdir(parents=True)  # a run killed before it copied anything
    tenth = attempts / "attempt10"
    tenth.mkdir()
    (tenth / "solve.log").write_text("tenth\n")
    (tenth / "a name with spaces").write_bytes(b"x")
    (tenth / "-rf").write_bytes(b"x")
    (tenth / "Terrain").symlink_to(outside)
    (tenth / "nested").mkdir()
    (tenth / "nested" / "made_by_solver").write_bytes(b"x")

    script = solve.solve_stage_script(folder, str(engine), 1)
    done = subprocess.run(["bash", "-c", script], capture_output=True, text=True)

    assert done.returncode == 3, done.stderr
    assert list((attempts / "attempt1").iterdir()) == []
    assert [p.name for p in tenth.iterdir()] == ["solve.log"]
    assert (tenth / "solve.log").read_text() == "tenth\n"
    assert (outside / "keep.tif").read_bytes() == b"terrain"
    assert (attempts / "attempt11" / "proj.p01.tmp.hdf").read_bytes() == b"plan"
    assert solve.next_solve_attempt_dir(folder).name == "attempt12"
