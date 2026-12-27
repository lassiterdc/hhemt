"""The edges of the published HEC-RAS result: which launches keep it, which remove it, and what reads it."""

from __future__ import annotations

import sys
from types import SimpleNamespace

import h5py
import pytest

from hhemt import run_simulation
from hhemt.adapters import _hecras_family as family
from hhemt.run_simulation import run_launch_stages
from tests.test_hecras_launch_phases import _hecras_launch_run, _manifest

pytestmark = pytest.mark.contract("hecras-published-result")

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
    """A prepared storm under a path with a space, and a fake native solver."""
    monkeypatch.setattr(run_simulation, "image_stage_executable", lambda run, stage, model_type: stage.executable)
    root = tmp_path / "with space"
    engine = root / "engine dir"
    engine.mkdir(parents=True)
    (engine / "RasUnsteady").write_text(FAKE_SOLVER)
    (engine / "RasUnsteady").chmod(0o755)

    def build(*, flag=False):
        run, folder, _ = _hecras_launch_run(root, monkeypatch, flag=flag, prepared=True, engine_dir=engine)

        def attempt(mode, **options):
            (engine / "mode").write_text(mode)
            return run_launch_stages(
                run, "hecras2d", wait=lambda proc, logfile, index: (proc.wait(), False), verbose=False, **options
            )

        return run, folder, attempt

    return build


def test_neither_a_later_launch_nor_a_prepare_only_call_touches_a_finished_result(storm):
    _, folder, attempt = storm()
    assert attempt("finish").completed
    published = folder / "proj.p01.solved.hdf"
    result = published.read_bytes()

    assert attempt("finish") is None
    assert attempt("finish", stop_after_stage=0) is None

    assert published.read_bytes() == result


def test_a_forced_launch_whose_solve_does_not_finish_leaves_no_earlier_result(storm):
    run, folder, attempt = storm(flag=True)
    _manifest(folder, ["proj.p01.tmp.hdf", "proj.u01"])
    assert attempt("finish").completed
    run._scenario.get_log.return_value.force_rerun_pending.get.return_value = True

    again = attempt("unfinished")

    assert not again.completed
    assert not (folder / "proj.p01.solved.hdf").exists()


@pytest.mark.parametrize("damage", [OSError("unreadable"), RuntimeError("damaged internals")])
def test_resource_evidence_reads_the_published_file_and_reports_no_build_when_it_cannot(tmp_path, monkeypatch, damage):
    folder = tmp_path / "sim" / "out_hecras2d"
    folder.mkdir(parents=True)
    with h5py.File(folder / "proj.p01.solved.hdf", "w") as hdf:
        hdf.attrs["File Version"] = b"HEC-RAS 7.0.2"
    analysis = SimpleNamespace(cfg_analysis=SimpleNamespace(n_omp_threads=1))
    scenario = SimpleNamespace(scen_paths=SimpleNamespace(sim_folder=tmp_path / "sim"))

    assert family.resource_evidence(analysis, scenario, 0, "hecras2d")["actual_build_type"] == "HEC-RAS 7.0.2"

    def fail(*args, **kwargs):
        raise damage

    monkeypatch.setattr(h5py, "File", fail)

    assert family.resource_evidence(analysis, scenario, 0, "hecras2d")["actual_build_type"] is None
