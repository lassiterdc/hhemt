"""A native HEC-RAS solve is COMPLETE exactly when it published ``proj.p01.solved.hdf``.

No solver is compiled. The composed solve stage runs in a real subprocess against a fake ``RasUnsteady`` under the
engine directory.
"""

from __future__ import annotations

import sys
from types import SimpleNamespace

import h5py
import pytest

from hhemt import run_simulation
from hhemt.adapters import registry
from hhemt.adapters.base import CompletionVerdict
from hhemt.adapters.hecras2dpipe import Hecras2dPipeAdapter
from hhemt.exceptions import ConfigurationError
from hhemt.run_simulation import run_launch_stages
from tests.test_hecras_launch_phases import _hecras_launch_run, _manifest, _sha256

pytestmark = pytest.mark.contract("hecras-published-result")

FINISH_LINE = "Finished Unsteady Flow Simulation"

# `mode` beside it: "finish" (finish line, exit 0), "killed" (finish line, exit 137), "unfinished" (no finish line).
# Every start appends to `starts`, and the plan HDF it writes holds that start's number.
FAKE_SOLVER = f"""#!{sys.executable}
import sys
from pathlib import Path

here = Path(sys.argv[0]).parent
with (here / "starts").open("a") as starts:
    starts.write("started\\n")
with open(sys.argv[1], "a") as plan:
    plan.write("solved" + str(len((here / "starts").read_text().splitlines())))
mode = (here / "mode").read_text()
if mode != "unfinished":
    print("{FINISH_LINE}")
sys.exit(137 if mode == "killed" else 0)
"""

INPUTS = ["proj.p01.tmp.hdf", "proj.b01", "proj.x01", "proj.u01", "proj.g01.hdf", "prepare_result.json"]


@pytest.fixture
def storm(tmp_path, monkeypatch):
    """A prepared storm, with the preparation's ``proj.p01.hdf`` stub, and a fake native solver."""
    monkeypatch.setattr(run_simulation, "image_stage_executable", lambda run, stage, model_type: stage.executable)
    engine = tmp_path / "engine"
    engine.mkdir()
    (engine / "RasUnsteady").write_text(FAKE_SOLVER)
    (engine / "RasUnsteady").chmod(0o755)

    def build(*, flag):
        run, folder, _ = _hecras_launch_run(tmp_path, monkeypatch, flag=flag, prepared=True, engine_dir=engine)
        (folder / "proj.p01.hdf").write_bytes(b"the preparation's stub")

        def attempt(mode):
            (engine / "mode").write_text(mode)
            return run_launch_stages(
                run, "hecras2d", wait=lambda proc, logfile, index: (proc.wait(), False), verbose=False
            )

        return run, folder, attempt

    def starts():
        record = engine / "starts"
        return len(record.read_text().splitlines()) if record.exists() else 0

    return build, starts


@pytest.mark.parametrize(
    ("mode", "published", "reason_says"),
    [
        ("killed", False, "exited non-zero"),
        ("unfinished", False, f"holds no {FINISH_LINE!r} line"),
        ("finish", True, None),
    ],
)
def test_only_an_exit_0_with_the_finish_line_publishes(storm, monkeypatch, mode, published, reason_says):
    build, _ = storm
    run, folder, attempt = build(flag=False)
    prepared = _sha256(folder / "proj.p01.tmp.hdf")
    opened = []
    monkeypatch.setattr(h5py, "File", lambda *args, **kwargs: opened.append(args))

    result = attempt(mode)

    assert (folder / "proj.p01.solved.hdf").is_file() is published
    assert result.completed is published
    adapter = registry.get("hecras2d")
    expected = CompletionVerdict.COMPLETE if published else CompletionVerdict.INCOMPLETE
    assert adapter.judge_completion(run, 1) is expected
    assert adapter.judge_completion(run, 0) is CompletionVerdict.COMPLETE
    if published:
        assert result.last.reason is None
        assert [p.name for p in (folder / "solve_attempts" / "attempt1").iterdir()] == ["solve.log"]
    else:
        assert reason_says in result.last.reason.text
        assert reason_says in adapter.incomplete_reason(run, 1).text
    assert _sha256(folder / "proj.p01.tmp.hdf") == prepared
    assert opened == []


def test_a_forced_launch_of_a_released_storm_solves_the_pinned_inputs_again(storm):
    build, starts = storm
    run, folder, attempt = build(flag=True)
    _manifest(folder, INPUTS)
    pinned = {name: _sha256(folder / name) for name in [*INPUTS, "launch_manifest.sha256", "launch_inputs.sha256"]}
    attempt("finish")
    first = (folder / "proj.p01.solved.hdf").read_bytes()
    run._scenario.get_log.return_value.force_rerun_pending.get.return_value = True

    again = attempt("finish")

    assert again.completed
    assert [stage.index for stage in again.stages] == [0, 1]
    assert starts() == 2
    assert (folder / "proj.p01.solved.hdf").read_bytes() != first
    assert {name: _sha256(folder / name) for name in pinned} == pinned

    (folder / "proj.u01").write_bytes(b"changed after the release")
    refused = attempt("finish")

    assert not refused.completed
    assert starts() == 2
    assert not (folder / "proj.p01.solved.hdf").exists()


def test_a_configuration_refusal_keeps_the_published_result(storm):
    build, _ = storm
    run, folder, attempt = build(flag=False)
    attempt("finish")
    images = run._analysis._system.cfg_system.solver_images["hecras2d"]
    images["prepare"].engine_dir = folder

    with pytest.raises(ConfigurationError, match="takes no engine directory"):
        registry.get("hecras2d").compose_launch(run, pickup_where_leftoff=False)

    assert (folder / "proj.p01.solved.hdf").is_file()


def test_the_wine_routes_launch_refusal_keeps_the_published_result(tmp_path):
    folder = tmp_path / "sim" / "out_hecras2dpipe"
    folder.mkdir(parents=True)
    (folder / "proj.p01.solved.hdf").write_bytes(b"result")
    entry = SimpleNamespace(sha256="a" * 64, engine_dir=None)
    images = {"hecras2dpipe": {"prepare": entry, "solve": SimpleNamespace(sha256="b" * 64, engine_dir=None)}}
    run = SimpleNamespace(
        _scenario=SimpleNamespace(scen_paths=SimpleNamespace(sim_folder=tmp_path / "sim")),
        _analysis=SimpleNamespace(
            cfg_analysis=SimpleNamespace(n_omp_threads=1),
            _system=SimpleNamespace(cfg_system=SimpleNamespace(solver_images=images)),
        ),
    )

    with pytest.raises(ConfigurationError, match="completion contract"):
        Hecras2dPipeAdapter("wine").compose_launch(run, pickup_where_leftoff=False)

    assert (folder / "proj.p01.solved.hdf").is_file()
