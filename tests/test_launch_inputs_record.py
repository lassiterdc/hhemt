"""The prepared launch inputs are recorded once, by the preparation.

The composed preparation body runs in a real subprocess with a stub ``xvfb-run`` in place of Wine, over a small
tarball in place of the image's prefix.
"""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
import tarfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from hhemt import analysis as analysis_module
from hhemt import run_simulation
from hhemt.adapters import _hecras_family as family
from hhemt.adapters import registry
from hhemt.adapters.base import CompletionVerdict
from hhemt.adapters.launch_inputs import read_record
from hhemt.analysis import TRITONSWMM_analysis
from hhemt.exceptions import ConfigurationError, ProcessingError
from hhemt.run_simulation import run_launch_stages
from tests.test_hecras_launch_phases import (
    _hecras_compose_run,
    _hecras_launch_run,
    _sha256,
    _StubPrepareAnalysis,
)

pytestmark = pytest.mark.contract("hecras-launch-inputs-record")

NAMES = ("proj.p01.tmp.hdf", "proj.b01", "proj.x01", "proj.u01", "proj.g01.hdf", "prepare_result.json")


@pytest.fixture
def stub_wine(tmp_path, monkeypatch):
    """Run a preparation body with a prefix tarball and an ``xvfb-run`` that exits with the given status."""
    prefix = tmp_path / "prefix"
    python = prefix / "drive_c" / "Python311" / "python.exe"
    python.parent.mkdir(parents=True)
    python.write_bytes(b"")
    tarball = tmp_path / "prefix.tgz"
    with tarfile.open(tarball, "w:gz") as archive:
        archive.add(prefix / "drive_c", arcname="drive_c")
    monkeypatch.setattr(family, "PREFIX_TARBALL_IN_IMAGE", str(tarball))
    stubs = tmp_path / "bin"
    stubs.mkdir()
    (stubs / "xvfb-run").write_text('#!/bin/sh\nexit "$STUB_STATUS"\n')
    (stubs / "xvfb-run").chmod(0o755)

    def run(body: str, status: int = 0) -> int:
        env = {**os.environ, "PATH": f"{stubs}{os.pathsep}{os.environ['PATH']}", "STUB_STATUS": str(status)}
        return subprocess.run(["bash", "-c", body], env=env, capture_output=True, text=True).returncode

    return run


def _composed_preparation(tmp_path) -> tuple[object, Path, str]:
    run, folder = _hecras_compose_run(tmp_path, prepared=True)
    stages = registry.get("hecras2d").compose_launch(run, pickup_where_leftoff=False)
    (body,) = shlex.split(stages[0].arguments[1])
    (folder / "launch_inputs.sha256").unlink()
    return run, folder, body


def test_a_preparation_that_exits_0_records_the_named_inputs(tmp_path, stub_wine):
    run, folder, body = _composed_preparation(tmp_path)

    assert stub_wine(body) == 0

    assert read_record(folder) == {name: _sha256(folder / name) for name in NAMES}
    assert registry.get("hecras2d").judge_completion(run, 0) is CompletionVerdict.COMPLETE


@pytest.mark.parametrize("failure", ["solver script exits non-zero", "a named file is missing"])
def test_a_failed_preparation_leaves_no_record_even_over_an_earlier_one(tmp_path, stub_wine, failure):
    run, folder, body = _composed_preparation(tmp_path)
    assert stub_wine(body) == 0
    if failure == "a named file is missing":
        (folder / "proj.g01.hdf").unlink()
        status = 0
    else:
        status = 3

    assert stub_wine(body, status) != 0

    assert not (folder / "launch_inputs.sha256").exists()
    assert registry.get("hecras2d").judge_completion(run, 0) is CompletionVerdict.INCOMPLETE


def test_the_shared_build_writes_no_record(tmp_path, stub_wine):
    folder = tmp_path / "shared"
    folder.mkdir()

    assert stub_wine(family.prepare_stage_script(folder, "p.json")) == 0

    assert list(folder.iterdir()) == []


def test_a_record_line_that_does_not_parse_names_the_file(tmp_path):
    assert read_record(tmp_path) is None
    (tmp_path / "launch_inputs.sha256").write_text("not a digest line\n")

    with pytest.raises(ProcessingError, match="launch_inputs.sha256"):
        read_record(tmp_path)


def test_prepare_launch_inputs_after_a_solve_lists_the_recorded_pre_solve_hashes(tmp_path, monkeypatch):
    monkeypatch.setattr(run_simulation, "image_stage_executable", lambda run, stage, model_type: stage.executable)
    engine = tmp_path / "engine"
    engine.mkdir()
    (engine / "RasUnsteady").write_text(
        f"#!{sys.executable}\nimport sys\nopen(sys.argv[1], 'a').write('solved')\n"
        "print('Finished Unsteady Flow Simulation')\n"
    )
    (engine / "RasUnsteady").chmod(0o755)
    run, folder, _ = _hecras_launch_run(tmp_path, monkeypatch, flag=False, prepared=True, engine_dir=engine)
    before = {f"out_hecras2d/{name}": _sha256(folder / name) for name in NAMES}
    wait = lambda proc, logfile, index: (proc.wait(), False)  # noqa: E731
    assert run_launch_stages(run, "hecras2d", wait=wait, verbose=False).completed
    analysis_dir = tmp_path / "analysis"
    analysis_dir.mkdir()
    scenario = SimpleNamespace(event_id="evt-0", run=run, scen_paths=SimpleNamespace(sim_folder=tmp_path / "sim"))
    analysis = _StubPrepareAnalysis(analysis_dir, {0: scenario})
    monkeypatch.setattr(analysis_module, "TRITONSWMM_scenario", lambda event_iloc, a: a._scenarios[event_iloc])
    monkeypatch.setattr(run_simulation, "_spawn_stage_process", lambda *args: pytest.fail("a stage started"))

    assert TRITONSWMM_analysis.prepare_launch_inputs(analysis, "hecras2d") is True

    record = json.loads((analysis_dir / "launch_inputs_prepared.json").read_text())
    assert record["scenarios"]["evt-0"]["files"] == before


def test_an_adapter_with_no_recorded_preparation_is_refused_before_anything_runs(tmp_path, monkeypatch):
    analysis = _StubPrepareAnalysis(tmp_path, {})
    monkeypatch.setattr(run_simulation, "_spawn_stage_process", lambda *args: pytest.fail("a stage started"))

    with pytest.raises(ConfigurationError, match="tritonswmm"):
        TRITONSWMM_analysis.prepare_launch_inputs(analysis, "tritonswmm")

    assert analysis.system_processed == 0
    assert analysis.scenarios_prepared == 0
    assert list(tmp_path.iterdir()) == []
