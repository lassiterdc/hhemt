"""Third set of Rivanna launch patches of the Norfolk HEC-RAS ensemble, upstreamed: the plan-end clip to the
hydrograph coverage and the preprocess step that fails with HEC-RAS's ``data_errors.txt`` (the shared-cell runoff
split is tested in ``test_hecras_pipe_translator.py``).

Every check runs on stand-ins; no Wine, image or solver runs.
"""

from __future__ import annotations

import importlib.machinery
import importlib.util
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from hhemt.adapters.hecras2d import _clip_to_series

SRC = Path(__file__).resolve().parents[1] / "src" / "hhemt" / "adapters"

# --- plan end clip -------------------------------------------------------------------------------------------------

START = datetime(2020, 1, 1, 0, 0)


def test_a_plan_longer_than_the_hydrograph_is_shortened_to_the_last_covered_time():
    end = _clip_to_series(START, datetime(2020, 1, 2), hydrograph_rows=11, interval_s=360)
    assert end == datetime(2020, 1, 1, 1, 0)  # (11 - 1) * 360 s


def test_a_plan_the_hydrograph_covers_keeps_the_swmm_end():
    swmm_end = datetime(2020, 1, 1, 2, 0)
    assert _clip_to_series(START, swmm_end, hydrograph_rows=1000, interval_s=360) == swmm_end


# --- the preprocess step fails with HEC-RAS's own text -------------------------------------------------------------


@pytest.fixture
def prepare(monkeypatch):
    """The preparation script as a module, with ``ras_commander`` replaced by a stand-in naming a fake Ras.exe."""
    stub = ModuleType("ras_commander")
    stub.ras = SimpleNamespace(ras_exe_path="Ras.exe")
    monkeypatch.setitem(sys.modules, "ras_commander", stub)
    loader = importlib.machinery.SourceFileLoader("hecras_prepare_under_test", str(SRC / "hecras_prepare.py.in"))
    module = importlib.util.module_from_spec(importlib.util.spec_from_loader(loader.name, loader))
    loader.exec_module(module)
    return module


def _project(tmp_path: Path) -> Path:
    for name in ("proj.prj", "proj.p01", "proj.p01.tmp.hdf"):  # the tmp.hdf is the shared build's stale copy
        (tmp_path / name).write_text("old")
        os.utime(tmp_path / name, ns=(1_000_000_000, 1_000_000_000))  # older than any file the fake run writes
    return tmp_path


def _params(project: Path, flags: str) -> dict:
    return {"project_dir": str(project), "plan": "01", "ras_flags": flags}


def _fake_ras(monkeypatch, project: Path, *, writes: dict[str, str]) -> None:
    def run(command, **kwargs):
        for name, text in writes.items():
            (project / name).write_text(text)
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(subprocess, "run", run)


def test_a_preprocess_that_exits_zero_without_writing_tmp_hdf_fails_with_the_data_errors_text(
    prepare, monkeypatch, tmp_path
):
    project = _project(tmp_path)
    text = "Time series data ends before the end of the simulation"
    _fake_ras(monkeypatch, project, writes={"proj.p01.data_errors.txt": text})
    with pytest.raises(RuntimeError, match="ends before the end of the simulation") as error:
        prepare._preprocess_plan(_params(project, "-c -Linux"))
    assert "proj.p01.tmp.hdf" in str(error.value)


def test_a_preprocess_that_wrote_tmp_hdf_passes(prepare, monkeypatch, tmp_path):
    project = _project(tmp_path)
    _fake_ras(monkeypatch, project, writes={"proj.p01.tmp.hdf": "new", "proj.p01.data_errors.txt": "none"})
    detail = prepare._preprocess_plan(_params(project, "-c -Linux"))
    assert "proj.p01.tmp.hdf" in detail["written"]


def test_a_preprocess_without_the_linux_flag_is_not_judged_by_tmp_hdf(prepare, monkeypatch, tmp_path):
    project = _project(tmp_path)
    _fake_ras(monkeypatch, project, writes={})
    assert prepare._preprocess_plan(_params(project, "-c"))["return_code"] == 0
