"""Status recovery restores only what its evidence proves (DR-7) and checks the required set (DR-8)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from hhemt.status_recovery import (
    NO_DEMONSTRATED_PATH,
    check_required_set,
    recover_status,
)
from hhemt.summary_paths import _SUMMARY_STEMS_BY_MODEL

MODEL = "swmm"
EVENTS = [f"e{i}" for i in range(1, 9)]


def _flag(status: Path, name: str, *, sidecar: bool = True) -> None:
    (status / name).touch()
    if sidecar:
        (status / f"{name}.json").write_text(json.dumps({"slurm_job_id": "1", "written_at": "t"}))


def _full_event(analysis_dir: Path, event_id: str) -> None:
    """One event with every bare flag and every sidecar present."""
    status = analysis_dir / "_status"
    status.mkdir(parents=True, exist_ok=True)
    (analysis_dir / "sims" / event_id).mkdir(parents=True, exist_ok=True)
    for name in (
        f"b_prepare_evt-{event_id}_complete.flag",
        f"c_run_{MODEL}_evt-{event_id}_complete.flag",
        f"d_process_{MODEL}_evt-{event_id}_complete.flag",
        f"f_consolidate_scenario_evt-{event_id}_complete.flag",
    ):
        _flag(status, name)


def _processed_output(analysis_dir: Path, event_id: str) -> None:
    processed = analysis_dir / "sims" / event_id / "processed"
    for stem in _SUMMARY_STEMS_BY_MODEL[MODEL]:
        (processed / f"{stem}.zarr").mkdir(parents=True, exist_ok=True)


@pytest.fixture
def analysis_dir(tmp_path: Path) -> Path:
    for event_id in EVENTS:
        _full_event(tmp_path, event_id)
    return tmp_path


def test_missing_f_consolidate_sidecar_is_listed_without_path_and_fails_required_set(analysis_dir: Path):
    sidecar = analysis_dir / "_status" / "f_consolidate_scenario_evt-e8_complete.flag.json"
    sidecar.unlink()

    report = recover_status(analysis_dir, sources_by_renderer={})

    assert not sidecar.exists()
    assert report.restored_sidecars == ()
    listed = [a for a in report.unrestorable if a.file == sidecar]
    assert len(listed) == 1
    assert listed[0].event_id == "e8"
    assert listed[0].phase == "f_consolidate_scenario"
    assert listed[0].demonstrated_path == NO_DEMONSTRATED_PATH
    assert not report.required_set.passed
    assert report.required_set.missing == ("_status/f_consolidate_scenario_evt-e8_complete.flag.json",)
    assert report.blocked
    assert NO_DEMONSTRATED_PATH in report.format_text()
    assert not check_required_set(analysis_dir, sources_by_renderer={}).passed


def test_complete_analysis_passes_and_writes_nothing(analysis_dir: Path):
    before = sorted(p.name for p in (analysis_dir / "_status").iterdir())

    report = recover_status(analysis_dir, sources_by_renderer={})

    assert report.restored == ()
    assert report.unrestorable == ()
    assert report.required_set.passed
    assert not report.blocked
    assert sorted(p.name for p in (analysis_dir / "_status").iterdir()) == before


def test_missing_d_process_flag_with_verified_output_restores_bare_flag_only(analysis_dir: Path):
    flag = analysis_dir / "_status" / f"d_process_{MODEL}_evt-e3_complete.flag"
    flag.unlink()
    (analysis_dir / "_status" / f"{flag.name}.json").unlink()
    _processed_output(analysis_dir, "e3")

    report = recover_status(analysis_dir, sources_by_renderer={})

    assert flag.exists()
    assert flag.stat().st_size == 0
    assert not (analysis_dir / "_status" / f"{flag.name}.json").exists()
    assert [(r.event_id, r.phase, r.file) for r in report.restored] == [("e3", "d_process", flag)]
    assert report.restored_sidecars == ()
    assert not list(analysis_dir.rglob(".tmp.flag*"))
    sidecar_listed = [a for a in report.unrestorable if a.file.name == f"{flag.name}.json"]
    assert [a.demonstrated_path for a in sidecar_listed] == ["override_force_rerun (event-scoped, stage=process)"]


def test_missing_flag_without_output_is_listed_and_not_written(analysis_dir: Path):
    flag = analysis_dir / "_status" / f"d_process_{MODEL}_evt-e3_complete.flag"
    flag.unlink()

    report = recover_status(analysis_dir, sources_by_renderer={})

    assert not flag.exists()
    assert report.restored == ()
    assert any(a.file == flag and a.phase == "d_process" for a in report.unrestorable)


def test_dry_run_writes_no_file(analysis_dir: Path):
    flag = analysis_dir / "_status" / f"d_process_{MODEL}_evt-e3_complete.flag"
    flag.unlink()
    _processed_output(analysis_dir, "e3")

    report = recover_status(analysis_dir, dry_run=True, sources_by_renderer={})

    assert not flag.exists()
    assert [r.file for r in report.restored] == [flag]


def test_sidecar_restored_only_from_authoritative_record_with_exact_fields(analysis_dir: Path):
    sidecar = analysis_dir / "_status" / f"c_run_{MODEL}_evt-e2_complete.flag.json"
    sidecar.unlink()
    record = {"slurm_job_id": "24585978", "written_at": "2026-12-19T10:00:00-05:00", "rule_name": "c_run"}

    incomplete = recover_status(
        analysis_dir,
        sources_by_renderer={},
        authoritative_records={sidecar.name: {"written_at": "2026-12-19T10:00:00-05:00"}},
    )
    assert not sidecar.exists()
    assert incomplete.restored_sidecars == ()

    report = recover_status(analysis_dir, sources_by_renderer={}, authoritative_records={sidecar.name: record})

    assert json.loads(sidecar.read_text()) == record
    assert [s.file for s in report.restored_sidecars] == [sidecar]
    assert report.required_set.passed
