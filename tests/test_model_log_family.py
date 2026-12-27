"""A model log's family is named in one place, and a member restart removes all of it.

No solver is compiled or started: the launches use the injected spawn of ``tests.test_model_log_attempts``.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from hhemt.analysis import TRITONSWMM_analysis
from hhemt.run_simulation import model_log_family
from tests.test_model_log_attempts import (
    PIPE_KEY,
    _attempt,
    _attempt_log,
    _nothing,
    pipe_run,  # noqa: F401 -- fixture
)

pytestmark = pytest.mark.contract("model-log-family")


def _seed_ledgers(logfile):
    """Write the two ledgers of ``logfile`` and return their paths."""
    ledgers = [logfile.parent / name / f"{logfile.stem}.jsonl" for name in ("_walltime", "_resume_events")]
    for ledger in ledgers:
        ledger.parent.mkdir(parents=True, exist_ok=True)
        ledger.write_text("{}\n")
    return ledgers


def _restart_member_1(analysis_dir, simlogs):
    analysis = SimpleNamespace(
        analysis_paths=SimpleNamespace(analysis_dir=analysis_dir, simlog_directory=simlogs),
        _workflow_builder=SimpleNamespace(_delete_flags_for_force_rerun=lambda spec: None),
        _get_enabled_model_types=lambda: [PIPE_KEY],
    )
    TRITONSWMM_analysis._clean_restart_wipe(analysis, ["1"])


def test_the_family_is_exactly_the_files_of_one_log(tmp_path):
    logfile = tmp_path / "model_triton_member_1_evt-event.0.log"
    files = [
        logfile,
        _attempt_log(logfile, 2),
        _attempt_log(logfile, 10),
        logfile.with_name(f"{logfile.name}.stages"),
    ]
    for path in files:
        path.write_text("x")
    files += _seed_ledgers(logfile)
    # Neither a file whose suffix is no attempt number nor another event's log belongs to this one.
    _attempt_log(logfile, "3.bak").write_text("x")
    _attempt_log(tmp_path / "model_triton_member_1_evt-event.00.log", 1).write_text("x")

    assert sorted(model_log_family(logfile)) == sorted(files)


def test_a_member_restart_removes_the_family_and_numbering_starts_again(pipe_run, tmp_path, monkeypatch):  # noqa: F811
    run, _, prepared, _ = pipe_run
    analysis_dir = tmp_path / "master"
    (analysis_dir / "members" / "member_1").mkdir(parents=True)
    simlogs = analysis_dir / "logs" / "sims"
    logfile = simlogs / f"model_{PIPE_KEY}_member_1_evt-event.0.log"
    monkeypatch.setattr(run, "_analysis_level_model_logfile", lambda key: logfile)

    _attempt(run, PIPE_KEY, {0: ("prepare\n", prepared), 1: ("solve one\n", _nothing)})
    _attempt(run, PIPE_KEY, {1: ("solve two\n", _nothing)})
    _attempt(run, PIPE_KEY, {1: ("solve three\n", _nothing)})
    ledgers = _seed_ledgers(logfile)
    seeded = [logfile, _attempt_log(logfile, 1), _attempt_log(logfile, 2), logfile.with_name(f"{logfile.name}.stages")]
    seeded += ledgers
    assert all(path.exists() for path in seeded)

    other = simlogs / f"model_{PIPE_KEY}_member_2_evt-event.0.log"
    others = [other, _attempt_log(other, 1), other.with_name(f"{other.name}.stages")]
    for path in others:
        path.write_text("x")
    others += _seed_ledgers(other)

    _restart_member_1(analysis_dir, simlogs)

    assert [path for path in seeded if path.exists()] == []
    assert all(path.exists() for path in others)

    _attempt(run, PIPE_KEY, {1: ("new one\n", _nothing)})
    _attempt(run, PIPE_KEY, {1: ("new two\n", _nothing)})
    assert logfile.read_text() == "new two\n"
    assert _attempt_log(logfile, 1).read_text() == "new one\n"
    assert not _attempt_log(logfile, 2).exists()


def test_a_member_restart_removes_the_files_of_a_log_that_does_not_exist(tmp_path):
    """The runner appends queue time to the wall-time ledger before the first launch creates the model log."""
    analysis_dir = tmp_path / "master"
    (analysis_dir / "members" / "member_1").mkdir(parents=True)
    simlogs = analysis_dir / "logs" / "sims"

    def log(member, event):
        return simlogs / f"model_{PIPE_KEY}_member_{member}_evt-event.{event}.log"

    # One family file per event, so each kind alone has to be enough to name its log.
    queued, _ = _seed_ledgers(log(1, 0))
    _, resumed = _seed_ledgers(log(1, 1))
    for ledger in (simlogs / "_resume_events" / f"{log(1, 0).stem}.jsonl", simlogs / "_walltime" / resumed.name):
        ledger.unlink()
    stages = log(1, 2).with_name(f"{log(1, 2).name}.stages")
    attempt = _attempt_log(log(1, 3), 1)
    for path in (stages, attempt):
        path.write_text("0\n")
    others = _seed_ledgers(log(11, 0))

    _restart_member_1(analysis_dir, simlogs)

    assert [path for path in (queued, resumed, stages, attempt) if path.exists()] == []
    assert all(path.exists() for path in others)
