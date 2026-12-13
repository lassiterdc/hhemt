"""Concurrency + compute-on-read regression tests for the log-write-race fix."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from hhemt.analysis import TRITONSWMM_analysis
from hhemt.log import TRITONSWMM_analysis_log


# TEST-NEW-1 (main agent authored) — the canonical lost-update regression (VMS-C).
def test_locked_write_preserves_concurrent_field(tmp_path):
    logfile = tmp_path / "log.json"
    TRITONSWMM_analysis_log(logfile=logfile).write()  # materialize the file
    owner = TRITONSWMM_analysis_log.from_json(logfile)
    stale = TRITONSWMM_analysis_log.from_json(logfile)  # loaded BEFORE owner's write
    owner.datatree_consolidation_complete.set(True)  # LogField.set() auto-writes
    stale.cpu_backend_available.set(True)  # writes from a stale baseline
    reloaded = TRITONSWMM_analysis_log.from_json(logfile)
    assert reloaded.datatree_consolidation_complete.get() is True  # NOT clobbered (pre-fix: None)
    assert reloaded.cpu_backend_available.get() is True


# TEST-NEW-2 (main agent authored) — rollups compute on read; persisted fields gone (VMS-D).
@pytest.mark.contract("log-rollups-compute-on-read")
def test_rollups_compute_on_read_and_are_not_persisted(golden_multisim_analysis):
    a = getattr(golden_multisim_analysis, "analysis", golden_multisim_analysis)
    for f in (
        "all_scenarios_created",
        "all_sims_run",
        "all_TRITONSWMM_performance_timeseries_processed",
        "all_raw_TRITON_outputs_cleared",
        "all_raw_SWMM_outputs_cleared",
    ):
        assert f not in TRITONSWMM_analysis_log.model_fields  # persisted field removed
    assert isinstance(a._all_sims_run, bool)  # property computes on read
    assert isinstance(a._all_scenarios_created, bool)
    assert isinstance(a._all_raw_TRITON_outputs_cleared, bool)


# TEST-NEW-2b (main agent authored) — legacy log.json with stale all_* keys still loads (extra="ignore").
def test_legacy_log_with_stale_rollup_keys_loads(tmp_path):
    logfile = tmp_path / "log.json"
    logfile.write_text(json.dumps({"logfile": str(logfile), "all_sims_run": True, "all_scenarios_created": True}))
    assert TRITONSWMM_analysis_log.from_json(logfile) is not None  # no validation error


# TEST-P2 (resume-retry-resilience Phase 2) — n_resumes additive LogField[int]:
# set() persists and accumulates across reloads (the per-retry cross-process
# increment contract — a new worker per retry loads the persisted value, +1s,
# and writes), and an unset field coalesces None -> 0.
def test_n_resumes_coalesce_and_increment(tmp_path):
    from hhemt.log import TRITONSWMM_model_log

    logfile = tmp_path / "log_tritonswmm.json"
    log = TRITONSWMM_model_log(event_iloc=0, event_idx={}, simulation_folder=tmp_path, logfile=logfile)
    # Unset on a fresh log -> get() is None; readers MUST coalesce to 0.
    assert log.n_resumes.get() is None
    assert (log.n_resumes.get() or 0) == 0

    # First resume increments to 1 and persists (LogField.set auto-writes).
    log.n_resumes.set((log.n_resumes.get() or 0) + 1)
    assert log.n_resumes.get() == 1
    assert log.model_dump(mode="json")["n_resumes"] == 1

    # A fresh load (mimicking a new worker process per retry) sees the persisted
    # value and accumulates — n_resumes counts resumed attempts across allocations.
    reloaded = TRITONSWMM_model_log.from_json(logfile)
    assert reloaded.n_resumes.get() == 1
    reloaded.n_resumes.set((reloaded.n_resumes.get() or 0) + 1)
    assert TRITONSWMM_model_log.from_json(logfile).n_resumes.get() == 2


# TEST-P2b — a legacy per-model log.json that predates n_resumes loads cleanly
# (pydantic default_factory, no migration) and the reader coalesces None -> 0.
def test_legacy_model_log_without_n_resumes_key_coalesces_zero(tmp_path):
    from hhemt.log import TRITONSWMM_model_log

    logfile = tmp_path / "log_tritonswmm.json"
    logfile.write_text(
        json.dumps(
            {
                "event_iloc": 0,
                "event_idx": {},
                "simulation_folder": str(tmp_path),
                "logfile": str(logfile),
                "simulation_completed": {"value": True},
            }
        )
    )
    log = TRITONSWMM_model_log.from_json(logfile)
    assert log.n_resumes.get() is None
    assert (log.n_resumes.get() or 0) == 0


# TEST-NEW-3 (main agent authored) — read-only construction authors no log write (VMS-SW2-renderer).
# Uses the *cached* (start_from_scratch=False) multisim fixture so it does NOT wipe the
# shared `synth_multi_sim` cache that the session-scoped `synthetic_multisim_completed`
# fixture (still used by the solver-bearing tests) depends on when these files
# run in the same pytest session. The start_from_scratch=True variant would destroy that
# shared state and cascade unrelated fixture-precondition failures.
def test_readonly_construction_writes_no_log(synth_multi_sim_analysis_cached):
    a = synth_multi_sim_analysis_cached
    a._update_log()  # ensure the log file exists
    logfile = a.log.logfile
    before = (logfile.stat().st_mtime_ns, logfile.read_bytes())
    TRITONSWMM_analysis(
        a.analysis_config_yaml,
        a._system,
        skip_log_update=True,
        is_main_orchestrator=False,
    )  # renderer path
    after = (logfile.stat().st_mtime_ns, logfile.read_bytes())
    assert before == after  # observer authored no write


# TEST-NEW-4 (routed from SE VMS-TEST-1) — static single-writer-invariant guard.
def test_log_single_writer_invariant():
    import hhemt

    src = Path(hhemt.__file__).parent
    assert "member._update_log()" not in (src / "sensitivity_analysis.py").read_text()
    assert "skip_log_update=True" in (src / "report_renderers" / "_cli.py").read_text()


# TEST-NEW-5 (hhemt-specialist, friction round 27 VMS-D2) — M3 version-skew field drop.
# `write()`'s overlay is filtered by `k in mine`, so a writer whose model does not
# DECLARE an on-disk field erases it silently. Arm (a): non-null undeclared key -> warn.
def test_write_warns_when_it_drops_a_nonnull_undeclared_field(tmp_path, caplog):
    import logging

    from hhemt.log import TRITONSWMM_system_log

    logfile = tmp_path / "system_log.json"
    logfile.write_text(
        json.dumps(
            {
                "logfile": str(logfile),
                "dem_processed": True,
                "triton_head_sha": "deadbeefcafe0000000000000000000000000000",
                "legacy_only_field": "irreplaceable-provenance",
            },
            indent=4,
        )
    )
    log = TRITONSWMM_system_log.from_json(logfile)
    with caplog.at_level(logging.WARNING, logger="hhemt.log"):
        log.write()
    assert "legacy_only_field" not in json.loads(logfile.read_text())  # still dropped
    assert [r for r in caplog.records if "legacy_only_field" in r.getMessage()]


# Arm (b): a DIFFERENTLY-positioned satisfying state — the undeclared key is NULL on
# disk (nothing is lost by dropping it) and a declared field is DELIBERATELY changed.
# Must stay silent, or the warning over-fires on every legitimate write.
def test_write_is_silent_when_the_undeclared_field_is_null(tmp_path, caplog):
    import logging

    from hhemt.log import TRITONSWMM_system_log

    logfile = tmp_path / "system_log.json"
    logfile.write_text(
        json.dumps(
            {
                "logfile": str(logfile),
                "dem_processed": True,
                "triton_head_sha": "deadbeefcafe0000000000000000000000000000",
                "legacy_only_field": None,
            },
            indent=4,
        )
    )
    log = TRITONSWMM_system_log.from_json(logfile)
    with caplog.at_level(logging.WARNING, logger="hhemt.log"):
        log.dem_processed.set(False)
        log.write()
    assert json.loads(logfile.read_text())["dem_processed"] is False
    assert not [r for r in caplog.records if "legacy_only_field" in r.getMessage()]
