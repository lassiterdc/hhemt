"""Phase 3: sensitivity master reprocess refreshes per-member + master datatree.

The Phase 3 reprocess contract (R12 in the master plan): a sensitivity
master analysis at the post-master-consolidate state can be reprocessed
with ``sensitivity.reprocess(start_with="consolidate", execution_mode="local")``
to regenerate ``sensitivity_datatree.zarr`` (and the master consolidate
flag) without re-running any simulation rule.

Every row of this module runs on the committed sensitivity GOLDEN (``golden_member``, built from
``tests/fixtures/golden_trees.py``) instead of a session-scoped completed synthetic tree: they extract the golden into
``tmp_path`` and reprocess it, or refuse to, so they need no solver build. Each row asserts what it asserted
before: the master datatree zarr's mtime advances or is preserved, the reprocess succeeds or the refusal arrives.
The fixture writes the Snakefile without planning it, so it starts no process. A row whose own reprocess starts
Snakemake (a real run or a ``--dry-run``) is ``rivanna_only``; the other rows run on a local workstation.

Phase 3 (reprocess_orchestrator_liveness_gate) adds the sensitivity
analogues of gate-integration scenarios (a)/(b)/(e) against the master
``_status/_orchestrator/`` authority dir: reprocess PROCEEDS past
``_submitted/`` sim-worker sentinels with no live driver, REFUSES fast on a
live ``_orchestrator/`` driver, and NEVER reaches the interactive
``input()`` prompt.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from hhemt import orchestrator_sentinels as osent
from hhemt.provenance import store_build_mismatch
from hhemt.utils import resolve_experiment_tree
from hhemt.workflow import _NON_INTERACTIVE_LOCK_CLEAR_ENV, WorkflowError

pytestmark = [pytest.mark.requires_snakemake_subprocess, pytest.mark.contract("sensitivity-reprocess-downstream-only")]

# A reprocess runs its rules as child interpreters, and each child constructs an analysis, which refuses a toolkit
# checkout with uncommitted tracked changes (``hhemt.validation.running_identity`` -> ``dirty``). The golden fixtures
# clear ``dirty`` in THIS process only; a child needs the same, so this shim is put first on the children's
# ``PYTHONPATH`` as a ``sitecustomize`` that clears ``dirty`` once ``hhemt.validation`` is imported. On a clean
# tree the shim changes nothing (``dirty`` is already False). It touches no sha, so the identity gate still compares
# the configured ``hhemt_sha`` with the real commit.
_IDENTITY_SHIM = """
import dataclasses
import importlib.abc
import importlib.machinery
import sys


class _ClearDirty(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name != "hhemt.validation":
            return None
        spec = importlib.machinery.PathFinder.find_spec(name, path)
        if spec is None or spec.loader is None:
            return spec
        loader = spec.loader
        exec_module = loader.exec_module

        def patched(module):
            exec_module(module)
            real = module.running_identity
            module.running_identity = lambda: dataclasses.replace(real(), dirty=False)

        loader.exec_module = patched
        return spec


sys.meta_path.insert(0, _ClearDirty())
"""


@pytest.fixture
def golden_member(golden_sensitivity_analysis_keeping_scenarios, monkeypatch, tmp_path):
    """The sensitivity golden as the ``sensitivity`` facade the old tests got from the completed-session clone.

    Three things a golden does not provide for a reprocess: the Snakefile (SPEC section 9 does not carry it), which is
    written from the builder without planning it, so that building the fixture starts no process; the interpreter on
    ``PATH`` (the sensitivity Snakefile calls a bare ``python``); and a toolkit
    identity the child interpreters accept on a tree with uncommitted changes (``_IDENTITY_SHIM``).

    It also declares the consolidation build stale-but-acceptable (``HHEMT_DECLARE_STALE_BUILD=1``, the operator escape
    of ``provenance.store_build_mismatch``). A golden's log carries no consolidation build stamp, and an absent stamp
    is always a mismatch, so without the declaration the build gate is armed on every golden and rebuilds the
    consolidated store unconditionally, which would make the rows that assert PRESERVATION fail and the rows that
    assert an mtime ADVANCE pass vacuously. With it the gate reuses the store exactly as on a matching build."""
    return _prepare_golden_member(golden_sensitivity_analysis_keeping_scenarios, monkeypatch, tmp_path)


@pytest.fixture
def golden_member_two_pass(golden_sensitivity_analysis_keeping_scenarios, monkeypatch, tmp_path):
    """``golden_member`` with ``toggle_timeseries_two_pass_fallback: true`` in every member file but the first's.

    A reprocess of the first member alone rebuilds the other members' consolidated stores, whose stored build stamp
    is stale, by a path the write-through cannot take over, so those members consolidate by the older two passes
    with the transient setting stated on. The first member (the subset) keeps the setting off, so it still goes
    through its allocation and write rules (DR-20) and the test still covers that write path.

    How the setting reaches the Snakemake subprocess: the subprocess reads each member's YAML file
    (``members/member_N/member_N.yaml``, the ``sub_config_args`` of its rules), not this process's objects. The
    sensitivity writes those files once, at construction, from the experiment config and the member's row
    (``_create_members``, driver only: ``_should_materialize_analysis_yaml``), and a reprocess reconstructs nothing
    of the kind, so a member file edited after construction and before the reprocess is the file the subprocess
    reads. Each file is loaded and written back with the one key set; the master config and the first member's file
    are untouched. If a reprocess did regenerate the files, the setting would be lost and the stale members would
    meet the refusal again."""
    import yaml

    member = _prepare_golden_member(golden_sensitivity_analysis_keeping_scenarios, monkeypatch, tmp_path)
    first, *others = list(member.members)
    assert others, "the subset test needs a member outside the subset"
    for member_id in others:
        path = Path(member.members[member_id].analysis_config_yaml)
        document = yaml.safe_load(path.read_text(encoding="utf-8"))
        document["toggle_timeseries_two_pass_fallback"] = True
        path.write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf-8")
    assert first not in others
    return member


def _prepare_golden_member(analysis, monkeypatch, tmp_path):
    """The environment and Snakefile a golden needs before a reprocess (see ``golden_member``); its facade."""


    shim_dir = tmp_path / "identity_shim"
    shim_dir.mkdir()
    (shim_dir / "sitecustomize.py").write_text(_IDENTITY_SHIM)
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(filter(None, [str(shim_dir), os.environ.get("PYTHONPATH", "")])))
    monkeypatch.setenv("PATH", os.pathsep.join([str(Path(sys.executable).parent), os.environ.get("PATH", "")]))
    monkeypatch.setenv("HHEMT_DECLARE_STALE_BUILD", "1")
    snakefile = Path(analysis.analysis_paths.analysis_dir) / "Snakefile"
    content = analysis.sensitivity._workflow_builder.generate_master_snakefile_content()
    snakefile.write_text(content, encoding="utf-8")
    return analysis.sensitivity


def _fake_ps_run(ps_alive):
    """``subprocess.run`` stub: ``ps -p {pid}`` exits 0 iff pid in ``ps_alive``."""

    def _run(cmd, *a, **k):
        rc = 1
        if cmd[:2] == ["ps", "-p"] and int(cmd[2]) in ps_alive:
            rc = 0
        return subprocess.CompletedProcess(cmd, rc, b"", b"")

    return _run


def _zarr_mtime_target(zarr):
    """mtime signal robust to zarr layout: prefer ``.zgroup``; fall back to root."""
    zgroup = zarr / ".zgroup"
    return zgroup if zgroup.exists() else zarr


def _tree_signature(root):
    """Every file under ``root`` with its size and nanosecond mtime: any rewrite, removal or addition changes it."""
    return {
        str(path.relative_to(root)): (path.stat().st_size, path.stat().st_mtime_ns)
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def _stamp_master_current(mdt):
    """Give the golden master the root stamp a finished consolidation writes last.

    The golden predates the stamp; a root without the current stamp is read as an interrupted write and its summary
    groups are rewritten, which is the recovery this test is not about.
    """
    import zarr

    from hhemt.processing_analysis import TRITONSWMM_analysis_post_processing as post

    zarr.open_group(str(mdt), mode="r+").attrs["consolidation_version"] = post.CONSOLIDATION_VERSION


def test_a_changed_tree_has_a_different_signature(tmp_path):
    """Control for the preservation test: the signature reds a rewrite, a removal and an addition of any file."""
    (tmp_path / "member_0" / "timeseries").mkdir(parents=True)
    kept = tmp_path / "member_0" / "timeseries" / "c0"
    kept.write_bytes(b"series")
    before = _tree_signature(tmp_path)
    assert _tree_signature(tmp_path) == before
    kept.write_bytes(b"series!")
    assert _tree_signature(tmp_path) != before, "a rewritten chunk must change the signature"
    kept.unlink()
    assert _tree_signature(tmp_path) != before, "a removed chunk must change the signature"
    kept.write_bytes(b"series")
    (tmp_path / "member_0" / "extra").write_bytes(b"x")
    assert _tree_signature(tmp_path) != before, "an added file must change the signature"


@pytest.mark.rivanna_only
def test_sensitivity_reprocess_consolidate_default_preserves_zarr(golden_member):
    """Phase 2 FQ1 default (regenerate_existing=False): sensitivity master
    reprocess(consolidate) PRESERVES the master datatree zarr and re-fires the report.

    The property is content preserved, not one directory's mtime: every file of the master, its summary branches and
    its series branches, keeps its size and mtime. The master of a finished consolidation carries its root stamp, so
    the stamp is written first (the golden predates it); a wrong implementation that rewrites the summary groups or
    deletes the series branches changes some file and reds the equality."""
    member = golden_member
    mdt = resolve_experiment_tree(member.experiment.analysis_paths.analysis_dir)
    assert mdt.exists(), "fixture should have materialized sensitivity_datatree.zarr"
    _stamp_master_current(mdt)
    signature0 = _tree_signature(mdt)
    assert signature0, "control: the master must hold files, or the equality below is vacuous"
    result = member.reprocess(start_with="consolidate", execution_mode="local")
    assert result["success"], f"reprocess failed: {result.get('message')!r}"
    signature1 = _tree_signature(mdt)
    changed = sorted(k for k in set(signature0) | set(signature1) if signature0.get(k) != signature1.get(k))
    assert not changed, (
        "Default sensitivity reprocess(consolidate) must PRESERVE the master datatree zarr (every file unchanged). "
        f"target={mdt!r}; {len(changed)} file(s) differ, first: {changed[:5]}"
    )
    # Report re-rendered against the preserved zarr.
    master_dir = member.experiment.analysis_paths.analysis_dir
    html = master_dir / "analysis_report.html"
    zf = master_dir / "analysis_report.zip"
    assert html.exists() or zf.exists(), (
        f"Default sensitivity reprocess must re-render the master report; none found at {master_dir}."
    )


@pytest.mark.rivanna_only
def test_sensitivity_reprocess_consolidate_regenerate_existing_rebuilds_zarr(golden_member):
    """Phase 2 regenerate_existing=True: sensitivity master reprocess(consolidate)
    deletes and rebuilds the master datatree zarr (mtime advances)."""
    member = golden_member
    mdt = resolve_experiment_tree(member.experiment.analysis_paths.analysis_dir)
    assert mdt.exists(), "fixture precondition: master zarr present"
    # DROP-WITNESS PRECONDITION. This test asserts an mtime ADVANCE, which is only
    # evidence about regenerate_existing=True while the consolidation build gate is
    # DISARMED. An armed gate rebuilds unconditionally, so the advance would occur
    # whether or not the flag did anything and the assertion would pass vacuously.
    # This ERRORS rather than skipping, and the distinction is the entire value of the
    # guard: a skip is green, so a warm cache would silently delete this coverage on
    # every run and nothing would report it -- which is exactly the invisible loss this
    # precondition exists to prevent. One character apart in pytest; do not soften it.
    member.experiment._refresh_log()
    _stamped_build = (
        member.experiment.log.consolidation_build_stamp.get()
        if hasattr(member.experiment.log, "consolidation_build_stamp")
        else None
    )
    _armed = store_build_mismatch(mdt, _stamped_build)
    assert _armed is None, (
        "INCONCLUSIVE, not a product failure: the consolidation build gate is armed on "
        f"this tree, so the mtime advance below would be unconditional. {_armed}"
    )
    mtime_target = _zarr_mtime_target(mdt)
    mtime0 = mtime_target.stat().st_mtime
    result = member.reprocess(start_with="consolidate", execution_mode="local", regenerate_existing=True)
    assert result["success"], f"reprocess(regenerate_existing=True) failed: {result.get('message')!r}"
    assert mtime_target.stat().st_mtime > mtime0, (
        "regenerate_existing=True sensitivity reprocess(consolidate) must REBUILD the "
        f"master datatree zarr (mtime advance). target={mtime_target!r}."
    )


@pytest.mark.rivanna_only
def test_sensitivity_reprocess_consolidate_subset_member_ids(golden_member_two_pass):
    """sensitivity.reprocess(member_ids=[...]) restricts per-member invalidation to the subset.

    The invalidation step only deletes the named per-member consolidate flags; the
    master consolidate flag is invalidated regardless. After reprocess, both the
    subset's per-member flags and the master flag must be re-created (success exit
    proves Snakemake completed the consolidate + experiment_consolidation chain).
    """
    member = golden_member_two_pass
    status_dir = member.experiment.analysis_paths.analysis_dir / "_status"
    all_member_ids = [str(sid) for sid in member.members.keys()]
    # Subset: first member only.
    subset = all_member_ids[:1]
    result = member.reprocess(
        start_with="consolidate",
        member_ids=subset,
        execution_mode="local",
    )
    assert result["success"], f"reprocess(subset) failed: {result.get('message')!r}"
    # Master flag re-created after reprocess.
    assert (status_dir / "f_consolidate_experiment_complete.flag").exists()
    # Every per-member flag exists post-reprocess (the subset ones re-created, the
    # others were never invalidated).
    for sid in all_member_ids:
        assert (status_dir / f"e_consolidate_member-{sid}_complete.flag").exists()


# This row calls reprocess for real and cannot be replaced by a dry-run plan. Under ``dry_run`` the driver claim
# (``_acquire_reprocess_driver_claim``, src/hhemt/workflow.py line 8196: ``if dry_run:`` returns None) and the
# liveness gate (src/hhemt/workflow.py line 7564: ``if not dry_run and claimed_driver_id is None:``) are both
# skipped, so a dry-run plan succeeds whether or not the gate would refuse and cannot show that the gate lets this
# call through.
@pytest.mark.rivanna_only
def test_sensitivity_reprocess_proceeds_with_submitted_workers_no_orchestrator(
    golden_member,
):
    """(a) R2: sensitivity reprocess PROCEEDS when ``_submitted/`` sim-WORKER
    sentinels are present in the master dir but no live ``_orchestrator/``
    DRIVER sentinel exists."""
    member = golden_member
    master_dir = member.experiment.analysis_paths.analysis_dir
    submitted = master_dir / "_status" / "_submitted"
    submitted.mkdir(parents=True, exist_ok=True)
    worker = submitted / "run_tritonswmm_evt-gatecheck.json"
    worker.write_text(json.dumps({"slurm_jobid": "999999"}))
    try:
        result = member.reprocess(start_with="consolidate", execution_mode="local", verbose=False)
        assert result.get("success"), (
            "Sensitivity reprocess must proceed with _submitted/ workers present and no "
            f"live _orchestrator/ sentinel; got {result.get('message', '(no message)')!r}. "
            f"Snakemake log: {result.get('snakemake_logfile')}"
        )
    finally:
        worker.unlink(missing_ok=True)


def test_sensitivity_reprocess_refuses_fast_with_live_orchestrator(golden_member, monkeypatch):
    """(b) R3: a live master ``_orchestrator/`` DRIVER sentinel makes the
    sensitivity reprocess refuse fast with a ``WorkflowError``.

    Tested at the ``submit_reprocess_workflow`` builder level so no per-member or
    master flags are invalidated (the facade's pre-invalidation is irrelevant —
    the gate fires first in submit).
    """
    member = golden_member
    builder = member._workflow_builder
    master_dir = member.experiment.analysis_paths.analysis_dir
    osent.write_orchestrator_sentinel(master_dir, driver_id="live-driver", workflow_submission_mode="local", pid=4242)
    monkeypatch.setattr("subprocess.run", _fake_ps_run({4242}))
    try:
        with pytest.raises(WorkflowError) as excinfo:
            builder.submit_reprocess_workflow(
                start_with="consolidate", execution_mode="local", dry_run=False, verbose=False
            )
        # Assert the LIVENESS CLASSIFICATION, not the prose. The tri-state gate
        # (Gotcha 72) emits "live-or-indeterminate orchestration driver" as a
        # generic prefix for BOTH liveness=ALIVE and liveness=UNKNOWN/held, so
        # asserting that prefix would pass even if a definitively-live driver were
        # misclassified as indeterminate — deleting the discrimination this test
        # exists to provide. `liveness=ALIVE` is the semantic tag and is what R3
        # actually requires here (verified 2026-07-21: the emitted entry is
        # `live-driver (mode=local, host=local-workstation, liveness=ALIVE)`).
        assert "liveness=ALIVE" in excinfo.value.stderr
    finally:
        osent.remove_orchestrator_sentinel(master_dir, "live-driver")


# This row calls reprocess for real and cannot be replaced by a dry-run plan. The stale-lock check returns as soon as
# ``dry_run`` is true (src/hhemt/workflow.py line 1777: ``if dry_run:``), before it reads the lock files or consults
# ``skip_lock_check``, so a dry-run plan never reaches the prompt this row guards against and passes even when the
# bypass is removed.
@pytest.mark.rivanna_only
def test_sensitivity_reprocess_never_calls_input_even_with_stale_lock(golden_member, monkeypatch):
    """(e) non-TTY no-hang: even with the non-interactive lock-clear env var
    UNSET and a stale ``.snakemake/locks/*.lock`` planted on the master dir,
    the sensitivity reprocess path's ``skip_lock_check=True`` returns before
    the interactive prompt (``builtins.input`` raises if reached)."""
    member = golden_member
    master_dir = member.experiment.analysis_paths.analysis_dir
    monkeypatch.delenv(_NON_INTERACTIVE_LOCK_CLEAR_ENV, raising=False)
    locks_dir = master_dir / ".snakemake" / "locks"
    locks_dir.mkdir(parents=True, exist_ok=True)
    stale_lock = locks_dir / "gatecheck.lock"
    stale_lock.write_text("stale")

    def _boom(*a, **k):
        raise AssertionError("input() must never be reached on the reprocess path")

    monkeypatch.setattr("builtins.input", _boom)
    try:
        result = member.reprocess(start_with="consolidate", execution_mode="local", verbose=False)
        assert result.get("success"), (
            "Sensitivity reprocess must complete without prompting; got "
            f"{result.get('message', '(no message)')!r}. "
            f"Snakemake log: {result.get('snakemake_logfile')}"
        )
    finally:
        stale_lock.unlink(missing_ok=True)


@pytest.mark.rivanna_only
def test_sensitivity_reprocess_dry_run_no_destructive_mutation(golden_member):
    """R3/R4: sensitivity.reprocess(dry_run=True, start_with='consolidate') must NOT
    delete the master or any member datatree zarr, nor re-stamp _du.json sentinels."""
    from hhemt.du_sentinels import compute_and_write_scope_sentinel

    member = golden_member
    master_zarr = resolve_experiment_tree(member.analysis_paths.analysis_dir)
    assert master_zarr is not None and master_zarr.exists(), "fixture precondition: master zarr present"
    sub_zarrs = [
        s.analysis_paths.analysis_datatree_zarr
        for s in member.members.values()
        if s.analysis_paths.analysis_datatree_zarr is not None and s.analysis_paths.analysis_datatree_zarr.exists()
    ]
    assert sub_zarrs, "fixture precondition: at least one member zarr present"
    # Establish a known master-scope _du.json so the no-restamp assertion is
    # unconditional (R4): without this, an absent sentinel skips the mtime check.
    experiment_dir = member.experiment.analysis_paths.analysis_dir
    compute_and_write_scope_sentinel(experiment_dir, scope="analysis")
    master_du = experiment_dir / "_status" / "_du.json"
    assert master_du.exists(), "precondition: master-scope _du.json materialized"
    master_du_mtime0 = master_du.stat().st_mtime_ns

    # regenerate_existing=True is NOT incidental. At its default the zarr-deletion branch
    # (`elif regenerate_existing and not dry_run:`) is unreachable on EITHER value of
    # dry_run, so the two zarr assertions below would discriminate nothing about the flag
    # this test is named for. Pinning the other conjunct True makes dry_run the sole
    # discriminator: at dry_run=False this same call reaches the branch and deletes them.
    result = member.reprocess(
        start_with="consolidate",
        execution_mode="local",
        dry_run=True,
        regenerate_existing=True,
        verbose=False,
    )
    assert result.get("success"), f"dry-run sensitivity reprocess failed: {result.get('message')!r}"

    assert master_zarr.exists(), "dry-run must NOT delete the master sensitivity_datatree.zarr"
    for z in sub_zarrs:
        assert z.exists(), f"dry-run must NOT delete member zarr {z}"
    assert master_du.stat().st_mtime_ns == master_du_mtime0, "dry-run must NOT re-stamp master _du.json"


@pytest.mark.rivanna_only
def test_reprocess_rebuild_rewrites_summary(golden_member):
    """FIX 1 end-to-end: sensitivity ``reprocess(start_with='process',
    regenerate_existing=True)`` re-fires the per-member ``process_*`` rebuild rules
    AND clears the per-model processing log so the runner actually re-writes the
    per-scenario summaries — then the consolidate + experiment_consolidation chain
    rebuilds ``sensitivity_datatree.zarr`` against the freshly-written summaries
    (no ``FileNotFoundError``).

    This is the compile-gated regression for the silent-failure mode FIX 1
    closes: before the fix, ``start_with='process'`` deleted the per-scenario
    ``processed/`` dir but never cleared ``processing_log.outputs``, so the
    rebuilt process rule's runner skipped every ``_export_*`` write
    (``_already_written`` gate, Gotcha #28) and master consolidation then failed
    to find the per-member summary it expected. Asserts the master datatree zarr's
    mtime advances and ``result["success"]`` is True.
    """
    member = golden_member
    mdt = resolve_experiment_tree(member.experiment.analysis_paths.analysis_dir)
    assert mdt.exists(), "fixture precondition: master sensitivity_datatree.zarr present"
    # DROP-WITNESS PRECONDITION -- see the identical guard in
    # test_sensitivity_reprocess_consolidate_regenerate_existing_rebuilds_zarr for why
    # this ERRORS rather than skips. Same reasoning, same one-character hazard.
    member.experiment._refresh_log()
    _stamped_build = (
        member.experiment.log.consolidation_build_stamp.get()
        if hasattr(member.experiment.log, "consolidation_build_stamp")
        else None
    )
    _armed = store_build_mismatch(mdt, _stamped_build)
    assert _armed is None, (
        "INCONCLUSIVE, not a product failure: the consolidation build gate is armed on "
        f"this tree, so the mtime advance below would be unconditional. {_armed}"
    )
    mtime_target = _zarr_mtime_target(mdt)
    mtime0 = mtime_target.stat().st_mtime

    result = member.reprocess(
        start_with="process",
        regenerate_existing=True,
        execution_mode="local",
    )

    assert result["success"], (
        "reprocess(start_with='process', regenerate_existing=True) must succeed "
        f"(consolidate rebuilt against freshly-written summaries); got "
        f"{result.get('message')!r}. Snakemake log: {result.get('snakemake_logfile')}"
    )
    assert mtime_target.stat().st_mtime > mtime0, (
        "process-stage reprocess(regenerate_existing=True) must REBUILD the master "
        f"datatree zarr (mtime advance). target={mtime_target!r}."
    )


def test_unlink_dprocess_flags_for_regenerate_clears_only_matching_flags(tmp_path):
    """R2/R5 fast guard (no compile, no fixture mutation): the extracted FIX-2b
    free function unlinks every per-member d_process_* flag for the named targets and
    leaves non-target / non-d_process flags intact. This is the seconds-scale
    tripwire for the d5d0084 re-removal class — it exercises EXACTLY the loop that
    commit dropped, with zero coupling to reprocess()'s destructive body (D1
    Option A)."""
    from hhemt.sensitivity_analysis import (
        _unlink_dprocess_flags_for_regenerate,
    )

    status_dir = tmp_path / "_status"
    status_dir.mkdir()
    # Two target member_ids with d_process flags, plus decoys that MUST survive.
    (status_dir / "d_process_tritonswmm_member-0_evt-a_complete.flag").touch()
    (status_dir / "d_process_tritonswmm_member-1_evt-b_complete.flag").touch()
    (status_dir / "d_process_tritonswmm_member-2_evt-c_complete.flag").touch()  # not a target
    (status_dir / "c_run_tritonswmm_member-0_evt-a_complete.flag").touch()  # not d_process
    (status_dir / "e_consolidate_member-0_complete.flag").touch()  # not d_process

    _unlink_dprocess_flags_for_regenerate(["0", "1"], status_dir)

    survivors = sorted(p.name for p in status_dir.glob("*.flag"))
    assert survivors == [
        "c_run_tritonswmm_member-0_evt-a_complete.flag",
        "d_process_tritonswmm_member-2_evt-c_complete.flag",
        "e_consolidate_member-0_complete.flag",
    ], f"free function must unlink only target d_process flags; survivors={survivors}"


@pytest.fixture
def synth_partial_state_analysis(golden_member):
    """A completed synth sensitivity analysis with ONE member induced into
    the summary-absent partial state (its d_process/c_run flags left intact),
    for conditional-process-emit regression coverage (R5)."""
    from tests.fixtures.test_case_builder import induce_incomplete_analysis

    member = golden_member
    target_member_id = sorted(member.members)[0]
    induce_incomplete_analysis(member, target_member_id, delete_master_tree=True)
    return member, target_member_id


@pytest.mark.rivanna_only
def test_reprocess_conditional_emit_over_partial_state(synth_partial_state_analysis):
    """R5 (local-Snakemake run, NOT a fast unit test — launches a real reprocess
    subprocess; the genuinely-fast R5 guard is the monkeypatch-based unlink test
    above): a process-stage reprocess over a partial-state sensitivity analysis
    rebuilds the induced-incomplete sub and succeeds (the conditional process-emit
    path fires only for the incomplete sub; complete subs are untouched)."""
    member, target_member_id = synth_partial_state_analysis
    result = member.reprocess(start_with="process", regenerate_existing=True, execution_mode="local")
    assert result["success"], (
        f"conditional-emit reprocess over partial state must succeed; got {result.get('message')!r}"
    )
    mdt = resolve_experiment_tree(member.experiment.analysis_paths.analysis_dir)
    assert mdt.exists(), "master sensitivity_datatree.zarr must be rebuilt after partial-state reprocess"


# ---------------------------------------------------------------------------
# Edit 3 (2026-07-20) — scoped-delete failure must surface, and an explicit
# execution_mode="local" must not be overridden by multi_sim_run_method.
#
# Production failure this encodes: reprocess(regenerate_existing=True) routed the
# scoped delete to SLURM, the delete workflow failed 112 times and raised, the
# call site DISCARDED the returned dict, and reprocess fell through to consolidate
# against trees it believed were deleted. The result was a silent no-op that took
# a full debugging cycle to attribute. regenerate_existing invalidates by DELETION,
# so a failed deletion makes the flag a lie.
# ---------------------------------------------------------------------------


def _force_hpc(member):
    """Make master AND every member config a COHERENT HPC run.

    Forcing the MASTER alone is not enough, and the reason is a MIXED-OBJECT
    read worth recording. ``workflow.py::_build_resource_block`` (:1525) raises
    ``ValueError("hpc partition must be set when generating SLURM resources")``
    when ``partition is None and self.cfg_analysis.multi_sim_run_method !=
    "local"`` (:1572). At the per-sub reprocess emission site
    (``workflow.py:8062``) those two reads resolve against DIFFERENT objects:

    * the guard PREDICATE reads ``self.cfg_analysis`` on the base builder,
      which ``SnakemakeWorkflowBuilder.__init__`` ALIASES to
      ``master_analysis.cfg_analysis`` (:767) — so forcing the master DOES
      reach it;
    * the partition VALUE is ``member.cfg_analysis.
      hpc_setup_and_analysis_processing_partition`` — a DISTINCT per-sub model
      built by ``model_validate({**master.model_dump(), **overlay})``, which a
      master mutation never touches (probed: all 4 subs report
      ``proc_part=None, run_method='local'`` after forcing the master alone).

    Forcing the master therefore ARMS the guard while leaving the value it
    demands unset, and every SLURM-bound per-sub rule raises before the test's
    own assertion. Both tiers must be forced.

    If a THIRD config object ever appears on this path (a per-target
    synthesized system YAML, or a persisted per-sub ``member_{id}.yaml`` re-read
    in-process), do NOT add a third tier here — rebuild the fixture from a
    config that already carries these fields instead.
    """
    forced = {
        "multi_sim_run_method": "batch_job",
        "hpc_ensemble_partition": "standard",
        "hpc_setup_and_analysis_processing_partition": "standard",
    }
    cfgs = [member.experiment.cfg_analysis]
    cfgs += [sub.cfg_analysis for sub in member.members.values()]
    for cfg in cfgs:
        for field, value in forced.items():
            try:
                setattr(cfg, field, value)
            except (AttributeError, TypeError, ValueError):  # pydantic-frozen model
                object.__setattr__(cfg, field, value)


def _stub_delete(member, calls, *, success):
    """Replace the scoped-delete submission with a recording stub."""
    builder = member._workflow_builder._base_builder

    def _fake(*args, **kwargs):
        calls.append(kwargs)
        return {
            "success": success,
            "returncode": 0 if success else 1,
            "snakemake_logfile": "/tmp/fake_reprocess_delete.log",
        }

    builder.submit_reprocess_delete_workflow = _fake


def test_failed_scoped_delete_raises_instead_of_consolidating_stale(
    golden_member,
    monkeypatch,
):
    """A scoped reprocess-delete that reports failure must RAISE, not fall through.

    Before Edit 3 the returned dict was discarded entirely, so this call completed
    'successfully' while the consolidated trees survived untouched.
    """
    # The node-local preflight (validation.assert_configs_visible_cross_node, extended
    # to the reprocess facades at d2a9fc9d) refuses a slurm-resolving dispatch whose
    # configs sit under tempfile.gettempdir(). This fixture is a tmp_path clone and
    # _force_hpc's batch_job is a PRETEND detached mode -- the same false-positive shape
    # 8779568a already acknowledged at tests/test_synth_07_reprocess.py:358. The property
    # under test is the scoped-delete failure contract, which has nothing to do with
    # cross-node path visibility.
    #
    # execution_mode stays "auto" because it IS the subject: sensitivity_analysis.py
    # gates route_delete_via_slurm on `execution_mode != "local"`, so any other value
    # takes the delete off the SLURM route and `assert calls` below would fail instead.
    # If a THIRD test needs this acknowledgement, extract a named fixture rather than
    # copying the literal a third time.
    monkeypatch.setenv("HHEMT_ALLOW_NODE_LOCAL_CONFIGS", "1")
    member = golden_member
    _force_hpc(member)
    calls = []
    _stub_delete(member, calls, success=False)

    with pytest.raises(WorkflowError) as excinfo:
        member.reprocess(
            start_with="consolidate",
            execution_mode="auto",
            regenerate_existing=True,
            verbose=False,
        )

    assert calls, "the scoped delete must have been routed before the failure check"
    msg = str(excinfo.value)
    # The message must point at the executor-INDEPENDENT capture Edit 4 creates.
    assert "logs/delete_reprocess/" in msg, (
        f"the WorkflowError must name the toolkit-owned per-rule log directory; got: {msg!r}"
    )
    assert "NOT invalidated" in msg, "the message must state that the trees survived"


# This row calls reprocess for real and cannot be replaced by a dry-run plan. The scoped-delete route is a conjunction
# that includes ``and not dry_run`` (src/hhemt/sensitivity_analysis.py line 984), so under ``dry_run`` the delete is
# never routed to SLURM for any ``execution_mode``, and a dry-run plan cannot show that "local" is what kept it off.
@pytest.mark.rivanna_only
def test_explicit_local_execution_mode_is_not_overridden_by_run_method(
    golden_member,
):
    """execution_mode='local' must keep the scoped delete off the SLURM route.

    The config says batch_job; the caller says local. The caller wins. Before
    Edit 3 the config won silently, so a caller forcing local execution still had
    the deletion offloaded to SLURM.
    """
    member = golden_member
    _force_hpc(member)
    calls = []
    # success=False so that IF the SLURM route were taken, the raise would fire
    # and fail this test loudly rather than passing for the wrong reason.
    _stub_delete(member, calls, success=False)

    result = member.reprocess(
        start_with="consolidate",
        execution_mode="local",
        regenerate_existing=True,
        verbose=False,
    )

    assert not calls, (
        "execution_mode='local' must NOT route the scoped delete through the "
        f"SLURM workflow; it was invoked {len(calls)} time(s)."
    )
    assert result["success"], f"local-route reprocess failed: {result.get('message')!r}"
