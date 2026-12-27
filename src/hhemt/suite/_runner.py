"""Login-node driver and chunk executor for the hhemt pytest suite on SLURM.

Two modes in one file, because the second mode is also a pytest plugin and the
resolution record it writes is the whole reason this harness exists.

  --plan (default)  On the LOGIN node: pin the source, warm the shared borrow and
                    compile SERIALLY, collect the test universe, build the chunk
                    manifest, and PRINT the run dir and chunk count. It does NOT
                    call sbatch: the submit script owns cluster knowledge (account,
                    partition, module stack) that this module has no business
                    duplicating, and the chunk count crosses that seam as DATA read
                    from the manifest rather than as a parameter either side may
                    choose. A count chosen independently of the manifest silently
                    reverts fixture-closure chunking to a count-based slice.
  --chunk N         Inside one array element: run chunk N's node ids and write a
                    status sidecar recording, among other things, the resolved
                    hhemt.__file__ of BOTH the pytest session and a sibling
                    process that did not load the repo-root conftest.
  --complement      On a Rivanna compute node, after the array has ended: append ONE
                    chunk (`covers: "complement"`) carrying the manifest's
                    `declared_complement` to an existing run's manifest, then run it
                    through the chunk path under the suite role `complement`.

Why the two resolutions. The toolkit's repo-root conftest prepends its own src to
sys.path BEFORE it imports hhemt to check the resolution, so inside pytest the
check cannot fail; a sibling process in the same job has no such prepend and can
resolve elsewhere. Recording both and requiring agreement is what makes a
cross-process divergence visible. aggregate.py VOIDs a chunk whose recorded
resolutions disagree.

Cache invariant: one run, one slug, one _software. This driver never sets
XDG_CACHE_HOME and never runs a chunk from a per-chunk directory, because either
would relocate the hhemt cache root and restore a per-chunk clone and compile.

Ordering invariant: A RUN DIR EXISTING IMPLIES A WARM SUCCEEDED. The run id is
minted only after the warm returns clean, so a failed warm leaves no directory at
all rather than a manifest-less one. That distinction is not tidiness: aggregate.py
reads manifest.json first, so a directory without it raises rather than reporting,
and the failure that has no verdict is the one nobody sees.
"""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

#: The suite role a chunk's pytest process runs under, handed over in this variable. `tests/fixtures/
#: _triton_source_cache.py::_SUITE_ROLE_ENV` is the tests-side statement of the name (`src/hhemt/**` may not import
#: `tests/**`). `chunk` is every array and tail chunk; `complement` is the one chunk whose manifest `covers` is
#: `complement`.
SUITE_ROLE_ENV = "HHEMT_SUITE_ROLE"
CHUNK_ROLE = "chunk"
COMPLEMENT_ROLE = "complement"

#: The manifest chunk `covers` value of the complement chunk (the others are absent/"array" and "tail").
COMPLEMENT_COVERS = "complement"

#: xunit1 is required: xunit2 (the pytest default) omits the `file` attribute, and
#: without it a junit entry cannot be mapped back to a collected node id.
JUNIT_ARGS = ("-o", "junit_family=xunit1")

#: Diagnostics harvested from a FAILING chunk's pytest basetemp. The heavy fixtures
#: nest their working trees under `tmp_path_factory`, which is node-local, so a
#: snakemake log that explains a dry-run failure dies with the compute node and its
#: REASON is unreachable from the run dir. Harvest is failure-only: a passing chunk
#: copies nothing.
#: WIDENED from `("snakemake*.log",)` 2026-08-23. The narrow glob captured the snakemake
#: log and NOT the rule log that log points at: a failing rule renders
#: `Error in rule render_report: log: .../logs/render_report_zip.log`, which does not match
#: `snakemake*.log`. Measured on a real cluster failure -- 40 files harvested, 0 dropped, and
#: the root cause absent. A captured log whose entire content is a pointer to a file that was
#: NOT captured is worse than no artifact, because it reads as diagnostic and is not.
#:
#: Broad rather than precise, on FAILURE DIRECTION rather than cost. Following the named
#: `log:` path would capture exactly the right file and fail SILENTLY whenever a rule has no
#: log declaration, snakemake's error format changes, or the useful log belongs to an
#: adjacent rule -- and in each case the diagnostics dir looks complete. It would also add a
#: format parse: a second instrument with its own way of being wrong for a reason other than
#: the one it names. The glob's only failure mode is volume, volume is capped, and every cap
#: that binds is RECORDED with the file it dropped. Measured headroom: 40 of a 200-file cap.
#:
#: `snakemake*.log` is subsumed by `*.log` and `found` is deduped, so listing it separately
#: buys nothing; HARVEST_PRIORITY below still names the snakemake tiers, which is where the
#: intent belongs. HARVEST_PRIORITY needs NO edit: `_rank`'s `for...else` already assigns an
#: unmatched file `i = len(HARVEST_PRIORITY)`, so a rule log sits in the last tier today and
#: sits in the last tier after -- verified by simulating both orderings, which is what turned
#: this from a several-line change into a one-line one. Within that tier the tie-break is
#: most-recently-modified, and the failing rule's log is normally the last thing written.
HARVEST_GLOBS: tuple[str, ...] = ("*.log",)

#: PRIORITY ORDER, most diagnostic first. Under a cap, ORDER IS POLICY: a cap applied
#: to a lexicographic listing drops whatever sorts last, which has nothing to do with
#: what explains the failure. Measured on the first test of this harvest -- 205 filler
#: logs named `snakemake_extra_*` sorted AHEAD of `snakemake_master_dry_run.log`, so
#: the count cap kept 200 useless files and dropped the only one carrying the reason,
#: while every cap was respected and the manifest was honest. A file is ranked by the
#: index of the FIRST pattern it matches; ties break on most-recently-modified, since
#: the failure is normally the last thing written.
HARVEST_PRIORITY: tuple[str, ...] = (
    "*dry_run*.log",
    "snakemake_master*.log",
    "snakemake*.log",
)

#: Caps, grounded on the 24 snakemake logs measured on the maintainer host
#: (min 525 B, median 53,712 B, max 71,457 B). The per-file cap is ~29x the largest
#: ever observed, so a file that trips it is pathological rather than merely large;
#: truncation keeps head AND tail so both the invocation banner and the failure
#: survive. The count cap binds first in every realistic case (25 MiB is ~475 logs at
#: the measured median); the byte cap is the backstop.
HARVEST_MAX_FILE_BYTES = 2 * 1024 * 1024
HARVEST_MAX_FILES = 200
HARVEST_MAX_TOTAL_BYTES = 25 * 1024 * 1024

#: Where the chunk-mode pytest plugin writes the session's resolved module path.
RESOLUTION_ENV = "HHEMT_SUITE_RESOLUTION_OUT"

#: Written by the plugin below; consumed by _write_status.
FIXTURES_ENV = "HHEMT_SUITE_FIXTURES_OUT"

#: Where the chunk records the shared analysis trees it ACTUALLY touched.
REACH_ENV = "HHEMT_SUITE_REACH_OUT"

#: Where the COLLECT-time plugin writes each test's resolved fixture closure. ARM A's new
#: input: pytest's own resolver, not a substring guess at it. `--collect-only` populates
#: `item._fixtureinfo` without running anything, and the closure is TRANSITIVE -- measured,
#: a fixture two hops from the test appears in it -- which is exactly the indirection the
#: literal scan could not see.
CLOSURE_ENV = "HHEMT_SUITE_CLOSURE_OUT"

#: Where the chunk-mode plugin appends one durable JSON record per test report, as the
#: session runs. Every OTHER per-chunk sidecar is written at `pytest_sessionfinish` and is
#: therefore ABSENT -- not truncated -- when a chunk is cancelled or hits walltime; the
#: junit is the surprising member of that set, because `LogXML` accumulates in memory and
#: opens its logfile with mode `w` inside that same hook. Measured on the 2026-08-25 cancel:
#: the chunk left this file's `pytest_configure` sibling and its `-v` stdout, and left NO
#: junit, fixtures or reach sidecar. `-v` carries identity and outcome live but carries no
#: traceback at all, so a killed run has said WHICH tests are red and nothing about why.
LOGREPORT_ENV = "HHEMT_SUITE_LOGREPORT_OUT"

#: Per-record cap on the rendered failure text. Measured ceiling on a deliberately deep
#: 13-frame chain was 1320 bytes, so this is generous; it exists so one pathological repr
#: carrying large locals cannot dominate the file.
LOGREPORT_MAX_LONGREPR_CHARS = 8192

#: The slug-cache path segment. A test reaches a shared tree by OPENING a file under
#: it, and the tree name is the component after the slug.
SHARED_CACHE_MARK = "synthetic_test_runs"

#: Observed reach, populated by the audit hook installed in pytest_configure. ARM B of
#: a two-arm check: partition.py DERIVES which chunks reach which trees, and a
#: derivation has a HORIZON. Observation has a DIFFERENT blind spot (opens that bypass
#: Python's `open`), so an edge missed by BOTH arms needs two unrelated failures.
#:
#: KEYED ON AN ABSOLUTE PATH, NOT A NAME. The previous version keyed on `parts[i + 2]`
#: -- the component after the cache marker -- which is wrong twice over. (a) It assumes
#: the shape `.../synthetic_test_runs/{slug}/{entry}/...`, but tests/fixtures/
#: test_case_builder.py builds the runs-root THREE ways and only ONE has a slug: the
#: else-branch uses `slug_runs_root(worktree_slug())`, while the override branch (:342)
#: and the scratch branch (:386) both build `Path(...)/"synthetic_test_runs"` with NO
#: slug component. Under those, `parts[i + 2]` is a component INSIDE a tree, so
#: `subanalyses` was recorded as though it were a top-level entry and the tree's own
#: subdirectory was stat'd in place of the tree. (b) A name is not an identity: the
#: root was memoized on FIRST SIGHTING and every later root under the same name
#: discarded, while read/write flags and samples kept accumulating -- so one record
#: could be a union over several directories, described by a stat of whichever was seen
#: first. Measured 2026-08-23: the same entry classified `is_dir=True stamp=True` in one
#: chunk and `is_dir=False` in two others; one False bucketed it TRANSIENT and dropped
#: two genuinely racing trees out of the contention check entirely.
#:
#: The record now carries BOTH candidate prefixes, the stat at BOTH observation times,
#: the resolved root, and the shape -- so the artifact can diagnose its own
#: misclassification, which the previous one could not: `_reach_roots` was module-local
#: and never serialized, which is why neither candidate mechanism could be excluded.
_reach_records: dict[str, dict] = {}

#: The toolkit's own layout stamp. Every analysis and system tree carries one
#: (`version_migration`); the shared compiled tier and the config staging dir do not.
#: Measured on the local slug cache 2026-08-23: 13/13 analysis trees carry it, 0/2
#: shared-by-design dirs do. This is the discriminator INSTEAD of a curated name list,
#: because a name list is the derivation-with-a-horizon this harness rejected elsewhere.
#: It is now ALSO the boundary resolver: whichever candidate carries the stamp is the
#: entity, so the shape is discovered rather than assumed.
_TREE_STAMP = "_version.json"

#: Writes are sampled, not enumerated, so the record stays small. Held ABSOLUTE in the
#: hook and relativized to the resolved entity at session end -- the hook cannot know
#: which candidate is the entity, so relativizing there would bake in the assumption
#: this change exists to remove.
_WRITE_SAMPLE_CAP = 5

#: os.open passes mode=None, so intent lives in the flags. Anything but a pure read.
#: Safe against binary modes: CPython normalizes the audit event's mode argument, so
#: `open(p, "rb")` arrives here as `'r'` and `open(p, "wb")` as `'w'` -- measured, since
#: a write over-report here would be indistinguishable in the output from the
#: tree-mislabelling this change fixes.
_WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_APPEND | os.O_CREAT | os.O_TRUNC


def _stat_candidate(path: str) -> tuple[bool | None, bool | None]:
    """(is_dir, carries_stamp) for one candidate prefix; (None, None) if unstattable."""
    try:
        return os.path.isdir(path), os.path.isfile(os.path.join(path, _TREE_STAMP))
    except OSError:
        return None, None


def _either(cand: dict, field: str) -> bool | None:
    """True if the property held at EITHER observation; None only if both are unknown.

    A root that existed when it was opened and was deleted before session end is still a
    real directory that a chunk really touched -- collapsing that to the session-end
    value is the failure direction that demoted two racing trees to TRANSIENT.
    """
    a, b = cand[f"{field}_first"], cand[f"{field}_end"]
    if a is None and b is None:
        return None
    return bool(a) or bool(b)


#: Renames are sampled apart from opens, with the same chosen cap (not measured): an atomic write is a rename whose
#: source is a unique temporary, and the destination is the path another chunk can meet.
_REPLACE_SAMPLE_CAP = 5


def _is_coordination_basename(path: str) -> bool:
    """Whether `path`'s basename starts with `.`: the first clause of `aggregate._is_coordination_path`.

    Repeated here because this module imports nothing from its sibling modules; `tests/test_suite_reach_rename.py` pins
    the two copies against each other over several names."""
    return os.path.basename(path).startswith(".")


def _reach_record_for(p: str):
    """The reach record for an absolute path under `SHARED_CACHE_MARK`, created on first sight; None when `p` is not
    under the mark or is too shallow to name an entry."""
    if SHARED_CACHE_MARK not in p:
        return None
    parts = p.split(os.sep)
    try:
        i = parts.index(SHARED_CACHE_MARK)
    except ValueError:
        return None
    if len(parts) <= i + 2:
        return None
    # BOTH candidates, no offset assumption. p1 is the entity under a slugless override
    # root; p2 is the entity under the slugged shared root. Which one is resolved at
    # session end from the layout stamp.
    p1 = os.sep.join(parts[: i + 2])
    p2 = os.sep.join(parts[: i + 3])
    rec = _reach_records.get(p2)
    if rec is None:
        # Two stats, MEMOIZED per distinct 2-prefix -- bounded by trees x slugs, not by
        # opens. The per-open budget forbids a syscall PER OPEN; taking the only stat at
        # session end was an over-correction that made the record describe session-end
        # state rather than the state when the write happened.
        d1, s1 = _stat_candidate(p1)
        d2, s2 = _stat_candidate(p2)
        rec = _reach_records[p2] = {
            "p1": p1,
            "p2": p2,
            "read": False,
            "written": False,
            "write_samples": [],
            "replace_samples": [],
            "replace_cap_bound": False,
            "coordination_writes": 0,
            "candidates": {
                "p1": {"path": p1, "dir_first": d1, "stamp_first": s1, "dir_end": None, "stamp_end": None},
                "p2": {"path": p2, "dir_first": d2, "stamp_first": s2, "dir_end": None, "stamp_end": None},
            },
        }
    return rec


def _reach_hook(event, args):  # pragma: no cover - audit hook
    if event == "os.rename":
        # Both `os.rename` and `os.replace` raise this event with (src, dst, src_dir_fd, dst_dir_fd); CPython
        # normalises a `pathlib.Path` argument to `str` before the event, and leaves `bytes` as `bytes`. Only the
        # DESTINATION is recorded: it is the path another chunk can meet; the source is a private temporary.
        if len(args) < 2 or not isinstance(args[1], str):
            return
        dst = args[1]
        rec = _reach_record_for(dst)
        if rec is None:
            return
        rec["written"] = True
        samples = rec["replace_samples"]
        if dst not in samples:
            if len(samples) < _REPLACE_SAMPLE_CAP:
                samples.append(dst)
            else:
                rec["replace_cap_bound"] = True
        return
    if event != "open" or not args:
        return
    p = args[0]
    if not isinstance(p, str):
        return
    rec = _reach_record_for(p)
    if rec is None:
        return
    rec["read"] = True
    mode, flags = (args[1] if len(args) > 1 else None), (args[2] if len(args) > 2 else 0)
    if (isinstance(mode, str) and mode != "r") or (mode is None and (flags & _WRITE_FLAGS)):
        rec["written"] = True
        if _is_coordination_basename(p):
            # A unique temporary or a dot-file lock: counted, not sampled, so temporaries cannot crowd payload paths
            # out of the five slots.
            rec["coordination_writes"] += 1
            return
        samples = rec["write_samples"]
        if p not in samples and len(samples) < _WRITE_SAMPLE_CAP:
            samples.append(p)


def _finalize_reach_entries() -> dict[str, dict]:
    """Resolve each record's entity, re-stat both candidates, and merge to entity keys.

    Returns a mapping keyed on the ENTITY PATH -- `tree_root` when the stamp resolved,
    else `p2`. The fallback is not cosmetic: `tree_root` is None for every unstamped
    entry BY DEFINITION (that is what SHARED_BY_DESIGN means), so keying on it alone
    would collapse `_software` and `_sensitivity_configs` into one bucket and report
    contention on a directory that does not exist -- a new conflation replacing the one
    this change removes, landing in the quietest bucket. `p2` is exact for every
    shared-shape entry, and an override/scratch root is minted per session
    (`mkdtemp` / `tmp_path`), so two chunks can never share one and the case where `p2`
    is one level too deep can produce no cross-chunk join to get wrong.
    """
    for rec in _reach_records.values():
        for cand in rec["candidates"].values():
            cand["dir_end"], cand["stamp_end"] = _stat_candidate(cand["path"])
        c1, c2 = rec["candidates"]["p1"], rec["candidates"]["p2"]
        if _either(c2, "stamp"):
            rec["tree_root"], rec["root_shape"], entity = c2["path"], "shared", c2
        elif _either(c1, "stamp"):
            rec["tree_root"], rec["root_shape"], entity = c1["path"], "override", c1
        else:
            rec["tree_root"], rec["root_shape"], entity = None, "indeterminate", c2
        rec["entity_path"] = rec["tree_root"] or rec["p2"]
        rec["label"] = os.path.basename(rec["entity_path"])
        rec["is_dir"] = _either(entity, "dir")
        rec["has_version_stamp"] = _either(entity, "stamp")
        rec["existed_at_first_open"] = entity["dir_first"]
        rec["exists_at_end"] = entity["dir_end"]

    merged: dict[str, dict] = {}
    for rec in _reach_records.values():
        key = rec["entity_path"]
        cur = merged.get(key)
        if cur is None:
            rec["write_samples"] = _relativize(rec["write_samples"], key)
            rec["replace_samples"] = _relativize(rec["replace_samples"], key)
            merged[key] = rec
            continue
        # Several p2 keys resolve to ONE entity under the override shape
        # (.../{tree}/sims and .../{tree}/subanalyses both resolve to .../{tree}).
        cur["read"] = cur["read"] or rec["read"]
        cur["written"] = cur["written"] or rec["written"]
        for s in _relativize(rec["write_samples"], key):
            if s not in cur["write_samples"] and len(cur["write_samples"]) < _WRITE_SAMPLE_CAP:
                cur["write_samples"].append(s)
        for s in _relativize(rec["replace_samples"], key):
            if s in cur["replace_samples"]:
                continue
            if len(cur["replace_samples"]) < _REPLACE_SAMPLE_CAP:
                cur["replace_samples"].append(s)
            else:
                cur["replace_cap_bound"] = True
        cur["replace_cap_bound"] = cur["replace_cap_bound"] or rec["replace_cap_bound"]
        cur["coordination_writes"] += rec["coordination_writes"]
    return merged


def _relativize(paths: list[str], root: str) -> list[str]:
    out = []
    for a in paths:
        try:
            out.append(os.path.relpath(a, root))
        except ValueError:  # pragma: no cover - different drives, Windows only
            out.append(a)
    return out


# --------------------------------------------------------------------------
# pytest plugin half (active only when loaded via `-p run_suite`)
# --------------------------------------------------------------------------
def pytest_configure(config):  # noqa: D103 - pytest hook
    # Arm B installs FIRST and on its OWN channel. It used to sit after the resolution
    # write, behind that block's `if not out: return`, so a session with REACH_ENV set and
    # RESOLUTION_ENV unset installed no audit hook and reported an empty reach -- a
    # detector silently not firing under a condition its own comment ("gated on the
    # channel") denied. run_chunk sets both, so production was unaffected and the coupling
    # was invisible; it surfaced the first time the hook was exercised on its own.
    # Installed here rather than at import so a plugin load that is not a chunk run pays
    # nothing.
    if os.environ.get(REACH_ENV):
        sys.addaudithook(_reach_hook)

    out = os.environ.get(RESOLUTION_ENV)
    if not out:
        return
    try:
        import hhemt

        resolved = str(Path(hhemt.__file__).resolve())
    except Exception as exc:  # noqa: BLE001 - recorded, never raised into the session
        resolved = f"IMPORT-FAILED: {type(exc).__name__}: {exc}"
    Path(out).write_text(json.dumps({"pytest": resolved}) + "\n", encoding="utf-8")


def pytest_collection_modifyitems(items):  # noqa: D103 - pytest hook
    out = os.environ.get(CLOSURE_ENV)
    if not out:
        return
    closures = {}
    marks: dict[str, list[str]] = {}
    reasons: dict[str, list[str]] = {}
    for it in items:
        info = getattr(it, "_fixtureinfo", None)
        # FAIL LOUD, at collect time. `_fixtureinfo` is a pytest internal; if a version
        # renames or removes it, an empty closure is indistinguishable downstream from a
        # test that genuinely uses no fixtures, and the partition would silently
        # under-connect -- the same class this derivation exists to end.
        if info is None:
            raise RuntimeError(
                f"pytest item {it.nodeid} exposes no `_fixtureinfo`; the fixture-closure "
                "derivation cannot be computed. Refusing to emit a partial closure."
            )
        closures[it.nodeid] = sorted(info.name2fixturedefs)
        # `iter_markers`, NEVER `own_markers`. A module-scope `pytestmark` list is NOT in
        # `own_markers` -- probed: own=[] iter=['slow'] -- and all four complement node ids
        # declare `slow` at module scope, so `own_markers` would emit no mark token for any
        # of them. `iter_markers` walks the node chain and sees the module-level marks.
        marks[it.nodeid] = sorted({m.name for m in it.iter_markers()})
        # EVERY skipif reason, not the one that wins. pytest evaluates the conditions in
        # order and the first truthy one supplies the junit message, so a test carrying an
        # operator gate ahead of a scheduler gate reports the operator reason and its
        # structural exclusion is invisible downstream. Only here is the full set visible.
        reasons[it.nodeid] = [r for m in it.iter_markers("skipif") if (r := m.kwargs.get("reason")) is not None]
    Path(out).write_text(
        json.dumps({"closures": closures, "marks": marks, "skipif_reasons": reasons}) + "\n",
        encoding="utf-8",
    )


_LOGREPORT_FAILED = False


def _logreport_emit(out, payload):  # noqa: D103 - internal writer
    # Append-only, one JSON object per line, flushed AND fsynced. The three properties
    # each answer a distinct way this instrument can fail. Append (never mode "w") means a
    # second write cannot destroy the first. One object per line means a process killed
    # mid-write leaves at most ONE unparseable trailing line, which a reader skips; any
    # format with a closing delimiter is unreadable while incomplete, which is to say
    # unreadable at the only moment it matters. flush() is what survives a scancel --
    # measured, a SIGKILLed session left a flush-only file fully parseable while its junit
    # was absent entirely -- because killing the PROCESS does not reclaim bytes already in
    # the kernel page cache. fsync() buys node-level durability on top, and every record
    # gets it: setup, call and teardown alike (shape item 1d.1; developer ruling of
    # 2026-11-02, fsync on all three phases). The cost is measured per record, not per
    # test: 3.263 ms per fsynced record against 0.024 ms flush-only, a 136x ratio, so three
    # records per test is about ten seconds per thousand-test chunk (arithmetic over that
    # measured figure: 3 x 3.263 ms x 1000), where one record per passing call was about three.
    global _LOGREPORT_FAILED
    if _LOGREPORT_FAILED:
        return
    try:
        with open(out, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(payload, ensure_ascii=True) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
    except OSError as exc:  # noqa: BLE001 - an instrument may not break what it measures
        # Latch off and say so ONCE. An unwritable path (quota, permissions, a run dir
        # removed underneath) must degrade to a missing record, never to a failed suite.
        _LOGREPORT_FAILED = True
        print(f"run_suite: durable report log disabled: {exc}", file=sys.stderr, flush=True)


def pytest_sessionstart(session):  # noqa: D103 - pytest hook
    # SESSION START, recorded on the session object rather than in a file, because its one
    # consumer runs in the same process: the repo-root conftest's session-finish hook stamps
    # it into the cache disclosure, where it is what separates a tree this session BUILT from
    # one it ADOPTED (a marker older than this instant was already there). Set before the
    # env-var return below, since a chunk that records no durable report log still owes the
    # disclosure its start time.
    session._hhemt_suite_session_started_at = time.time()
    # The header exists so that "no failure records" is unambiguous. Without it, an
    # all-green chunk and a chunk whose writer never loaded produce the same empty file.
    out = os.environ.get(LOGREPORT_ENV)
    if not out:
        return
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    _logreport_emit(
        out,
        {
            "t": datetime.now(UTC).isoformat(timespec="milliseconds"),
            "kind": "session_start",
            "pid": os.getpid(),
        },
    )


def _xdist_worker_id(report):
    """The xdist worker that ran ``report``'s phase, or ``None`` when the session is not under xdist.

    Inside a worker process the plugin sees ``PYTEST_XDIST_WORKER``; on the controller the report
    arrives carrying ``node.workerinput['workerid']``. Both name the same ``gwN``."""
    wid = os.environ.get("PYTEST_XDIST_WORKER")
    if wid:
        return wid
    workerinput = getattr(getattr(report, "node", None), "workerinput", None)
    if isinstance(workerinput, dict):
        return workerinput.get("workerid")
    return None


def pytest_runtest_logreport(report):  # noqa: D103 - pytest hook
    # What the ledger carries beyond `-v`: (a) the failure reason -- pytest renders
    # `longrepr` only in the end-of-run summary, so a killed chunk has none of it -- and
    # (b) the per-test duration of EVERY phase, which `--durations=0` also renders only in
    # that summary. The second is the one with the larger consequence:
    # submit_suite_uva.sh records that the duration ranking "yields ONLY from a chunk that
    # completes" and is the input the fixture-closure re-partition needs, and two runs
    # have now died reaching for it. Setup and teardown are recorded for PASSING tests too
    # (shape item 1d.1), because a session fixture's build cost is paid in the setup
    # phase of the first test that requests it and a duration table that omits that phase
    # balances a split on call time alone. Each record names the xdist worker that ran the
    # phase (``worker``, null outside xdist).
    out = os.environ.get(LOGREPORT_ENV)
    if not out:
        return
    if not os.environ.get("PYTEST_XDIST_WORKER") and getattr(report, "node", None) is not None:
        # The xdist controller receives a copy of every report a worker already wrote (it carries the worker's
        # node); only the worker that ran the phase writes it, so each phase has exactly one record.
        return
    rec = {
        "t": datetime.now(UTC).isoformat(timespec="milliseconds"),
        "kind": "report",
        "nodeid": report.nodeid,
        "when": report.when,
        "outcome": report.outcome,
        "duration": round(getattr(report, "duration", 0.0), 4),
        "worker": _xdist_worker_id(report),
    }
    if report.outcome != "passed":
        # `when` is retained above precisely so a reader can separate a test whose
        # assertion failed from one that never ran because its precondition died. A wall
        # of setup-phase records sharing one first line is ONE lost precondition with N
        # dependents, which aggregate.unevaluated_reasons already knows how to collapse.
        text = report.longreprtext or ""
        if len(text) > LOGREPORT_MAX_LONGREPR_CHARS:
            text = text[:LOGREPORT_MAX_LONGREPR_CHARS] + "\nTRUNCATED by run_suite\n"
            rec["longrepr_truncated"] = True
        rec["longrepr"] = text
    _logreport_emit(out, rec)


def _merge_reach_entries(into: dict[str, dict], other: dict[str, dict]) -> None:
    """Fold the reach ``other`` entries (one worker's) into ``into`` by entity path: union of what was read,
    written and sampled, and the logical OR of the existence observations."""
    for key, rec in other.items():
        cur = into.get(key)
        if cur is None:
            into[key] = rec
            continue
        for flag in ("read", "written", "is_dir", "has_version_stamp", "existed_at_first_open", "exists_at_end"):
            cur[flag] = bool(cur.get(flag)) or bool(rec.get(flag))
        for sample in rec.get("write_samples") or []:
            if sample not in cur.setdefault("write_samples", []) and len(cur["write_samples"]) < _WRITE_SAMPLE_CAP:
                cur["write_samples"].append(sample)
        for sample in rec.get("replace_samples") or []:
            if sample in cur.setdefault("replace_samples", []):
                continue
            if len(cur["replace_samples"]) < _REPLACE_SAMPLE_CAP:
                cur["replace_samples"].append(sample)
            else:
                cur["replace_cap_bound"] = True
        cur["replace_cap_bound"] = bool(cur.get("replace_cap_bound")) or bool(rec.get("replace_cap_bound"))
        cur["coordination_writes"] = int(cur.get("coordination_writes") or 0) + int(rec.get("coordination_writes") or 0)


def _worker_sidecars(path: str) -> list[Path]:
    """The per-worker sidecars ``{path}.gwN`` an xdist worker wrote beside the controller's ``path``."""
    base = Path(path)
    return sorted(base.parent.glob(base.name + ".gw*"))


def pytest_sessionfinish(session, exitstatus):  # noqa: D103 - pytest hook
    worker = os.environ.get("PYTEST_XDIST_WORKER")
    reach_out = os.environ.get(REACH_ENV)
    if reach_out:
        entries = _finalize_reach_entries()
        if worker:
            # A worker writes its own sidecar; the controller merges them (it sees none of the worker's I/O).
            Path(f"{reach_out}.{worker}").write_text(json.dumps(entries) + "\n", encoding="utf-8")
            reach_out = None
        else:
            for sidecar in _worker_sidecars(reach_out):
                try:
                    _merge_reach_entries(entries, json.loads(sidecar.read_text(encoding="utf-8")))
                except (OSError, ValueError):
                    continue
                sidecar.unlink(missing_ok=True)  # EXEMPT-DU: outside-analysis-tree
    if reach_out:
        # The flat `observed`/`written` lists are RETAINED so a pre-fix reader and a
        # pre-fix run dir both keep working -- carrying LABELS, which is what those lists
        # always meant. `entries` is keyed on the ABSOLUTE entity path, because that is
        # the identity the cross-chunk join needs and the label is not unique.
        Path(reach_out).write_text(
            json.dumps(
                {
                    "observed": sorted({r["label"] for r in entries.values()}),
                    "written": sorted({r["label"] for r in entries.values() if r["written"]}),
                    "entries": entries,
                }
            )
            + "\n",
            encoding="utf-8",
        )
    out = os.environ.get(FIXTURES_ENV)
    if not out:
        return
    names = set(getattr(session, "_hhemt_suite_fixtures_ok", set()))
    if worker:
        Path(f"{out}.{worker}").write_text(json.dumps(sorted(names)) + "\n", encoding="utf-8")
        return
    for sidecar in _worker_sidecars(out):
        try:
            names |= set(json.loads(sidecar.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            continue
        sidecar.unlink(missing_ok=True)  # EXEMPT-DU: outside-analysis-tree
    Path(out).write_text(json.dumps(sorted(names)) + "\n", encoding="utf-8")


try:  # the plugin half needs pytest; the driver half must import without it
    import pytest as _pytest

    @_pytest.hookimpl(hookwrapper=True)
    def pytest_fixture_setup(fixturedef, request):  # noqa: D103 - pytest hook
        outcome = yield
        if not os.environ.get(FIXTURES_ENV) or fixturedef.scope != "session":
            return
        if outcome.excinfo is not None:
            return
        session = request.session
        ok = getattr(session, "_hhemt_suite_fixtures_ok", None)
        if ok is None:
            ok = set()
            session._hhemt_suite_fixtures_ok = ok
        ok.add(fixturedef.argname)

except ImportError:  # pragma: no cover - driver-only import path
    pass


# --------------------------------------------------------------------------
# shared helpers
# --------------------------------------------------------------------------
def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=True).stdout.strip()


def _sha_and_dirty(repo: Path) -> tuple[str, bool]:
    return _git(repo, "rev-parse", "HEAD"), bool(_git(repo, "status", "--porcelain"))


def _pytest_cmd(python: str) -> list[str]:
    return [python, "-m", "pytest", "-p", "no:cacheprovider"]


#: The tiers a plan can select: the whole suite, or only the solver-bearing (``compile_tier``-marked) tests.
SELECT_TIERS = ("all", "compile_tier")


def _tier_args(select_tier: str) -> list[str]:
    """The pytest arguments that restrict collection to ``select_tier`` (none for the whole suite)."""
    if select_tier not in SELECT_TIERS:
        raise SystemExit(f"--select-tier must be one of {SELECT_TIERS}, got {select_tier!r}")
    return [] if select_tier == "all" else ["-m", select_tier]


def _read_select_files(list_path: Path) -> tuple[list[str], str]:
    """(sorted unique paths, sha256 of the list file's bytes) for a `--select-files` list.

    The list is newline-separated repository-relative test-file paths; blank lines are ignored. The digest is of
    the file's bytes as given, so it names exactly the input the operator holds.
    """
    if not list_path.is_file():
        raise SystemExit(f"refusing to plan: --select-files {list_path} is not a file")
    raw = list_path.read_bytes()
    paths = sorted({ln.strip() for ln in raw.decode("utf-8").splitlines() if ln.strip()})
    if not paths:
        raise SystemExit(f"refusing to plan: --select-files {list_path} lists no test files")
    return paths, hashlib.sha256(raw).hexdigest()


def _validate_select_files(repo: Path, list_path: Path, paths: list[str], select_tier: str) -> None:
    """Refuse a selection that would silently drop a test or break the tail, before anything is collected.

    Every path must be a file tracked in the toolkit tree under test whose name matches `test_*.py`: a silently
    dropped path would be a test that never ran. The selection keeps the full-suite shape, so the file holding each
    tail node id must be listed (the tail runs as the harness's last chunk), unless the tail is opted out with an
    empty `HHEMT_SUITE_TAIL_NODE_IDS_FILE`.
    """
    if select_tier != "all":
        raise SystemExit(
            f"refusing to plan: --select-files and --select-tier {select_tier} are both given; a plan covers a "
            "tier or a file list, not both. Drop one of the two flags."
        )
    tracked = set(_git(repo, "ls-files").splitlines())
    for path in paths:
        if path not in tracked or not fnmatch.fnmatchcase(Path(path).name, "test_*.py"):
            raise SystemExit(
                f"refusing to plan: {path} in {list_path} is not a tracked test file of {repo}; remove it or correct it"
            )
    from hhemt.suite import policy as _policy

    tail_ids, _source = _policy.tail_node_ids()
    listed = set(paths)
    for tail_file in sorted({n.split("::", 1)[0] for n in tail_ids}):
        if tail_file not in listed:
            ids = [n for n in tail_ids if n.split("::", 1)[0] == tail_file]
            raise SystemExit(
                f"refusing to plan: {list_path} does not list {tail_file}, which holds the tail node ids {ids}; "
                f"add {tail_file} to {list_path}"
            )


# --------------------------------------------------------------------------
# drive mode
# --------------------------------------------------------------------------
def collect(
    repo: Path, python: str, select_tier: str = "all", select_files: list[str] | None = None
) -> tuple[list[str], dict[str, list[str]], dict[str, list[str]], list[str]]:
    """Return (node ids, fixture closures, per-test marks, declared complement).

    ``select_tier`` ``"compile_tier"`` adds ``-m compile_tier`` to the collection, so the plan covers only the
    solver-bearing tier; ``select_files`` passes the listed test files to pytest in place of the tier marker, so
    the plan covers exactly those files. The closures, marks and declared complement are then filtered to the
    collected node ids (the collect-time plugin may see tests that pytest's own marker deselection drops afterwards).
    At the default ``"all"`` with no file list the collection command is unchanged.

    The DECLARED COMPLEMENT is the set of node ids whose DECLARED skipif reasons include
    a STRUCTURAL_SKIP_REASONS member -- every gate, not the one that wins at runtime.
    Only this collect pass can see all of them: pytest's first truthy skipif supplies the
    junit message, so a test carrying an operator env gate ahead of a scheduler gate
    reports the operator reason and its structural exclusion is invisible downstream.

    The closure rides THIS invocation rather than a second one: the collection pass was
    already being paid, and `--collect-only` populates `_fixtureinfo` without executing a
    test. Measured on the real corpus: 2566 tests collected in 7.3 s.
    """
    closure_out = Path(tempfile.mkdtemp(prefix="hhemt-closure-")) / "closures.json"
    env = dict(os.environ)
    env[CLOSURE_ENV] = str(closure_out)
    # `-p run_suite` is imported by the pytest CHILD, which does not inherit this process's
    # sys.path; PYTHONPATH is the only channel that survives the `conda run` wrapper.
    _harness = str(Path(__file__).resolve().parent)
    env["PYTHONPATH"] = f"{_harness}{os.pathsep}{env['PYTHONPATH']}" if env.get("PYTHONPATH") else _harness
    proc = subprocess.run(
        [
            *_pytest_cmd(python),
            "--collect-only",
            "-q",
            "-p",
            "_runner",
            *(_tier_args(select_tier)),
            *(select_files or []),
        ],
        cwd=repo,
        capture_output=True,
        text=True,
        env=env,
    )
    tail = proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else ""
    if proc.returncode != 0 or " error" in tail:
        raise SystemExit(
            "refusing to submit: collection did not complete cleanly.\n"
            f"  exit={proc.returncode}\n  summary={tail!r}\n"
            "A partial collection yields a manifest that reconciles perfectly "
            "against itself while the uncollected tests never run."
        )
    node_ids = [ln.strip() for ln in proc.stdout.splitlines() if "::" in ln]
    if not closure_out.is_file():
        raise SystemExit(
            "refusing to submit: the collect-time closure plugin wrote nothing to "
            f"{closure_out}. Without it the partition would fall back to a derivation that "
            "under-connects on 28 known files, and the failure would surface as a flaky "
            "suite rather than as an error."
        )
    payload = json.loads(closure_out.read_text(encoding="utf-8"))
    closures = payload["closures"]
    marks = payload.get("marks") or {}
    reasons = payload.get("skipif_reasons") or {}
    from hhemt.suite.aggregate import STRUCTURAL_SKIP_REASONS

    declared_complement = sorted(n for n, rs in reasons.items() if any(r in STRUCTURAL_SKIP_REASONS for r in rs))
    if select_tier != "all" or select_files:
        keep = set(node_ids)
        closures = {n: v for n, v in closures.items() if n in keep}
        marks = {n: v for n, v in marks.items() if n in keep}
        declared_complement = [n for n in declared_complement if n in keep]
    return node_ids, closures, marks, declared_complement


def warm(repo: Path, python: str, target: str) -> None:
    """Serially borrow the shared object store and compile into the run slug."""
    proc = subprocess.run([*_pytest_cmd(python), "-q", target], cwd=repo)
    if proc.returncode != 0:
        raise SystemExit(
            f"refusing to submit: warm step failed (exit {proc.returncode}).\n"
            "  Nothing was dispatched and no run id was minted."
        )


def _assert_external_warm(warm_log: str, warm_result: str = "", expect_pin: str = "") -> dict:
    """Verify an externally-performed warm left a durable record, and describe it.

    When the warm runs as its own awaited job, "it was warmed" arrives here as a
    CLAIM. This turns it into a check: the log the warm was required to write must
    exist and be non-empty. That is deliberately weaker than a cache-freshness
    predicate -- which submit-side bash owns, because only it decides whether to
    submit the warm at all -- and it is the half this module can verify without
    duplicating the toolkit's cache-path derivation, whose in-source note warns that
    a second copy would let the two roots drift apart.
    """
    if not warm_log:
        raise SystemExit(
            "refusing to submit: --warm-performed-externally requires --warm-log.\n"
            "  The warm's recorded output IS the failure-locality property; without a\n"
            "  path to it, 'the warm succeeded' is an unverifiable assertion."
        )
    p = Path(warm_log).resolve()
    if not p.is_file():
        raise SystemExit(f"refusing to submit: warm log {p} does not exist. Nothing was dispatched.")
    size = p.stat().st_size
    if size == 0:
        raise SystemExit(
            f"refusing to submit: warm log {p} is 0 bytes.\n"
            "  An empty log is the signature of a killed or unflushed writer, not of a\n"
            "  clean warm; it is the exact shape that destroyed a 57-minute run earlier."
        )
    digest = hashlib.sha256(p.read_bytes()).hexdigest()

    # The log is the HUMAN record and is not sufficient evidence. Measured: a warm that
    # skipped all five compile tests wrote `5 skipped, 1 warning in 1.26s` -- present,
    # non-empty, exit 0, and it had compiled nothing. Every log-shaped check above
    # passed on it. The ARTIFACT probe is what actually answers the question.
    if not warm_result:
        raise SystemExit(
            "refusing to submit: --warm-performed-externally requires --warm-result.\n"
            "  A log records that a process ran; only the artifact probe records that a\n"
            "  binary exists. This guard passed on a warm that compiled nothing when it\n"
            "  had only the log."
        )
    rp = Path(warm_result).resolve()
    if not rp.is_file():
        raise SystemExit(f"refusing to submit: warm result {rp} does not exist. Nothing was dispatched.")
    try:
        rec = json.loads(rp.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise SystemExit(f"refusing to submit: warm result {rp} is not valid JSON ({exc}).") from exc

    if rec.get("compiled") is not True:
        detail = [f"borrow_healthy={rec.get('borrow_healthy')}"]
        for m in rec.get("markers", []):
            if not m.get("matched"):
                detail.append(
                    f"no marker matched in {m.get('path')} "
                    f"(exists={m.get('exists')}, wanted any of {m.get('required_any_of')})"
                )
        raise SystemExit(
            "refusing to submit: the warm did not produce a compiled tier.\n"
            + "".join(f"  {d}\n" for d in detail)
            + f"  full record: {rp}\n  human log:   {p}"
        )

    pin = rec.get("triton_pin")
    if expect_pin and pin != expect_pin:
        raise SystemExit(
            f"refusing to submit: the compiled tier is at TRITON pin {pin}, not the\n"
            f"  expected {expect_pin}. A tier compiled at a DIFFERENT pin satisfies every\n"
            "  marker check and every exit code; only this comparison catches it."
        )

    return {
        "mode": "external",
        "log": str(p),
        "log_bytes": size,
        "log_sha256": digest,
        "result": str(rp),
        "compiled": True,
        "triton_pin": pin,
        "borrow_healthy": rec.get("borrow_healthy"),
    }


def _file_durations(run_dir: Path, only_node_ids: set[str] | None = None) -> dict[str, float]:
    """file -> summed reported duration, from a prior run's per-test JSONL records.

    The figure for a file is the sum of the ``duration`` of EVERY ``kind == "report"`` row naming one of its
    tests: ``setup`` + ``call`` + ``teardown``, not ``call`` alone, so a session fixture's build cost (paid in the
    setup phase of the first test that requests it) counts toward the file that triggered it and a heavy split
    balances fixture cost. A ledger written before the plugin recorded passing setup and teardown rows holds
    ``call`` and non-passing rows only, and sums to that smaller figure. Rows are summed as written;
    the plugin writes each phase once (a worker's report is not rewritten by the xdist controller), so a chunk
    run under xdist is not double counted.

    Reads `chunk-*.reports.jsonl`, which is the ONE sidecar written AS THE SESSION RUNS --
    every other per-chunk artifact is a pytest_sessionfinish product and is simply ABSENT
    when a chunk is cancelled or times out. That is what makes a CANCELLED run a usable
    cost source: measured on 20260904T074157Z_cd4d8f6d9a91, chunk 0 left 572 records and no
    junit at all. Coverage is therefore PARTIAL by construction; build_manifest records
    which files were covered, and split_heavy_component imputes the rest at a stated rate.

    ``only_node_ids`` (a tier-restricted plan) credits a file with the durations of the node ids the plan selects
    in it, not the file's total; ``None`` (the default, the whole suite) credits every row.
    """
    out: dict[str, float] = {}
    for p in sorted(run_dir.glob("chunk-*.reports.jsonl")):
        for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            if rec.get("kind") != "report" or "nodeid" not in rec:
                continue
            if only_node_ids is not None and rec["nodeid"] not in only_node_ids:
                continue
            out[rec["nodeid"].split("::")[0]] = out.get(rec["nodeid"].split("::")[0], 0.0) + float(
                rec.get("duration") or 0.0
            )
    if not out:
        raise SystemExit(
            f"refusing to submit: no per-test duration records under {run_dir}. A heavy split "
            "balanced on an empty table is a node-count split wearing a duration label."
        )
    return out


def _compile_precondition(args: argparse.Namespace, node_ids: list[str], marks: dict[str, list[str]]) -> dict:
    """Refuse a compile-bearing plan unless BOTH compile conjuncts hold; record the pair.

    THE HAZARD. A session with the toolchain absent and ``HHEMT_REQUIRE_COMPILE_TIER``
    unset does not fail on the compile tier -- it SKIPS it, and reports green with an
    ``N skipped`` line nothing downstream reads. A run therefore green while
    structurally unable to compile, indistinguishable in its own output from one that
    built the tier. The plan is where that is caught, because it is the only site that
    knows what the run was ASKED to cover.

    TWO CONJUNCTS, and neither implies the other. CAPABILITY is
    ``venue_is_permitted()``: with no permitted venue every compile inside a pytest
    session refuses, so a compile-bearing plan cannot be honoured at all. ANTI-SILENCE
    is ``compile_tier_required()``: without it a compile-tier skip is quiet, so a plan
    that proceeds would produce the green above. Capability without anti-silence gives
    the silent skip; anti-silence without capability gives a loud red at the first
    compile instead of a refusal here. Both are reported by name, because a caller
    told only "refused" cannot tell which export to set.

    POSITION, and why it is not earlier. "Compile-bearing" means a run was asked to
    cover at least one ``compile_tier``-marked node, and that is decidable only from
    the collection marks -- which are produced after ``warm`` by this function's own
    ordering. Hoisting the check above the warm would require either a second
    collection pass or refusing plans that are not compile-bearing, so the refusal
    lands here and pays one warm. That cost is real but bounded, and in the
    no-venue case the warm itself already refuses loudly at the compile guard.

    A plan may DECLARE itself non-compile-bearing. That is a positive statement by the
    caller, recorded as such; it is deliberately not inferred from an empty mark set,
    because "covered no compile nodes" and "chose not to cover them" are different
    facts and only the second is a decision.
    """
    from hhemt._compile_venue import compile_tier_required, venue_is_permitted

    compile_tier_nodes = sorted(n for n in node_ids if "compile_tier" in (marks.get(n) or ()))
    compile_bearing = bool(compile_tier_nodes)
    venue_permitted = venue_is_permitted()
    tier_required = compile_tier_required()
    declared_non_compile_bearing = bool(getattr(args, "declare_non_compile_bearing", False))

    missing: list[str] = []
    if compile_bearing and not declared_non_compile_bearing:
        if not venue_permitted:
            missing.append(
                "capability -- no permitted compile venue: export HHEMT_COMPILE_VENUE "
                "to a value this project permits to build and execute (see "
                "hhemt._compile_venue.PERMITTED_VENUES)"
            )
        if not tier_required:
            missing.append(
                "anti-silence -- HHEMT_REQUIRE_COMPILE_TIER is not 1, so a compile-tier "
                "skip would be a quiet `N skipped` rather than a failure"
            )
    if missing:
        raise SystemExit(
            f"refusing to plan: this plan covers {len(compile_tier_nodes)} compile-bearing "
            "node(s) and is missing "
            + ("both compile conjuncts" if len(missing) == 2 else "a compile conjunct")
            + ":\n  - "
            + "\n  - ".join(missing)
            + "\nNothing was dispatched and no run id was minted. Either supply the missing "
            "conjunct(s), or declare the plan non-compile-bearing with "
            "--declare-non-compile-bearing if covering the compile tier is genuinely not "
            "intended."
        )

    return {
        "compile_bearing": compile_bearing,
        "compile_tier_node_count": len(compile_tier_nodes),
        # THE POPULATION, not only its size. The disclosure splits these nodes into
        # built / adopted / skipped / errored, and that split is computable after the fact
        # only from the IDs: the manifest's `signals` map carries `slow` as its one
        # corroborating mark and deliberately drops `compile_tier`, so a reader holding the
        # manifest can recover the COUNT but never WHICH nodes it ranged over.
        "compile_tier_nodes": compile_tier_nodes,
        "declared_non_compile_bearing": declared_non_compile_bearing,
        # The resolved pair, by the names the disclosure and the ledger read.
        "compile_venue_permitted": venue_permitted,
        "compile_tier_required": tier_required,
        "satisfied": (not compile_bearing) or declared_non_compile_bearing or (venue_permitted and tier_required),
    }


def _now_ms() -> str:
    """The current UTC instant as ISO-8601 with milliseconds, the form the aggregator compares."""
    return datetime.now(UTC).isoformat(timespec="milliseconds")


def kept_whole_lines(manifest: dict) -> list[str]:
    """The plan's two kept-whole lines: the costliest kept-whole file, and each one over the part budget B.

    Printed by `plan` and not by `partition.py`, which is a library and must not write into the plan's stdout. Empty
    when the plan kept no file whole.
    """
    kept = manifest.get("kept_whole") or []
    if not kept:
        return []
    lines = [f"kept_whole_max_s={max(k['cost_s'] for k in kept)}"]
    budget = manifest.get("heavy_split_budget_s")
    if budget is not None:
        lines += [f"kept_whole_over_budget={k['file']}:{k['cost_s']}" for k in kept if k["cost_s"] > budget]
    return lines


def _planned_durations(args: argparse.Namespace, select_tier: str, node_ids: list[str]) -> dict[str, float] | None:
    """The prior run's per-file durations the plan balances chunks with, over the plan's node ids under a tier."""
    if not args.durations_from:
        return None
    return _file_durations(Path(args.durations_from), None if select_tier == "all" else set(node_ids))


def _planned_selection(repo: Path, args: argparse.Namespace) -> tuple[list[str] | None, str]:
    """The ``--select-files`` list a plan covers and its digest; ``(None, "")`` without one.

    Read and validated first, before the warm and before any collection: a refused list must cost nothing, and a
    path dropped silently would be a test that never ran.
    """
    if not getattr(args, "select_files", None):
        return None, ""
    list_path = Path(args.select_files)
    select_files, select_files_sha256 = _read_select_files(list_path)
    _validate_select_files(repo, list_path, select_files, getattr(args, "select_tier", "all") or "all")
    return select_files, select_files_sha256


def plan(args: argparse.Namespace) -> int:
    repo = Path(args.toolkit).resolve()
    select_files, select_files_sha256 = _planned_selection(repo, args)
    sha, dirty = _sha_and_dirty(repo)
    if dirty and not args.allow_dirty:
        raise SystemExit(f"refusing to submit: {repo} is dirty; pass --allow-dirty to override")

    # WARM FIRST. Nothing below this point runs until the warm is known good, and
    # nothing above it writes anything, so a failed warm leaves the runs_root
    # untouched -- no run id, no directory, no manifest, nothing for the aggregator
    # to find and choke on.
    if args.warm_performed_externally:
        warm_provenance = _assert_external_warm(args.warm_log, args.warm_result, args.expect_triton_pin)
    else:
        warm(repo, args.python, args.warm_target)
        warm_provenance = {"mode": "inline", "target": args.warm_target}

    run_id = f"{datetime.now(UTC):%Y%m%dT%H%M%SZ}_{sha[:12]}"
    run_dir = Path(args.runs_root).resolve() / run_id

    # DECLARE FIRST, then conform to the declaration like every other site. Drive is the
    # site that PARSES the test tree (partition.py reads {repo_root}/tests/** to decide
    # chunk membership), so a drive resolving `hhemt` from a different tree than it parses
    # runs one version's parser over another version's source at the step that decides what
    # each chunk contains. A detector keyed on the importing package reports the parser and
    # is silent about the parsed -- which is why the declaration names the TREE.
    from hhemt.suite import verify_version_conformance, write_version_expectation

    write_version_expectation(run_dir, sha=sha, tree=str(repo))
    _status, _rec = verify_version_conformance(run_dir, site="drive")
    # MISMATCH *and* UNRESOLVABLE. The two non-MATCH states are NOT symmetric, and treating
    # them alike in either direction is a defect: NO_EXPECTATION is a property of the RUN --
    # a pre-floor run dir legitimately has no declaration and refusing there would make old
    # runs unusable -- whereas UNRESOLVABLE is a property of THIS PROCESS, and here the
    # expectation was written moments earlier BY THIS SAME PROCESS. A drive that cannot
    # determine its own tree is not meeting a legacy artifact; it cannot certify anything
    # about the run it is creating. Exempting it would wave through the most obviously broken
    # configuration this floor exists for: a wheel-installed hhemt driving a source --toolkit,
    # i.e. the parser deciding chunk membership being a different version from the tree parsed.
    if _status in ("MISMATCH", "UNRESOLVABLE"):
        if _status == "UNRESOLVABLE":
            raise SystemExit(
                "refusing to plan: this process cannot determine which source tree it resolved "
                "hhemt from (no `src` component -- a wheel or non-src layout), so it cannot "
                "certify the run it is about to create. Re-invoke with PYTHONPATH={--toolkit}/src."
            )
        raise SystemExit(
            f"refusing to plan: drive resolved hhemt from {_rec['resolved_tree']!r} but this "
            f"run is declared against {_rec['expected_tree']!r}. The manifest would be derived "
            "by one version and executed by another. Most often the driver was invoked as "
            "`python -m hhemt.suite._runner` with no PYTHONPATH set, so hhemt resolved from "
            "the installed environment; it also happens when PYTHONPATH or an editable "
            "install points at a tree other than --toolkit. Export PYTHONPATH={--toolkit}/src "
            "at the call site that launches this driver, and at every array element that "
            "runs a chunk."
        )

    select_tier = getattr(args, "select_tier", "all") or "all"
    # The file list is passed by keyword and only when given, so a plan without one calls `collect` as it always did.
    collect_kw = {} if select_files is None else {"select_files": select_files}
    node_ids, closures, marks, declared_complement = collect(repo, args.python, select_tier, **collect_kw)
    compile_precondition = _compile_precondition(args, node_ids, marks)
    # LAZY, and load-bearing. This module is loaded as a pytest PLUGIN in the child
    # (`-p _runner`), and a plugin module is imported BEFORE the toolkit's repo-root
    # conftest runs its `sys.path.insert(0, _SRC)` -- measured. A module-level
    # `from hhemt.suite import partition` therefore binds `hhemt` in sys.modules before
    # the guard can point it at the checkout under test, and the guard then exits 99 on
    # every chunk whose --toolkit differs from the installed toolkit. Keep it in here.
    from hhemt.suite import partition as _partition
    from hhemt.suite import policy as _policy

    tail_ids, tail_source = _policy.tail_node_ids()
    manifest = _partition.build_manifest(
        repo_root=repo,
        node_ids=node_ids,
        source_sha=sha,
        run_id=run_id,
        closures=closures,
        marks=marks,
        declared_complement=declared_complement,
        cheap_bins=args.cheap_bins,
        heavy_split_budget_s=(None if args.heavy_split_budget_min is None else args.heavy_split_budget_min * 60.0),
        durations=_planned_durations(args, select_tier, node_ids),
        tree_isolation_per_chunk=bool(args.isolate_trees_per_chunk),
        tail_node_ids=tail_ids or None,
    )
    manifest["tail_source"] = tail_source
    manifest["warm"] = warm_provenance
    manifest["select_tier"] = select_tier
    if select_files is not None:
        manifest["select_files"] = select_files
        manifest["select_files_sha256"] = select_files_sha256
    if int(getattr(args, "chunk_workers", 1) or 1) < 1:
        raise SystemExit("--chunk-workers must be at least 1")
    manifest["chunk_workers"] = int(getattr(args, "chunk_workers", 1) or 1)
    manifest["keep_failed_trees"] = bool(getattr(args, "keep_failed_trees", False))
    manifest["compile_precondition"] = compile_precondition
    # The ADDRESS the run's caches live under, recorded at plan time because it is the one
    # moment this process holds the checkout root. A disclosure without it reads as a claim
    # about whatever machine the reader happens to be on; `warm` is a property of ONE address
    # (src/hhemt/cache/paths.py), so a hash comparison across addresses compares nothing.
    from hhemt.cache.paths import tier_address_for

    manifest["tier_address"] = tier_address_for(repo)
    _partition.write_manifest(manifest, run_dir)

    n = manifest["chunk_count"]
    (run_dir / "chunk_count").write_text(f"{n}\n", encoding="utf-8")
    print(f"run_id={run_id}")
    print(f"run_dir={run_dir}")
    print(f"chunk_count={n}")
    print(f"tail_chunk={manifest['tail_chunk'] if 'tail_chunk' in manifest else 'none'}")
    for line in kept_whole_lines(manifest):
        print(line)
    print(f"cheap_bins={args.cheap_bins}")
    print(f"tree_isolation_per_chunk={bool(args.isolate_trees_per_chunk)}")
    print(f"collected={len(node_ids)}")
    return 0


# --------------------------------------------------------------------------
# chunk mode
# --------------------------------------------------------------------------
def _chunk_basetemp(run_id: str, cid: int) -> Path:
    """The pytest basetemp this chunk will use -- CHOSEN, never discovered.

    Keyed by run AND chunk because pytest REMOVES an explicit basetemp if it exists,
    so two array elements co-scheduled on one node would otherwise wipe each other.

    Deliberately NODE-LOCAL: derived from TMPDIR and never assigned to it. Redirecting
    TMPDIR would move every heavy fixture's working tree onto shared storage, taxing
    the chunk that already dominates wall clock on every run for a benefit that accrues
    only on failing ones, and -- because `tmp_path_retention_policy = "failed"` retains
    exactly the trees a debugging loop produces most of -- would accumulate without
    bound where the node no longer reclaims them.
    """
    tmp = os.environ.get("TMPDIR") or tempfile.gettempdir()
    return Path(tmp) / f"hhemt-suite-{run_id}-{cid:02d}"


def _chunk_isolation_root(run_id: str, cid: int) -> Path:
    """The per-chunk analysis-tree root exported as ``HHEMT_TEST_RUNS_ROOT_OVERRIDE`` under isolation.

    NODE-LOCAL, a sibling of the chunk's pytest basetemp (same parent, so under the system temp directory and
    never under the run directory). The trees a chunk builds are scratch that no later reader needs on a
    passing chunk, and building thousands of small files on shared storage was the cost this location removes.
    It is a SIBLING and not a child of the basetemp because pytest removes an explicit basetemp that already
    exists. The chunk wrapper removes it on every exit path it survives; a SIGKILL or a SLURM KillWait expiry
    leaves it to the node's job-end temporary-directory cleanup.
    """
    return _chunk_basetemp(run_id, cid).parent / f"hhemt-suite-{run_id}-{cid:02d}-trees"


def _truncate(raw: bytes, limit: int) -> bytes:
    """Keep the head and the tail, with an explicit marker naming what was dropped."""
    half = limit // 2
    dropped = len(raw) - 2 * half
    marker = (
        f"\n\n... [hhemt-suite] {dropped} bytes elided from the middle of a "
        f"{len(raw)}-byte file (per-file cap {limit}) ...\n\n"
    ).encode()
    return raw[:half] + marker + raw[-half:]


def _harvest_diagnostics(basetemp: Path, dest: Path, extra_roots: tuple[Path, ...] = ()) -> dict:
    """Copy failure diagnostics out of a node-local basetemp and any ``extra_roots``, under caps.

    ``extra_roots`` (the chunk's isolation root) is walked with the same globs, priority and caps as the
    basetemp, and its files are named ``isolation_root__...`` in the bundle so they cannot collide with the
    basetemp's.

    Never raises into the chunk result: a diagnostics failure must not change the
    verdict of the run it is diagnosing. Every cap that binds is RECORDED -- a
    silently partial bundle is the defect class this harness exists to close, and
    hitting a cap is itself a finding.
    """
    manifest: dict = {
        "basetemp": str(basetemp),
        "isolation_roots": [str(r) for r in extra_roots],
        "globs": list(HARVEST_GLOBS),
        "priority_order": list(HARVEST_PRIORITY),
        "caps": {
            "max_file_bytes": HARVEST_MAX_FILE_BYTES,
            "max_files": HARVEST_MAX_FILES,
            "max_total_bytes": HARVEST_MAX_TOTAL_BYTES,
        },
        "harvested": [],
        "truncated": [],
        "dropped": [],
        "dropped_bytes": 0,
        "total_bytes_written": 0,
    }
    try:
        present = [r for r in (basetemp, *extra_roots) if r.is_dir()]
        if not present:
            manifest["note"] = "basetemp absent; pytest may have died before creating it"
            return manifest

        found: list[Path] = []
        for root in present:
            for g in HARVEST_GLOBS:
                found.extend(root.rglob(g))

        def _rank(f: Path) -> tuple[int, float, str]:
            # noqa justified: `i` is not used in the loop BODY but escapes it -- the
            # for-else sets it when nothing matched and `return (i, ...)` consumes it.
            for i, pat in enumerate(HARVEST_PRIORITY):  # noqa: B007
                if fnmatch.fnmatch(f.name, pat):
                    break
            else:
                i = len(HARVEST_PRIORITY)
            try:
                mtime = f.stat().st_mtime
            except OSError:
                mtime = 0.0
            return (i, -mtime, str(f))

        found = sorted({f.resolve() for f in found if f.is_file()}, key=_rank)

        dest.mkdir(parents=True, exist_ok=True)
        written = 0
        for src in found:
            try:
                size = src.stat().st_size
            except OSError:
                continue
            rel = Path(src.name)
            for root in present:
                if src.is_relative_to(root.resolve()):
                    rel = src.relative_to(root.resolve())
                    if root is not basetemp:
                        rel = Path("isolation_root") / rel
                    break
            flat = str(rel).replace(os.sep, "__")

            if len(manifest["harvested"]) >= HARVEST_MAX_FILES:
                manifest["dropped"].append({"path": str(rel), "bytes": size, "cap": "max_files"})
                manifest["dropped_bytes"] += size
                continue
            keep = min(size, HARVEST_MAX_FILE_BYTES)
            if written + keep > HARVEST_MAX_TOTAL_BYTES:
                manifest["dropped"].append({"path": str(rel), "bytes": size, "cap": "max_total_bytes"})
                manifest["dropped_bytes"] += size
                continue
            try:
                raw = src.read_bytes()
            except OSError:
                continue
            if len(raw) > HARVEST_MAX_FILE_BYTES:
                raw = _truncate(raw, HARVEST_MAX_FILE_BYTES)
                manifest["truncated"].append({"path": str(rel), "original_bytes": size})
            (dest / flat).write_bytes(raw)
            written += len(raw)
            manifest["harvested"].append({"path": str(rel), "as": flat, "bytes": len(raw)})

        manifest["total_bytes_written"] = written
    except Exception as exc:  # noqa: BLE001 - diagnostics never decide a verdict
        manifest["error"] = f"{type(exc).__name__}: {exc}"
    try:
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    except OSError:
        pass
    return manifest


#: Triage run dirs are suffixed so nothing can mistake one for a suite run, and so a
#: later --from-run default cannot select one as a source of truth. This is the SECOND
#: of two independent arms: a triage run also writes `summary.triage.json` rather than
#: `summary.json`, so `_select_source_run`'s own `summary.json` filter already excludes
#: it. Two unrelated mechanisms, so neither one being wrong is sufficient to leak a
#: triage run into a suite reader.
TRIAGE_SUFFIX = ".triage"


def _select_source_run(runs_root: Path, from_run: str) -> Path:
    """Pick the run whose failures are being re-tested, and say which one aloud."""
    if from_run:
        p = (runs_root / from_run).resolve()
        if not (p / "summary.json").is_file():
            raise SystemExit(f"refusing: {p}/summary.json does not exist.")
        return p
    cands = sorted(
        (d for d in runs_root.iterdir() if (d / "summary.json").is_file() and not d.name.endswith(TRIAGE_SUFFIX)),
        key=lambda d: d.stat().st_mtime,
    )
    if not cands:
        raise SystemExit(f"refusing: no run under {runs_root} carries a summary.json.")
    return cands[-1]


def triage(args: argparse.Namespace) -> int:
    """Re-run only the prior run's FAILED and UNEVALUATED tests, as one session.

    Answers the operator's iteration question -- did the failing set become empty --
    without re-running the whole suite. It is NOT a suite result and cannot be read as
    one: the manifest declares `scope_intent="triage"`, which aggregate.py BINDS as the
    scope regardless of what the caller passed, so the verdict line carries scope=triage
    adjacent to verdict=, its `collected` is the triage set size rather than the suite's,
    and its summary is written under a distinct filename that no later reader can pick up
    as a suite summary.
    """
    repo = Path(args.toolkit).resolve()
    sha, dirty = _sha_and_dirty(repo)
    runs_root = Path(args.runs_root).resolve()
    src = _select_source_run(runs_root, args.from_run)
    summary = json.loads((src / "summary.json").read_text(encoding="utf-8"))
    src_sha = str(summary.get("source_sha") or "?")
    print(f"triage source run: {src.name}  (sha {src_sha[:12]})")

    # A summary predating the id-shape fix has an INCOMPLETE failed list: class-based
    # failures landed in `absent` then, so triaging from it would silently omit every
    # failing test in a class. The fix added `unmatched_junit`; its absence dates the
    # artifact. Refuse rather than warn -- a warned-past incomplete input is exactly
    # the shape this harness exists to make impossible. This refusal is safe to keep
    # sharp because it fires on an OBSOLETE artifact, never on a legitimate use: every
    # aggregate.py since the fix emits the key unconditionally.
    if "unmatched_junit" not in summary:
        raise SystemExit(
            f"refusing: {src / 'summary.json'} predates the id-shape fix (no "
            "'unmatched_junit' key), so its failed list omits every class-based test. "
            "Re-aggregate that run, or triage from a newer one."
        )
    if dirty and not args.allow_dirty:
        raise SystemExit(f"refusing: {repo} is dirty; pass --allow-dirty to override")

    # SHA DRIFT IS REPORTED, NEVER REFUSED. Triage exists to answer "did my fix work",
    # so the source run is at the PRE-fix sha by construction and a refusal keyed on
    # "the shas differ" would fire on 100% of legitimate uses -- a guard nobody reads,
    # whose override becomes reflex. The condition that actually makes the input the
    # wrong instrument is narrower and is checked below: node ids the source run named
    # that NO LONGER EXIST at HEAD, because the fix renamed, reparametrized, or deleted
    # them. That check discriminates; a sha comparison does not.
    if src_sha != sha:
        print(
            f"NOTE: source run is at {src_sha[:12]} and the toolkit is at {sha[:12]}. "
            "Expected -- the failure list predates the fix under test. The triage set is "
            "verified against the CURRENT collection below."
        )

    failed = list(summary.get("failed") or [])
    uneval = list(summary.get("unevaluated") or [])
    requested = sorted(set(failed) | set(uneval))
    if not requested:
        print("triage set is EMPTY -- the source run had no failed or unevaluated tests.")
        return 0

    # The real drift check. pytest ERRORS OUT ENTIRELY (exit 4) on a single unmatched
    # node id, so one test renamed by the fix would take the whole triage run down as a
    # VOID chunk with an opaque reason. Collecting first turns that into a named,
    # legible line -- and a vanished id is usually GOOD NEWS, since the fix removed or
    # renamed the failing test. Vanished ids are DROPPED and REPORTED, never silently
    # omitted; the run refuses only when nothing survives.
    # BIND the closures rather than discarding them with `[0]`. The triage manifest needs the
    # same closure-derived `expected_fixtures` the normal path gets, and this collect pass has
    # already computed them -- `collect()` returns `(node_ids, closures)`.
    live_ids, closures, marks, declared_complement = collect(repo, args.python)
    live = set(live_ids)
    # FILTER THE COLLECTED LIST, NOT THE SORTED REQUESTED SET. pytest runs the ids it is
    # handed in the order it is handed them, and a chain file's tests depend on each other's
    # tree output (`test_synth_01_singlesim` defines produce before consume). Iterating
    # `requested` (sorted) would re-run that chain in name order and repeat P1.
    requested_live = set(requested)
    node_ids = [n for n in live_ids if n in requested_live]
    vanished = [n for n in requested if n not in live]
    if vanished:
        print(f"{len(vanished)} node id(s) from the source run do not exist at {sha[:12]}:")
        for n in vanished:
            print(f"  vanished: {n}")
        print("  (renamed, reparametrized, or deleted by the fix -- dropped from the set)")
    if not node_ids:
        raise SystemExit(
            f"refusing: none of the {len(requested)} node id(s) in the source run's "
            f"failed+unevaluated set still exist at {sha[:12]}. There is nothing to "
            "re-test; run the full suite instead."
        )

    run_id = f"{datetime.now(UTC):%Y%m%dT%H%M%SZ}_{sha[:12]}{TRIAGE_SUFFIX}"
    run_dir = runs_root / run_id
    (run_dir / "chunks").mkdir(parents=True, exist_ok=True)

    # DECLARE HERE TOO, AND DECLARE EARLY. triage() hand-builds its run dir and never calls
    # plan(), so without this the single triage chunk has nothing to conform to -- and the
    # roster check in the aggregator would count `drive` and `chunk-00` as silent on every
    # triage run. `repo` (:890), `sha` (:891) and `run_dir` (:961) are all bound above this
    # line; nothing new is computed.
    #
    # THE PLACEMENT IS THE POINT, and it was wrong in the previous form of this spec, which
    # inserted after the manifest and chunk_count writes. plan()'s check earns a STRUCTURAL
    # bound -- its raise precedes collect() and long precedes the manifest write, so a
    # mis-resolved drive never produces a manifest and the roster denominator a later
    # aggregate reads is therefore only ever written by a drive whose own gate held. Placed
    # after the manifest write, triage AUTHORS that denominator and then refuses, losing the
    # bound for its own runs. Triage cannot check as early as plan() does -- it must collect
    # to learn which ids survive, and run_dir does not exist until run_id is composed -- so
    # this line is the EARLIEST point at which the record can be written, and it is early
    # enough that a refusing triage leaves no manifest behind.
    from hhemt.suite import verify_version_conformance, write_version_expectation

    write_version_expectation(run_dir, sha=sha, tree=str(repo))
    # AND CONFORM. Declaring without checking makes triage the one writer the roster trusts
    # and never verifies: a triage process resolving a different tree than --toolkit would
    # declare THAT tree, run its chunk against it, and every record would agree -- peer
    # agreement with a population of one, which is exactly what a declaration exists to
    # replace. The referent is NOT self-supplied: `repo = Path(args.toolkit).resolve()` comes
    # from the CLI, so the comparison is "where this process imported hhemt from" against
    # "the tree the operator named", identically to plan(). triage() is structurally the
    # DRIVE of its own run, so it takes the drive's policy: MISMATCH and UNRESOLVABLE refuse,
    # NO_EXPECTATION cannot occur here because the declaration is written on the line above.
    _tstatus, _trec = verify_version_conformance(run_dir, site="drive")
    if _tstatus in ("MISMATCH", "UNRESOLVABLE"):
        raise SystemExit(
            f"refusing to triage: resolved hhemt from {_trec['resolved_tree']!r} against a run "
            f"declared for {_trec['expected_tree']!r} ({_tstatus})."
        )
    (run_dir / "chunks" / "00.txt").write_text("\n".join(node_ids) + "\n", encoding="utf-8")
    # LAZY, and load-bearing. This module is loaded as a pytest PLUGIN in the child
    # (`-p _runner`), and a plugin module is imported BEFORE the toolkit's repo-root
    # conftest runs its `sys.path.insert(0, _SRC)` -- measured. A module-level
    # `from hhemt.suite import partition` therefore binds `hhemt` in sys.modules before
    # the guard can point it at the checkout under test, and the guard then exits 99 on
    # every chunk whose --toolkit differs from the installed toolkit. Keep it in here.
    from hhemt.suite import partition as _partition

    # CLOSURE-DERIVED, matching partition.py's enrichment loop. A substring scan would keep
    # the defect alive on exactly the path an operator uses most while iterating toward green:
    # `test_partition_split.py` mentions `tritonswmm_cpu_compiled` seven times in string
    # literals, the scan reads all seven as requests, and the single triage chunk VOIDs.
    #
    # REFUSE BY NAME rather than subscripting blind OR defaulting to empty. `node_ids` is a
    # subset of `live` and `collect()` builds both halves in one invocation, so a miss is
    # excluded by construction TODAY -- but only while the two halves agree on ID SHAPE:
    # `node_ids` is parsed from `--collect-only -q` STDOUT, `closures` is keyed on
    # `item.nodeid`. The stdout half accepts ANY line containing `::` (_runner.py:544), so a
    # warnings-summary entry naming a nodeid, or a plugin banner, enters `node_ids` while
    # `closures` -- keyed strictly on `item.nodeid` -- cannot contain it. Same invocation,
    # genuine divergence, dependent on pytest's stdout shape rather than on this code.
    # On the NORMAL path such a divergence is caught legibly by build_manifest's wholesale
    # guard; THE TRIAGE PATH HAND-BUILDS ITS MANIFEST AND NEVER CALLS build_manifest, so it
    # has nothing above it. This guard is therefore NOT redundant -- do not delete it by
    # analogy with the redundant per-node guard in partition.py's enrichment loop.
    _unkeyed = [n for n in node_ids if n not in closures]
    if _unkeyed:
        raise SystemExit(
            f"refusing to triage: {len(_unkeyed)} collected node id(s) have no fixture closure, "
            f"first {_unkeyed[0]!r}. The two halves of collect() disagree on id shape "
            "(stdout-parsed ids vs item.nodeid); expected_fixtures cannot be derived from "
            "absent evidence."
        )
    expected = sorted({fx for n in node_ids for fx in closures[n] if fx in _partition.RECORDED_FIXTURES})
    manifest = {
        "run_id": run_id,
        "source_sha": sha,
        "scope_intent": "triage",
        "from_run": src.name,
        "from_sha": src_sha,
        "from_failed": sorted(failed),
        "from_unevaluated": sorted(uneval),
        "vanished_at_head": vanished,
        "collected": node_ids,
        "chunk_count": 1,
        "signals": _partition.evidence_signals(closures, marks),
        "declared_complement": [n for n in declared_complement if n in set(node_ids)],
        "shared_tree_exposure": [],
        "chunks": [
            {
                "chunk_id": 0,
                "kind": "triage",
                "files": sorted({n.split("::")[0] for n in node_ids}),
                "node_ids": node_ids,
                "expected_fixtures": expected,
            }
        ],
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (run_dir / "chunk_count").write_text("1\n", encoding="utf-8")
    print(f"run_id={run_id}")
    print(f"run_dir={run_dir}")
    print("chunk_count=1")
    print(f"collected={len(node_ids)}  (failed {len(failed)}, unevaluated {len(uneval)}, vanished {len(vanished)})")
    # The bill, printed before the run rather than discovered during it: triage costs
    # the DISTINCT heavy fixture chains its set touches, plus the tests themselves.
    print(f"fixture closure: {expected or '(none -- pure unit set)'}")
    return 0


def _sibling_resolution(repo: Path, python: str) -> str:
    proc = subprocess.run(
        [python, "-c", "import hhemt, pathlib; print(pathlib.Path(hhemt.__file__).resolve())"],
        cwd=repo,
        capture_output=True,
        text=True,
    )
    return proc.stdout.strip() if proc.returncode == 0 else f"IMPORT-FAILED: {proc.stderr.strip()}"


class _ChunkTerminated(BaseException):
    """Raised by the wrapper's SIGTERM handler outside the pytest child's run, to unwind to the cleanup."""


def _raise_chunk_terminated(signum, frame):  # noqa: ANN001, ARG001 - signal handler signature
    """SIGTERM handler for the wrapper's phases other than the pytest child's run."""
    raise _ChunkTerminated


#: faulthandler dump timeout of a harness chunk (seconds). Gate B and local runs keep the project's 300 s; a
#: chunk's long phases (the longest observed is 621 s) must not dump, and a hung chunk still dumps after 30 minutes.
CHUNK_FAULTHANDLER_TIMEOUT_S = 1800


def _chunk_pytest_cmd(python: str, junit: Path, basetemp: Path, node_ids: list[str], workers: int = 1) -> list[str]:
    """The pytest command line of one chunk.

    Every chunk passes the ``faulthandler_timeout`` override; ``workers`` above 1 adds ``-n {workers} --dist
    loadgroup`` (tests of one ``xdist_group`` stay on one worker), and 1 adds nothing else."""
    xdist = ["-n", str(workers), "--dist", "loadgroup"] if workers > 1 else []
    return [
        *_pytest_cmd(python),
        "-v",
        *JUNIT_ARGS,
        f"--junitxml={junit}",
        f"--basetemp={basetemp}",
        "-o",
        f"faulthandler_timeout={CHUNK_FAULTHANDLER_TIMEOUT_S}",
        *xdist,
        "-p",
        "_runner",
        "--durations=0",
        *node_ids,
    ]


def _run_pytest_child(cmd: list[str], cwd: Path, env: dict[str, str], *, term_grace_s: float = 30.0) -> int:
    """Run the chunk's pytest child to its end and return its exit code, surviving a SIGTERM to this wrapper.

    A SIGTERM delivered to the wrapper is forwarded to the child as a SIGTERM, and the wrapper keeps waiting so
    its caller can still harvest and clean up; a child that ignores it is killed after ``term_grace_s``. A child
    that exits 0 after the wrapper was terminated is reported as 143 so a terminated chunk never reads as a pass.
    The previous handler is restored on every path. Off the main thread no handler can be installed and the
    wrapper simply waits.
    """
    term_at: list[float] = []
    proc_box: list[subprocess.Popen] = []

    def _on_term(signum, frame):  # noqa: ANN001, ARG001 - signal handler signature
        if not term_at:
            term_at.append(time.monotonic())
        if proc_box and proc_box[0].poll() is None:
            proc_box[0].terminate()

    # The handler is installed BEFORE the child is spawned, so a SIGTERM arriving between the spawn and the
    # first wait is forwarded below and never orphans the child.
    try:
        previous = signal.signal(signal.SIGTERM, _on_term)
    except ValueError:
        previous = None
    try:
        proc = subprocess.Popen(cmd, cwd=cwd, env=env)
        proc_box.append(proc)
        if term_at:
            proc.terminate()
        while True:
            try:
                rc = proc.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                if term_at and time.monotonic() - term_at[0] > term_grace_s:
                    proc.kill()
                continue
            return rc if rc != 0 or not term_at else 128 + int(signal.SIGTERM)
    finally:
        if previous is not None:
            signal.signal(signal.SIGTERM, previous)
        if proc_box and proc_box[0].poll() is None:
            proc_box[0].kill()
            proc_box[0].wait()


def _chunk_worker_count(manifest: dict, own_chunk: dict | None) -> int:
    """The worker count a chunk runs at: its own ``workers`` (the tail, the complement: 1), else the manifest's."""
    own_workers = (own_chunk or {}).get("workers")
    return int(own_workers or manifest.get("chunk_workers") or 1)


def run_chunk(args: argparse.Namespace) -> int:
    run_dir = Path(args.run_dir).resolve()

    # Conform BEFORE reading the manifest. A chunk that resolves a different tree than the
    # one the manifest was derived against would execute node ids selected by a parser it
    # is not running -- and would do it silently, because every downstream artifact is
    # keyed on the run dir rather than on the tree.
    from hhemt.suite import chunk_site, verify_version_conformance

    _status, _rec = verify_version_conformance(run_dir, site=chunk_site(args.chunk))
    # MISMATCH *and* UNRESOLVABLE -- see U2-2 for why the two non-MATCH states are not
    # symmetric. NO_EXPECTATION stays non-fatal: a hand re-invocation of run_chunk against a
    # pre-floor run dir is a legitimate operator action and is untouched by this.
    if _status in ("MISMATCH", "UNRESOLVABLE"):
        if _status == "UNRESOLVABLE":
            raise SystemExit(
                f"refusing to run chunk {args.chunk}: this process cannot determine which source "
                "tree it resolved hhemt from (no `src` component). Re-invoke with "
                "PYTHONPATH={--toolkit}/src."
            )
        raise SystemExit(
            f"refusing to run chunk {args.chunk}: resolved hhemt from "
            f"{_rec['resolved_tree']!r} against a run declared for {_rec['expected_tree']!r}."
        )
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    if args.n_chunks is not None and args.n_chunks != manifest["chunk_count"]:
        raise SystemExit(
            f"refusing to run: --n-chunks {args.n_chunks} disagrees with the manifest's "
            f"chunk_count {manifest['chunk_count']}. The chunk count is DERIVED from the "
            "fixture closure and the collected universe; it is not a free parameter. "
            "Read it from the run dir's chunk_count file instead of defaulting it."
        )
    repo = Path(args.toolkit).resolve()
    cid = args.chunk
    node_file = run_dir / "chunks" / f"{cid:02d}.txt"
    node_ids = [ln for ln in node_file.read_text(encoding="utf-8").splitlines() if ln.strip()]

    sha_start, dirty_start = _sha_and_dirty(repo)
    res_path = run_dir / f"chunk-{cid:02d}.resolution.json"
    fix_path = run_dir / f"chunk-{cid:02d}.fixtures.json"
    reach_path = run_dir / f"chunk-{cid:02d}.reach.json"
    junit = run_dir / f"chunk-{cid:02d}.junit.xml"

    env = dict(os.environ)
    env[RESOLUTION_ENV] = str(res_path)
    env[FIXTURES_ENV] = str(fix_path)
    env[REACH_ENV] = str(reach_path)
    # Named `.reports.jsonl` rather than `.log` because it is a machine-read record, and
    # sited in the run dir alongside its siblings so a cancelled chunk's evidence is where
    # a reader already looks. Unlike them it is written AS THE SESSION RUNS, which is the
    # whole point: every other sidecar here is a `pytest_sessionfinish` artifact and is
    # simply absent when the chunk is cancelled or hits walltime.
    env[LOGREPORT_ENV] = str(run_dir / f"chunk-{cid:02d}.reports.jsonl")
    # The cache facts this chunk's pytest session can see and nothing afterwards can
    # reconstruct: whether each heavy fixture adopted or built its tree, which compiled
    # builds predate the session, whether the TRITON checkout is a borrower, and which cache
    # roots the session wrote. Handed over as a PATH because the inventory is produced at the
    # session's END, by tests/conftest.py's session-finish hook, and read back into the chunk
    # status below -- an aggregator running days later has none of these facts.
    from hhemt.cache.markers import CACHE_DISCLOSURE_ENV

    cache_disclosure_path = run_dir / f"chunk-{cid:02d}.cache.json"
    env[CACHE_DISCLOSURE_ENV] = str(cache_disclosure_path)
    # Latent, NOT the measured cause. pytest_sessionfinish in tests/conftest.py runs a run-dir reaper against
    # the SHARED slug cache at every session end, and each chunk is a controller rather
    # than an xdist worker, so an early-finishing chunk sweeps while siblings still run.
    # It is refuted as this run's mechanism -- the sweep skips anything younger than
    # ttl_days=7 and checks liveness first -- but a session-end sweep of shared state
    # under concurrent readers is a hazard the TTL happens to prevent rather than one
    # the design excludes. One env var, defence in depth.
    env["HHEMT_DISABLE_RUN_DIR_REAPER"] = "1"
    # ROLE, NOT SITE. There are three compile sites (system.py:1254, :1688, :2009) and
    # three process roles (warm, chunk, ad-hoc local), and the same fixture code runs in
    # all of them -- so a policy keyed on a site would either miss two sites or grant
    # rebuild rights to a chunk. A chunk is one of N array elements: a re-provision there
    # is N concurrent destructive deletes of one shared tier plus N cold borrows against a
    # rate limit whose threshold is unknown and whose 403 is sticky for at least 20s.
    # Warm and local are unmarked and keep today's rebuild behaviour; that is a decision,
    # and it makes the ad-hoc local session a second unsupervised rebuild site.
    #
    # The role is DERIVED from the manifest chunk's `covers` field: the complement chunk
    # (one job, `workers: 1`, submitted after the array has ended) runs as `complement`,
    # which the tier-provisioning gate does not refuse, and every other chunk (array and
    # tail) runs as `chunk`. The same value is what `tests/utils_for_testing.py::
    # in_suite_array_chunk` reads to decline the run-proof tests inside an array chunk.
    own_chunk = next((c for c in manifest.get("chunks") or [] if c["chunk_id"] == cid), None)
    env[SUITE_ROLE_ENV] = COMPLEMENT_ROLE if (own_chunk or {}).get("covers") == COMPLEMENT_COVERS else CHUNK_ROLE
    env["PYTHONUNBUFFERED"] = "1"
    # THE LEVER THE README NAMES AND THE HARNESS DID NOT PULL. rerun.sh:242 and :389 unset
    # HHEMT_TEST_RUNS_ROOT_OVERRIDE, and a repo-wide grep finds no site that ever set it --
    # so until now every chunk shared one analysis-tree root and a split component would have
    # raced. Setting it HERE rather than in rerun.sh is deliberate: the login-node unset stays
    # (a chunk must never INHERIT a private root from an operator's shell), and the only thing
    # that grants one is the manifest the partition was planned under.
    #
    # This is NOT either prohibited lever. XDG_CACHE_HOME and a per-chunk working directory
    # are prohibited because each relocates the hhemt cache root and restores an N-times clone
    # and compile; this one does not. `_software_root` is pinned to the SLUG runs_root at
    # tests/fixtures/test_case_builder.py:354, OUTSIDE the if/else at :329-332 that consumes
    # the override, so one borrow / one compile and the 403 ceiling are untouched. It composes
    # with the three privately-rooted session fixtures because conftest.py's
    # _runs_root_override_env saves and RESTORES the prior value rather than clearing it.
    #
    # The cost it buys, stated: synthetic_multisim_completed and synthetic_sensitivity_completed
    # gate on _marker_state, which is never "complete" against a fresh root, so each isolated
    # chunk pays its own analysis.run() / submit_workflow(). Upper bound measured at 2570 s for
    # the whole setup tier of chunk 0 (20535 s wall minus 17964.7 s of reported call duration).
    #
    # WHERE the root lives: node-local, beside the chunk's basetemp (``_chunk_isolation_root``), and not in the
    # run directory on shared storage, so a chunk's tree builds cost local disk. The wrapper removes it below on
    # every exit path it survives, and a failed chunk's whole trees are copied into the run directory only when
    # the plan was made with ``--keep-failed-trees``.
    iso_root: Path | None = None
    if manifest.get("tree_isolation_per_chunk"):
        # The directory is CREATED inside the ``try`` below, as its first statement, so that creation and the
        # ``finally`` that removes it cover each other with no gap.
        iso_root = _chunk_isolation_root(manifest["run_id"], cid)
        env["HHEMT_TEST_RUNS_ROOT_OVERRIDE"] = str(iso_root)
    else:
        # Absent isolation the chunk must not inherit one from the submitting shell either:
        # a stray override would silently move this chunk's trees off the root every OTHER
        # chunk uses, which is the same race with the blame pointing the wrong way.
        env.pop("HHEMT_TEST_RUNS_ROOT_OVERRIDE", None)
    # `-p run_suite` is imported by the pytest CHILD, which does not inherit this
    # process's sys.path. The module-level insert above runs here and never reaches
    # it, so the plugin -- and with it the whole per-process resolution record --
    # silently failed to load. PYTHONPATH is the only channel that survives the
    # `conda run` wrapper the submit script uses. Prepended, not replaced: the
    # toolkit's repo-root conftest rewrites PYTHONPATH to put its own src first and
    # preserves the remaining entries, so this survives that rewrite.
    _harness = str(Path(__file__).resolve().parent)
    _existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{_harness}{os.pathsep}{_existing}" if _existing else _harness

    sibling = _sibling_resolution(repo, args.python)

    basetemp = _chunk_basetemp(manifest["run_id"], cid)
    # A chunk that carries its own `workers` (the tail, the complement: 1) runs at that; every other chunk at the
    # manifest's.
    cmd = _chunk_pytest_cmd(args.python, junit, basetemp, node_ids, _chunk_worker_count(manifest, own_chunk))
    harvest = None
    kept_trees = None
    kept_trees_error = None
    rc = None
    started_at = ended_at = None
    phase = "start"
    previous_term = None
    try:
        # From here until the ``finally`` a SIGTERM to this wrapper unwinds to the cleanup instead of killing the
        # process (``_ChunkTerminated`` is a BaseException so no ``except Exception`` in the harvest swallows it).
        # While the pytest child runs, ``_run_pytest_child`` installs its own handler that forwards the signal.
        try:
            previous_term = signal.signal(signal.SIGTERM, _raise_chunk_terminated)
        except ValueError:  # not the main thread: no handler can be installed
            previous_term = None
        if iso_root is not None:
            iso_root.mkdir(parents=True, exist_ok=True)
        phase = "pytest"
        started_at = _now_ms()
        rc = _run_pytest_child(cmd, repo, env)
        ended_at = _now_ms()
        phase = "harvest"

        # Failure-only harvest. The reason a chunk failed lives in a node-local log that
        # dies with the node; copying it out on rc != 0 is what makes the reason reachable
        # from the run dir. A passing chunk pays nothing at all -- not a walk, not a stat.
        # The isolation root is walked too: it holds the analysis trees whose logs explain
        # a failure in a heavy fixture.
        if rc != 0:
            harvest = _harvest_diagnostics(
                basetemp,
                run_dir / f"chunk-{cid:02d}.diagnostics",
                extra_roots=(iso_root,) if iso_root is not None else (),
            )
            # The whole trees are large; they are copied only when the plan asked for them.
            if iso_root is not None and iso_root.is_dir() and manifest.get("keep_failed_trees"):
                phase = "kept-trees copy"
                _kept = run_dir / "tree_isolation_failed" / f"chunk-{cid:02d}"
                try:
                    shutil.copytree(iso_root, _kept, symlinks=True, dirs_exist_ok=True)
                    kept_trees = str(_kept)
                except (OSError, shutil.Error) as exc:
                    kept_trees_error = f"{type(exc).__name__}: {exc}"
    except _ChunkTerminated:
        # The chunk was terminated before, between or after its pytest child. It is reported as a terminated
        # chunk in the existing status fields: a non-zero ``pytest_exit`` (143 when pytest had not already
        # failed) and the reason in the free-text ``kept_failed_trees_error``; no new status field is added.
        kept_trees_error = f"terminated by SIGTERM during the {phase} phase"
        if not rc:
            rc = 128 + int(signal.SIGTERM)
    finally:
        # Every exit path this process survives: pytest's own exit, pytest killed, SIGTERM to
        # this wrapper in any phase (before the child, while it runs, during the harvest or the copy).
        if previous_term is not None:
            signal.signal(signal.SIGTERM, previous_term)
        if iso_root is not None:
            shutil.rmtree(iso_root, ignore_errors=True)

    sha_end, dirty_end = _sha_and_dirty(repo)
    pytest_res = ""
    if res_path.exists():
        pytest_res = json.loads(res_path.read_text(encoding="utf-8")).get("pytest", "")
    else:
        # The plugin did not run. Say so IN the record rather than leaving the field
        # empty, because an empty string and "the instrument never loaded" are the
        # same bytes downstream, and aggregate.py VOIDs a chunk with no recorded
        # resolution -- which is the correct outcome and needs a legible reason.
        pytest_res = "PLUGIN-DID-NOT-LOAD: no resolution written by -p _runner"
    fixtures_ok = json.loads(fix_path.read_text(encoding="utf-8")) if fix_path.exists() else []
    # ABSENT IS NOT EMPTY. A chunk whose session wrote no disclosure (an old checkout, a
    # session killed before its finish hook) records None, and the aggregator renders that
    # as "the session reported nothing" rather than as a run that adopted nothing.
    cache_disclosure = (
        json.loads(cache_disclosure_path.read_text(encoding="utf-8")) if cache_disclosure_path.exists() else None
    )
    _reach = json.loads(reach_path.read_text(encoding="utf-8")) if reach_path.exists() else {}
    observed_trees = _reach.get("observed", []) if isinstance(_reach, dict) else _reach
    written_trees = _reach.get("written", []) if isinstance(_reach, dict) else []
    reach_entries = _reach.get("entries", {}) if isinstance(_reach, dict) else {}

    status = {
        "chunk_id": cid,
        "run_id": manifest["run_id"],
        "pytest_exit": rc,
        # Wall-clock bounds of the pytest child (UTC ISO-8601, milliseconds), the only record of run order the
        # aggregator has: it exempts the tail chunk from the cross-chunk joins only when the tail started at or
        # after every array chunk ended. None when the child never ran (terminated before it).
        "started_at": started_at,
        "ended_at": ended_at,
        "node_count": len(node_ids),
        "source_sha_start": sha_start,
        "source_sha_end": sha_end,
        "dirty_start": dirty_start,
        "dirty_end": dirty_end,
        "resolved_hhemt": {"pytest": pytest_res, "sibling": sibling},
        "session_fixtures_ok": fixtures_ok,
        "cache_disclosure": cache_disclosure,
        "observed_trees": observed_trees,
        "reach_entries": reach_entries,
        "written_trees": written_trees,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID", ""),
        "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID", ""),
        "slurm_state": os.environ.get("HHEMT_SUITE_SLURM_STATE", ""),
        "basetemp": str(basetemp),
        "runs_root_override": env.get("HHEMT_TEST_RUNS_ROOT_OVERRIDE", ""),
        "kept_failed_trees": kept_trees,
        "kept_failed_trees_error": kept_trees_error,
        "diagnostics": (
            None
            if harvest is None
            else {
                "dir": f"chunk-{cid:02d}.diagnostics",
                "harvested": len(harvest.get("harvested", [])),
                "truncated": len(harvest.get("truncated", [])),
                "dropped": len(harvest.get("dropped", [])),
                "dropped_bytes": harvest.get("dropped_bytes", 0),
                "bytes_written": harvest.get("total_bytes_written", 0),
                "error": harvest.get("error"),
                "note": harvest.get("note"),
            }
        ),
    }
    (run_dir / f"chunk-{cid:02d}.status.json").write_text(
        json.dumps(status, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return rc


def _append_complement_chunk(args: argparse.Namespace) -> int:
    """Append the complement chunk to an existing run's manifest and return its chunk id; start nothing.

    The chunk carries the manifest's `declared_complement` (the plan-time node ids that hold a structural gate),
    `kind: "cheap"`, `workers: 1` and `covers: "complement"`. It takes the next chunk id, so `chunk_count` rises by
    one in the manifest and in the run directory's `chunk_count` file, and `run_chunk` then writes the path-keyed
    conformance record and every per-chunk artifact for it. A run holds at most one complement chunk: a second append
    would double-count it in `chunk_count` and in the conformance roster, so a run that has one is refused.
    """
    run_dir = Path(args.run_dir).resolve()
    manifest_path = run_dir / "manifest.json"
    if not manifest_path.is_file():
        raise SystemExit(f"refusing --complement: {run_dir} has no manifest.json; --run-dir must name a planned run.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    held = next((c for c in manifest["chunks"] if c.get("covers") == COMPLEMENT_COVERS), None)
    if held is not None:
        rid, held_id = manifest["run_id"], held["chunk_id"]
        raise SystemExit(
            f"run {rid} already has its complement chunk {held_id}; "
            f"re-run it with `rerun.sh uva --run-id {rid} --chunk {held_id}`"
        )
    declared = list(manifest.get("declared_complement") or [])
    if not declared:
        # An empty chunk would hand pytest no node ids, and pytest then collects the whole suite.
        raise SystemExit(
            f"refusing --complement: run {manifest['run_id']} declares an empty complement, "
            "so there is nothing to append."
        )
    cid = manifest["chunk_count"]
    manifest["chunks"].append(
        {"chunk_id": cid, "covers": COMPLEMENT_COVERS, "kind": "cheap", "node_ids": declared, "workers": 1}
    )
    manifest["chunk_count"] = cid + 1
    (run_dir / "chunks").mkdir(exist_ok=True)
    (run_dir / "chunks" / f"{cid:02d}.txt").write_text("\n".join(declared) + "\n", encoding="utf-8")
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (run_dir / "chunk_count").write_text(f"{cid + 1}\n", encoding="utf-8")
    print(f"complement_chunk={cid}")
    print(f"chunk_count={cid + 1}")
    return cid


def complement(args: argparse.Namespace) -> int:
    """Append the complement chunk to an existing run's manifest, then run it as that chunk."""
    args.chunk = _append_complement_chunk(args)
    return run_chunk(args)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument(
        "--toolkit",
        default=os.environ.get("HHEMT_TOOLKIT", os.getcwd()),
        help="path to the pinned hhemt checkout; defaults to $HHEMT_TOOLKIT then cwd",
    )
    p.add_argument("--python", default=sys.executable, help="interpreter that runs pytest")
    p.add_argument("--runs-root", default=os.environ.get("SCRATCH_DIR", "."), help="parent of the run directory")
    p.add_argument("--cheap-bins", type=int, default=1, help="bins for the non-heavy remainder")
    # NOT a chunk COUNT. The count is derived from the budget, because makespan saturates
    # at the heaviest indivisible unit -- measured 10,343.5 s at FILE granularity and
    # 5,178.3 s at NODE granularity on run 20260904T145255Z_2853a077a3ee -- so a caller
    # choosing K directly would inflate chunk_count and pay one more isolated fixture build
    # per part for zero wall-clock gain.
    p.add_argument(
        "--heavy-split-budget-min",
        type=float,
        default=None,
        help="split each heavy component into time-balanced parts of about this many "
        "minutes; requires --durations-from and --isolate-trees-per-chunk",
    )
    p.add_argument(
        "--durations-from",
        default=None,
        help="run dir whose chunk-*.reports.jsonl supplies the per-file duration table",
    )
    p.add_argument(
        "--isolate-trees-per-chunk",
        action="store_true",
        help="export a per-chunk HHEMT_TEST_RUNS_ROOT_OVERRIDE so a split component's parts "
        "do not share an analysis tree; _software stays on the slug root either way "
        "(pinned by test_case_builder.retrieve_synth_TRITON_SWMM_test_case._software_root). "
        "NOTE: the FIRST run using this is not red-set-comparable "
        "to an earlier one -- isolation flips the *_completed session fixtures from adopt to "
        "REBUILD, so a new red needs a second isolated run before it is a regression.",
    )
    p.add_argument(
        "--select-tier",
        choices=SELECT_TIERS,
        default="all",
        help="which tests the plan covers: the whole suite (default) or only the solver-bearing `compile_tier` "
        "tests; recorded in the manifest, and a run that is not `all` can never report scope=union",
    )
    p.add_argument(
        "--select-files",
        default=None,
        help="path of a file of newline-separated repository-relative test-file paths; the plan then covers exactly "
        "those files. Every path must be a tracked `test_*.py` file, the file holding the tail node ids must be "
        "listed, and the flag cannot be combined with --select-tier. Recorded in the manifest, and a run that "
        "carries it can never report scope=union or be ledgered (it reports scope=selection)",
    )
    p.add_argument(
        "--chunk-workers",
        type=int,
        default=1,
        help="xdist workers inside each chunk (`-n K --dist loadgroup`); recorded in the manifest, default 1 "
        "runs a chunk as one serial pytest session",
    )
    p.add_argument(
        "--keep-failed-trees",
        action="store_true",
        help="with --isolate-trees-per-chunk, copy a FAILED chunk's whole isolation-root trees to "
        "{run_dir}/tree_isolation_failed/chunk-NN before the node-local root is removed; recorded in the "
        "manifest and off by default (the trees are large; the harvested logs are always kept)",
    )
    p.add_argument(
        "--declare-non-compile-bearing",
        action="store_true",
        help="assert that covering the compile tier is NOT intended; without this a plan "
        "covering any compile_tier-marked node is refused unless BOTH compile conjuncts "
        "hold (a permitted HHEMT_COMPILE_VENUE and HHEMT_REQUIRE_COMPILE_TIER=1)",
    )
    p.add_argument("--warm-target", default="tests/test_synth_00_compile_models.py")
    p.add_argument("--allow-dirty", action="store_true")
    p.add_argument(
        "--warm-performed-externally",
        action="store_true",
        help="the borrow+compile ran as its own awaited job; verify its log instead of compiling here",
    )
    p.add_argument(
        "--warm-log",
        default="",
        help="path to the external warm's recorded output; required with --warm-performed-externally",
    )
    p.add_argument(
        "--warm-result",
        default="",
        help="path to the warm's artifact-probe result.json; required with --warm-performed-externally",
    )
    p.add_argument(
        "--expect-triton-pin",
        default="",
        help="when given, the probed tier's triton_pin must equal this or the run is refused",
    )
    p.add_argument(
        "--n-chunks",
        type=int,
        default=None,
        help="cross-check only: rejected when it disagrees with the manifest",
    )
    p.add_argument("--chunk", type=int, default=None, help="chunk mode: run this chunk id")
    p.add_argument(
        "--triage",
        action="store_true",
        help="build a run from the prior run's failed+unevaluated tests; NOT a suite result",
    )
    p.add_argument(
        "--complement",
        action="store_true",
        help="append the run's complement chunk (covers=complement) to --run-dir's manifest and run it; "
        "one per run, on a compute node after the array has ended",
    )
    p.add_argument(
        "--from-run",
        default="",
        help="triage source run id; default is the newest non-triage run carrying a summary.json",
    )
    p.add_argument("--run-dir", default="", help="chunk mode: the run directory")
    return p


def _require_run_dir(args: argparse.Namespace) -> None:
    """Refuse the two modes that act on a run (``--complement``, ``--chunk``) when ``--run-dir`` is missing.

    ``--triage`` is dispatched first and names its own inputs, so it is exempt.
    """
    if args.triage:
        return
    if args.complement:
        if not args.run_dir:
            raise SystemExit("--complement requires --run-dir")
        return
    if args.chunk is not None and not args.run_dir:
        raise SystemExit("--chunk requires --run-dir")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    _require_run_dir(args)
    if args.triage:
        return triage(args)
    if args.complement:
        return complement(args)
    if args.chunk is not None:
        return run_chunk(args)
    return plan(args)


if __name__ == "__main__":  # pragma: no cover - module-execution path
    # `main()` RETURNS pytest's exit code; SystemExit is what makes it the PROCESS's.
    # Retained for `python -m hhemt.suite._runner` after the move. The Typer command
    # in `suite/_cli.py` does the equivalent conversion with `raise typer.Exit(code=...)`
    # -- a Typer command body that merely RETURNS the code exits 0 (measured), which
    # would report COMPLETED to SLURM for a failed chunk.
    raise SystemExit(main())
