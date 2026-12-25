"""A pytest plugin that writes `result_record.json`, the machine-readable record of one pytest session.

The record answers four questions a green exit code cannot:

* what was asked for (`invocation`, `environment`);
* what was left out (`exclusion_set`: every collected node id against the ones the session kept);
* which commit the results describe (`subject`), and whether it is the commit the caller asked for;
* what went wrong with the measuring rather than with the tests (`harness_findings`).

A session whose requested and resolved subjects differ reads `VOID`: its outcomes describe a different tree from the
one the caller meant, so no pass or fail in it may be counted. `harness_findings` is a separate field so a test failure
(a finding about the code under test) is never mixed with a finding about the harness (a subject that could not be
resolved, a collection no process could observe). The private harness aggregator composes the per-chunk records into
the union record; this module writes one record per session and composes nothing.

The record is written only when `--result-record FILE` (or `HHEMT_RESULT_RECORD`) names a path, so an ordinary local
run leaves no file behind. `--requested-subject REF` (or `HHEMT_REQUESTED_SUBJECT`) names the commit the caller
believes it is testing; with none, the verdict reads the exit status alone.

The module is loaded from tests/conftest.py (`add_options` from `pytest_addoption`, `register` from
`pytest_configure`) and holds no fixtures, so importing it has no effect on a session that does not register it.
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import pytest

SCHEMA = 1
VERDICT_VOID = "VOID"
VERDICT_PASS = "PASS"
VERDICT_FAIL = "FAIL"

RECORD_ENV = "HHEMT_RESULT_RECORD"
REQUESTED_SUBJECT_ENV = "HHEMT_REQUESTED_SUBJECT"
_GIT_TIMEOUT_SECONDS = 30
_PLUGIN_NAME = "hhemt-result-record"
_WORKER_KEY = "hhemt_result_record"
# A node's outcome is the worst phase outcome it reported, in this order.
_OUTCOME_RANK = {"passed": 0, "skipped": 1, "failed": 2}


def add_options(parser) -> None:
    """Register `--result-record` and `--requested-subject`; called from `pytest_addoption`."""
    group = parser.getgroup("hhemt-result-record")
    group.addoption(
        "--result-record",
        metavar="FILE",
        default=os.environ.get(RECORD_ENV) or None,
        help=f"write the session's result record (JSON) to FILE; default: ${RECORD_ENV}, else no record",
    )
    group.addoption(
        "--requested-subject",
        metavar="REF",
        default=os.environ.get(REQUESTED_SUBJECT_ENV) or None,
        help=f"the commit the caller means to test; the record reads VOID when the checkout is not at it "
        f"(default: ${REQUESTED_SUBJECT_ENV})",
    )


def register(config) -> None:
    """Register the recording plugin; called from `pytest_configure`.

    An xdist worker registers it too, because only workers collect: it hands what it collected to the controller
    through `workeroutput` and writes nothing. The controller writes the one record.
    """
    if config.pluginmanager.has_plugin(_PLUGIN_NAME):
        return
    config.pluginmanager.register(ResultRecordPlugin(), _PLUGIN_NAME)


def _git(root: Path, *args: str) -> str:
    """Run `git *args` in `root` and return stripped stdout; raise `RuntimeError` naming the failure."""
    try:
        done = subprocess.run(
            ["git", *args],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=_GIT_TIMEOUT_SECONDS,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise RuntimeError(f"git {' '.join(args)}: {type(exc).__name__}: {exc}") from exc
    if done.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} exited {done.returncode}: {done.stderr.strip()}")
    return done.stdout.strip()


def resolve_subject(root: Path, requested: str | None) -> tuple[dict, list[str]]:
    """Return the subject block for the checkout at `root`, and the harness findings met while resolving it.

    `head_sha` and `dirty` describe the checkout (`dirty` counts tracked-file changes only, because a session's own
    untracked output is not a change to the subject). `requested_sha` is `requested` resolved to a commit, or None.
    `matches` is None when nothing was requested, True when the checkout is clean and at the requested commit, and
    False otherwise, including every case where either side could not be resolved.
    """
    findings: list[str] = []
    head_sha: str | None = None
    dirty: bool | None = None
    try:
        head_sha = _git(root, "rev-parse", "HEAD")
        dirty = bool(_git(root, "status", "--porcelain", "--untracked-files=no"))
    except RuntimeError as exc:
        findings.append(f"subject resolution failed: {exc}")
    requested_sha: str | None = None
    if requested:
        try:
            requested_sha = _git(root, "rev-parse", "--verify", f"{requested}^{{commit}}")
        except RuntimeError as exc:
            findings.append(f"requested subject {requested!r} did not resolve to a commit: {exc}")
    matches: bool | None = None
    if requested:
        matches = head_sha is not None and requested_sha == head_sha and dirty is False
    subject = {
        "requested": requested,
        "requested_sha": requested_sha,
        "head_sha": head_sha,
        "dirty": dirty,
        "matches": matches,
    }
    return subject, findings


def verdict_for(subject: dict, exit_status: int) -> str:
    """`VOID` when a requested subject was not the one resolved, else `PASS` for exit status 0 and `FAIL` otherwise."""
    if subject["matches"] is False:
        return VERDICT_VOID
    return VERDICT_PASS if int(exit_status) == 0 else VERDICT_FAIL


def _environment(config) -> dict:
    try:
        import hhemt

        hhemt_source = str(Path(hhemt.__file__).resolve())
    except Exception as exc:  # noqa: BLE001 - recorded as environment, the import failing is itself the datum
        hhemt_source = f"unimportable: {type(exc).__name__}: {exc}"
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "hostname": platform.node(),
        "pytest": pytest.__version__,
        "conda_env": os.environ.get("CONDA_DEFAULT_ENV"),
        "ci": bool(os.environ.get("CI")),
        "hhemt_source": hhemt_source,
        "numprocesses": getattr(config.option, "numprocesses", None),
        "hhemt_env": {key: value for key, value in sorted(os.environ.items()) if key.startswith("HHEMT_")},
    }


def _invocation(config) -> dict:
    params = config.invocation_params
    return {
        "args": [str(arg) for arg in params.args],
        "dir": str(params.dir),
        "rootdir": str(config.rootpath),
        "markexpr": config.option.markexpr or None,
        "keyword": config.option.keyword or None,
        "deselect": list(config.option.deselect or []),
    }


@dataclass
class ResultRecordPlugin:
    """Collects the session's universe, selection and outcomes and writes the record at session finish."""

    universe: list[str] | None = None
    selected: list[str] | None = None
    outcomes: dict[str, str] = field(default_factory=dict)
    harness_findings: list[str] = field(default_factory=list)

    # A wrapper, and first among them, so the universe is read before any hook deselects (`-m`, `-k`, `--deselect`,
    # the CI shard and isolated-node plugins) and the selection after the last one has run.
    @pytest.hookimpl(wrapper=True, tryfirst=True)
    def pytest_collection_modifyitems(self, config, items):
        # Keyed by identity: pytest-xdist appends `@<group>` to the id of a grouped item, and the record names the
        # bare id that an unsharded `--collect-only` prints.
        bare = {id(item): item.nodeid for item in items}
        result = yield
        self.universe = list(bare.values())
        self.selected = [bare[id(item)] for item in items if id(item) in bare]
        return result

    @pytest.hookimpl(optionalhook=True)
    def pytest_testnodedown(self, node, error):
        """Take the collection a finished xdist worker reported; every worker collects the same population."""
        reported = getattr(node, "workeroutput", {}).get(_WORKER_KEY)
        if reported is None:
            self.harness_findings.append(f"xdist worker {getattr(node, 'gateway', node).id} reported no collection")
            return
        if self.universe is None:
            self.universe, self.selected = reported["universe"], reported["selected"]
        elif (self.universe, self.selected) != (reported["universe"], reported["selected"]):
            self.harness_findings.append(
                "xdist workers collected different populations; the first worker's is recorded"
            )

    def pytest_runtest_logreport(self, report):
        previous = self.outcomes.get(report.nodeid)
        if report.when == "call" or report.outcome != "passed":
            if previous is None or _OUTCOME_RANK[report.outcome] > _OUTCOME_RANK[previous]:
                self.outcomes[report.nodeid] = report.outcome

    @pytest.hookimpl(trylast=True)
    def pytest_sessionfinish(self, session, exitstatus):
        config = session.config
        workeroutput = getattr(config, "workeroutput", None)
        if workeroutput is not None:
            workeroutput[_WORKER_KEY] = {"universe": self.universe, "selected": self.selected}
            return
        path = config.getoption("--result-record", default=None)
        if not path:
            return
        findings = list(self.harness_findings)
        if self.universe is None or self.selected is None:
            findings.append("no process of this session observed collection, so the exclusion set is unavailable")
        subject, subject_findings = resolve_subject(config.rootpath, config.getoption("--requested-subject"))
        findings.extend(subject_findings)
        selected = self.selected or []
        selected_set = set(selected)
        excluded = [nodeid for nodeid in (self.universe or []) if nodeid not in selected_set]
        record = {
            "schema": SCHEMA,
            "verdict": verdict_for(subject, exitstatus),
            "exit_status": int(exitstatus),
            "invocation": _invocation(config),
            "environment": _environment(config),
            "subject": subject,
            "exclusion_set": {
                "universe_count": None if self.universe is None else len(self.universe),
                "selected": selected,
                "excluded": excluded,
            },
            "outcomes": dict(sorted((_bare_id(nodeid, selected_set), out) for nodeid, out in self.outcomes.items())),
            "harness_findings": findings,
        }
        _write_atomically(Path(config.invocation_params.dir) / path, record)


def _bare_id(nodeid: str, known: set[str]) -> str:
    """`nodeid` without an xdist `@<group>` suffix, when the suffixless form is a collected id."""
    bare = nodeid.rpartition("@")[0]
    return bare if nodeid not in known and bare in known else nodeid


def _write_atomically(target: Path, record: dict) -> None:
    """Write `record` as JSON to `target` via a same-directory temporary file, so a reader never sees half."""
    target.parent.mkdir(parents=True, exist_ok=True)
    handle, tmp_name = tempfile.mkstemp(prefix=target.name + ".", suffix=".tmp", dir=target.parent)
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            json.dump(record, stream, indent=2)
            stream.write("\n")
        os.replace(tmp_name, target)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise
