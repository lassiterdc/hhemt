"""F: the whole-suite command, ``just test-full``.

One non-interactive command for a machine that may build the solver. It does four things in order.

1. THE DISK CHECK. Free bytes at invocation against ``SHARED_FOOTPRINT`` plus ``CHECKOUT_FOOTPRINT`` for each counted
   checkout, summed over the machine's hhemt checkouts (the main tree and its worktrees). A checkout that already
   holds a compiled solver is not counted, because it needs no second build.
2. THE PARTITION. The bound cluster catalogue C (``tests/cluster_only_nodes.toml``, checked against its bound digest),
   the credentialed set, and the hosted partition C4 built: H (``compile-tests.yml``) and R (``solver-remainder.yml``),
   both read from the workflow files by ``pytest_admission`` exactly as the hosted jobs are launched. Nothing here
   recomputes R or M; F only reads which hosted job selects a node.
3. THE SESSION. One pytest child process.
   * Check passes: the child alone is declared a permitted build venue (``session_environment``) and runs every
     collected test outside C and the credentialed set. Unproven nodes run provisionally in both arms.
   * Check fails: the refusal stays (an inherited declaration is removed), every collected item carrying
     ``compile_tier`` is deselected, and each such item outside C is recorded as SELECTED by H or solver-remainder,
     which is a statement of selection and never of an outcome.
4. THE RECORD. One per-test record with the free bytes, the checkouts counted, both footprints and the check's result
   under each. It keeps selected, evaluated (passed, failed, skipped) and not evaluated apart and claims clearance
   for no node. A deselected ``compile_tier`` item outside C that neither hosted job selects is MISSING HOSTED COVER:
   the record is still written, names it, and the command exits ``EXIT_MISSING_COVER``. (The ruled table row makes the
   low-disk missing-cover set Zf empty, so any such item is a defect in the partition, not an expected gap.)

F gates nothing: its exit status is the child's pytest status, except for the record step's own failure.

This file is also the pytest plugin of the child (``-p full_suite``): its module-level hooks act only when the plan
file named by ``PLAN_ENV`` exists, so importing it from a test changes nothing.

Extra pytest options are not accepted and an inherited PYTEST_ADDOPTS is removed from the child, so the session's
selection is the plan's alone; the record keeps the plan apart from the selection the session actually made and the
command exits ``EXIT_SELECTION_DRIFT`` when they differ.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
import shutil
import subprocess
import sys
import tomllib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
for _entry in (str(REPO_ROOT / "src"), str(REPO_ROOT)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

from hhemt._compile_venue import session_environment  # noqa: E402
from hhemt.cache import paths as cache_paths  # noqa: E402

MIB = 1024 * 1024
#: Disk footprint shared by every checkout on the machine (the canonical TRITON object store and the caches).
SHARED_FOOTPRINT = 443 * MIB
#: Disk footprint of one checkout's own compiled solver build tier.
CHECKOUT_FOOTPRINT = 857 * MIB

CATALOGUE_PATH = "tests/cluster_only_nodes.toml"
#: c_sha256 of the catalogue: the sha256 of tests/cluster_only_nodes.toml, as the verdict artifact records it.
CATALOGUE_SHA256 = "4356b1bc75d7f585e8fb667324cb9430245cfe972b198c7cdd1720660c379e46"
EVIDENCE_PATH = "tests/cluster_membership_evidence.toml"
#: evidence_sha256 of the same receipt; the unproven rows are read from this file.
EVIDENCE_SHA256 = "5c88a9bc6f474ad6ec5a236078004442408f9ff750b10c588937168644bf5f85"
HOSTED_JOB = "H"
REMAINDER_JOB = "solver-remainder"
CREDENTIALED_JOB = "credentialed"
#: Markers of the credential-gated tests that exist today; the `credentialed` job's own selection is added when it is
#: configured in pyproject.toml.
CREDENTIALED_MARKER_EXPRESSION = "globus_e2e or publish_e2e"

PLAN_ENV = "HHEMT_FULL_SUITE_PLAN"
OUTCOMES_ENV = "HHEMT_FULL_SUITE_OUTCOMES"
NOT_EVALUATED = "not evaluated"

EXIT_MISSING_COVER = 3
EXIT_REFUSED = 4
EXIT_SELECTION_DRIFT = 5


class FullSuiteError(RuntimeError):
    """The inputs F reads are not the bound ones, so no run or record is made."""


# ---- the disk check -------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class DiskCheck:
    """The free-byte reading against the footprint of the checkouts that still need a solver build."""

    free_bytes: int
    checkouts_counted: int
    shared_bytes: int = SHARED_FOOTPRINT
    checkout_bytes: int = CHECKOUT_FOOTPRINT

    @property
    def required_bytes(self) -> int:
        return self.shared_bytes + self.checkout_bytes * self.checkouts_counted

    @property
    def passes(self) -> bool:
        return self.free_bytes >= self.required_bytes

    def as_record(self) -> dict:
        """Free bytes, checkouts counted, both footprints, and the result under each footprint."""
        checkouts_total = self.checkout_bytes * self.checkouts_counted
        return {
            "free_bytes": self.free_bytes,
            "checkouts_counted": self.checkouts_counted,
            "footprints": {"shared_bytes": self.shared_bytes, "per_checkout_bytes": self.checkout_bytes},
            "result": {
                "shared": self.free_bytes >= self.shared_bytes,
                "shared_plus_checkouts": self.free_bytes >= self.shared_bytes + checkouts_total,
            },
            "required_bytes": self.required_bytes,
            "passed": self.passes,
        }


#: The completed-build witness: the build dirs the compile fixture (``tritonswmm_cpu_compiled``) fills, each with the
#: log markers ``TRITONSWMM_system``'s own success predicates read and the executable they promise. Relative to the
#: ``_software`` root. A checkout holds a compiled solver only when ALL THREE are complete.
_SOLVER_WITNESS = (
    # (build dir, markers that must ALL be in compilation.log (a tuple entry is a set of alternatives),
    #  executable names one of which must be non-empty)
    ("triton/build_tritonswmm_cpu", ("Built target swmm5", "[100%] Built target triton.exe"), ("triton.exe",)),
    ("triton/build_triton_cpu", ("[100%] Built target triton.exe",), ("triton.exe",)),
    ("swmm", (("Built target runswmm", "Built target swmm5"),), ("runswmm", "swmm5", "swmm")),
)


def _build_is_complete(build_dir: Path, markers: Sequence[str | tuple[str, ...]], executables: Sequence[str]) -> bool:
    log = build_dir / "compilation.log"
    try:
        text = log.read_text(errors="replace")
    except OSError:
        return False
    if not all(any(alt in text for alt in ((m,) if isinstance(m, str) else m)) for m in markers):
        return False
    return any(
        (Path(dirpath) / name).stat().st_size > 0
        for dirpath, _dirs, files in os.walk(build_dir)
        for name in files
        if name in executables
    )


def has_compiled_solver(checkout: Path) -> bool:
    """True iff the checkout's build tier holds the COMPLETE solver tier the compile fixture builds.

    A partial build (a log without its markers, a missing or zero-byte executable, one of the three builds absent) and
    an unrelated build (another backend's directory) leave the checkout counted, because the check must not lower the
    required bytes for a tier that still needs building.
    """
    software = cache_paths.software_root(cache_paths.tier_address_for(checkout))
    return all(_build_is_complete(software / rel, markers, exes) for rel, markers, exes in _SOLVER_WITNESS)


def machine_checkouts(repo_root: Path) -> list[Path]:
    """The main tree and every linked worktree of this repository, from ``git worktree list``."""
    out = subprocess.run(
        ["git", "worktree", "list", "--porcelain"], cwd=repo_root, capture_output=True, text=True, check=True
    ).stdout
    found = [Path(line.split(" ", 1)[1]) for line in out.splitlines() if line.startswith("worktree ")]
    return found or [repo_root]


def counted_checkouts(repo_root: Path) -> list[Path]:
    """The checkouts the disk check counts: every one of the machine's checkouts without a compiled solver."""
    return [path for path in machine_checkouts(repo_root) if not has_compiled_solver(path)]


def measured_free_bytes() -> int:
    """Free bytes on the volume that holds the build tier."""
    probe = cache_paths.cache_root()
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    return shutil.disk_usage(probe).free


# ---- the partition --------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Partition:
    """The node-id sets F reads. All are literal collected node ids."""

    catalogue: frozenset[str]
    unproven: frozenset[str]
    hosted: frozenset[str]
    remainder: frozenset[str]
    credentialed: frozenset[str]


Collector = Callable[[Sequence[str]], list[str]]


def _digest_checked(path: Path, digest: str) -> bytes:
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise FullSuiteError(f"{path.name} does not match its bound digest {digest}; refusing to read it")
    return data


def load_partition(repo_root: Path, collect: Collector) -> Partition:
    """Read C, the unproven rows, H, R and the credentialed set. Refuses a catalogue or evidence file off its digest."""
    catalogue_rows = tomllib.loads(_digest_checked(repo_root / CATALOGUE_PATH, CATALOGUE_SHA256).decode())["node"]
    evidence = tomllib.loads(_digest_checked(repo_root / EVIDENCE_PATH, EVIDENCE_SHA256).decode())
    unproven = frozenset(node for row in evidence.get("unproven", []) for node in row["nodes"])

    from pytest_admission.config import Source, read_config
    from pytest_admission.workflow_args import source_invocations

    config = read_config(repo_root)
    jobs = {job.name: job for job in config.jobs}
    for name in (HOSTED_JOB, REMAINDER_JOB):
        if name not in jobs:
            raise FullSuiteError(f"pytest-admission job {name!r} is not configured; the hosted partition is unreadable")

    def invocations(name: str) -> list:
        found = []
        for source in jobs[name].sources:
            if not isinstance(source, Source):
                raise FullSuiteError(f"pytest-admission job {name!r} must select through workflow sources")
            found.extend(source_invocations(repo_root, source, config.launchers))
        return found

    hosted: set[str] = set()
    for invocation in invocations(HOSTED_JOB):
        hosted.update(collect(invocation.args))
    remainder = {
        arg for inv in invocations(REMAINDER_JOB) for arg in inv.args if arg.startswith("tests/") and "::" in arg
    }
    credentialed = set(collect(["tests", "-m", CREDENTIALED_MARKER_EXPRESSION]))
    if CREDENTIALED_JOB in jobs:
        for invocation in invocations(CREDENTIALED_JOB):
            credentialed.update(collect(invocation.args))
    return Partition(
        catalogue=frozenset(row["id"] for row in catalogue_rows),
        unproven=unproven,
        hosted=frozenset(hosted),
        remainder=frozenset(remainder),
        credentialed=frozenset(credentialed),
    )


# ---- the plan and the record ----------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Plan:
    """What F does with each collected node, in collection order within each group."""

    run: tuple[str, ...]
    excluded: dict[str, str]  # node -> "cluster" | "credentialed"
    deselected: dict[str, tuple[str, ...]]  # compile_tier node outside C -> hosted jobs that select it
    missing_cover: tuple[str, ...]  # deselected nodes that no hosted job selects

    @property
    def not_run(self) -> list[str]:
        return [*self.excluded, *self.deselected, *self.missing_cover]


def make_plan(collected: Sequence[str], compile_tier: frozenset[str], part: Partition, *, disk_passes: bool) -> Plan:
    """Both arms exclude C and the credentialed set; the failing arm also deselects every ``compile_tier`` item."""
    run: list[str] = []
    excluded: dict[str, str] = {}
    deselected: dict[str, tuple[str, ...]] = {}
    missing: list[str] = []
    for node in collected:
        if node in part.catalogue:
            excluded[node] = "cluster"
        elif node in part.credentialed:
            excluded[node] = "credentialed"
        elif not disk_passes and node in compile_tier:
            selectors = tuple(
                name
                for name, members in ((HOSTED_JOB, part.hosted), (REMAINDER_JOB, part.remainder))
                if node in members
            )
            if selectors:
                deselected[node] = selectors
            else:
                missing.append(node)
        else:
            run.append(node)
    return Plan(tuple(run), excluded, deselected, tuple(missing))


def build_record(disk: DiskCheck, plan: Plan, observed: Mapping, part: Partition, pytest_status: int) -> dict:
    """The per-test record.

    ``observed`` is what the child session wrote: ``selected`` (the node ids it actually selected, or None when it
    never got that far) and ``outcomes``. The plan's ``run`` is only what F asked for; the record keeps it apart from
    the selection the session actually made. An outcome appears only for a node the child reported, and no node is
    ever marked cleared.
    """
    outcomes = observed.get("outcomes", {})
    session_selected = None if observed.get("selected") is None else set(observed["selected"])
    planned = set(plan.run)
    tests: dict[str, dict] = {}
    counts = {"passed": 0, "failed": 0, "skipped": 0}
    not_evaluated = 0
    for node in plan.run:
        outcome = outcomes.get(node, NOT_EVALUATED)
        tests[node] = {
            "disposition": "run",
            "session_selected": None if session_selected is None else node in session_selected,
            "outcome": outcome,
        }
        if outcome in counts:
            counts[outcome] += 1
        else:
            not_evaluated += 1
    for node, listed in plan.excluded.items():
        tests[node] = {"disposition": "excluded", "list": listed}
    for node, selectors in plan.deselected.items():
        tests[node] = {"disposition": "deselected", "selected_by": list(selectors), "outcome": NOT_EVALUATED}
        not_evaluated += 1
    for node in plan.missing_cover:
        tests[node] = {
            "disposition": "deselected",
            "selected_by": [],
            "outcome": NOT_EVALUATED,
            "missing_hosted_cover": True,
        }
        not_evaluated += 1
    unplanned = [] if session_selected is None else sorted(session_selected - planned)
    for node in unplanned:
        outcome = outcomes.get(node, NOT_EVALUATED)
        tests.setdefault(node, {"disposition": "unplanned", "session_selected": True, "outcome": outcome})
    for node in part.unproven & tests.keys():
        tests[node]["unproven"] = True
    return {
        "disk": disk.as_record(),
        "venue_declared": disk.passes,
        "pytest_status": pytest_status,
        "selection": {
            "planned": len(plan.run),
            "session_selected": None if session_selected is None else len(session_selected),
            "missing": [] if session_selected is None else sorted(planned - session_selected),
            "unplanned": unplanned,
        },
        "summary": {
            "selected": None if session_selected is None else len(session_selected),
            "evaluated": counts,
            "not_evaluated": not_evaluated,
            "excluded": {
                kind: sum(1 for listed in plan.excluded.values() if listed == kind)
                for kind in ("cluster", "credentialed")
            },
            "deselected_hosted": len(plan.deselected),
            "missing_hosted_cover": len(plan.missing_cover),
        },
        "tests": dict(sorted(tests.items())),
    }


# ---- the child pytest session ---------------------------------------------------------------------------------------

_collection_counter = itertools.count()


def _collect_ids(args: Sequence[str]) -> list[str]:
    """Collection only, node ids written through the repository's ``--ci-shard-record`` hook (no solver runs)."""
    args = list(args)
    if "--ci-shard-record" in args:
        index = args.index("--ci-shard-record")
        del args[index : index + 2]
    env = os.environ.copy()
    env.pop("PYTEST_ADDOPTS", None)
    env = session_environment(env, permitted=False)
    scratch = Path(os.environ.get("TMPDIR", "/tmp"))
    scratch.mkdir(parents=True, exist_ok=True)
    out = scratch / f"full_suite_collect_{os.getpid()}_{next(_collection_counter)}.ids"
    try:
        result = subprocess.run(
            [sys.executable, "-m", "pytest", *args, "--collect-only", "-q", "--ci-shard-record", str(out)],
            cwd=REPO_ROOT,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode != 0:
            raise FullSuiteError(f"collection of {args} failed:\n{result.stdout}{result.stderr}")
        return out.read_text().splitlines()
    finally:
        out.unlink(missing_ok=True)


def _run_pytest(argv: Sequence[str], env: Mapping[str, str]) -> int:
    return subprocess.run([sys.executable, "-m", "pytest", *argv], cwd=REPO_ROOT, env=dict(env), check=False).returncode


_outcomes: dict[str, str] = {}
_selected: list[str] | None = None


def pytest_collection_modifyitems(config, items):
    """Plugin hook: deselect the nodes the plan names. Inert unless ``PLAN_ENV`` names a plan file."""
    plan_path = os.environ.get(PLAN_ENV)
    if not plan_path:
        return
    not_run = set(json.loads(Path(plan_path).read_text())["not_run"])
    kept, dropped = [], []
    for item in items:
        (dropped if item.nodeid in not_run else kept).append(item)
    if dropped:
        config.hook.pytest_deselected(items=dropped)
        items[:] = kept


def pytest_collection_finish(session):
    """Plugin hook: the items the session will actually run, after every deselection of every plugin and option."""
    global _selected
    if os.environ.get(OUTCOMES_ENV):
        _selected = [item.nodeid for item in session.items]


def pytest_runtest_logreport(report):
    """Plugin hook: the call outcome, or a failing or skipping setup, or a failing teardown."""
    if not os.environ.get(OUTCOMES_ENV):
        return
    if report.when == "call":
        _outcomes[report.nodeid] = report.outcome
    elif report.when == "setup" and report.outcome != "passed":
        _outcomes[report.nodeid] = "skipped" if report.skipped else "failed"
    elif report.when == "teardown" and report.failed:
        _outcomes[report.nodeid] = "failed"


def pytest_sessionfinish(session, exitstatus):
    """Plugin hook: write what the session actually selected and the outcomes it observed."""
    out = os.environ.get(OUTCOMES_ENV)
    if out:
        Path(out).write_text(json.dumps({"selected": _selected, "outcomes": _outcomes}))


# ---- the command ----------------------------------------------------------------------------------------------------


def default_record_path() -> Path:
    return cache_paths.cache_root() / "full_suite" / cache_paths.tier_address_for(REPO_ROOT) / "record.json"


def main(
    argv: Sequence[str] | None = None,
    *,
    collect: Collector = _collect_ids,
    run_pytest: Callable[[Sequence[str], Mapping[str, str]], int] = _run_pytest,
    load: Callable[[Path, Collector], Partition] = load_partition,
    checkouts: Callable[[Path], Sequence[Path]] = counted_checkouts,
    base_env: Mapping[str, str] | None = None,
) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").partition("\n")[0])
    parser.add_argument("--free-bytes", type=int, help="a supplied free-byte reading, in place of the measured one")
    parser.add_argument("--record", type=Path, default=None, help="where the per-test record is written")
    args = parser.parse_args(argv)

    record_path = args.record or default_record_path()
    record_path.parent.mkdir(parents=True, exist_ok=True)
    plan_path = record_path.with_suffix(".plan.json")
    outcomes_path = record_path.with_suffix(".outcomes.json")

    disk = DiskCheck(
        free_bytes=measured_free_bytes() if args.free_bytes is None else args.free_bytes,
        checkouts_counted=len(checkouts(REPO_ROOT)),
    )
    print(
        f"[full_suite] disk check: free={disk.free_bytes} required={disk.required_bytes} "
        f"checkouts_counted={disk.checkouts_counted} -> {'pass' if disk.passes else 'FAIL'}",
        flush=True,
    )

    try:
        part = load(REPO_ROOT, collect)
        collected = collect(["tests"])
        compile_tier = frozenset(collect(["tests", "-m", "compile_tier"]))
    except FullSuiteError as exc:
        print(f"[full_suite] refused: {exc}", file=sys.stderr, flush=True)
        return EXIT_REFUSED
    plan = make_plan(collected, compile_tier, part, disk_passes=disk.passes)

    plan_path.write_text(json.dumps({"not_run": plan.not_run}))
    outcomes_path.unlink(missing_ok=True)
    env = session_environment(os.environ if base_env is None else base_env, permitted=disk.passes)
    # The session's selection is the plan's alone: an inherited option string must not narrow or widen it.
    env.pop("PYTEST_ADDOPTS", None)
    env[PLAN_ENV] = str(plan_path)
    env[OUTCOMES_ENV] = str(outcomes_path)
    env["PYTHONPATH"] = os.pathsep.join(
        entry for entry in (str(Path(__file__).resolve().parent), env.get("PYTHONPATH", "")) if entry
    )
    status = run_pytest(["tests", "-p", "full_suite"], env)

    observed = json.loads(outcomes_path.read_text()) if outcomes_path.exists() else {}
    record = build_record(disk, plan, observed, part, status)
    record_path.write_text(json.dumps(record, indent=2) + "\n")
    print(f"[full_suite] record: {record_path}", flush=True)
    if plan.missing_cover:
        print(
            f"[full_suite] missing hosted cover for {len(plan.missing_cover)} compile_tier item(s) outside C that "
            f"neither H nor solver-remainder selects: {list(plan.missing_cover)[:5]}",
            file=sys.stderr,
            flush=True,
        )
        return EXIT_MISSING_COVER
    drift = record["selection"]
    if drift["missing"] or drift["unplanned"]:
        print(
            f"[full_suite] the session's selection differs from the plan: {len(drift['missing'])} planned node(s) "
            f"not selected, {len(drift['unplanned'])} selected node(s) not planned",
            file=sys.stderr,
            flush=True,
        )
        return EXIT_SELECTION_DRIFT
    return status


if __name__ == "__main__":
    sys.exit(main())
