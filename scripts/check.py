#!/usr/bin/env python3
"""The one local command: static checks, admission, eight fast slices and the isolated nodes.

This is the command ``just check`` runs. It runs four steps in order and reports every step even after an earlier one
fails:

1. ``static`` -- ``ruff check``, the three type-gate commands against the conda ``hhemt`` prefix, and
   ``scripts/check_ruleset_sync.py --static``.
2. ``admission`` -- ``pytest-admission check --base <base>``, where ``<base>`` is the merge base with
   ``origin/develop`` or ``HEAD^`` when HEAD is already on ``origin/develop``.
3. ``fast`` -- the eight ``--ci-shard K/8`` slices of the local fast selection, one fresh pytest per slice, each with
   ``-n <workers> --dist loadgroup``. An unsliced collection is the reference; the slices fail the step when their
   recorded node ids are missing, extra or duplicated against it.
4. ``isolated`` -- ``scripts/ci/run_isolated_nodes.py -- ... --isolated-nodes only --isolated-group local``, one
   pytest process per item.

The selection is read from job ``local`` of ``tests/jobs.yml``, in the workflow grammar ``pytest-admission`` already
parses: this script adds only the slice, worker and record arguments to the fast command, and runs the isolated
command's own arguments. Both selections exclude the solver, compile, Snakemake-subprocess, cluster-only, venue-only
and live-deposit tests by that job's marker expression, and the child environment drops every variable that could
widen a session's selection or declare a build venue.

A full run writes ``~/.local/state/hhemt/check/{commit}.json`` only when HEAD, its tree and the clean working-tree
state are unchanged across the run and all four steps passed. It removes an earlier record for the commit before the
first step, so a failed or interrupted run leaves no record. ``--only STEP`` runs one step for daily work, and
``--print-cluster-files`` lists each file holding a test the two local selections leave out.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
JOBS_FILE = "tests/jobs.yml"
LAUNCHER = "scripts/ci/run_isolated_nodes.py"
STEPS = ("static", "admission", "fast", "isolated")
FAST_SLICES = 8
DEFAULT_WORKERS = 4
EXCLUDED_ENV = (
    "HHEMT_COMPILE_VENUE",
    "PYTEST_ADDOPTS",
    "PYTEST_PLUGINS",
    "PYTEST_DISABLE_PLUGIN_AUTOLOAD",
    "HHEMT_EFFECTIVE_INPUTS",
    "HHEMT_PUBLISH_E2E",
)
SETUP_HINT = "docs/contributing.md#development-setup"
RECORD_RELATIVE = Path(".local") / "state" / "hhemt" / "check"
_NODE_ID = re.compile(r"^\S+\.py::.*$")


class CheckError(RuntimeError):
    """A step could not run because its inputs or a child command failed."""


@dataclass(frozen=True)
class RepoState:
    """The commit, tree and clean state a record attests."""

    commit: str
    tree: str
    clean: bool


@dataclass(frozen=True)
class StepResult:
    """One step's verdict and the number of tests it ran (0 for static and admission)."""

    status: str
    tests: int


def run_command(
    argv: Sequence[str], *, env: Mapping[str, str] | None = None, capture_output: bool = False
) -> subprocess.CompletedProcess[str]:
    """Run one parsed argument list, with no shell and from the repository root."""
    return subprocess.run(
        list(argv),
        cwd=REPO_ROOT,
        env=None if env is None else dict(env),
        text=True,
        capture_output=capture_output,
        check=False,
    )


def child_environment(base: Mapping[str, str] | None = None) -> dict[str, str]:
    """The environment a child command gets: everything except the inherited selection and venue variables."""
    env = dict(os.environ if base is None else base)
    for name in EXCLUDED_ENV:
        env.pop(name, None)
    return env


def record_directory() -> Path:
    """Where a full run's record lives."""
    return Path.home() / RECORD_RELATIVE


def record_path(commit: str) -> Path:
    """The one record path for a commit."""
    return record_directory() / f"{commit}.json"


def _git(args: Sequence[str]) -> str:
    completed = run_command(["git", *args], capture_output=True)
    if completed.returncode != 0:
        detail = (completed.stderr or "").strip()
        raise CheckError(f"git {' '.join(args)} failed" + (f": {detail}" if detail else ""))
    return completed.stdout.strip()


def read_repo_state() -> RepoState:
    """Read HEAD, its tree and whether the working tree is clean."""
    commit = _git(["rev-parse", "HEAD"])
    tree = _git(["rev-parse", "HEAD^{tree}"])
    status = _git(["status", "--porcelain"])
    return RepoState(commit=commit, tree=tree, clean=not status)


def admission_base() -> str:
    """The base ``pytest-admission check`` grades changed tests against."""
    verify = run_command(["git", "rev-parse", "--verify", "origin/develop^{commit}"], capture_output=True)
    if verify.returncode != 0:
        raise CheckError("admission: origin/develop is not available; fetch origin/develop and retry")
    ancestor = run_command(["git", "merge-base", "--is-ancestor", "HEAD", "origin/develop"], capture_output=True)
    if ancestor.returncode == 0:
        return "HEAD^"
    if ancestor.returncode != 1:
        raise CheckError("admission: cannot tell whether HEAD is on origin/develop")
    merge_base = run_command(["git", "merge-base", "HEAD", "origin/develop"], capture_output=True)
    base = merge_base.stdout.strip()
    if merge_base.returncode != 0 or not base:
        raise CheckError("admission: cannot compute the merge base with origin/develop")
    return base


def find_conda_hhemt_prefix(env: Mapping[str, str]) -> Path | None:
    """The prefix of the conda environment named ``hhemt``, or None when it is not installed."""
    conda = env.get("CONDA_EXE") or shutil.which("conda", path=env.get("PATH"))
    if not conda:
        return None
    completed = run_command([conda, "env", "list", "--json"], env=env, capture_output=True)
    if completed.returncode != 0:
        return None
    try:
        data = json.loads(completed.stdout)
    except (TypeError, ValueError):
        return None
    envs = data.get("envs") if isinstance(data, dict) else None
    if not isinstance(envs, list):
        return None
    for entry in envs:
        if isinstance(entry, str) and Path(entry).name == "hhemt":
            return Path(entry)
    return None


def _job_invocations(job: str) -> list[tuple[str, ...]]:
    """The parsed pytest argument lists the workflow grammar reads from a job of ``tests/jobs.yml``."""
    from pytest_admission.config import Source
    from pytest_admission.workflow_args import source_invocations

    try:
        invocations = source_invocations(REPO_ROOT, Source(JOBS_FILE, job), (LAUNCHER,))
    except Exception as exc:  # pytest.UsageError, OSError, ValueError and friends all mean an unreadable job
        raise CheckError(f"cannot read job `{job}` from {JOBS_FILE}: {exc}") from exc
    return [invocation.args for invocation in invocations]


def _isolated_mode(args: Sequence[str]) -> str | None:
    if "--isolated-nodes" not in args:
        return None
    index = args.index("--isolated-nodes")
    return args[index + 1] if index + 1 < len(args) else None


def load_local_selection() -> tuple[tuple[str, ...], tuple[str, ...]]:
    """The fast and isolated pytest argument lists from job ``local`` of ``tests/jobs.yml``."""
    fast = None
    isolated = None
    for args in _job_invocations("local"):
        mode = _isolated_mode(args)
        if mode == "exclude":
            fast = args
        elif mode == "only":
            isolated = args
    if fast is None or isolated is None:
        raise CheckError(
            f"{JOBS_FILE} job `local` needs a fast command (`--isolated-nodes exclude`) and an isolated command "
            "(`--isolated-nodes only`)"
        )
    return fast, isolated


def load_cluster_args() -> tuple[str, ...]:
    """The cluster job's pytest argument list from ``tests/jobs.yml``."""
    invocations = _job_invocations("cluster")
    if len(invocations) != 1:
        raise CheckError(f"{JOBS_FILE} job `cluster` must hold one pytest command, found {len(invocations)}")
    return invocations[0]


def collect_node_ids(args: Sequence[str], env: Mapping[str, str]) -> list[str]:
    """Collect one pytest selection and return the node ids it prints."""
    argv = [sys.executable, "-m", "pytest", *args, "--collect-only", "-q"]
    completed = run_command(argv, env=env, capture_output=True)
    if completed.returncode != 0:
        output = "\n".join(part.strip() for part in (completed.stdout, completed.stderr) if part.strip())
        detail = f"collection failed (exit {completed.returncode}) for {' '.join(args)}"
        raise CheckError(detail + (f"\n{output}" if output else ""))
    return [line.strip() for line in completed.stdout.splitlines() if _NODE_ID.match(line.strip())]


def _examples(items: Sequence[str]) -> str:
    shown = ", ".join(items[:5])
    return shown + (f", ... ({len(items)} total)" if len(items) > 5 else "")


def run_static(workers: int, env: Mapping[str, str]) -> StepResult:
    """Ruff, the three type-gate commands against the conda ``hhemt`` prefix, and the static ruleset check."""
    failures: list[str] = []

    def attempt(label: str, argv: Sequence[str], step_env: Mapping[str, str] | None = None) -> None:
        completed = run_command(argv, env=step_env or env)
        if completed.returncode != 0:
            failures.append(f"{label} exited {completed.returncode}")

    attempt("ruff check", [sys.executable, "-m", "ruff", "check"])
    prefix = find_conda_hhemt_prefix(env)
    if prefix is None:
        failures.append(f"type gate: no `hhemt` conda environment; create it as {SETUP_HINT} describes")
        print(
            f"[check] static: the type gate needs the `hhemt` conda environment; see {SETUP_HINT}",
            file=sys.stderr,
            flush=True,
        )
    else:
        ty_env = dict(env)
        ty_env["HHEMT_TY_ENV"] = str(prefix)
        ty_env["PATH"] = os.pathsep.join(
            entry for entry in (str(Path(sys.executable).parent), ty_env.get("PATH", "")) if entry
        )
        attempt(
            "generate_ty_overrides --check",
            [sys.executable, str(REPO_ROOT / "scripts/generate_ty_overrides.py"), "--check"],
            ty_env,
        )
        attempt(
            "check_ty_overrides_in_force --gating",
            [sys.executable, str(REPO_ROOT / "scripts/check_ty_overrides_in_force.py"), "--gating"],
            ty_env,
        )
        attempt("ty check --error-on-warning", [sys.executable, "-m", "ty", "check", "--error-on-warning"], ty_env)
    attempt(
        "check_ruleset_sync --static",
        [sys.executable, str(REPO_ROOT / "scripts/check_ruleset_sync.py"), "--static"],
    )
    attempt(
        "check_env_lock_consistency",
        [sys.executable, str(REPO_ROOT / "scripts/check_env_lock_consistency.py")],
    )
    for failure in failures:
        print(f"[check] static failed: {failure}", file=sys.stderr, flush=True)
    return StepResult("passed" if not failures else "failed", 0)


def run_admission(workers: int, env: Mapping[str, str]) -> StepResult:
    """``pytest-admission check --base`` the merge base with origin/develop (or HEAD^ on develop)."""
    try:
        base = admission_base()
    except CheckError as exc:
        print(f"[check] admission failed: {exc}", file=sys.stderr, flush=True)
        return StepResult("failed", 0)
    argv = [sys.executable, "-m", "pytest_admission.cli", "check", "--base", base]
    completed = run_command(argv, env=env)
    if completed.returncode != 0:
        print(
            f"[check] admission failed: pytest-admission check --base {base} exited {completed.returncode}",
            file=sys.stderr,
            flush=True,
        )
        return StepResult("failed", 0)
    return StepResult("passed", 0)


def run_fast(workers: int, env: Mapping[str, str]) -> StepResult:
    """Eight fresh sliced pytest runs whose recorded ids partition the unsliced reference collection."""
    try:
        fast_args, _ = load_local_selection()
        reference = collect_node_ids(fast_args, env)
    except CheckError as exc:
        print(f"[check] fast failed: {exc}", file=sys.stderr, flush=True)
        return StepResult("failed", 0)
    if not reference:
        print("[check] fast failed: the reference collection selected no tests", file=sys.stderr, flush=True)
        return StepResult("failed", 0)

    failures: list[str] = []
    recorded: list[str] = []
    with tempfile.TemporaryDirectory(prefix="hhemt-check-") as directory:
        for slice_index in range(1, FAST_SLICES + 1):
            record_file = Path(directory) / f"slice-{slice_index}.ids"
            argv = [
                sys.executable,
                "-m",
                "pytest",
                *fast_args,
                "-n",
                str(workers),
                "--dist",
                "loadgroup",
                "--ci-shard",
                f"{slice_index}/{FAST_SLICES}",
                "--ci-shard-record",
                str(record_file),
            ]
            completed = run_command(argv, env=env)
            if completed.returncode != 0:
                failures.append(f"slice {slice_index} exited {completed.returncode}")
            if not record_file.exists():
                failures.append(f"slice {slice_index} recorded no ids")
                continue
            recorded.extend(
                line.strip() for line in record_file.read_text(encoding="utf-8").splitlines() if line.strip()
            )
    seen = Counter(recorded)
    reference_ids = set(reference)
    duplicates = sorted(node for node, count in seen.items() if count > 1)
    missing = sorted(reference_ids - set(seen))
    extra = sorted(set(seen) - reference_ids)
    if duplicates:
        failures.append(f"duplicated ids: {_examples(duplicates)}")
    if missing:
        failures.append(f"missing from every slice: {_examples(missing)}")
    if extra:
        failures.append(f"not in the reference collection: {_examples(extra)}")
    if failures:
        for failure in failures:
            print(f"[check] fast failed: {failure}", file=sys.stderr, flush=True)
        return StepResult("failed", len(reference))
    return StepResult("passed", len(reference))


def run_isolated(workers: int, env: Mapping[str, str]) -> StepResult:
    """The isolated local nodes, one pytest process per item."""
    try:
        _, isolated_args = load_local_selection()
        selected = collect_node_ids(isolated_args, env)
    except CheckError as exc:
        print(f"[check] isolated failed: {exc}", file=sys.stderr, flush=True)
        return StepResult("failed", 0)
    if not selected:
        print("[check] isolated failed: the isolated collection selected no tests", file=sys.stderr, flush=True)
        return StepResult("failed", 0)
    with tempfile.TemporaryDirectory(prefix="hhemt-check-") as directory:
        argv = [
            sys.executable,
            str(REPO_ROOT / LAUNCHER),
            "--junit-dir",
            str(Path(directory) / "junit"),
            "--",
            *isolated_args,
        ]
        completed = run_command(argv, env=env)
    if completed.returncode != 0:
        failure = f"the isolated launcher exited {completed.returncode}"
        print(f"[check] isolated failed: {failure}", file=sys.stderr, flush=True)
        return StepResult("failed", len(selected))
    return StepResult("passed", len(selected))


def run_step(name: str, workers: int, env: Mapping[str, str]) -> StepResult:
    """Run one named step."""
    if name == "static":
        return run_static(workers, env)
    if name == "admission":
        return run_admission(workers, env)
    if name == "fast":
        return run_fast(workers, env)
    return run_isolated(workers, env)


def cluster_files(env: Mapping[str, str]) -> list[str]:
    """Each file holding a test the two local selections leave out."""
    cluster_args = load_cluster_args()
    fast_args, isolated_args = load_local_selection()
    whole = collect_node_ids(cluster_args, env)
    local = set(collect_node_ids(fast_args, env)) | set(collect_node_ids(isolated_args, env))
    return sorted({node.split("::", 1)[0] for node in whole if node not in local})


def write_record(path: Path, payload: Mapping[str, object]) -> None:
    """Write a record atomically; an interrupted write leaves no ``{commit}.json``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    try:
        temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _positive_int(text: str) -> int:
    try:
        value = int(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected a positive integer") from exc
    if value < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="check", description=(__doc__ or "").partition("\n\n")[0])
    parser.add_argument(
        "--workers", type=_positive_int, default=DEFAULT_WORKERS, help="xdist workers per fast slice (default: 4)"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--only", choices=STEPS, metavar="STEP", help="run only this step")
    mode.add_argument(
        "--print-cluster-files",
        action="store_true",
        help="print each file holding a test the two local selections leave out",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    env = child_environment()
    if args.print_cluster_files:
        try:
            files = cluster_files(env)
        except CheckError as exc:
            print(f"[check] --print-cluster-files failed: {exc}", file=sys.stderr, flush=True)
            return 1
        for filename in files:
            print(filename)
        return 0
    if args.only:
        outcome = run_step(args.only, args.workers, env)
        print(f"[check] {args.only}: {outcome.status} ({outcome.tests} tests)", flush=True)
        return 0 if outcome.status == "passed" else 1

    try:
        start = read_repo_state()
    except CheckError as exc:
        print(f"[check] refusing to run: {exc}", file=sys.stderr, flush=True)
        return 1
    if not start.clean:
        print(
            "[check] refusing to run on a dirty working tree; commit or stash changes first",
            file=sys.stderr,
            flush=True,
        )
        return 1
    target = record_path(start.commit)
    target.unlink(missing_ok=True)

    outcomes: dict[str, StepResult] = {}
    for name in STEPS:
        outcome = run_step(name, args.workers, env)
        outcomes[name] = outcome
        print(f"[check] {name}: {outcome.status} ({outcome.tests} tests)", flush=True)

    try:
        end = read_repo_state()
    except CheckError as exc:
        print(f"[check] refusing to write a record: {exc}", file=sys.stderr, flush=True)
        return 1
    if end != start:
        print(
            "[check] refusing to write a record: HEAD, its tree or the clean state changed during the run",
            file=sys.stderr,
            flush=True,
        )
        return 1
    failed = [name for name in STEPS if outcomes[name].status != "passed"]
    if failed:
        print(f"[check] failed steps: {', '.join(failed)}; no record written", file=sys.stderr, flush=True)
        return 1
    payload = {
        "commit": start.commit,
        "tree": start.tree,
        "workers": args.workers,
        "steps": {name: {"status": outcomes[name].status, "tests": outcomes[name].tests} for name in STEPS},
    }
    write_record(target, payload)
    print(f"[check] record: {target}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
