#!/usr/bin/env python3
"""Run each selected test, or each named test, in a pytest process of its own.

A test that measures process memory or wall time, or that reruns have confirmed varying, cannot share a pytest
process with another test: the tracemalloc peak it asserts on moves with whichever test ran just before it on the same
xdist worker, and a wall-clock bound competes with that test's work. DR-7 keeps such tests in
`tests/isolated_nodes.toml`, and every CI job that selects one runs it through this launcher.

Usage
-----
    python scripts/ci/run_isolated_nodes.py -- tests --isolated-nodes only --isolated-group gating
    python scripts/ci/run_isolated_nodes.py -- tests -m "not slow" --isolated-nodes only --isolated-group nonrequired
    python scripts/ci/run_isolated_nodes.py --nodes tests/test_x.py::test_a tests/test_x.py::test_b
    python scripts/ci/run_isolated_nodes.py -- tests/test_x.py

With no `--nodes`, the launcher collects the items the pytest arguments select (`--collect-only -q` under exactly
those arguments) and runs each node id it printed. With `--nodes` it runs the ids given, in the order given, and does
no collection of its own.

Each item runs as `python -m pytest -p no:xdist {node id} --junitxml={dir}/{NNN}_{id}.xml` in the CURRENT working
directory, so the launcher may live in a harness checkout while the tests, their conftest and their dependencies are
the subject checkout it is run in (DR-8). When `HHEMT_EFFECTIVE_INPUTS` is set, the command also carries
`-p record_effective_inputs` (DR-21): the plugin is named on the command line of each per-node process and never
through `PYTEST_PLUGINS`, so a test that starts a child pytest does not inherit it. The caller puts the harness
`scripts/ci` on `PYTHONPATH`. For the same reason this file uses the standard library only: the harness
and the subject are checked out at different commits.

Exit status: 0 when every item passed, 1 when any item failed. A collection that fails or selects nothing
propagates pytest's own exit status, because an isolated run that quietly executed nothing must not read as green.
"""

from __future__ import annotations

import argparse
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

# The shape `pytest --collect-only -q` prints one selected node per line (`tests/test_x.py::test_y`). Warnings,
# reaper notices and the `N/M tests collected` footer do not match.
_NODE_ID = re.compile(r"^\S+\.py::")

_DEFAULT_JUNIT_DIR = "isolated-nodes-junit"


def _parse_arguments(argv: list[str]) -> tuple[argparse.Namespace, list[str]]:
    """Split `argv` at the first `--`; the part after it is the pytest argument list, verbatim."""
    if "--" in argv:
        split = argv.index("--")
        own, pytest_arguments = argv[:split], argv[split + 1 :]
    else:
        own, pytest_arguments = argv, []
    parser = argparse.ArgumentParser(
        prog="run_isolated_nodes.py",
        description="Run each selected or named test in its own pytest process.",
        epilog="Pass the pytest arguments after a `--` separator, as in `-- tests --isolated-nodes exclude`.",
    )
    parser.add_argument(
        "--nodes",
        metavar="ID",
        nargs="+",
        action="extend",
        default=None,
        help="node ids to run, instead of collecting them from pytest arguments (repeatable)",
    )
    parser.add_argument(
        "--junit-dir",
        metavar="DIR",
        default=_DEFAULT_JUNIT_DIR,
        help=f"directory for one junit file per item (default: {_DEFAULT_JUNIT_DIR} under the current directory)",
    )
    arguments = parser.parse_args(own)
    if arguments.nodes is not None and pytest_arguments:
        parser.error("give either `--nodes` or pytest arguments after `--`, not both")
    if arguments.nodes is None and not pytest_arguments:
        parser.error("give `--nodes ID ...` or pytest arguments after `--`")
    return arguments, pytest_arguments


def _collect(pytest_arguments: list[str]) -> tuple[list[str], int]:
    """The node ids the pytest arguments select, and pytest's own exit status for the collection."""
    command = [sys.executable, "-m", "pytest", *pytest_arguments, "--collect-only", "-q"]
    print(f"[run-isolated-nodes] collect: {shlex.join(command)}", flush=True)
    completed = subprocess.run(command, capture_output=True, text=True)
    if completed.returncode != 0:
        sys.stderr.write(completed.stdout)
        sys.stderr.write(completed.stderr)
    node_ids = [line for line in completed.stdout.splitlines() if _NODE_ID.match(line)]
    return node_ids, completed.returncode


def _junit_path(junit_dir: Path, position: int, node_id: str) -> Path:
    """One stable, filesystem-safe junit file per item, ordered by the position the item runs in."""
    stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", node_id.replace("::", "."))[:120]
    return junit_dir / f"{position:03d}_{stem}.xml"


def _run_item(node_id: str, junit_path: Path, position: int, total: int) -> int:
    """Run one item in its own process; return its exit status."""
    command = [sys.executable, "-m", "pytest", "-p", "no:xdist"]
    if os.environ.get("HHEMT_EFFECTIVE_INPUTS"):
        command += ["-p", "record_effective_inputs"]
    command += [node_id, f"--junitxml={junit_path}", "-o", "junit_family=xunit1"]
    print(f"[run-isolated-nodes] process {position}/{total}: {node_id}", flush=True)
    print(f"[run-isolated-nodes] $ {shlex.join(command)}", flush=True)
    return subprocess.run(command).returncode


def main(argv: list[str] | None = None) -> int:
    arguments, pytest_arguments = _parse_arguments(sys.argv[1:] if argv is None else argv)
    if arguments.nodes is not None:
        node_ids = list(arguments.nodes)
    else:
        node_ids, collection_status = _collect(pytest_arguments)
        if collection_status != 0:
            print(f"[run-isolated-nodes] collection exited {collection_status}; running nothing", file=sys.stderr)
            return collection_status

    if not node_ids:
        print("[run-isolated-nodes] the selection collected no items; running nothing", file=sys.stderr)
        return 1

    junit_dir = Path(arguments.junit_dir)
    junit_dir.mkdir(parents=True, exist_ok=True)
    total = len(node_ids)
    print(f"[run-isolated-nodes] {total} item(s), one process each; junit files in {junit_dir}", flush=True)

    failures: list[tuple[str, int]] = []
    for position, node_id in enumerate(node_ids, start=1):
        status = _run_item(node_id, _junit_path(junit_dir, position, node_id), position, total)
        if status != 0:
            failures.append((node_id, status))

    print(f"[run-isolated-nodes] {total - len(failures)}/{total} item(s) passed", flush=True)
    for node_id, status in failures:
        print(f"[run-isolated-nodes] FAILED (exit {status}): {node_id}", file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
