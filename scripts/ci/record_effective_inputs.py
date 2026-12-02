#!/usr/bin/env python3
"""Standard-library pytest plugin and provenance recorder, loaded from the harness, never copied to the subject.

Name the plugin on each pytest command line with `-p record_effective_inputs`, never through `PYTEST_PLUGINS`, which a
test's child pytest process would inherit. Put the harness scripts/ci on PYTHONPATH and set
HHEMT_EFFECTIVE_INPUTS to an absolute output directory. Each pytest process writes its own JSONL trace;
worker call reports preserve execution order and node ids, including setup failures. The CLI records commits,
working directory and uv pip freeze before execution. Traces record every pytest invocation that names the plugin,
including the per-node processes `run_isolated_nodes.py` starts.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


def _record(event: dict) -> None:
    directory = os.environ.get("HHEMT_EFFECTIVE_INPUTS")
    if not directory:
        return
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    worker = os.environ.get("PYTEST_XDIST_WORKER", "controller")
    with (root / f"{worker}-{os.getpid()}.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(event) + "\n")


def pytest_sessionstart(session):
    _record({"event": "invocation", "argv": [sys.executable, *sys.argv], "cwd": str(Path.cwd())})


def pytest_collection_finish(session):
    _record({"event": "collection", "nodeids": [item.nodeid for item in session.items]})


def pytest_runtest_logstart(nodeid, location):
    _record({"event": "start", "nodeid": nodeid})


def pytest_runtest_logreport(report):
    _record({"event": "report", "nodeid": report.nodeid, "when": report.when, "outcome": report.outcome})


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--harness", type=Path, required=True)
    parser.add_argument("--subject", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=True)

    def commit(path):
        return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()

    record = {
        "harness_commit": commit(args.harness),
        "subject_commit": commit(args.subject),
        "subject_working_directory": str(args.subject.resolve()),
    }
    (args.output / "inputs.json").write_text(json.dumps(record, indent=2) + "\n")
    freeze = subprocess.check_output(["uv", "pip", "freeze", "--python", sys.executable], cwd=args.subject, text=True)
    (args.output / "freeze.txt").write_text(freeze)
    return 0


if __name__ == "__main__":
    sys.exit(main())
