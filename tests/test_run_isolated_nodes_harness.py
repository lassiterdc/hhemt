"""The harness executes and records an old subject without copying any helper into it."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.contract("ci-rerun-harness")

REPO = Path(__file__).resolve().parents[1]


def test_harness_runs_two_nodes_in_two_subject_processes_and_records_them(tmp_path):
    subject = tmp_path / "subject"
    subject.mkdir()
    (subject / "pytest.ini").write_text("[pytest]\n")
    (subject / "test_subject.py").write_text(
        "import os\nfrom pathlib import Path\n"
        "def record():\n"
        '    with Path("processes.txt").open("a") as f:\n'
        '        f.write(str(os.getpid()) + " " + str(Path.cwd()) + "\\n")\n'
        "def test_first():\n    record()\n"
        "def test_second():\n    record()\n"
    )
    output = tmp_path / "effective"
    env = {
        **{key: value for key, value in os.environ.items() if key != "PYTEST_PLUGINS"},
        "PYTHONPATH": str(REPO / "scripts/ci"),
        "HHEMT_EFFECTIVE_INPUTS": str(output),
        "PYTEST_ADDOPTS": "",
    }
    nodes = ["test_subject.py::test_first", "test_subject.py::test_second"]
    completed = subprocess.run(
        [sys.executable, str(REPO / "scripts/ci/run_isolated_nodes.py"), "--nodes", *nodes],
        cwd=subject,
        env=env,
        text=True,
        capture_output=True,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    rows = (subject / "processes.txt").read_text().splitlines()
    assert len(rows) == 2 and len({row.split()[0] for row in rows}) == 2
    assert all(row.endswith(str(subject)) for row in rows)
    assert not (subject / "scripts").exists()
    traces = [[json.loads(line) for line in path.read_text().splitlines()] for path in output.glob("*.jsonl")]
    assert len(traces) == 2
    assert {event["nodeid"] for trace in traces for event in trace if event["event"] == "start"} == set(nodes)
    for trace in traces:
        invocation = next(event for event in trace if event["event"] == "invocation")
        assert invocation["cwd"] == str(subject)
        assert "no:xdist" in invocation["argv"]
        assert "record_effective_inputs" in invocation["argv"]
