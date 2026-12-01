"""`scripts/ci/run_isolated_nodes.py`: one pytest process per item, from the directory it is run in.

Problem this file pins. A listed node (tests/isolated_nodes.toml, DR-7) may not share a pytest process with another
test, so the launcher must start one process per item and must start it in the CURRENT directory: the harness script
and the subject checkout are different trees (DR-8), and a launcher that resolved paths from `__file__` would run the
harness's tests rather than the subject's. Both properties are silent when broken — a launcher that ran every item in
one process still exits 0, and one that used its own directory still passes in this repository. So each is measured
by a fixture project that records the process id of the test that ran, and by the junit file left behind.

AC-2.1 asks for the process count; AC-2.2 asks for the separate working directory. The tests here cover both.
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

pytestmark = pytest.mark.contract("ci-node-isolation")


_REPO = Path(__file__).resolve().parents[1]
_SCRIPT = _REPO / "scripts" / "ci" / "run_isolated_nodes.py"

# Each test records the pid of the process that ran it. Two items that shared one process write the same pid twice,
# so the count of DISTINCT pids is the number of pytest processes the launcher started.
_RECORDING_TESTS = """\
import os


def _record():
    with open(os.environ["ISOLATED_PIDS"], "a", encoding="utf-8") as handle:
        handle.write(f"{os.getpid()}\\n")


def test_one():
    _record()


def test_two():
    _record()
"""

_FAILING_TESTS = """\
import os


def _record():
    with open(os.environ["ISOLATED_PIDS"], "a", encoding="utf-8") as handle:
        handle.write(f"{os.getpid()}\\n")


def test_one():
    _record()


def test_two():
    _record()
    assert False, "this item fails on purpose"
"""


def _project(root: Path, body: str = _RECORDING_TESTS, name: str = "test_alpha.py") -> Path:
    """A subject checkout with one test file and nothing else, in a directory that holds no copy of the launcher."""
    tests = root / "tests"
    tests.mkdir(parents=True)
    (tests / name).write_text(textwrap.dedent(body), encoding="utf-8")
    return root


def _run(*arguments: str, cwd: Path, pids: Path) -> subprocess.CompletedProcess[str]:
    env = {**os.environ, "ISOLATED_PIDS": str(pids)}
    return subprocess.run(
        [sys.executable, str(_SCRIPT), *arguments],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )


def _pids(path: Path) -> list[str]:
    return [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _junit_testcases(directory: Path) -> list[ET.Element]:
    cases = []
    for path in sorted(directory.glob("*.xml")):
        cases.extend(ET.parse(path).getroot().iter("testcase"))
    return cases


def test_each_named_item_runs_in_its_own_process_in_the_current_directory(tmp_path):
    """Property: `--nodes {id} ...` starts one process per named item, in the cwd, and writes one junit file each.

    Class: NEW CAPABILITY. Plausible wrong implementations: one `pytest {id1} {id2}` invocation (one process, and an
    item's tracemalloc peak then depends on the item before it); `subprocess` with `cwd=_REPO` (the harness tree's
    tests, not the subject's); no `--junitxml` (nothing for the rerun comparator to read).
    Input class: a two-item fixture project in a fresh directory that holds no copy of the launcher.
    Why required: DR-7's isolation is per item, and DR-8 runs this script from a harness checkout against a subject.
    What kills it: collecting ids into one invocation, or dropping `cwd` from the per-item call.
    Second correct implementation: any junit naming, any `-p no:xdist` spelling, any per-item argument order; the
    test reads distinct pids, the junit file count and the testcase count.
    """
    project = _project(tmp_path / "subject")
    pids = project / "pids.txt"
    junit = project / "junit"

    result = _run(
        "--nodes",
        "tests/test_alpha.py::test_one",
        "tests/test_alpha.py::test_two",
        "--junit-dir",
        "junit",
        cwd=project,
        pids=pids,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    recorded = _pids(pids)
    assert len(recorded) == 2, recorded
    assert len(set(recorded)) == 2, f"one process ran both items: pids {recorded}"
    files = sorted(junit.glob("*.xml"))
    assert len(files) == 2, [path.name for path in files]
    assert len(_junit_testcases(junit)) == 2
    # The launcher's own record of what it started agrees with the pids the tests observed.
    assert result.stdout.count("[run-isolated-nodes] process ") == 2, result.stdout


def test_pytest_arguments_are_collected_and_each_collected_item_gets_its_own_process(tmp_path):
    """Property: without `--nodes`, the launcher collects under its pytest arguments and runs each collected id.

    Class: NEW CAPABILITY. Plausible wrong implementation: running the pytest arguments once (the whole selection in
    one process), which honours the selection but not the isolation.
    Input class: a two-item fixture project selected by a path argument.
    Why required: DR-7's own form passes `tests --isolated-nodes only --isolated-group ...`, so the ids must come
    from collection, not from the caller.
    What kills it: forwarding the pytest arguments to the per-item invocations, or skipping collection.
    Second correct implementation: any collection invocation that prints `-q` node ids; the test reads the process
    count and the junit files.
    """
    project = _project(tmp_path / "subject")
    pids = project / "pids.txt"
    junit = project / "junit"

    result = _run("--junit-dir", "junit", "--", "tests", cwd=project, pids=pids)

    assert result.returncode == 0, result.stdout + result.stderr
    assert len(set(_pids(pids))) == 2, result.stdout
    assert len(list(junit.glob("*.xml"))) == 2
    assert result.stdout.count("[run-isolated-nodes] process ") == 2, result.stdout
    assert "collect:" in result.stdout and "tests" in result.stdout, result.stdout


def test_a_failing_item_makes_the_launcher_exit_non_zero_and_every_other_item_still_runs(tmp_path):
    """Property: a non-zero item fails the launcher, and the remaining items still run (one junit file each).

    Class: NEW CAPABILITY. Plausible wrong implementations: returning the LAST item's status (a failure followed by a
    pass reads green); stopping at the first failure (the rerun comparator then compares a truncated run).
    Input class: a two-item fixture project whose second item fails.
    Why required: the CI step is the gate, and a red item that is followed by a green one must still fail it.
    What kills it: accumulating `status = subprocess.run(...).returncode` without a failure list.
    Second correct implementation: any aggregation that ORs the statuses; the test reads only the exit status, the
    pid count and the junit count.
    """
    project = _project(tmp_path / "subject", body=_FAILING_TESTS)
    pids = project / "pids.txt"
    junit = project / "junit"

    result = _run(
        "--nodes",
        "tests/test_alpha.py::test_one",
        "tests/test_alpha.py::test_two",
        "--junit-dir",
        "junit",
        cwd=project,
        pids=pids,
    )

    assert result.returncode != 0, result.stdout + result.stderr
    assert len(set(_pids(pids))) == 2, result.stdout
    assert len(list(junit.glob("*.xml"))) == 2
    assert "FAILED" in result.stderr, result.stderr


def test_a_collection_that_selects_nothing_runs_nothing_and_exits_non_zero(tmp_path):
    """Property: a selection pytest cannot collect exits non-zero and starts no pytest process.

    Class: NEW CAPABILITY. Plausible wrong implementation: reading the empty id list as success, so a mistyped path
    reports a green isolated run that executed nothing.
    Input class: a selection naming a file that does not exist.
    Why required: an empty isolation run must not satisfy the CI step.
    What kills it: `if not node_ids: return 0`, or ignoring the collection's return code.
    Second correct implementation: pytest's own exit status (4 here) or a launcher-specific one; the test reads only
    "non-zero" and "no junit file written".
    """
    project = _project(tmp_path / "subject")

    result = _run("--junit-dir", "junit", "--", "tests/test_missing.py", cwd=project, pids=project / "pids.txt")

    assert result.returncode != 0, result.stdout + result.stderr
    assert not list((project / "junit").glob("*.xml"))


def test_nodes_together_with_pytest_arguments_is_a_usage_error(tmp_path):
    """Property: `--nodes` and pytest arguments after `--` are refused rather than one of them silently winning.

    Class: NEW CAPABILITY. Plausible wrong implementation: `--nodes` wins and the pytest arguments (a marker filter,
    say) are dropped, so the run is a different selection from the one the job describes.
    Input class: both forms in one invocation.
    Why required: the two forms mean different things, and no caller needs both.
    What kills it: `if arguments.nodes: ... else: collect(...)` with no refusal.
    Second correct implementation: any argparse error text at exit status 2.
    """
    project = _project(tmp_path / "subject")

    result = _run("--nodes", "tests/test_alpha.py::test_one", "--", "tests", cwd=project, pids=project / "pids.txt")

    assert result.returncode == 2, result.stdout + result.stderr
    assert "not both" in result.stderr, result.stderr
