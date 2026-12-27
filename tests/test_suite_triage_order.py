"""A suite triage re-run keeps the collected order of its node ids, never the sorted requested list.

Package D of the residual-red-tests plan: triage takes the source run's FAILED and UNEVALUATED ids and intersects
them with the live collection. Filtering the collected list keeps a chain file's tests in the order pytest collected
them (produce before consume in ``test_synth_01_singlesim``); iterating the sorted requested ids would re-run that
chain in name order and repeat P1.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from tests.test_suite_tier_selection import _env, _git, _project

pytestmark = pytest.mark.contract("triage-keeps-collected-order")

_ORDER_TESTS = """\
def test_z_produce():
    assert True


def test_a_consume():
    assert True


def test_m_untouched():
    assert True
"""

_COLLECTED = ["tests/test_order.py::test_z_produce", "tests/test_order.py::test_a_consume"]


def _source_run(runs: Path, failed: list[str]) -> Path:
    src = runs / "20260101T000000Z_aaaaaaaaaaaa"
    src.mkdir(parents=True)
    (src / "summary.json").write_text(
        json.dumps(
            {
                "source_sha": "a" * 40,
                "unmatched_junit": [],
                "failed": failed,
                "unevaluated": [],
            }
        ),
        encoding="utf-8",
    )
    return src


def test_triage_manifest_keeps_collected_file_order(tmp_path):
    """The triage manifest and chunk file list the requested ids in collected order, dropping unrequested ids.

    Input class: a stand-in project whose test file defines ``test_z_produce`` before ``test_a_consume``, and a
    source summary naming both (sorted, so ``test_a_consume`` would come first). Required so a triage re-run of a
    chain file executes produce before consume. Killed by iterating the sorted requested set in ``triage``.
    """
    repo = _project(tmp_path)
    (repo / "tests" / "test_order.py").write_text(_ORDER_TESTS, encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "add ordered test file")
    runs = tmp_path / "runs"
    runs.mkdir()
    src = _source_run(runs, list(reversed(_COLLECTED)))
    cmd = [
        sys.executable,
        "-m",
        "hhemt.suite._runner",
        "--triage",
        "--toolkit",
        str(repo),
        "--python",
        sys.executable,
        "--runs-root",
        str(runs),
        "--from-run",
        src.name,
    ]
    done = subprocess.run(cmd, env=_env(tmp_path), capture_output=True, text=True, timeout=240, check=False)
    assert done.returncode == 0, done.stdout[-1500:] + done.stderr[-1500:]
    run_dir = next(runs.glob("*.triage"))
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["chunks"][0]["node_ids"] == _COLLECTED
    assert manifest["collected"] == _COLLECTED
    assert (run_dir / "chunks" / "00.txt").read_text(encoding="utf-8").split() == _COLLECTED
