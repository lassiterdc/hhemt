"""DR-9 measurement: comparable timings must remain usable after a provisional skip."""

import hashlib
import json
import shlex
import subprocess
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = Path(".github/workflows/hosted-solver-measure.yml")


@pytest.mark.parametrize("skip_live_deposit", [False, True])
def test_measurement_reports_ratio_for_comparable_nodes(tmp_path, monkeypatch, capsys, skip_live_deposit):
    """A hosted-only skip is expected without opt-in credentials; other timings still exist."""
    workflow_path = REPO_ROOT / WORKFLOW
    workflow = yaml.safe_load(workflow_path.read_text())
    jobs = workflow["jobs"]
    step = next(s for s in jobs["shard"]["steps"] if s.get("name", "").startswith("Run literal measurement"))
    command = next(line for line in step["run"].replace("\\\n", " ").splitlines() if line.startswith("pytest "))
    nodes = {arg for arg in shlex.split(command) if arg.startswith("tests/") and "::" in arg}
    live_node = "tests/test_doi_roundtrip_e2e.py::test_leg1_self_contained_roundtrip_runs"
    assert live_node in nodes and len(nodes) > 1
    report = next(s["run"] for s in jobs["report"]["steps"] if s.get("name", "").startswith("Check the partition"))
    script = report.split("\n", 1)[1].rsplit("\nPY", 1)[0]
    bound = subprocess.check_output(
        ["git", "show", "5438feeefabb075e8122608ccc982a914e9482a6:tests/cluster_membership_evidence.toml"],
        cwd=REPO_ROOT,
    )
    monkeypatch.setattr(subprocess, "check_output", lambda *args, **kwargs: bound)
    monkeypatch.chdir(tmp_path)
    (tmp_path / WORKFLOW).parent.mkdir(parents=True)
    (tmp_path / WORKFLOW).write_text(workflow_path.read_text())
    monkeypatch.setenv("GITHUB_SHA", "hosted-subject")
    monkeypatch.setenv("SHARD_RESULT", "success")
    monkeypatch.setenv(
        "RIVANNA_RECORD",
        json.dumps({"commit": "rivanna-subject", "seconds_by_node": dict.fromkeys(nodes, 2)}),
    )
    for k in range(1, 9):
        shard = tmp_path / "measure-artifacts" / f"solver-measure-{k}-of-8"
        shard.mkdir(parents=True)
        selected = sorted(
            n
            for n in nodes
            if int.from_bytes(hashlib.sha256(n.split("::")[0].encode()).digest()[:8], "big") % 8 == k % 8
        )
        (shard / "nodeids.txt").write_text("\n".join(selected) + "\n")
        for metric in ("compile_seconds", "wall_seconds"):
            (shard / f"{metric}.txt").write_text("10\n")
        records = {
            n: {
                "outcome": "skipped" if skip_live_deposit and n == live_node else "passed",
                "setup_seconds": 1,
                "body_seconds": 1,
            }
            for n in selected
        }
        (shard / "tier-record-test.json").write_text(
            json.dumps(
                {
                    "commit": "hosted-subject",
                    "complete": True,
                    "part": k,
                    "part_count": 8,
                    "tests": records,
                }
            )
        )
    exec(compile(script, str(WORKFLOW), "exec"), {})
    output = capsys.readouterr().out
    # Control: the same synthetic population without a skip reports 1.
    # The common passing cohort also has equal per-node seconds with the skip.
    assert "Hosted-to-Rivanna seconds ratio: 1" in output
