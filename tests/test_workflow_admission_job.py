"""AC-1.8: admission checks every change and its refusal fails the required context.

These structural and shell-execution tests need neither a solver nor a compile.
The landing's actual pull-request run is checked separately by RC-G.
"""

from __future__ import annotations

import os
import shlex
import subprocess
from pathlib import Path

import pytest
import yaml

pytestmark = pytest.mark.contract("ci-admission-job")

_WORKFLOW = Path(__file__).resolve().parents[1] / ".github" / "workflows" / "test.yml"


def _workflow() -> dict:
    return yaml.safe_load(_WORKFLOW.read_text(encoding="utf-8"))


def _admission_step(job: dict) -> dict:
    steps = [step for step in job["steps"] if "pytest-admission" in step.get("run", "")]
    assert len(steps) == 1, "one full-population admission command must enforce the change"
    return steps[0]


def test_admission_is_an_unsharded_required_producer_on_prs_and_develop_pushes():
    """NEW CAPABILITY: dropping admission from needs or gating it to PRs alone must fail."""
    workflow = _workflow()
    # PyYAML's YAML 1.1 loader reads the GitHub Actions `on` key as True.
    triggers = workflow.get("on", workflow.get(True))
    assert "develop" in triggers["push"]["branches"]
    assert "develop" in triggers["pull_request"]["branches"]
    job = workflow["jobs"]["admission"]
    assert job.get("name", "admission") == "admission"
    assert not job.get("strategy"), "admission must collect the full population, not a shard"
    assert job.get("if") in (None, "${{ !inputs.nodes }}"), "ordinary PR and push runs must admit"
    assert not job.get("continue-on-error", False)
    fan_in = workflow["jobs"]["build"]
    assert "admission" in fan_in["needs"]
    assert "always()" in fan_in["if"]


def test_admission_has_history_and_uses_the_pr_base_or_subject_parent_without_selection_filters():
    """Use the PR base or checked-out subject's parent, with full history and no tier filter."""
    job = _workflow()["jobs"]["admission"]
    checkout = next(step for step in job["steps"] if step.get("uses", "").startswith("actions/checkout@"))
    assert checkout["with"]["fetch-depth"] == 0
    assert checkout["with"]["ref"] == "${{ inputs.ref || github.sha }}"
    step = _admission_step(job)
    assert shlex.split(step["run"]) == [
        "uv",
        "run",
        "--no-sync",
        "pytest-admission",
        "check",
        "--base",
        "$ADMISSION_BASE",
    ]
    assert step["env"]["ADMISSION_BASE"] == (
        "${{ github.event.pull_request.base.sha || format('{0}^', inputs.ref || github.sha) }}"
    )
    assert not step.get("continue-on-error", False)
    assert step.get("if") is None


@pytest.mark.parametrize(
    "result, expected", [("success", 0), ("failure", 1), ("cancelled", 1), ("skipped", 1), ("", 1)]
)
def test_fan_in_refuses_admission_alone_when_every_other_dependency_succeeded(result, expected):
    """NEW CAPABILITY: reading but ignoring admission, or checking only shards, must fail.

    Unlike the all-results-equal control in test_review_a3_ci_shard, only admission
    varies here: another producer's failure cannot conceal an ignored admission.
    """
    fan_in = _workflow()["jobs"]["build"]
    steps = [
        step
        for step in fan_in["steps"]
        if any("needs.admission.result" in str(value) for value in step.get("env", {}).values())
    ]
    assert len(steps) == 1
    step = steps[0]
    assert "always()" in step["if"]
    env = {"PATH": os.environ["PATH"]}
    for name, value in step["env"].items():
        env[name] = result if "needs.admission.result" in str(value) else "success"
    completed = subprocess.run(
        ["bash", "--noprofile", "--norc", "-e", "-o", "pipefail", "-c", step["run"]],
        env=env,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == expected, completed.stdout + completed.stderr
