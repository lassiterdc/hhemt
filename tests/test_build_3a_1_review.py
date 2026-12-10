"""Reviewer instruments for chunk 3a.1 (the golden tier, DR-10 tier 1, AC-2.4).

The coder's module proves the comparison fails on ONE perturbed tree cell. These instruments ask what the
comparison could still be comparing the wrong object of: a base side that is not the measurement commit, a
per-scenario tier it never perturbs, a dropped store or node, a changed coordinate or dtype, and a population
that shrank. They reuse the coder's module-scoped ``golden_tier`` fixture (one driver process per tree), so
no solver is compiled or run.
"""

from __future__ import annotations

import copy
import json
import re
import subprocess
import tomllib
from pathlib import Path

import numpy as np
import pytest
import yaml

from tests.test_golden_tier_equality import PRODUCING_COORDS, _differences, _producing_stamp, golden_tier  # noqa: F401
from tests.test_launch_command_check_roles import BASE_COMMIT

REPO_ROOT = Path(__file__).resolve().parents[1]


def _first_numeric(payload: dict, tier: str) -> tuple[str, str]:
    """The first (key, variable) of ``tier`` holding a finite numeric array."""
    for key in sorted(payload[tier]):
        dataset = payload[tier][key]
        for name in sorted(dataset.data_vars):
            values = dataset[name].values
            if np.issubdtype(values.dtype, np.number) and np.isfinite(values.astype("float64")).any():
                return key, name
    raise AssertionError(f"no numeric array in the {tier} tier")


def test_the_two_sides_are_the_measurement_commit_and_this_tree(golden_tier):  # noqa: F811
    """The base side must be the 76e0fe3f tree and the head side this chunk tree, and they must differ.

    The coder's test checks each side's stamp against that side's OWN reported sha only, so a base worktree that
    materialized the head (or any other commit) would agree with itself and pass.
    """
    base, head, _ = golden_tier
    head_sha = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    assert base["sha"] == BASE_COMMIT, (base["sha"], BASE_COMMIT)
    assert head["sha"] == head_sha, (head["sha"], head_sha)
    assert base["sha"] != head["sha"]
    base_stamp, _ = _producing_stamp(base)
    head_stamp, _ = _producing_stamp(head)
    assert base_stamp != head_stamp
    assert BASE_COMMIT.startswith(base_stamp)
    assert head_sha.startswith(head_stamp)


def test_the_population_is_the_measured_one_on_both_sides(golden_tier):  # noqa: F811
    """A shrunken population would let the equality pass over less; pin what the coder measured."""
    base, head, event_ids = golden_tier
    for side in (base, head):
        assert len(side["stores"]) == 51
        assert len(side["tree"]) == 22
        total = sum(len(ds.data_vars) + len(ds.coords) for tier in ("stores", "tree") for ds in side[tier].values())
        assert total >= 2482
        for prefix, expected in (("TRITONSWMM_", 8), ("SWMM_only_", 5), ("TRITON_only_", 4)):
            for event_id in event_ids:
                found = [k for k in side["stores"] if f"sims/{event_id}/processed/{prefix}" in k]
                assert len(found) == expected, (event_id, prefix, sorted(found))


def test_a_perturbed_per_scenario_array_is_detected(golden_tier):  # noqa: F811
    """The coder perturbed a TREE cell only; the per-scenario tier must be equally sensitive."""
    base, head, _ = golden_tier
    perturbed = copy.deepcopy(head)
    key, name = _first_numeric(perturbed, "stores")
    values = perturbed["stores"][key][name].values
    values.flat[np.flatnonzero(np.isfinite(values.astype("float64")).ravel())[0]] += 1
    problems = _differences(base, perturbed)
    assert len(problems) == 1, problems
    assert key in problems[0] and name in problems[0]


def test_a_dropped_store_and_a_dropped_node_are_detected(golden_tier):  # noqa: F811
    """An arm that wrote nothing at one side is a difference, not an agreement."""
    base, head, _ = golden_tier
    for tier in ("stores", "tree"):
        dropped = copy.deepcopy(head)
        key = sorted(dropped[tier])[0]
        del dropped[tier][key]
        problems = _differences(base, dropped)
        assert any(key in p and "exists at the base and not at the head" in p for p in problems), problems


def test_a_changed_coordinate_and_a_changed_dtype_are_detected(golden_tier):  # noqa: F811
    """The comparison must read coordinates and dtypes, not only the values of data variables."""
    base, head, _ = golden_tier
    key, name = _first_numeric(head, "stores")

    retyped = copy.deepcopy(head)
    retyped["stores"][key][name] = retyped["stores"][key][name].astype("float32")
    problems = _differences(base, retyped)
    assert any(key in p and name in p and "dtype_match=False" in p for p in problems), problems

    shifted = copy.deepcopy(head)
    dataset = shifted["stores"][key]
    dim = next(d for d in dataset[name].dims if d in dataset.coords and np.issubdtype(dataset[d].dtype, np.number))
    shifted["stores"][key] = dataset.assign_coords({dim: dataset[dim] + 1})
    problems = _differences(base, shifted)
    assert any(key in p and "coord_match=False" in p for p in problems), problems


def test_only_the_two_producing_coordinates_are_excluded(golden_tier):  # noqa: F811
    """Changing any OTHER coordinate-free scalar must show; changing a producing coordinate must not."""
    base, head, _ = golden_tier
    assert PRODUCING_COORDS == ("hhemt_producing_sha", "hhemt_producing_version")
    renamed = copy.deepcopy(head)
    touched = 0
    for tier in ("stores", "tree"):
        for key, dataset in renamed[tier].items():
            for coord in PRODUCING_COORDS:
                if coord in dataset.coords:
                    changed = np.char.add(dataset[coord].values.astype(str), "x")
                    dataset = dataset.assign_coords({coord: dataset[coord].copy(data=changed)})
                    touched += 1
            renamed[tier][key] = dataset
    assert touched, "no producing coordinate to alter"
    assert _differences(base, renamed) == _differences(base, head)


# ---------------------------------------------------------------------------------------------------------
# Chunk 3a.1 of the testing-corpus run: the D timing gate's caller permission (G37.Q1), DR-3, DR-4, DR-6,
# DR-16. Static workflow data and one stubbed shell run; no solver, no hosted dispatch.
# ---------------------------------------------------------------------------------------------------------

_WORKFLOWS = REPO_ROOT / ".github" / "workflows"
_CONTENTS_ONLY = {"contents": "read"}
_TIMING_READ = {"contents": "read", "actions": "read"}


def _workflow(name: str) -> dict:
    return yaml.safe_load((_WORKFLOWS / name).read_text(encoding="utf-8"))


def _check_timing_grants(caller: dict, called: dict) -> None:
    """G37.Q1: both job-level blocks exactly, and contents only everywhere else the caller declares."""
    assert caller["jobs"]["rerun"]["uses"] == "./.github/workflows/test.yml"
    assert caller["permissions"] == _CONTENTS_ONLY
    assert caller["jobs"]["rerun"]["permissions"] == _TIMING_READ
    for sibling in ("prepare", "compare"):
        assert caller["jobs"][sibling].get("permissions", caller["permissions"]) == _CONTENTS_ONLY
    assert called["permissions"] == _CONTENTS_ONLY
    assert called["jobs"]["build"]["permissions"] == _TIMING_READ


def test_the_caller_and_the_build_job_hold_exactly_the_timing_grants():
    """Positive control: the unmutated files satisfy the G37.Q1 contract."""
    _check_timing_grants(_workflow("determinism-rerun.yml"), _workflow("test.yml"))


@pytest.mark.parametrize(
    ("which", "job", "grant"),
    [
        ("caller", "rerun", "contents"),
        ("caller", "rerun", "actions"),
        ("called", "build", "contents"),
        ("called", "build", "actions"),
    ],
)
def test_removing_any_one_grant_fails_the_contract(which, job, grant):
    """Negative controls: each copy has one grant removed and the check must fail on exactly that copy."""
    workflows = {"caller": _workflow("determinism-rerun.yml"), "called": _workflow("test.yml")}
    mutated = copy.deepcopy(workflows)
    del mutated[which]["jobs"][job]["permissions"][grant]
    with pytest.raises(AssertionError):
        _check_timing_grants(mutated["caller"], mutated["called"])


def test_widening_a_sibling_or_the_workflow_scope_fails_the_contract():
    """The grant must not leak: actions on the workflow, `prepare` or `compare` is also refused."""
    caller, called = _workflow("determinism-rerun.yml"), _workflow("test.yml")
    widened = copy.deepcopy(caller)
    widened["permissions"]["actions"] = "read"
    with pytest.raises(AssertionError):
        _check_timing_grants(widened, called)
    for sibling in ("prepare", "compare"):
        widened = copy.deepcopy(caller)
        widened["jobs"][sibling]["permissions"] = dict(_TIMING_READ)
        with pytest.raises(AssertionError):
            _check_timing_grants(widened, called)


def _step(job: dict, name: str) -> dict:
    matches = [step for step in job["steps"] if step.get("name") == name]
    assert len(matches) == 1, name
    return matches[0]


def test_the_shard_record_artifacts_are_exactly_what_the_fan_in_downloads():
    """DR-3/DR-4: the upload name's prefix up to the shard number is the download pattern, and the record's
    run id is the id embedded in that name, so the ratchet can join all eight parts of one run."""
    test = _workflow("test.yml")
    shard = test["jobs"]["shard"]
    upload = _step(shard, "Upload this shard's tier record")["with"]["name"]
    pattern = _step(test["jobs"]["build"], "Download this run's D tier records")["with"]["pattern"]
    assert upload.replace("part-${{ matrix.shard }}", "part-*") == pattern
    env = _step(shard, "Run this shard's tests")["env"]
    run_id = env["PYTEST_ADMISSION_RUN_ID"]
    assert f"-{run_id}-part-" in upload
    assert env["PYTEST_ADMISSION_PART"] == "${{ matrix.shard }}/${{ matrix.shard-count }}"
    assert shard["strategy"]["matrix"]["shard-count"] == [8]
    assert env["PYTEST_ADMISSION_TIER"] == "D"
    assert env["PYTEST_ADMISSION_EXECUTION_MODE"] == "xdist-8x-auto"


def _ratchet_step() -> dict:
    build = _workflow("test.yml")["jobs"]["build"]
    names = [step.get("name") for step in build["steps"]]
    assert names.index("Download this run's D tier records") < names.index("Enforce the D tier timing ceiling")
    return _step(build, "Enforce the D tier timing ceiling")


def test_the_ratchet_keys_match_the_records_the_shards_write():
    """DR-4: the ratchet is asked for the same tier, host and execution mode the shards record, over the
    downloaded directory and the real hosted history of test.yml."""
    run = _ratchet_step()["run"]
    for fragment in (
        "--tier D",
        "--host ubuntu-latest",
        "--execution-mode xdist-8x-auto",
        '--records "$RUNNER_TEMP/tier-records"',
        "--github-workflow test.yml",
        '--github-repo "$GITHUB_REPOSITORY"',
    ):
        assert fragment in run, fragment
    assert "--report-only" not in run
    assert _ratchet_step()["shell"] == "bash"
    assert _ratchet_step()["env"]["GH_TOKEN"] == "${{ github.token }}"


@pytest.mark.parametrize(
    ("ratchet_status", "step_status"),
    [(0, 0), (3, 0), (1, 1), (2, 2)],
)
def test_only_the_not_evaluated_status_passes_and_a_refusal_survives_the_tee(tmp_path, ratchet_status, step_status):
    """DR-4 (refuse) and DR-6 (not evaluated passes): run the real step script with a stub `uv` under the
    shell GitHub uses for `shell: bash` (`-eo pipefail`). A refusal must not be masked by `| tee`."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    stub = bin_dir / "uv"
    stub.write_text("#!/bin/sh\necho stub-ratchet-output\nexit ${STUB_STATUS}\n", encoding="utf-8")
    stub.chmod(0o755)
    summary = tmp_path / "summary.md"
    step = _ratchet_step()
    env = {
        "PATH": f"{bin_dir}:/usr/bin:/bin",
        "STUB_STATUS": str(ratchet_status),
        "GITHUB_STEP_SUMMARY": str(summary),
        "RUNNER_TEMP": str(tmp_path),
        "GITHUB_REPOSITORY": "owner/repo",
        "CEILING_BASE": "base",
    }
    result = subprocess.run(
        ["bash", "-eo", "pipefail", "-c", step["run"]], env=env, capture_output=True, text=True, check=False
    )
    assert result.returncode == step_status, result.stderr
    assert "stub-ratchet-output" in summary.read_text(encoding="utf-8")


def test_the_seeding_driver_pins_one_subject_for_both_tiers():
    """DR-6: one develop head is read once, and every seeded slot checks out and dispatches that pin."""
    seed = _workflow("tier-seed.yml")
    jobs = seed["jobs"]
    pin_steps = [step for step in jobs["pin"]["steps"] if "rev-parse" in step.get("run", "")]
    assert len(pin_steps) == 1
    assert "ref: develop" in (_WORKFLOWS / "tier-seed.yml").read_text(encoding="utf-8")
    assert jobs["seed"]["needs"] == "pin"
    assert jobs["seed"]["strategy"]["max-parallel"] == 1
    assert {entry["tier"] for entry in jobs["seed"]["strategy"]["matrix"]["include"]} == {"D", "H"}
    assert jobs["seed"]["permissions"] == {"contents": "read", "actions": "write"}
    checkout = jobs["seed"]["steps"][0]
    assert checkout["with"]["ref"] == "${{ needs.pin.outputs.commit }}"
    triggers = seed.get("on", seed.get(True))
    assert {"schedule", "workflow_dispatch"} <= triggers.keys()


def test_dispatch_runs_of_test_yml_use_their_own_concurrency_group_and_a_required_ref():
    """DR-6: a seeded D run is not cancelled by, and does not cancel, ordinary or nested runs."""
    test = _workflow("test.yml")
    triggers = test.get("on", test.get(True))
    assert triggers["workflow_dispatch"]["inputs"]["ref"]["required"] is True
    group = test["concurrency"]["group"]
    assert "tier-seed-D-{0}" in group and "inputs.ref" in group
    assert test["concurrency"]["cancel-in-progress"] is False


def test_the_admission_job_set_gains_no_row_for_the_seed_or_measure_workflows():
    """DR-16: tier-seed and hosted-solver-measure select no test of their own, so neither is a job row; the
    configured ceilings and record directory resolve, and the plugin pin equals the lock."""
    config = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    admission = config["tool"]["pytest-admission"]
    names = {row["name"] for row in admission["jobs"]}
    assert names.isdisjoint({"tier-seed", "hosted-solver-measure"})
    ceilings = REPO_ROOT / admission["ceilings"]["path"]
    assert isinstance(json.loads(ceilings.read_text(encoding="utf-8"))["ceilings"], list)
    assert admission["tier_records"]["directory"].startswith("~/")
    pins = [req for req in config["project"]["optional-dependencies"]["test"] if req.startswith("pytest-admission")]
    assert len(pins) == 1 and re.fullmatch(r"pytest-admission==[0-9][^,;\s]*", pins[0]), pins
    pinned = pins[0].split("==", 1)[1]
    lock = tomllib.loads((REPO_ROOT / "uv.lock").read_text(encoding="utf-8"))
    locked = [package["version"] for package in lock["package"] if package["name"] == "pytest-admission"]
    assert locked == [pinned]
