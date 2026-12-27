"""Tests for `scripts/check.py`, the local `just check` command."""

from __future__ import annotations

import json
import subprocess
from collections.abc import Callable, Sequence
from pathlib import Path

import pytest

import scripts.check as check

pytestmark = pytest.mark.contract("local-check-command")

JOBS_YAML = """\
jobs:
  local:
    steps:
      - name: fast
        run: >-
          pytest tests
          -m "not slow and not compile_tier and not requires_snakemake_subprocess and not cluster_only
          and not rivanna_only and not publish_e2e and not globus_e2e"
          --isolated-nodes exclude
      - name: isolated
        run: >-
          python scripts/ci/run_isolated_nodes.py --
          tests
          -m "not slow and not compile_tier and not requires_snakemake_subprocess and not cluster_only
          and not rivanna_only and not publish_e2e and not globus_e2e"
          --isolated-nodes only --isolated-group local
  cluster:
    steps:
      - name: cluster
        run: pytest tests
"""


def _toy_repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "repo"
    (root / "tests").mkdir(parents=True)
    (root / "tests" / "jobs.yml").write_text(JOBS_YAML, encoding="utf-8")
    monkeypatch.setattr(check, "REPO_ROOT", root)
    return root


def _home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    return home


def _completed(
    argv: Sequence[str], returncode: int = 0, stdout: str = "", stderr: str = ""
) -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(list(argv), returncode, stdout, stderr)


def _partition(ids: list[str]) -> dict[int, list[str]]:
    slices: dict[int, list[str]] = {index: [] for index in range(1, check.FAST_SLICES + 1)}
    for position, node in enumerate(ids):
        slices[(position % check.FAST_SLICES) + 1].append(node)
    return slices


def _slice_runner(
    slices: dict[int, list[str]],
    calls: list[tuple[list[str], dict[str, str] | None]] | None = None,
) -> Callable[..., subprocess.CompletedProcess[str]]:
    def run(argv: Sequence[str], *, env=None, capture_output: bool = False) -> subprocess.CompletedProcess[str]:
        if calls is not None:
            calls.append((list(argv), None if env is None else dict(env)))
        if "--ci-shard-record" in argv:
            record = Path(argv[argv.index("--ci-shard-record") + 1])
            shard = argv[argv.index("--ci-shard") + 1]
            index = int(shard.split("/", 1)[0])
            lines = slices.get(index, [])
            record.write_text("".join(f"{node}\n" for node in lines), encoding="utf-8")
        return _completed(argv)

    return run


def _rate_step(monkeypatch: pytest.MonkeyPatch, outcomes: dict[str, check.StepResult], calls=None) -> None:
    def run_step(name: str, workers: int, env) -> check.StepResult:
        if calls is not None:
            calls.append((name, workers))
        return outcomes[name]

    monkeypatch.setattr(check, "run_step", run_step)


def _passing_outcomes() -> dict[str, check.StepResult]:
    return {
        "static": check.StepResult("passed", 0),
        "admission": check.StepResult("passed", 0),
        "fast": check.StepResult("passed", 12),
        "isolated": check.StepResult("passed", 3),
    }


def _seed_record(commit: str, text: str = "old record") -> Path:
    path = check.record_path(commit)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def test_local_selection_is_read_from_tests_jobs_yml(tmp_path, monkeypatch):
    _toy_repo(tmp_path, monkeypatch)
    fast, isolated = check.load_local_selection()
    assert fast[:2] == ("tests", "-m")
    assert fast[fast.index("--isolated-nodes") + 1] == "exclude"
    assert isolated[:2] == ("tests", "-m")
    assert isolated[isolated.index("--isolated-nodes") + 1] == "only"
    assert isolated[isolated.index("--isolated-group") + 1] == "local"
    assert check.load_cluster_args() == ("tests",)


def test_default_workers_is_four_and_never_auto():
    assert check.build_parser().parse_args([]).workers == 4


@pytest.mark.parametrize("defect", ["missing", "duplicated"])
def test_fast_slices_fail_when_ids_are_dropped_or_duplicated(tmp_path, monkeypatch, capsys, defect):
    _toy_repo(tmp_path, monkeypatch)
    _home(tmp_path, monkeypatch)
    ids = ["tests/test_a.py::test_one", "tests/test_b.py::test_two", "tests/test_c.py::test_three"]
    slices = _partition(ids)
    if defect == "missing":
        slices[3].remove(ids[2])
    else:
        slices[2].append(ids[0])
    monkeypatch.setattr(check, "collect_node_ids", lambda args, env: list(ids))
    monkeypatch.setattr(check, "run_command", _slice_runner(slices))
    assert check.main(["--only", "fast"]) == 1
    err = capsys.readouterr().err
    assert ("missing from every slice" if defect == "missing" else "duplicated ids") in err


def test_fast_slices_pass_when_they_partition_the_reference_with_the_requested_workers(tmp_path, monkeypatch):
    _toy_repo(tmp_path, monkeypatch)
    _home(tmp_path, monkeypatch)
    ids = ["tests/test_a.py::test_one", "tests/test_b.py::test_two", "tests/test_c.py::test_three"]
    slices = _partition(ids)
    calls = []
    monkeypatch.setattr(check, "collect_node_ids", lambda args, env: list(ids))
    monkeypatch.setattr(check, "run_command", _slice_runner(slices, calls))
    assert check.main(["--only", "fast", "--workers", "3"]) == 0
    assert len(calls) == check.FAST_SLICES
    for argv, _env in calls:
        assert argv[argv.index("-n") + 1] == "3"
        assert argv[argv.index("--dist") + 1] == "loadgroup"
        assert argv[argv.index("--ci-shard") + 1].endswith("/8")


def test_commands_receive_the_cleaned_child_environment(tmp_path, monkeypatch):
    _toy_repo(tmp_path, monkeypatch)
    _home(tmp_path, monkeypatch)
    for name in (
        "HHEMT_COMPILE_VENUE",
        "PYTEST_ADDOPTS",
        "PYTEST_PLUGINS",
        "PYTEST_DISABLE_PLUGIN_AUTOLOAD",
        "HHEMT_EFFECTIVE_INPUTS",
        "HHEMT_PUBLISH_E2E",
    ):
        monkeypatch.setenv(name, "inherited")
    monkeypatch.setenv("HHEMT_CHECK_TEST_MARKER", "kept")
    monkeypatch.setattr(check, "collect_node_ids", lambda args, env: ["tests/test_a.py::test_one"])
    captured = []

    def run(argv, *, env=None, capture_output: bool = False):
        captured.append((list(argv), dict(env or {})))
        return _completed(argv)

    monkeypatch.setattr(check, "run_command", run)
    assert check.main(["--only", "isolated"]) == 0
    assert len(captured) == 1
    argv, child_env = captured[0]
    for name in check.EXCLUDED_ENV:
        assert name not in child_env
    assert child_env["HHEMT_CHECK_TEST_MARKER"] == "kept"
    assert argv[:2] == [check.sys.executable, str(check.REPO_ROOT / check.LAUNCHER)]
    assert argv[argv.index("--isolated-nodes") + 1] == "only"
    assert argv[argv.index("--isolated-group") + 1] == "local"


def test_child_environment_drops_venue_addopts_and_tracing_variable():
    base = {
        "HHEMT_COMPILE_VENUE": "toolchain",
        "PYTEST_ADDOPTS": "-k one",
        "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
        "HHEMT_EFFECTIVE_INPUTS": "/tmp/effective",
        "KEEP": "yes",
    }
    assert check.child_environment(base) == {"KEEP": "yes"}


def test_static_without_the_hhemt_conda_environment_fails_and_points_to_setup(monkeypatch, capsys):
    monkeypatch.delenv("CONDA_EXE", raising=False)
    monkeypatch.setattr(check.shutil, "which", lambda *args, **kwargs: None)
    calls = []

    def run(argv, *, env=None, capture_output: bool = False):
        calls.append(list(argv))
        return _completed(argv)

    monkeypatch.setattr(check, "run_command", run)
    assert check.run_static(4, {}) == check.StepResult("failed", 0)
    assert "docs/contributing.md" in capsys.readouterr().err
    assert any("ruff" in argv for argv in calls)
    assert any("check_ruleset_sync.py" in " ".join(argv) for argv in calls)
    assert any("check_env_lock_consistency.py" in " ".join(argv) for argv in calls)
    assert not any("generate_ty_overrides.py" in " ".join(argv) for argv in calls)


def test_static_runs_the_type_gate_against_the_conda_hhemt_prefix(monkeypatch):
    calls = []

    def run(argv, *, env=None, capture_output: bool = False):
        if "list" in argv and "--json" in argv:
            return _completed(argv, 0, json.dumps({"envs": ["/opt/conda", "/opt/conda/envs/hhemt"]}))
        calls.append((list(argv), dict(env or {})))
        return _completed(argv)

    monkeypatch.setattr(check, "run_command", run)
    assert check.run_static(4, {"CONDA_EXE": "conda"}) == check.StepResult("passed", 0)
    type_commands = [
        (argv, call_env)
        for argv, call_env in calls
        if "generate_ty_overrides.py" in " ".join(argv)
        or "check_ty_overrides_in_force.py" in " ".join(argv)
        or (argv[1:3] == ["-m", "ty"])
    ]
    assert len(type_commands) == 3
    assert all(call_env.get("HHEMT_TY_ENV") == "/opt/conda/envs/hhemt" for _argv, call_env in type_commands)


@pytest.mark.parametrize(("ancestor_status", "expected"), ((0, "HEAD^"), (1, "merge-base-sha")))
def test_admission_base_uses_head_parent_on_develop_else_merge_base(monkeypatch, ancestor_status, expected):
    def run(argv, *, env=None, capture_output: bool = False):
        if argv[:3] == ["git", "rev-parse", "--verify"]:
            return _completed(argv, 0, "develop-sha\n")
        if "--is-ancestor" in argv:
            return _completed(argv, ancestor_status)
        if argv[:2] == ["git", "merge-base"]:
            return _completed(argv, 0, "merge-base-sha\n")
        raise AssertionError(argv)

    monkeypatch.setattr(check, "run_command", run)
    assert check.admission_base() == expected


def test_admission_step_runs_pytest_admission_check_at_the_computed_base(monkeypatch):
    monkeypatch.setattr(check, "admission_base", lambda: "BASE")
    calls = []

    def run(argv, *, env=None, capture_output: bool = False):
        calls.append(list(argv))
        return _completed(argv)

    monkeypatch.setattr(check, "run_command", run)
    assert check.run_admission(4, {}) == check.StepResult("passed", 0)
    assert calls == [[check.sys.executable, "-m", "pytest_admission.cli", "check", "--base", "BASE"]]


def test_print_cluster_files_lists_files_with_tests_the_local_selections_leave_out(tmp_path, monkeypatch, capsys):
    _toy_repo(tmp_path, monkeypatch)
    _home(tmp_path, monkeypatch)
    whole = [
        "tests/test_a.py::test_fast",
        "tests/test_b.py::test_isolated",
        "tests/test_c.py::test_also_fast",
        "tests/test_d.py::test_cluster",
        "tests/test_d.py::test_also_fast",
    ]

    def collect(args, env):
        if "--isolated-nodes" in args:
            if args[args.index("--isolated-nodes") + 1] == "only":
                return ["tests/test_b.py::test_isolated"]
            return ["tests/test_a.py::test_fast", "tests/test_c.py::test_also_fast"]
        return whole

    monkeypatch.setattr(check, "collect_node_ids", collect)
    assert check.main(["--print-cluster-files"]) == 0
    assert capsys.readouterr().out.splitlines() == ["tests/test_d.py"]


def test_a_full_clean_passing_run_writes_the_exact_record(tmp_path, monkeypatch):
    _home(tmp_path, monkeypatch)
    commit = "a" * 40
    tree = "b" * 40
    state = check.RepoState(commit, tree, True)
    monkeypatch.setattr(check, "read_repo_state", lambda: state)
    old = _seed_record(commit)
    calls = []
    _rate_step(monkeypatch, _passing_outcomes(), calls)
    assert check.main(["--workers", "2"]) == 0
    assert calls == [(name, 2) for name in check.STEPS]
    assert json.loads(check.record_path(commit).read_text(encoding="utf-8")) == {
        "commit": commit,
        "tree": tree,
        "workers": 2,
        "steps": {
            "static": {"status": "passed", "tests": 0},
            "admission": {"status": "passed", "tests": 0},
            "fast": {"status": "passed", "tests": 12},
            "isolated": {"status": "passed", "tests": 3},
        },
    }
    assert old.exists()


def test_a_dirty_tree_is_refused_before_any_step_or_record(tmp_path, monkeypatch):
    _home(tmp_path, monkeypatch)
    state = check.RepoState("a" * 40, "b" * 40, False)
    monkeypatch.setattr(check, "read_repo_state", lambda: state)

    def fail_step(*_args):
        raise AssertionError("no step may run on a dirty tree")

    monkeypatch.setattr(check, "run_step", fail_step)
    assert check.main([]) != 0
    assert not check.record_path(state.commit).exists()


def test_head_changed_during_the_run_leaves_no_record_and_removes_the_old_one(tmp_path, monkeypatch):
    _home(tmp_path, monkeypatch)
    start = check.RepoState("a" * 40, "b" * 40, True)
    end = check.RepoState("c" * 40, "d" * 40, True)
    states = iter([start, end])
    monkeypatch.setattr(check, "read_repo_state", lambda: next(states))
    old = _seed_record(start.commit)
    _rate_step(monkeypatch, _passing_outcomes())
    assert check.main([]) != 0
    assert not old.exists()
    assert not check.record_path(end.commit).exists()


def test_an_interrupted_re_run_leaves_no_record_and_removes_the_old_one(tmp_path, monkeypatch):
    _home(tmp_path, monkeypatch)
    state = check.RepoState("a" * 40, "b" * 40, True)
    monkeypatch.setattr(check, "read_repo_state", lambda: state)
    old = _seed_record(state.commit)

    def interrupt(*_args):
        raise KeyboardInterrupt

    monkeypatch.setattr(check, "run_step", interrupt)
    with pytest.raises(KeyboardInterrupt):
        check.main([])
    assert not old.exists()
    assert not check.record_path(state.commit).exists()


@pytest.mark.parametrize("failing_step", check.STEPS)
def test_a_step_child_exit_one_fails_the_run_and_blocks_the_record(tmp_path, monkeypatch, capsys, failing_step):
    _toy_repo(tmp_path, monkeypatch)
    _home(tmp_path, monkeypatch)
    state = check.RepoState("a" * 40, "b" * 40, True)
    monkeypatch.setattr(check, "read_repo_state", lambda: state)
    ids = ["tests/test_a.py::test_one", "tests/test_b.py::test_two"]
    monkeypatch.setattr(check, "collect_node_ids", lambda args, env: list(ids))
    slices = _partition(ids)

    def run(argv, *, env=None, capture_output: bool = False):
        joined = " ".join(argv)
        if "list" in argv and "--json" in argv:
            return _completed(argv, 0, json.dumps({"envs": ["/opt/conda/envs/hhemt"]}))
        if argv[:3] == ["git", "rev-parse", "--verify"]:
            return _completed(argv, 0, "develop-sha\n")
        if "--is-ancestor" in argv:
            return _completed(argv, 1)
        if argv[:2] == ["git", "merge-base"]:
            return _completed(argv, 0, "merge-base-sha\n")
        if "--ci-shard-record" in argv:
            index = argv.index("--ci-shard-record") + 1
            shard = argv[argv.index("--ci-shard") + 1]
            k = int(shard.split("/", 1)[0])
            Path(argv[index]).write_text("".join(f"{node}\n" for node in slices[k]), encoding="utf-8")
            return _completed(argv, 1 if failing_step == "fast" else 0)
        if "pytest_admission.cli" in joined:
            return _completed(argv, 1 if failing_step == "admission" else 0)
        if check.LAUNCHER in joined:
            return _completed(argv, 1 if failing_step == "isolated" else 0)
        static_commands = (
            "ruff",
            "ty",
            "generate_ty_overrides.py",
            "check_ty_overrides_in_force.py",
            "check_ruleset_sync.py",
            "check_env_lock_consistency.py",
        )
        if failing_step == "static" and any(token in joined for token in static_commands):
            return _completed(argv, 1)
        return _completed(argv, 0)

    monkeypatch.setattr(check, "run_command", run)
    assert check.main([]) == 1
    out = capsys.readouterr().out
    assert f"[check] {failing_step}: failed" in out
    for name in check.STEPS:
        if name != failing_step:
            assert f"[check] {name}: passed" in out
    assert not check.record_path(state.commit).exists()


def test_every_step_runs_and_reports_even_after_failure(tmp_path, monkeypatch, capsys):
    _home(tmp_path, monkeypatch)
    state = check.RepoState("a" * 40, "b" * 40, True)
    monkeypatch.setattr(check, "read_repo_state", lambda: state)
    outcomes = _passing_outcomes()
    outcomes["static"] = check.StepResult("failed", 0)
    outcomes["fast"] = check.StepResult("failed", 12)
    calls = []
    _rate_step(monkeypatch, outcomes, calls)
    assert check.main([]) == 1
    assert [name for name, _workers in calls] == list(check.STEPS)
    out = capsys.readouterr().out
    for name in check.STEPS:
        assert f"[check] {name}:" in out
    assert not check.record_path(state.commit).exists()
