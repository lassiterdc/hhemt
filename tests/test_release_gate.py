"""The release gate refuses a missing, skipped, failed or other-commit input and admits a complete set at one commit."""

from __future__ import annotations

import copy
import importlib.util
import json
import sys
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "release_gate.py"
_spec = importlib.util.spec_from_file_location("release_gate_under_test", _SCRIPT)
gate = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = gate
_spec.loader.exec_module(gate)

SHA = "a" * 40
OTHER = "b" * 40


def _run(name: str, *, sha: str = SHA, status: str = "completed", conclusion: str = "success") -> dict:
    return {"name": name, "head_sha": sha, "status": status, "conclusion": conclusion}


def _runs() -> list[dict]:
    return [
        _run("shard 1 of 2"),
        _run("shard 2 of 2"),
        _run("isolated nodes (ubuntu-latest, 3.12)"),
        _run("admission"),
        _run("compile-synth-render-gate"),
    ]


def _credentialed() -> dict:
    return {"commit": SHA, "verdict": "passed", "counts": {"tests": 4, "failures": 0, "errors": 0, "skipped": 0}}


N = 10


def _summary(scope: str) -> dict:
    files = {"select_files": sorted(gate.cluster_list_files())} if scope == "selection" else {}
    return {
        **files,
        "scope": scope,
        "source_sha": SHA,
        "verdict": "GREEN",
        "counts": {"collected": N, "covered": N, "failed": 0, "unevaluated": 0, "absent": 0},
    }


def _evaluate(**overrides) -> gate.Report:
    inputs = {
        "check_run_list": _runs(),
        "credentialed_result": _credentialed(),
        "selection_summary": _summary("selection"),
        "union_summary": _summary("union"),
    }
    inputs.update(overrides)
    return gate.evaluate(SHA, **inputs)


def test_complete_set_at_one_commit_is_admitted_and_counts_are_printed():
    report = _evaluate()
    assert report.admitted, report.refusals
    text = report.render()
    assert "D_check_runs=4" in text and "H_check_runs=1" in text
    assert f"union_covered={N}" in text and f"cluster_list_covered={N}" in text
    assert text.endswith("ADMITTED")


def _without(name: str) -> list[dict]:
    return [r for r in _runs() if not r["name"].startswith(name)]


@pytest.mark.parametrize(
    ("runs", "fragment"),
    [
        (_without("admission"), "no check run named 'admission'"),
        (_without("compile-synth"), "no check run named 'compile-synth-render-gate'"),
        (_without("shard "), "no check run named 'shard'"),
        ([*_without("admission"), _run("admission", conclusion="skipped")], "concluded 'skipped'"),
        ([*_without("admission"), _run("admission", conclusion="failure")], "concluded 'failure'"),
        ([*_without("admission"), _run("admission", conclusion="cancelled")], "concluded 'cancelled'"),
        ([*_without("admission"), _run("admission", status="in_progress", conclusion=None)], "in_progress"),
        ([*_without("admission"), _run("admission", sha=OTHER)], "not the candidate"),
    ],
)
def test_a_missing_skipped_failed_or_other_commit_check_run_refuses(runs, fragment):
    report = _evaluate(check_run_list=runs)
    assert not report.admitted
    assert any(fragment in refusal for refusal in report.refusals), report.refusals


def test_one_failed_shard_among_passing_shards_refuses():
    runs = _runs()
    runs[1] = _run("shard 2 of 2", conclusion="failure")
    report = _evaluate(check_run_list=runs)
    assert not report.admitted
    assert report.counts["D_check_runs"] == 4 and report.counts["D_check_runs_success"] == 3


@pytest.mark.parametrize(
    "mutation",
    [
        {"commit": OTHER},
        {"verdict": "failed"},
        {"counts": {"tests": 0}},
    ],
)
def test_a_credentialed_result_for_another_commit_or_not_passed_refuses(mutation):
    result = {**_credentialed(), **mutation}
    assert not _evaluate(credentialed_result=result).admitted


@pytest.mark.parametrize("which", ["selection_summary", "union_summary"])
@pytest.mark.parametrize(
    "mutation",
    [
        {"source_sha": OTHER},
        {"verdict": "NOT-GREEN"},
        {"scope": "array"},
        {"counts": {"collected": 10, "covered": 9, "failed": 1, "unevaluated": 0, "absent": 0}},
        {"counts": {"collected": 10, "covered": 9, "failed": 0, "unevaluated": 1, "absent": 0}},
        {"counts": {"collected": 10, "covered": 9, "failed": 0, "unevaluated": 0, "absent": 1}},
        {"counts": {"collected": 0, "covered": 0, "failed": 0, "unevaluated": 0, "absent": 0}},
    ],
)
def test_a_suite_summary_of_another_commit_scope_or_with_unclean_counts_refuses(which, mutation):
    base = _summary("selection" if which == "selection_summary" else "union")
    assert not _evaluate(**{which: {**base, **mutation}}).admitted


def test_selection_summary_is_not_accepted_as_the_union_summary():
    assert not _evaluate(union_summary=_summary("selection")).admitted


def _write_inputs(tmp_path: Path, *, selection: dict | None = None) -> list[str]:
    paths = {
        "cred.json": _credentialed(),
        "sel.json": selection if selection is not None else _summary("selection"),
        "union.json": _summary("union"),
    }
    for name, body in paths.items():
        (tmp_path / name).write_text(json.dumps(body), encoding="utf-8")
    return [
        "--repo", "o/r",
        "--candidate", "HEAD",
        "--credentialed-result", str(tmp_path / "cred.json"),
        "--selection-summary", str(tmp_path / "sel.json"),
        "--union-summary", str(tmp_path / "union.json"),
    ]  # fmt: skip


def _main(argv, runs=None, env=None):
    seen = {}

    def fetch(repo, sha, token):
        seen.update(repo=repo, sha=sha, token=token)
        return copy.deepcopy(_runs() if runs is None else runs)

    code = gate.main(argv, fetch=fetch, resolve=lambda ref: SHA, environ={"GITHUB_TOKEN": "t"} if env is None else env)
    return code, seen


def test_main_exit_codes_and_the_api_read_is_for_the_resolved_commit(tmp_path, capsys):
    code, seen = _main(_write_inputs(tmp_path))
    assert code == gate.EXIT_ADMITTED
    assert seen == {"repo": "o/r", "sha": SHA, "token": "t"}
    assert "ADMITTED" in capsys.readouterr().out

    bad = {**_summary("selection"), "verdict": "NOT-GREEN"}
    code, _ = _main(_write_inputs(tmp_path, selection=bad))
    assert code == gate.EXIT_REFUSED


def test_unreadable_evidence_is_exit_2_and_not_a_refusal_of_the_candidate(tmp_path, capsys):
    argv = _write_inputs(tmp_path)
    (tmp_path / "union.json").write_text("{not json", encoding="utf-8")
    assert _main(argv)[0] == gate.EXIT_UNREADABLE
    (tmp_path / "union.json").unlink()
    assert _main(argv)[0] == gate.EXIT_UNREADABLE
    assert _main(_write_inputs(tmp_path), env={})[0] == gate.EXIT_UNREADABLE
    assert "could not read its evidence" in capsys.readouterr().err


def _selected(files) -> dict:
    return {**_summary("selection"), "select_files": sorted(files)}


def test_selection_summary_must_name_the_cluster_list_files_and_only_them_plus_the_tail():
    required = gate.cluster_list_files()
    tail = gate.tail_files()
    assert required and tail
    assert _evaluate(selection_summary=_selected(required)).admitted
    assert _evaluate(selection_summary=_selected(required | tail)).admitted
    assert not _evaluate(selection_summary=_selected(["tests/test_one.py"])).admitted
    assert not _evaluate(selection_summary=_selected(required - {sorted(required)[0]})).admitted
    assert not _evaluate(selection_summary=_selected(required | {"tests/test_other.py"})).admitted
    no_list = {k: v for k, v in _summary("selection").items() if k != "select_files"}
    assert not _evaluate(selection_summary=no_list).admitted
