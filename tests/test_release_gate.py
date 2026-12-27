"""The release gate refuses a missing, skipped or other-commit input and admits a complete set at one commit."""

from __future__ import annotations

import copy
import importlib.util
import json
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.contract("release-gate-admission")

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "release_gate.py"
_spec = importlib.util.spec_from_file_location("release_gate_under_test", _SCRIPT)
gate = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = gate
_spec.loader.exec_module(gate)

SHA = "a" * 40
TREE = "c" * 40
OTHER = "b" * 40
N = 50


def _step(status: str = "passed", tests: int = 0) -> dict:
    return {"status": status, "tests": tests}


def _check_record() -> dict:
    return {
        "commit": SHA,
        "tree": TREE,
        "workers": 4,
        "steps": {
            "static": _step(),
            "admission": _step(),
            "fast": _step(tests=18000),
            "isolated": _step(tests=13),
        },
    }


def _allowed() -> dict[str, str]:
    return dict(gate.load_allowed_skips())


def _summary() -> dict:
    skips = sorted(_allowed())
    return {
        "source_sha": SHA,
        "scope": "union",
        "verdict": "GREEN",
        "counts": {
            "collected": N,
            "covered": N - len(skips),
            "failed": 0,
            "unevaluated": 0,
            "absent": 0,
            "incidental_skips": len(skips),
        },
        "declared_not_attempted": [],
        "incidental_skips": skips,
    }


def _gpu() -> dict:
    return {
        "verdict": "PASS",
        "subject": {"requested": SHA, "requested_sha": SHA, "head_sha": SHA, "dirty": False, "matches": True},
        "outcomes": {node: "passed" for node in gate.GPU_TESTS},
        "harness_findings": [],
    }


def _evaluate(**overrides) -> gate.Report:
    inputs = {
        "check_record": _check_record(),
        "union_summary": _summary(),
        "gpu_record": _gpu(),
    }
    inputs.update(overrides)
    return gate.evaluate(SHA, TREE, **inputs)


def _refuses(report: gate.Report, fragment: str) -> None:
    assert not report.admitted
    assert any(fragment in refusal for refusal in report.refusals), report.refusals


def test_complete_set_at_one_commit_is_admitted_and_counts_are_printed():
    report = _evaluate()
    assert report.admitted, report.refusals
    text = report.render()
    assert "check_steps=4" in text and "check_fast_tests=18000" in text
    assert f"union_covered={N - len(_allowed())}" in text and "gpu_tests_passed=2" in text
    assert text.endswith("ADMITTED")


def _with_step(record: dict, name: str, key: str, value: object) -> dict:
    record["steps"][name][key] = value
    return record


def _without_step(record: dict, name: str) -> dict:
    del record["steps"][name]
    return record


@pytest.mark.parametrize(
    ("mutate", "fragment"),
    [
        (lambda r: {**r, "commit": OTHER}, "commit bbbbbbbb"),
        (lambda r: {**r, "tree": OTHER}, "tree bbbbbbbb"),
        (lambda r: _without_step(r, "isolated"), "missing step(s) isolated"),
        (lambda r: {**r, "steps": {**r["steps"], "extra": _step()}}, "unexpected step(s) extra"),
        (lambda r: _with_step(r, "admission", "status", "skipped"), "step 'admission' is 'skipped'"),
        (lambda r: _with_step(r, "static", "status", "failure"), "step 'static' is 'failure'"),
        (lambda r: _with_step(r, "fast", "tests", 0), "step 'fast' counts no tests"),
        (lambda r: _with_step(r, "isolated", "tests", 0), "step 'isolated' counts no tests"),
    ],
)
def test_a_missing_skipped_failed_or_other_commit_check_record_refuses(mutate, fragment):
    _refuses(_evaluate(check_record=mutate(copy.deepcopy(_check_record()))), fragment)


def _with_count(summary: dict, key: str, value: int) -> dict:
    summary["counts"][key] = value
    return summary


def _with_extra_skip(summary: dict, node: str) -> dict:
    summary["incidental_skips"].append(node)
    summary["counts"]["incidental_skips"] += 1
    summary["counts"]["covered"] -= 1
    return summary


def _with_duplicate_skip(summary: dict) -> dict:
    summary["incidental_skips"].append(summary["incidental_skips"][0])
    summary["counts"]["incidental_skips"] += 1
    summary["counts"]["covered"] -= 1
    return summary


def _with_no_tests(summary: dict) -> dict:
    summary["incidental_skips"] = []
    summary["counts"] = {**summary["counts"], "collected": 0, "covered": 0, "incidental_skips": 0}
    return summary


def _with_only_skips(summary: dict) -> dict:
    summary["counts"] = {**summary["counts"], "collected": len(summary["incidental_skips"]), "covered": 0}
    return summary


@pytest.mark.parametrize(
    ("mutate", "fragment"),
    [
        (lambda s: {**s, "source_sha": OTHER}, "source_sha bbbbbbbb"),
        (lambda s: {**s, "scope": "selection"}, "scope 'selection'"),
        (lambda s: {**s, "verdict": "NOT-GREEN"}, "verdict 'NOT-GREEN'"),
        (lambda s: _with_count(s, "failed", 1), "1 test(s) failed"),
        (lambda s: _with_count(s, "unevaluated", 2), "2 test(s) unevaluated"),
        (lambda s: _with_count(s, "absent", 1), "1 test(s) absent"),
        (lambda s: _with_count(s, "covered", N - len(_allowed()) - 1), "is not collected"),
        (lambda s: _with_no_tests(s), "no test is covered"),
        (lambda s: _with_only_skips(s), "no test is covered"),
        (lambda s: _with_duplicate_skip(s), "duplicate incidental skip id(s)"),
        (lambda s: {**s, "declared_not_attempted": ["tests/test_x.py::test_a"]}, "declared but not attempted"),
        (lambda s: {k: v for k, v in s.items() if k != "declared_not_attempted"}, "no declared_not_attempted list"),
        (lambda s: {k: v for k, v in s.items() if k != "incidental_skips"}, "no incidental_skips list"),
        (lambda s: _with_count(s, "incidental_skips", 99), "but the list holds"),
        (lambda s: _with_extra_skip(s, "tests/test_other.py::test_x"), "is not listed in release_allowed_skips.toml"),
    ],
)
def test_a_missing_skipped_failed_or_other_commit_union_summary_refuses(mutate, fragment):
    _refuses(_evaluate(union_summary=mutate(copy.deepcopy(_summary()))), fragment)


@pytest.mark.parametrize("live_file", gate.LIVE_DEPOSIT_TEST_FILES)
def test_a_live_deposit_test_may_never_be_listed_in_the_allowed_skips(live_file):
    allowed = {**_allowed(), f"{live_file}::test_a_live_deposit": "excused"}
    _refuses(_evaluate(allowed_skips=allowed), "live-deposit test")


def test_a_solver_test_other_than_the_two_gpu_tests_may_not_be_listed_in_the_allowed_skips():
    other = sorted(gate.solver_node_ids() - set(gate.GPU_TESTS))[0]
    allowed = {**_allowed(), other: "excused"}
    _refuses(_evaluate(allowed_skips=allowed), "is not one of the two GPU tests")


def test_an_allowed_skip_with_no_reason_refuses():
    node = sorted(_allowed())[0]
    _refuses(_evaluate(allowed_skips={**_allowed(), node: "   "}), "has no reason")
    _refuses(_evaluate(allowed_skips={**_allowed(), node: 7}), "has no reason")


def test_a_gpu_record_that_is_not_pass_at_the_candidate_with_both_tests_is_refused():
    bad_outcomes = {node: "passed" for node in gate.GPU_TESTS}
    bad_outcomes[gate.GPU_TESTS[0]] = "skipped"
    missing = {gate.GPU_TESTS[1]: "passed"}
    other = "f" * 40
    mutations = [
        (lambda g: {**g, "verdict": "FAIL"}, "verdict 'FAIL'"),
        (lambda g: {**g, "verdict": "VOID"}, "verdict 'VOID'"),
        (lambda g: {**g, "subject": {**g["subject"], "head_sha": OTHER}}, "not the candidate"),
        (lambda g: {**g, "subject": {**g["subject"], "matches": False}}, "matches is False"),
        (lambda g: {**g, "subject": {**g["subject"], "requested_sha": OTHER}}, "requested subject is"),
        (lambda g: {**g, "outcomes": bad_outcomes}, f"{gate.GPU_TESTS[0]} is 'skipped', not 'passed'"),
        (lambda g: {**g, "outcomes": missing}, f"{gate.GPU_TESTS[0]} is None, not 'passed'"),
        (lambda g: {**g, "harness_findings": ["subject resolution failed"]}, "harness finding(s)"),
        (lambda g: {**g, "subject": {"head_sha": SHA, "matches": True, "requested_sha": other}}, "requested subject"),
    ]
    for mutate, fragment in mutations:
        _refuses(_evaluate(gpu_record=mutate(copy.deepcopy(_gpu()))), fragment)


def _write_state(root: Path, *, summary: dict | None = None) -> None:
    check = root / "check" / f"{SHA}.json"
    evidence = root / "release-evidence" / SHA
    check.parent.mkdir(parents=True, exist_ok=True)
    evidence.mkdir(parents=True, exist_ok=True)
    check.write_text(json.dumps(_check_record()), encoding="utf-8")
    (evidence / "summary.json").write_text(json.dumps(summary or _summary()), encoding="utf-8")
    (evidence / "gpu_record.json").write_text(json.dumps(_gpu()), encoding="utf-8")


def _main(argv: list[str], *, sha: str = SHA):
    return gate.main(argv, resolve=lambda ref: sha, tree_of=lambda commit: TREE)


def test_main_reads_local_evidence_and_returns_the_three_exit_codes(tmp_path, capsys):
    _write_state(tmp_path)
    argv = ["--candidate", "HEAD", "--state-root", str(tmp_path)]
    assert _main(argv) == gate.EXIT_ADMITTED
    assert "ADMITTED" in capsys.readouterr().out

    bad = {**_summary(), "verdict": "NOT-GREEN"}
    _write_state(tmp_path, summary=bad)
    assert _main(argv) == gate.EXIT_REFUSED
    assert "REFUSED" in capsys.readouterr().out

    (tmp_path / "release-evidence" / SHA / "summary.json").unlink()
    assert _main(argv) == gate.EXIT_UNREADABLE
    assert "could not read its evidence" in capsys.readouterr().err


def test_pack_writes_a_small_evidence_file_that_the_evidence_flag_evaluates(tmp_path, capsys):
    _write_state(tmp_path)
    big = {**_summary(), "chunks": [{"chunk_id": i, "state": "PASS"} for i in range(1000)]}
    _write_state(tmp_path, summary=big)
    packed = tmp_path / "packed.json"
    assert _main(["--candidate", "refs/heads/x", "--pack", str(packed), "--state-root", str(tmp_path)]) == 0
    capsys.readouterr()
    data = json.loads(packed.read_text(encoding="utf-8"))
    assert set(data) == {"schema", "check_record", "union_summary", "gpu_record"}
    assert "chunks" not in data["union_summary"]
    assert data["union_summary"]["counts"]["covered"] == N - len(_allowed())

    assert _main(["--candidate", "HEAD", "--evidence", str(packed)]) == gate.EXIT_ADMITTED
    assert "ADMITTED" in capsys.readouterr().out


def test_packed_evidence_for_another_commit_or_with_a_bad_schema_is_refused_or_unreadable(tmp_path, capsys):
    _write_state(tmp_path)
    packed = tmp_path / "packed.json"
    assert _main(["--candidate", "HEAD", "--pack", str(packed), "--state-root", str(tmp_path)]) == 0
    capsys.readouterr()

    assert _main(["--candidate", "HEAD", "--evidence", str(packed)], sha=OTHER) == gate.EXIT_REFUSED
    assert "not the candidate" in capsys.readouterr().out

    data = json.loads(packed.read_text(encoding="utf-8"))
    packed.write_text(json.dumps({**data, "schema": 2}), encoding="utf-8")
    assert _main(["--candidate", "HEAD", "--evidence", str(packed)]) == gate.EXIT_UNREADABLE
    packed.write_text(json.dumps({k: v for k, v in data.items() if k != "gpu_record"}), encoding="utf-8")
    assert _main(["--candidate", "HEAD", "--evidence", str(packed)]) == gate.EXIT_UNREADABLE
    assert "could not read its evidence" in capsys.readouterr().err


def test_pack_with_a_missing_state_file_is_exit_2_and_writes_nothing(tmp_path, capsys):
    packed = tmp_path / "packed.json"
    code = _main(["--candidate", "HEAD", "--pack", str(packed), "--state-root", str(tmp_path)])
    assert code == gate.EXIT_UNREADABLE
    assert not packed.exists()
    assert "could not read its evidence" in capsys.readouterr().err


@pytest.mark.parametrize(
    "corrupt",
    [
        lambda root: (root / "release-evidence" / SHA / "summary.json").write_text("{not json", encoding="utf-8"),
        lambda root: (root / "check" / f"{SHA}.json").unlink(),
        lambda root: (root / "release-evidence" / SHA / "summary.json").write_text(
            json.dumps({**_summary(), "counts": ["x"]}), encoding="utf-8"
        ),
        lambda root: (root / "release-evidence" / SHA / "summary.json").write_text(
            json.dumps({**_summary(), "incidental_skips": "none"}), encoding="utf-8"
        ),
        lambda root: (root / "check" / f"{SHA}.json").write_text(
            json.dumps({**_check_record(), "steps": []}), encoding="utf-8"
        ),
        lambda root: (root / "release-evidence" / SHA / "gpu_record.json").write_text(
            json.dumps({**_gpu(), "outcomes": []}), encoding="utf-8"
        ),
        lambda root: (root / "release-evidence" / SHA / "gpu_record.json").write_text(
            json.dumps({**_gpu(), "subject": "absent"}), encoding="utf-8"
        ),
    ],
)
def test_malformed_evidence_is_exit_2_and_not_a_refusal_of_the_candidate(tmp_path, capsys, corrupt):
    _write_state(tmp_path)
    corrupt(tmp_path)
    assert _main(["--candidate", "HEAD", "--state-root", str(tmp_path)]) == gate.EXIT_UNREADABLE
    assert "could not read its evidence" in capsys.readouterr().err
