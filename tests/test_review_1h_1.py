"""Reviewer probes for the release gate: the record shape it reads, and malformed evidence it refuses to crash on."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.contract("release-gate-admission")

_ROOT = Path(__file__).resolve().parents[1]


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, _ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


gate = _load("release_gate_probe", "scripts/release_gate.py")
SHA = "c" * 40
TREE = "d" * 40


def _check_record() -> dict:
    return {
        "commit": SHA,
        "tree": TREE,
        "workers": 4,
        "steps": {
            "static": {"status": "passed", "tests": 0},
            "admission": {"status": "passed", "tests": 0},
            "fast": {"status": "passed", "tests": 1},
            "isolated": {"status": "passed", "tests": 1},
        },
    }


def _summary(skips: list[str]) -> dict:
    return {
        "source_sha": SHA,
        "scope": "union",
        "verdict": "GREEN",
        "counts": {
            "collected": 10,
            "covered": 10 - len(skips),
            "failed": 0,
            "unevaluated": 0,
            "absent": 0,
            "incidental_skips": len(skips),
        },
        "declared_not_attempted": [],
        "incidental_skips": skips,
    }


def _gpu_record() -> dict:
    # The shape tests/_result_record.py writes: the subject block, the outcomes map and the harness findings.
    return {
        "schema": 1,
        "verdict": "PASS",
        "exit_status": 0,
        "invocation": {"args": ["tests/test_native_gpu_link_rivanna.py"], "dir": "/tmp/job", "rootdir": "/tmp/job"},
        "environment": {"python": "3.12", "platform": "linux", "hostname": "node"},
        "subject": {"requested": SHA, "requested_sha": SHA, "head_sha": SHA, "dirty": False, "matches": True},
        "exclusion_set": {"universe_count": 2, "selected": list(gate.GPU_TESTS), "excluded": []},
        "outcomes": {node: "passed" for node in gate.GPU_TESTS},
        "harness_findings": [],
    }


def _evaluate(*, check_record=None, summary=None, gpu=None, allowed=None) -> gate.Report:
    return gate.evaluate(
        SHA,
        TREE,
        check_record=check_record if check_record is not None else _check_record(),
        union_summary=summary if summary is not None else _summary(sorted(gate.load_allowed_skips())),
        gpu_record=gpu if gpu is not None else _gpu_record(),
        **({"allowed_skips": allowed} if allowed is not None else {}),
    )


def test_the_real_result_record_shape_the_plugin_writes_is_admitted():
    report = _evaluate()
    assert report.admitted, report.refusals


@pytest.mark.parametrize(
    "breakage",
    [
        lambda root: _write(root, "release-evidence", "summary.json", {**_summary([]), "counts": ["x"]}),
        lambda root: _write(root, "release-evidence", "summary.json", {**_summary([]), "incidental_skips": "none"}),
        lambda root: _write(root, "check", f"{SHA}.json", {**_check_record(), "steps": []}),
        lambda root: _write(root, "release-evidence", "gpu_record.json", {**_gpu_record(), "outcomes": []}),
        lambda root: _write(root, "release-evidence", "gpu_record.json", {**_gpu_record(), "subject": None}),
    ],
)
def test_malformed_evidence_types_are_unreadable_exit_2_not_a_refusal(tmp_path, capsys, breakage):
    check = tmp_path / "check" / f"{SHA}.json"
    evidence = tmp_path / "release-evidence" / SHA
    check.parent.mkdir(parents=True)
    evidence.mkdir(parents=True)
    check.write_text(json.dumps(_check_record()), encoding="utf-8")
    (evidence / "summary.json").write_text(json.dumps(_summary([])), encoding="utf-8")
    (evidence / "gpu_record.json").write_text(json.dumps(_gpu_record()), encoding="utf-8")
    breakage(tmp_path)
    argv = ["--candidate", "HEAD", "--state-root", str(tmp_path)]
    try:
        code = gate.main(argv, resolve=lambda ref: SHA, tree_of=lambda commit: TREE)
    except (AttributeError, TypeError, ValueError) as exc:
        pytest.fail(f"uncaught {type(exc).__name__}: the process would exit 1, read as a refusal")
    assert code == gate.EXIT_UNREADABLE
    assert "could not read its evidence" in capsys.readouterr().err


def _write(root: Path, sub: str, name: str, body: dict) -> None:
    target = root / sub if sub == "check" else root / sub / SHA
    (target / name).write_text(json.dumps(body), encoding="utf-8")


def test_a_skip_listed_for_a_live_deposit_test_refuses_even_when_the_summary_does_not_skip_it():
    allowed = {**gate.load_allowed_skips(), "tests/test_hydroshare_roundtrip_light_e2e.py::test_other": "excused"}
    report = _evaluate(allowed=allowed, summary=_summary(sorted(gate.load_allowed_skips())))
    assert not report.admitted
    assert any("live-deposit test" in refusal for refusal in report.refusals)


def test_the_unpacked_local_evidence_and_the_packed_file_agree(tmp_path, capsys):
    check = tmp_path / "check" / f"{SHA}.json"
    evidence = tmp_path / "release-evidence" / SHA
    check.parent.mkdir(parents=True)
    evidence.mkdir(parents=True)
    check.write_text(json.dumps(_check_record()), encoding="utf-8")
    (evidence / "summary.json").write_text(json.dumps(_summary(sorted(gate.load_allowed_skips()))), encoding="utf-8")
    (evidence / "gpu_record.json").write_text(json.dumps(_gpu_record()), encoding="utf-8")
    packed = tmp_path / "packed.json"
    assert (
        gate.main(
            ["--candidate", "HEAD", "--pack", str(packed), "--state-root", str(tmp_path)],
            resolve=lambda ref: SHA,
            tree_of=lambda commit: TREE,
        )
        == 0
    )
    capsys.readouterr()
    assert (
        gate.main(
            ["--candidate", "HEAD", "--evidence", str(packed)], resolve=lambda ref: SHA, tree_of=lambda commit: TREE
        )
        == gate.EXIT_ADMITTED
    )
    assert "ADMITTED" in capsys.readouterr().out
