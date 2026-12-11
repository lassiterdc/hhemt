"""Reviewer probes for chunk 1h.1 (release gate). Each test asserts the behavior the criterion implies."""

from __future__ import annotations

import http.client
import importlib.util
import io
import json
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, _ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


gate = _load("release_gate_probe", "scripts/release_gate.py")
preflight = _load("credential_preflight_probe", "scripts/ci/credential_preflight.py")
SHA = "c" * 40


def _runs():
    return [
        {"name": n, "head_sha": SHA, "status": "completed", "conclusion": "success"}
        for n in ("shard 1 of 1", "isolated nodes (x)", "admission", "compile-synth-render-gate")
    ]


def _summary(scope, **extra):
    return {
        "scope": scope,
        "source_sha": SHA,
        "verdict": "GREEN",
        "counts": {"collected": 3, "covered": 3, "failed": 0, "unevaluated": 0, "absent": 0},
        **extra,
    }


def test_real_credentialed_result_shape_is_admitted():
    real = preflight.build_result(
        commit=SHA, ref="r", run_id="1", preflight="success", tests="success",
        counts={"tests": 3, "failures": 0, "errors": 0, "skipped": 0},
    )  # fmt: skip
    r = gate.evaluate(
        SHA,
        check_run_list=_runs(),
        credentialed_result=real,
        selection_summary=_summary("selection", select_files=sorted(gate.cluster_list_files())),
        union_summary=_summary("union"),
    )
    assert r.admitted, r.refusals


def test_selection_summary_over_a_tiny_file_list_is_not_the_cluster_list():
    # DR-14 reads "the cluster list's summary.selection.json"; a one-file selection must not stand for it.
    sel = _summary("selection", select_files=["tests/test_one.py"], select_files_sha256="0" * 64)
    real = {"commit": SHA, "verdict": "passed", "counts": {"tests": 1}}
    r = gate.evaluate(
        SHA,
        check_run_list=_runs(),
        credentialed_result=real,
        selection_summary=sel,
        union_summary=_summary("union"),
    )
    assert not r.admitted


class _Resp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


@pytest.mark.parametrize(
    "exc",
    [TimeoutError("read timed out"), http.client.RemoteDisconnected("eof"), ConnectionResetError("reset")],
)
def test_transport_failures_are_unreadable_evidence_not_a_traceback(monkeypatch, exc):
    def boom(*a, **k):
        raise exc

    monkeypatch.setattr(gate.urllib.request, "urlopen", boom)
    with pytest.raises(gate.UnreadableEvidence):
        gate.fetch_check_runs("o/r", SHA, "t")


def test_fetch_follows_pagination(monkeypatch):
    pages = {
        1: {"total_count": 3, "check_runs": [{"name": "a"}, {"name": "b"}]},
        2: {"total_count": 3, "check_runs": [{"name": "c"}]},
    }

    def fake(request, timeout):
        page = int(request.full_url.rsplit("page=", 1)[1])
        return _Resp(json.dumps(pages[page]).encode())

    monkeypatch.setattr(gate.urllib.request, "urlopen", fake)
    assert [r["name"] for r in gate.fetch_check_runs("o/r", SHA, "t")] == ["a", "b", "c"]


@pytest.mark.parametrize("bad", [{"counts": ["x"]}, {"counts": {"covered": "many"}}])
def test_malformed_suite_summary_is_unreadable_exit_2(tmp_path, bad):
    files = {}
    for name, body in (
        ("c.json", {"commit": SHA, "verdict": "passed", "counts": {"tests": 1}}),
        ("s.json", {**_summary("selection"), **bad}),
        ("u.json", _summary("union")),
    ):
        (tmp_path / name).write_text(json.dumps(body))
        files[name] = str(tmp_path / name)
    argv = [
        "--repo", "o/r",
        "--credentialed-result", files["c.json"],
        "--selection-summary", files["s.json"],
        "--union-summary", files["u.json"],
    ]  # fmt: skip
    try:
        code = gate.main(argv, fetch=lambda *a: _runs(), resolve=lambda r: SHA, environ={"GITHUB_TOKEN": "t"})
    except (AttributeError, TypeError, ValueError) as exc:
        pytest.fail(f"uncaught {type(exc).__name__}: the process would exit 1, read as a refusal")
    assert code == gate.EXIT_UNREADABLE


def test_a_summary_the_aggregator_can_write_for_the_cluster_list_is_admitted():
    # The aggregator writes select_files as sorted unique test-FILE paths (suite/_runner.py:_read_select_files),
    # never node ids; a selection over exactly the cluster list's files must not be refused for its shape.
    files = sorted({node.split("::", 1)[0] for node in gate.cluster_list_ids()})
    sel = _summary("selection", select_files=files, select_files_sha256="0" * 64)
    real = {"commit": SHA, "verdict": "passed", "counts": {"tests": 1}}
    r = gate.evaluate(
        SHA,
        check_run_list=_runs(),
        credentialed_result=real,
        selection_summary=sel,
        union_summary=_summary("union"),
    )
    assert r.admitted, r.refusals


def test_a_selection_summary_that_names_no_list_is_not_the_cluster_list():
    real = {"commit": SHA, "verdict": "passed", "counts": {"tests": 1}}
    r = gate.evaluate(
        SHA,
        check_run_list=_runs(),
        credentialed_result=real,
        selection_summary=_summary("selection"),
        union_summary=_summary("union"),
    )
    assert not r.admitted
