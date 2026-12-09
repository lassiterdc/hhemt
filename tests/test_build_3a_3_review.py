"""Independent C5 disk-attestation and actual-selection regressions; no solver runs."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "full_suite.py"
_SPEC = importlib.util.spec_from_file_location("full_suite_review", _SCRIPT)
fs = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = fs
_SPEC.loader.exec_module(fs)


def _build_artifacts(directory, executable, log):
    directory.mkdir(parents=True)
    binary = directory / executable
    binary.write_bytes(b"#!/bin/sh\nexit 0\n")
    binary.chmod(0o755)
    (directory / "compilation.log").write_text(log)


@pytest.mark.parametrize("state", ["interrupted", "gpu-only", "partial-cpu", "complete"])
def test_disk_allowance_requires_the_applicable_completed_builds(tmp_path, monkeypatch, state):
    """A basename alone must not waive the footprint of builds the coupled fixture still needs."""
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    software = fs.cache_paths.software_root(fs.cache_paths.tier_address_for(checkout))
    coupled_log = "[100%] Built target swmm5\n[100%] Built target triton.exe\nBuild finished\n"
    if state == "interrupted":
        _build_artifacts(software / "triton/build_tritonswmm_cpu", "triton.exe", "[25%] Built target swmm5\n")
    elif state == "gpu-only":
        _build_artifacts(software / "triton/build_tritonswmm_gpu", "triton.exe", coupled_log)
    else:
        _build_artifacts(software / "triton/build_tritonswmm_cpu", "triton.exe", coupled_log)
        if state == "complete":
            _build_artifacts(
                software / "triton/build_triton_cpu", "triton.exe", "[100%] Built target triton.exe\nBuild finished\n"
            )
            _build_artifacts(software / "swmm", "runswmm", "[100%] Built target runswmm\n")
            (software / "swmm/libswmm5.so").write_bytes(b"synthetic library")
    monkeypatch.setattr(fs, "machine_checkouts", lambda _: [checkout])
    counted = fs.counted_checkouts(checkout)
    check = fs.DiskCheck(free_bytes=fs.SHARED_FOOTPRINT, checkouts_counted=len(counted))
    assert check.passes is (state == "complete")


@pytest.mark.parametrize("selection", ["none", "inherited", "extra", "drift"])
def test_full_suite_cannot_claim_selection_of_filtered_out_nodes(tmp_path, monkeypatch, selection):
    """Run a real tiny pytest child, outside the project suite, through the command's own launch path."""
    toy_tests = tmp_path / "tests"
    toy_tests.mkdir()
    (toy_tests / "test_toy.py").write_text("def test_kept(): pass\ndef test_other(): pass\n")
    ids = ["tests/test_toy.py::test_kept", "tests/test_toy.py::test_other"]
    monkeypatch.setattr(fs, "REPO_ROOT", tmp_path)
    monkeypatch.setenv("PYTEST_DISABLE_PLUGIN_AUTOLOAD", "1")
    monkeypatch.delenv("PYTEST_ADDOPTS", raising=False)
    monkeypatch.delenv("PYTEST_PLUGINS", raising=False)
    if selection == "inherited":
        monkeypatch.setenv("PYTEST_ADDOPTS", "-k test_kept")
    elif selection == "drift":
        (toy_tests / "conftest.py").write_text(
            "def pytest_collection_modifyitems(config, items):\n"
            "    dropped = [item for item in items if item.name == 'test_other']\n"
            "    config.hook.pytest_deselected(items=dropped)\n"
            "    items[:] = [item for item in items if item not in dropped]\n"
        )
    record_path = tmp_path / "record.json"
    args = ["--free-bytes", "0", "--record", str(record_path)]
    if selection == "extra":
        args.extend(["--", "-k", "test_kept"])
    empty = frozenset()
    partition = fs.Partition(empty, empty, empty, empty, empty)
    try:
        status = fs.main(
            args,
            collect=lambda argv: [] if "compile_tier" in argv else ids,
            load=lambda *_: partition,
            checkouts=lambda _: [],
        )
    except SystemExit as exc:
        # F is a whole-suite command, so explicitly rejecting a selection override is valid.
        assert selection == "extra" and exc.code != 0
        assert not record_path.exists()
        return
    if status != 0 and selection == "extra" and not record_path.exists():
        return
    record = json.loads(record_path.read_text())
    if selection == "drift":
        assert status != 0
        assert record["summary"]["selected"] == 1
        assert record["selection"]["missing"] == [ids[1]]
        assert record["tests"][ids[1]]["session_selected"] is False
        assert record["tests"][ids[1]]["outcome"] == "not evaluated"
        assert record["tests"][ids[0]]["outcome"] == "passed"
        return
    assert status == 0
    # Accepting the command must preserve the whole-suite selection; no silently filtered subset.
    assert record["summary"]["selected"] == 2
    assert record["summary"]["evaluated"]["passed"] == 2
    assert all(record["tests"][node]["outcome"] == "passed" for node in ids)
