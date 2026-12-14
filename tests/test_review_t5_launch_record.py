"""Reviewer's checks of chunk T5: the build receipt, the launch record and ``swmm_diagnostic_exchange_hold``.

No compile, no solver. A real git checkout in ``tmp_path`` stands in for the solver clone; the run is a stub.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.test_coupling_diagnostics_config import _real_defaults, _render, _result, _stand_in


def _git(clone: Path, *args: str) -> str:
    done = subprocess.run(
        ["git", "-C", str(clone), "-c", "user.email=a@b.c", "-c", "user.name=t", *args],
        capture_output=True,
        text=True,
        check=True,
    )
    return done.stdout.strip()


@pytest.fixture
def clone(tmp_path) -> Path:
    path = tmp_path / "triton_clone"
    path.mkdir()
    _git(path, "init", "-q")
    (path / "f").write_text("1")
    _git(path, "add", "f")
    _git(path, "commit", "-q", "-m", "one")
    _git(path, "tag", "pin-one")
    return path


def _exe(build: Path, content: bytes = b"binary-bytes") -> Path:
    build.mkdir(parents=True, exist_ok=True)
    exe = build / "triton.exe"
    exe.write_bytes(content)
    return exe


def _run(tmp_path, clone, exe, *, pin="pin-one"):
    logs = tmp_path / "scen" / "logs"
    adapter = SimpleNamespace(host_executable=lambda run: exe)
    cfg_system = SimpleNamespace(TRITONSWMM_branch_key=pin, TRITONSWMM_software_directory=clone)
    cfg_analysis = SimpleNamespace(
        execution_environment="native",
        require_launch_provenance=True,
        hpc_ensemble_partition=None,
    )
    run = SimpleNamespace(
        _analysis=SimpleNamespace(
            cfg_analysis=cfg_analysis,
            _system=SimpleNamespace(cfg_system=cfg_system),
            cfg_hpc_system=None,
        ),
        _scenario=SimpleNamespace(scen_paths=SimpleNamespace(logs_dir=logs)),
    )
    return run, adapter, logs / "launch_record.json"


def _attest(monkeypatch, run, adapter):
    from hhemt import run_simulation

    monkeypatch.setattr(run_simulation.registry, "get", lambda key: adapter)
    run_simulation.attest_launch(run, "tritonswmm", 0)


def _receipt(build: Path, *, commit: str, sha: str | None = None) -> None:
    exe_sha = sha or hashlib.sha256((build / "triton.exe").read_bytes()).hexdigest()
    (build / "build_receipt.json").write_text(
        json.dumps({"commit": commit, "executable": "triton.exe", "executable_sha256": exe_sha})
    )


def test_a_matching_receipt_passes_and_the_record_holds_the_real_path_and_sha(tmp_path, clone, monkeypatch) -> None:
    """Property: receipt sha == executable sha and receipt commit == pinned commit -> no refusal; the record carries
    the resolved real path (through a symlinked build dir) and the sha256.

    Class: NEW CAPABILITY. Wrong implementation: recording the symlink path, or refusing a consistent build.
    """
    real = tmp_path / "real_build"
    _exe(real)
    link = tmp_path / "scen_build"
    link.symlink_to(real)
    commit = _git(clone, "rev-parse", "HEAD")
    _receipt(real, commit=commit)
    run, adapter, record_path = _run(tmp_path, clone, link / "triton.exe")
    _attest(monkeypatch, run, adapter)
    record = json.loads(record_path.read_text())
    assert record["refused"] is False and record["refusals"] == []
    assert record["executable_path"] == str((real / "triton.exe").resolve())
    assert record["executable_sha256"] == hashlib.sha256(b"binary-bytes").hexdigest()
    assert record["pinned_commit"] == commit


@pytest.mark.parametrize("fault", ["absent", "sha", "commit"])
def test_each_mismatch_refuses_before_the_spawn_and_writes_the_refusal(tmp_path, clone, monkeypatch, fault) -> None:
    """Property: an absent receipt, a differing executable sha and a differing commit each raise
    ConfigurationError and leave a record with ``refused`` True naming one reason.

    Class: NEW CAPABILITY. Wrong implementation: comparing only one of the two bindings, or refusing without
    writing the record. Both-states anchor: the matching case above passes with the same fixture.
    """
    from hhemt.exceptions import ConfigurationError

    build = tmp_path / "build"
    exe = _exe(build)
    commit = _git(clone, "rev-parse", "HEAD")
    if fault == "sha":
        _receipt(build, commit=commit, sha="0" * 64)
    elif fault == "commit":
        _receipt(build, commit="1" * 40)
    run, adapter, record_path = _run(tmp_path, clone, exe)
    with pytest.raises(ConfigurationError):
        _attest(monkeypatch, run, adapter)
    record = json.loads(record_path.read_text())
    assert record["refused"] is True and len(record["refusals"]) == 1


def test_the_gate_runs_after_reuse_and_only_when_asked_and_a_refusal_prevents_the_spawn(tmp_path, monkeypatch) -> None:
    """Property: ``run_launch_stages`` calls the gate for the coupled model only when the field is True, never when
    no stage is prepared (a completed run), and a refusal stops the chain before the spawn.

    Class: NEW CAPABILITY. Wrong implementation: gating at the default, attesting a reused run, or spawning
    after the refusal.
    """
    from hhemt import run_simulation
    from hhemt.adapters import base

    calls: list[str] = []
    logfile = tmp_path / "model.log"

    class Run:
        launch_stage_index = 0
        launch_stage_names = ("only",)

        def __init__(self, flag, prepared):
            self._analysis = SimpleNamespace(cfg_analysis=SimpleNamespace(require_launch_provenance=flag))
            self._prepared = prepared

        def prepare_simulation_command(self, **kw):
            return self._prepared

    adapter = SimpleNamespace(judge_completion=lambda run, i: base.CompletionVerdict.COMPLETE)
    monkeypatch.setattr(run_simulation.registry, "get", lambda key: adapter)
    monkeypatch.setattr(run_simulation, "attest_launch", lambda run, mt, i: calls.append("attest"))

    class Proc:
        def wait(self):
            return 0

    def spawn(cmd, env, lf):
        calls.append("spawn")
        return Proc()

    def wait(proc, lf, i):
        return proc.wait(), False

    prepared = (["x"], {}, logfile, 0)
    assert run_simulation.run_launch_stages(Run(True, None), "tritonswmm", wait=wait, spawn=spawn) is None
    assert calls == []
    run_simulation.run_launch_stages(Run(False, prepared), "tritonswmm", wait=wait, spawn=spawn)
    assert calls == ["spawn"]
    calls.clear()
    run_simulation.run_launch_stages(Run(True, prepared), "tritonswmm", wait=wait, spawn=spawn)
    assert calls == ["attest", "spawn"]
    calls.clear()

    def refuse(run, mt, i):
        raise RuntimeError("refused")

    monkeypatch.setattr(run_simulation, "attest_launch", refuse)
    with pytest.raises(RuntimeError):
        run_simulation.run_launch_stages(Run(True, prepared), "tritonswmm", wait=wait, spawn=spawn)
    assert calls == []


def test_the_compile_step_writes_the_receipt_from_the_bytes_it_built(tmp_path, clone) -> None:
    """Property: ``_write_build_receipt`` records HEAD and the sha256 of the executable beside it; writes nothing
    when the executable or the git checkout is absent.

    Class: NEW CAPABILITY. Wrong implementation: recording the pin string, or a receipt for a build that produced
    no executable.
    """
    from hhemt.system import TRITONSWMM_system

    system = TRITONSWMM_system.__new__(TRITONSWMM_system)
    system.cfg_system = SimpleNamespace(TRITONSWMM_software_directory=clone)
    build = tmp_path / "b"
    build.mkdir()
    system._write_build_receipt(build)
    assert not (build / "build_receipt.json").exists()
    _exe(build)
    system._write_build_receipt(build)
    receipt = json.loads((build / "build_receipt.json").read_text())
    assert receipt["commit"] == _git(clone, "rev-parse", "HEAD")
    assert receipt["executable_sha256"] == hashlib.sha256(b"binary-bytes").hexdigest()
    system.cfg_system = SimpleNamespace(TRITONSWMM_software_directory=tmp_path / "nogit")
    (build / "build_receipt.json").unlink()
    system._write_build_receipt(build)
    assert not (build / "build_receipt.json").exists()


def test_exchange_hold_cfg_line_defaults_to_no_line_and_true_appends_exactly_one() -> None:
    """Property: default emits a cfg identical to a cfg from an analysis lacking the field; True appends
    ``swmm_diag_exchange_hold=1`` to the coupled cfg and nothing to the TRITON-only cfg.

    Class: REGRESSION GUARD + NEW CAPABILITY.
    """
    base = {k: v for k, v in _real_defaults().items() if k != "swmm_diagnostic_exchange_hold"}
    without = _render(True, _stand_in(**base))
    assert _render(True, _stand_in(**base, swmm_diagnostic_exchange_hold=False)) == without
    on = _render(True, _stand_in(**base, swmm_diagnostic_exchange_hold=True))
    assert on.count("swmm_diag_exchange_hold=1") == 1
    assert "exchange_hold" not in without
    assert _render(False, _stand_in(**base, swmm_diagnostic_exchange_hold=True)) == _render(
        False, _stand_in(**base, swmm_diagnostic_exchange_hold=False)
    )


@pytest.mark.parametrize(
    ("over", "system_pin", "listed", "refused"),
    [
        ({"swmm_diagnostic_exchange_hold": True, "swmm_coupling_interval": 2}, "p", True, True),
        ({"swmm_diagnostic_exchange_hold": True, "swmm_coupling_lag": 1}, "p", True, True),
        ({"swmm_diagnostic_exchange_hold": True}, "p", True, False),
        ({"swmm_diagnostic_exchange_hold": True}, "p", False, True),
        ({"require_launch_provenance": True}, None, True, True),
        ({"require_launch_provenance": True}, "p", True, False),
        ({"require_launch_provenance": True}, "p", False, True),
    ],
)
def test_preflight_refusals(over, system_pin, listed, refused) -> None:
    """Property: the preflight refuses exactly the combinations the field descriptions name.

    Class: NEW CAPABILITY. Both-states anchor: each refused row has an accepted sibling.
    """
    from hhemt import validation

    cfg_analysis = SimpleNamespace(**{**_real_defaults(), "adapter_keys": ["tritonswmm"] if listed else [], **over})
    cfg_system = SimpleNamespace(TRITONSWMM_branch_key=system_pin)
    result = _result()
    validation._validate_coupling_diagnostics(cfg_system, cfg_analysis, result)
    assert bool(result.errors) is refused
