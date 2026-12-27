"""Reviewer's checks: the instability signal is per attempt, and which launch is attested.

No solver is compiled or started. The runner checks drive the ``storm`` fixture of
``tests/test_runner_unstable_not_retried.py`` with their own fake solve output.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from hhemt import run_simulation
from hhemt import run_simulation_runner as runner
from hhemt.adapters import base, registry
from tests.test_runner_unstable_not_retried import BUDGET, UNSTABLE_LINE, _Proc, storm  # noqa: F401

contract = pytest.mark.contract("unstable-solve-not-retried")


def _solver_prints(monkeypatch, *lines: str) -> None:
    """Replace the fake solve stage: each launch prints the next of ``lines`` and publishes nothing."""
    pending = list(lines)

    def popen(cmd, *, stdout, **kwargs):
        if "RasUnsteady" in " ".join(cmd):
            stdout.write(f"{pending.pop(0)}\n")
        return _Proc()

    monkeypatch.setattr(runner.subprocess, "Popen", popen)


@contract
def test_an_earlier_attempt_s_instability_line_does_not_spend_a_later_attempt_s_budget(storm, monkeypatch):  # noqa: F811
    """Wrong implementation: reading the flag from a model log that still holds the earlier attempt."""
    attempt, _, model_log = storm
    _solver_prints(monkeypatch, UNSTABLE_LINE, "the node lost its filesystem")

    assert attempt("unstable", budget=0) == 1
    assert attempt("other") == 1

    assert model_log().consecutive_terminal_failures.get() == 2


@contract
def test_a_forced_rerun_that_goes_unstable_again_spends_the_budget_again(storm, monkeypatch):  # noqa: F811
    """Wrong implementation: a force marker that keeps the counter at its reset value or stays set."""
    attempt, _, model_log = storm
    _solver_prints(monkeypatch, UNSTABLE_LINE, UNSTABLE_LINE)

    assert attempt("unstable") == 1
    model_log().force_rerun_pending.set(True)
    assert attempt("unstable") == 1

    assert model_log().consecutive_terminal_failures.get() == BUDGET
    assert model_log().force_rerun_pending.get() is False
    # A third launch would pop from the empty list and be counted as an exception.
    assert attempt("unstable") == 1
    assert model_log().consecutive_terminal_failures.get() == BUDGET


@contract
@pytest.mark.parametrize("key", registry.keys())
def test_only_the_hec_ras_family_marks_an_instability_as_one_a_retry_would_repeat(key, tmp_path):
    model_logfile = tmp_path / "model.log"
    model_logfile.write_text(f"{UNSTABLE_LINE}\n")
    run = SimpleNamespace(
        _scenario=SimpleNamespace(scen_paths=SimpleNamespace(sim_folder=tmp_path / "sim")),
        _analysis_level_model_logfile=lambda model_type: model_logfile,
    )

    reason = base.incomplete_reason_of(registry.get(key), run, 1)

    assert (reason is not None and reason.retry_repeats) is key.startswith("hecras")


@pytest.mark.contract("launch-provenance-coupled-only")
@pytest.mark.parametrize("key", registry.keys())
def test_required_launch_provenance_attests_the_coupled_tritonswmm_launch_and_no_other(key, tmp_path, monkeypatch):
    """Over every registered key, required launch provenance attests tritonswmm and no other."""
    attested: list[str] = []
    monkeypatch.setattr(
        registry,
        "get",
        lambda k: SimpleNamespace(judge_completion=lambda run, i: base.CompletionVerdict.COMPLETE),
    )
    monkeypatch.setattr(run_simulation, "attest_launch", lambda run, model_type, index: attested.append(model_type))
    run = SimpleNamespace(
        launch_stage_index=0,
        launch_stage_names=("only",),
        _analysis=SimpleNamespace(cfg_analysis=SimpleNamespace(require_launch_provenance=True)),
        prepare_simulation_command=lambda **kwargs: (["x"], {}, tmp_path / "model.log", 0),
    )

    run_simulation.run_launch_stages(
        run, key, wait=lambda proc, logfile, i: (0, False), spawn=lambda cmd, env, lf: _Proc(), verbose=False
    )

    assert attested == (["tritonswmm"] if key == "tritonswmm" else [])
