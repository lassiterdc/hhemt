"""Reviewer tests for the model-scoped attempt lock (change 1130-1859).

The coder's tests drive `_acquire_scenario_attempt` and `_release_scenario_attempt` with an
explicit model type. These tests cover what they leave open:
- the two models of one event hold their locks at the same time, and a resubmitted job of one
  model cancels only its own model's previous holder (the measured Norfolk incident).
"""

from __future__ import annotations

import json

from hhemt.run_simulation_runner import _acquire_scenario_attempt, _attempt_lock_path, _release_scenario_attempt


class _Clock:
    def __init__(self):
        self.now = 0.0

    def clock(self):
        return self.now

    def sleep(self, s):
        self.now += s


class _Slurm:
    """Live jobs stay RUNNING until `scancel`led, then read CANCELLED. Records every call."""

    def __init__(self, live):
        self.live = set(live)
        self.cancelled: list[str] = []

    def __call__(self, cmd):
        if cmd[0] == "scancel":
            self.cancelled.append(cmd[1])
            self.live.discard(cmd[1])
            return 0, ""
        jobid = cmd[cmd.index("-j") + 1]
        if cmd[0] == "squeue":
            return 0, ("RUNNING\n" if jobid in self.live else "")
        return 0, ("" if jobid in self.live else "CANCELLED\n")


def _acquire(sim, jobid, model, slurm):
    ft = _Clock()
    return _acquire_scenario_attempt(
        sim,
        jobid,
        "node7",
        model_type=model,
        scenario_label=f"year.0/{model} (event_iloc=0)",
        run_cmd=slurm,
        sleep=ft.sleep,
        clock=ft.clock,
        wait_s=30.0,
        poll_s=5.0,
    )


def _holder(sim, model):
    return json.loads(_attempt_lock_path(sim, model).read_text())["slurm_jobid"]


def test_resubmitted_job_of_one_model_cancels_only_its_own_previous_holder(tmp_path):
    """Norfolk smoke run: coupled and TRITON-only jobs of one event were live together; a new
    coupled attempt must scancel the old coupled job and leave the TRITON-only job alone."""
    sim = tmp_path / "sim"
    slurm = _Slurm(live=set())
    assert _acquire(sim, "100", "triton", slurm) is None
    assert _acquire(sim, "101", "tritonswmm", slurm) is None
    slurm.live = {"100", "101"}

    assert _acquire(sim, "201", "tritonswmm", slurm) is None  # resubmission of the coupled job
    assert slurm.cancelled == ["101"]
    assert "100" in slurm.live
    assert _holder(sim, "tritonswmm") == "201"
    assert _holder(sim, "triton") == "100"
    slurm.live.add("201")  # the new coupled job is running

    assert _acquire(sim, "200", "triton", slurm) is None  # resubmission of the TRITON-only job
    assert slurm.cancelled == ["101", "100"]
    assert "201" in slurm.live
    assert _holder(sim, "triton") == "200"
    assert _holder(sim, "tritonswmm") == "201"


def test_refusal_in_one_model_leaves_the_other_models_lock_and_lets_it_acquire(tmp_path):
    sim = tmp_path / "sim"
    sim.mkdir()
    _attempt_lock_path(sim, "triton").write_text(json.dumps({"slurm_jobid": "100", "node": "n1"}))

    def stuck(cmd):  # holder 100 never leaves RUNNING, even after scancel
        if cmd[0] == "scancel":
            return 0, ""
        return (0, "RUNNING\n") if cmd[0] == "squeue" else (0, "")

    assert _acquire(sim, "200", "triton", stuck) is not None
    assert _acquire(sim, "300", "tritonswmm", stuck) is None
    assert _holder(sim, "triton") == "100"
    assert _holder(sim, "tritonswmm") == "300"


def test_release_of_one_model_does_not_remove_another_models_record_of_the_same_job(tmp_path):
    sim = tmp_path / "sim"
    sim.mkdir()
    for model in ("triton", "tritonswmm"):
        _attempt_lock_path(sim, model).write_text(json.dumps({"slurm_jobid": "200", "node": "n1"}))
    _release_scenario_attempt(sim, "200", "triton")
    assert not _attempt_lock_path(sim, "triton").exists()
    assert _attempt_lock_path(sim, "tritonswmm").exists()


def test_refusal_message_names_the_model_specific_record(tmp_path):
    sim = tmp_path / "sim"
    sim.mkdir()
    _attempt_lock_path(sim, "triton").write_text(json.dumps({"slurm_jobid": "100", "node": "n1"}))

    def stuck(cmd):
        return (0, "RUNNING\n") if cmd[0] == "squeue" else (0, "")

    message = _acquire(sim, "200", "triton", stuck)
    assert message is not None and str(_attempt_lock_path(sim, "triton")) in message
