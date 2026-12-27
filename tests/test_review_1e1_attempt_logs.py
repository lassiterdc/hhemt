"""Reviewer probes for the per-attempt model log: a launch that never returns, and a log removed by hand."""

from __future__ import annotations

import pytest

from hhemt.run_simulation import run_launch_stages
from tests.test_model_log_attempts import (
    PIPE_KEY,
    _attempt,
    _attempt_log,
    _nothing,
    pipe_run,  # noqa: F401 -- fixture
)

pytestmark = pytest.mark.contract("model-log-family")


def test_a_solve_stage_whose_runner_died_is_kept_apart_from_the_retry(pipe_run):  # noqa: F811
    run, logfile, prepared, _ = pipe_run
    _attempt(run, PIPE_KEY, {0: ("prepare\n", prepared)}, stop_after_stage=0)

    def killed(proc, path, index):
        raise KeyboardInterrupt

    def spawn(cmd, env, log_handle):
        log_handle.write("solve cut short\n")

    with pytest.raises(KeyboardInterrupt):
        run_launch_stages(run, PIPE_KEY, wait=killed, spawn=spawn, verbose=False)

    _attempt(run, PIPE_KEY, {1: ("solve again\n", _nothing)})

    assert logfile.read_text() == "solve again\n"
    assert _attempt_log(logfile, 1).read_text() == "prepare\nsolve cut short\n"


def test_a_removed_model_log_neither_overwrites_nor_splits_later_attempts(pipe_run):  # noqa: F811
    """A model log removed by hand leaves its ``.attempt{N}`` and ``.stages`` siblings behind."""
    run, logfile, prepared, _ = pipe_run
    _attempt(run, PIPE_KEY, {0: ("old prepare\n", prepared), 1: ("old solve\n", _nothing)})
    _attempt(run, PIPE_KEY, {1: ("old retry\n", _nothing)})
    logfile.unlink()

    _attempt(run, PIPE_KEY, {1: ("new solve\n", _nothing)})
    assert logfile.read_text() == "new solve\n"
    assert _attempt_log(logfile, 1).read_text() == "old prepare\nold solve\n"
    assert not _attempt_log(logfile, 2).exists()

    _attempt(run, PIPE_KEY, {1: ("new retry\n", _nothing)})
    assert logfile.read_text() == "new retry\n"
    assert _attempt_log(logfile, 1).read_text() == "old prepare\nold solve\n"
    assert _attempt_log(logfile, 2).read_text() == "new solve\n"
