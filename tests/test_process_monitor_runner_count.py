"""The runner monitor counts each Python runner once, and only the runners that are its own process's descendants."""

import os
import subprocess
import sys
import time
import uuid

import psutil

from tests.utils.process_monitor import RunnerConcurrencyMonitor

_TOKEN = "run_simulation_runner"
_MARK = f"standin-{uuid.uuid4().hex}"
_SLEEPER = f'"{sys.executable}" -c "import time; time.sleep(30)" {_TOKEN} {_MARK}'


def _own_runner_interpreters() -> list[int]:
    """PIDs of this process's descendant Python interpreters whose arguments name the token."""
    found = []
    for proc in psutil.Process(os.getpid()).children(recursive=True):
        try:
            argv = proc.cmdline() or []
        except psutil.NoSuchProcess:
            continue
        if RunnerConcurrencyMonitor._is_python_interpreter(argv) and _MARK in " ".join(argv[1:]):
            found.append(proc.pid)
    return found


def _wait_for(predicate, what: str) -> None:
    deadline = time.monotonic() + 15
    while not predicate() and time.monotonic() < deadline:
        time.sleep(0.05)
    assert predicate(), what


def _kill_tree(shell: subprocess.Popen) -> None:
    try:
        children = psutil.Process(shell.pid).children(recursive=True)
    except psutil.NoSuchProcess:
        children = []
    for child in children:
        try:
            child.kill()
        except psutil.NoSuchProcess:
            pass
    shell.kill()
    shell.wait()


def test_a_runner_launched_through_a_shell_counts_once():
    # bash stays the parent because a command follows the runner, so two descendants carry the token.
    shell = subprocess.Popen(["bash", "-c", f"{_SLEEPER}; true"])
    try:
        _wait_for(_own_runner_interpreters, "the runner stand-in never started")
        wrappers = [p for p in psutil.Process(os.getpid()).children(recursive=True) if _TOKEN in " ".join(p.cmdline())]
        assert len(wrappers) == 2, "the shell wrapper and the interpreter should both name the token"

        counts = RunnerConcurrencyMonitor()._count_runners()

        assert counts[_TOKEN] == 1
        assert counts["total"] == 1
    finally:
        _kill_tree(shell)


def _detached_runner_interpreters() -> list[psutil.Process]:
    """This user's runner stand-ins on the host that are not descendants of this process."""
    own = set(_own_runner_interpreters())
    found = []
    for proc in psutil.process_iter(["cmdline", "uids"]):
        uids, argv = proc.info["uids"], proc.info["cmdline"] or []
        if uids is None or uids.real != os.getuid() or proc.pid in own:
            continue
        if RunnerConcurrencyMonitor._is_python_interpreter(argv) and _MARK in " ".join(argv[1:]):
            found.append(proc)
    return found


def test_a_runner_that_is_not_a_descendant_of_the_monitoring_process_is_not_counted():
    # The background job leaves its shell, so init or a subreaper adopts it: it is the same user's runner on the same
    # node but not this process's own, which is what a concurrent job of the user looks like.
    subprocess.Popen(["bash", "-c", f"{_SLEEPER} & disown; true"]).wait()
    try:
        _wait_for(_detached_runner_interpreters, "the detached runner stand-in never started")
        assert not _own_runner_interpreters()

        counts = RunnerConcurrencyMonitor()._count_runners()

        assert counts.get(_TOKEN, 0) == 0
    finally:
        for proc in _detached_runner_interpreters():
            try:
                proc.kill()
            except psutil.NoSuchProcess:
                pass
