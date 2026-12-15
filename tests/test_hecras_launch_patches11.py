"""Eleventh set of Rivanna launch patches of the Norfolk HEC-RAS ensemble, upstreamed: the pipe base-area ratio rule
(the pond S1 is lowered so HEC-RAS's pipe solver stays stable) and the kill of a stalled ``Ras.exe`` once the compiled
geometry HDF has been idle.

Every check runs on stand-ins; no Wine, image or solver runs.
"""

from __future__ import annotations

import importlib.machinery
import importlib.util
import os
import subprocess
import sys
import time
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from hhemt.adapters import _hecras_pipe as hp

SRC = Path(__file__).resolve().parents[1] / "src" / "hhemt" / "adapters"

# --- pipe base-area ratio rule -------------------------------------------------------------------------------------


def _network(areas: dict[str, float], pairs: list[tuple[str, str]], outfalls: tuple[str, ...] = ()) -> hp.PipeNetwork:
    nodes = tuple(
        hp.PipeNode(n, "S", "outfall" if n in outfalls else "junction", "Junction", "None", 1, 1, 0.0, a, 0.0, 0.0)
        for n, a in areas.items()
    )
    conduits = tuple(
        hp.PipeConduit(
            f"c{i}", "S", us, ds, "Normal", 5.6, 5.6, "Ellipse", 1.0, 1.5, 0.013, 0, 0, 0, 0, 0, 0, 0, 0, False
        )
        for i, (us, ds) in enumerate(pairs)
    )
    return hp.PipeNetwork(nodes=nodes, conduits=conduits)


def _areas(network: hp.PipeNetwork) -> dict[str, float]:
    return {n.name: n.base_area_m2 for n in network.nodes}


def test_norfolk_pond_and_manhole_pair_gives_a_pond_of_about_300_m2_and_leaves_the_manhole():
    network = hp._cap_base_area_ratio(_network({"S1": 10143.68, "F143594": 3.344509}, [("S1", "F143594")]))
    assert network.node("S1").base_area_m2 == pytest.approx(300.0, rel=0.01)
    assert network.node("F143594").base_area_m2 == 3.344509


def test_the_larger_node_is_lowered_whichever_end_of_the_conduit_it_is_on():
    forward = hp._cap_base_area_ratio(_network({"big": 5000.0, "small": 2.0}, [("big", "small")]))
    backward = hp._cap_base_area_ratio(_network({"big": 5000.0, "small": 2.0}, [("small", "big")]))
    for network in (forward, backward):
        assert _areas(network) == {"big": 2.0 * hp.PIPE_BASE_AREA_RATIO_TARGET, "small": 2.0}


def test_a_pair_at_the_limit_is_left_as_translated():
    network = _network({"a": 2.0 * hp.PIPE_BASE_AREA_RATIO_LIMIT, "b": 2.0}, [("a", "b")])
    assert hp._cap_base_area_ratio(network) is network


def test_a_conduit_at_an_outfall_is_never_capped():
    network = _network({"S": 1.0e6, "O": 1.0}, [("S", "O")], outfalls=("O",))
    assert hp._cap_base_area_ratio(network) is network


def test_the_rule_reaches_a_fixed_point_through_a_chain_of_nodes():
    """Lowering ``b`` (ratio 10000 to ``c``) leaves ``a`` over the limit to ``b``, so the pass must repeat."""
    chain = _network({"a": 1.0e6, "b": 1.0e4, "c": 1.0}, [("a", "b"), ("b", "c")])
    once = hp._cap_base_area_ratio(chain)
    areas = _areas(once)
    assert areas["c"] == 1.0
    for us, ds in (("a", "b"), ("b", "c")):
        assert max(areas[us], areas[ds]) <= min(areas[us], areas[ds]) * hp.PIPE_BASE_AREA_RATIO_LIMIT
    assert hp._cap_base_area_ratio(once) is once  # a second pass changes nothing


# --- the stalled Ras.exe is killed once the geometry HDF has been idle ---------------------------------------------


@pytest.fixture
def prepare(monkeypatch):
    stub = ModuleType("ras_commander")
    stub.ras = SimpleNamespace(ras_exe_path="Ras.exe")
    monkeypatch.setitem(sys.modules, "ras_commander", stub)
    loader = importlib.machinery.SourceFileLoader("hecras_prepare_under_test11", str(SRC / "hecras_prepare.py.in"))
    module = importlib.util.module_from_spec(importlib.util.spec_from_loader(loader.name, loader))
    loader.exec_module(module)
    return module


class _Clock:
    """A fake clock: ``time.sleep`` advances ``time.time``, and ``on_sleep`` may touch the world each tick."""

    def __init__(self, monkeypatch, on_sleep=None):
        self.now = 1000.0
        self.on_sleep = on_sleep
        monkeypatch.setattr(time, "time", lambda: self.now)
        monkeypatch.setattr(time, "sleep", self._sleep)

    def _sleep(self, seconds):
        self.now += seconds
        if self.on_sleep:
            self.on_sleep(self.now)


class _FakeProc:
    """A process that runs until killed, or until ``exits_at`` on the fake clock when that is given."""

    def __init__(self, clock, exits_at=None, returncode=0):
        self.clock, self.exits_at, self.code = clock, exits_at, returncode
        self.killed = False
        self.returncode = None

    def poll(self):
        if self.killed:
            self.returncode = -9
        elif self.exits_at is not None and self.clock.now >= self.exits_at:
            self.returncode = self.code
        return self.returncode

    def kill(self):
        self.killed = True


def _launch(monkeypatch, proc):
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: proc)


def test_a_stalled_ras_is_killed_after_the_geometry_hdf_has_been_idle_and_reported_as_finished(
    prepare, monkeypatch, tmp_path
):
    hdf = tmp_path / "proj.g01.hdf"
    clock = _Clock(monkeypatch, on_sleep=lambda now: None if hdf.exists() else hdf.write_bytes(b"geometry"))
    proc = _FakeProc(clock)
    _launch(monkeypatch, proc)
    started = clock.now
    done = prepare._run_until_geometry_idle("cmd", hdf, {}, {"ras_timeout_s": 100000}, 150, None)
    assert proc.killed and done.returncode == 0
    assert clock.now - started > 150  # not before the file had been idle for the whole window


def test_a_geometry_hdf_still_growing_is_not_killed_and_the_exit_code_is_kept(prepare, monkeypatch, tmp_path):
    hdf = tmp_path / "proj.g01.hdf"
    clock = _Clock(monkeypatch, on_sleep=lambda now: hdf.write_bytes(b"x" * int(now)))
    proc = _FakeProc(clock, exits_at=1000.0 + 600, returncode=3)
    _launch(monkeypatch, proc)
    done = prepare._run_until_geometry_idle("cmd", hdf, {}, {"ras_timeout_s": 100000}, 150, None)
    assert not proc.killed and done.returncode == 3


def test_a_geometry_hdf_that_is_not_new_does_not_count_and_the_run_times_out(prepare, monkeypatch, tmp_path):
    hdf = tmp_path / "proj.g01.hdf"
    hdf.write_bytes(b"stale")
    clock = _Clock(monkeypatch)
    proc = _FakeProc(clock)
    _launch(monkeypatch, proc)
    before = {hdf.name: hdf.stat().st_mtime_ns}  # HEC-RAS has not rewritten it
    with pytest.raises(subprocess.TimeoutExpired):
        prepare._run_until_geometry_idle("cmd", hdf, before, {"ras_timeout_s": 400}, 150, None)
    assert proc.killed
    assert os.path.exists(hdf)
