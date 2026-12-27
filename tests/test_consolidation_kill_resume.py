"""Kill and resume safety of the series consolidation, proven by fault injection at every write boundary (DR-7).

No solver, no Snakemake and no compile: every case runs on the committed multi-sim golden (three events, the three
model arms), the way ``tests/test_write_through_consolidation.py`` does. A case raises ``_Killed`` once, at one named
boundary of one production method, in a store written by the path under test; a fresh run of the same path then
resumes from what the kill left on disk, and ``compare_stores`` (the equality gate of the consolidation) finds the final
store equal to the store of an uninterrupted two-pass run of the same golden. The reference store is built once for the
module and only read.

Two paths are injected, each with clearing of the scenarios' own series stores off and on: the two-pass
``consolidate_timeseries`` (after the ``event_iloc`` extension, after each variable's first span write, after the
read-back and before the pending record, between the pending record and the delete, between the delete and the done
record), and the write-through path (a raise after the allocation, after an event job's region write, after its
read-back, after its done record and before the pending record, and between pending, delete and done). The last
group injects into an allocation that extends a group (DR-15, G21 Q1): after each array's metadata write, after the
labels are lengthened over and before they are written, and after they are written; the retry of each ends with a
complete record and every planned label equal to the plan.
"""

from __future__ import annotations

import inspect
import os
from pathlib import Path

import pandas as pd
import pytest
import xarray as xr

from hhemt.processing_analysis import TRITONSWMM_analysis_post_processing as P
from hhemt.store_equality import compare_stores
from tests.test_write_through_consolidation import _GROUP, _finalize, _ready, _second_ready, _store, _truncate_to_events

pytestmark = pytest.mark.contract("consolidation-kill-resume")


class _Killed(RuntimeError):
    """The fault a case injects: stands for a process killed at that boundary."""


def _kill(monkeypatch, name: str, *, when: str, nth: int = 1, only=None, serial: bool = False) -> dict:
    """Make the ``nth`` call of ``P.name`` that ``only`` accepts raise ``_Killed``, once, ``when`` is before or
    after it.

    ``"after"`` runs the real method and then raises, so the write the method makes is on disk when the kill lands.
    Every later call, and every call ``only`` rejects, goes through to the real method, so the retry needs no undoing.
    ``serial`` makes the gridded writer decode and write its variables one after the other (one worker), so the nth span
    write is the same write on every run. Returns ``{"seen", "fired", "restore"}``: ``seen`` counts the calls ``only``
    accepted, ``fired`` says the raise happened (a case asserts it, so it is never vacuous), and ``restore()`` puts the
    real method back.
    """
    descriptor = inspect.getattr_static(P, name)
    original = getattr(P, name)
    state: dict = {"seen": 0, "fired": False}

    def wrapper(*args, **kwargs):
        if not state["fired"] and (only is None or only(*args, **kwargs)):
            state["seen"] += 1
            if state["seen"] == nth:
                state["fired"] = True
                if when == "before":
                    raise _Killed(f"killed before {name}")
                original(*args, **kwargs)
                raise _Killed(f"killed after {name}")
        return original(*args, **kwargs)

    monkeypatch.setattr(P, name, staticmethod(wrapper) if isinstance(descriptor, staticmethod) else wrapper)
    if serial:
        monkeypatch.setattr(os, "sched_getaffinity", lambda pid: {0})
    state["restore"] = lambda: monkeypatch.setattr(P, name, descriptor)
    return state


@pytest.fixture(scope="module")
def reference_store(tmp_path_factory) -> Path:
    """The store of an uninterrupted two-pass run of the multi-sim golden, built once and only read."""
    import dataclasses

    import hhemt.analysis as analysis_module

    with pytest.MonkeyPatch.context() as mp:
        real = analysis_module.running_identity
        mp.setattr(analysis_module, "running_identity", lambda: dataclasses.replace(real(), dirty=False))
        analysis = _second_ready(tmp_path_factory.mktemp("kill_resume_reference"))
        analysis.process.consolidate_timeseries()
    return _store(analysis)


def _event_lists(analysis, store: Path) -> dict[str, list[int]]:
    """The ``event_iloc`` values of every series group the store holds."""
    held = {}
    for group in analysis.process._TIMESERIES_MODE_TO_TREE_PATH.values():
        state = analysis.process._timeseries_group_state(Path(store), group)
        if state is not None:
            held[group] = [int(i) for i in state[1]]
    return held


def _assert_equals_the_reference(analysis, reference_store: Path) -> None:
    """The store equals the uninterrupted run's, and every group of it holds every event the reference's does."""
    assert compare_stores(reference_store, _store(analysis)) == []
    reference_events = _event_lists(analysis, reference_store)
    assert reference_events, "the reference store holds series groups"
    assert _event_lists(analysis, _store(analysis)) == reference_events


def _span_write(ds, store, group, region, write_through) -> bool:
    return "elapsed_s" in region


def _span_write_through(ds, store, group, region, write_through) -> bool:
    return "elapsed_s" in region and bool(write_through)


def _any_region_write_through(ds, store, group, region, write_through) -> bool:
    return bool(write_through)


def _appends(self, scen, ts_mode, group, event_iloc, start, step, axis, action, *rest, **kwargs) -> bool:
    return action == "append"


def _write_through_event_write(*args, **kwargs) -> bool:
    return args[10] is True


def _extension_is_an_append(self, store, group, action, padded) -> bool:
    return action == "append"


# One entry per write boundary of the two-pass path: (method, when, nth, only, serial, needs clearing on).
_TWO_PASS = {
    "after_the_event_iloc_extension": ("_extend_gridded_group", "after", 1, _extension_is_an_append, False, False),
    **{
        f"after_variable_{k}_first_span_write": ("_write_event_region", "after", k, _span_write, True, False)
        for k in (1, 2, 3, 4)
    },
    "after_the_read_back_before_the_pending_record": ("_write_gridded_event", "after", 1, _appends, False, False),
    "before_the_pending_record": ("_clear_scenario_timeseries", "before", 2, None, False, True),
    "between_pending_and_delete": ("_delete_cleared_stores", "before", 2, None, False, True),
    "between_delete_and_done": ("_delete_cleared_stores", "after", 2, None, False, True),
}


@pytest.mark.parametrize("clear", [False, True], ids=["clearing_off", "clearing_on"])
@pytest.mark.parametrize("boundary", list(_TWO_PASS))
def test_a_two_pass_consolidation_killed_at_a_write_boundary_resumes_to_the_uninterrupted_store(
    golden_extractor, monkeypatch, reference_store, boundary, clear
):
    """Property: after a raise at any write boundary of consolidate_timeseries, a fresh consolidate_timeseries ends
    with a store compare_stores finds equal to an uninterrupted run's; with clearing on, no event's slice is missing
    from any group.

    Class: REGRESSION AGAINST KILL (DR-7, AC-K-3). Plausible wrong implementations: an event the resume takes for
    verified because its group already holds its index (a blank slot left by the extension), a clearing that deletes
    the source before the slice was read back, and a pending clearing that is finished from a half-deleted source.
    Both-states anchor: the uninterrupted two-pass store of the same golden. Reachability: the real
    consolidate_timeseries twice;
    the injected raise fires (asserted). Killed by: any of the three.
    """
    method, when, nth, only, serial, needs_clearing = _TWO_PASS[boundary]
    if needs_clearing and not clear:
        pytest.skip("the boundary is inside the clearing, which is off")
    a = _ready(golden_extractor, clear=clear)
    state = _kill(monkeypatch, method, when=when, nth=nth, only=only, serial=serial)
    with pytest.raises(_Killed):
        a.process.consolidate_timeseries()
    assert state["fired"]
    a.process.consolidate_timeseries()
    _assert_equals_the_reference(a, reference_store)


def _run_write_through(a) -> None:
    """The jobs of the write-through path in a shuffled order, then the serial step's series part."""
    a.process.allocate_timeseries_store(0)
    for event_iloc in (2, 0, 1):
        a.process.write_event_series(event_iloc)
    _finalize(a)


# One entry per write boundary of the write-through path: (method, when, nth, only, serial, needs clearing on).
_WRITE_THROUGH = {
    "after_the_allocation": ("_apply_allocation", "after", 1, None, False, False),
    "after_an_event_jobs_first_region_write": (
        "_write_event_region",
        "after",
        1,
        _any_region_write_through,
        False,
        False,
    ),
    **{
        f"after_variable_{k}_first_span_write": (
            "_write_event_region",
            "after",
            k,
            _span_write_through,
            True,
            False,
        )
        for k in (1, 2, 3, 4)
    },
    "after_the_read_back_before_the_done_record": (
        "_write_gridded_event",
        "after",
        1,
        _write_through_event_write,
        False,
        False,
    ),
    "after_the_done_record_before_the_pending_record": ("_finish_event_clearing", "before", 2, None, False, True),
    "between_pending_and_delete": ("_delete_cleared_stores", "before", 2, None, False, True),
    "between_delete_and_done": ("_delete_cleared_stores", "after", 2, None, False, True),
}


@pytest.mark.parametrize("clear", [False, True], ids=["clearing_off", "clearing_on"])
@pytest.mark.parametrize("boundary", list(_WRITE_THROUGH))
def test_a_write_through_run_killed_at_a_write_boundary_resumes_to_the_uninterrupted_store(
    golden_extractor, monkeypatch, reference_store, boundary, clear
):
    """Property: after a raise at any write boundary of the allocation or of an event job, running the allocation, the
    jobs and the serial step again ends with a store compare_stores finds equal to the uninterrupted two-pass store, and
    with clearing on the serial step accepts every event as finished.

    Class: REGRESSION AGAINST KILL (DR-7, DR-9, DR-16). Plausible wrong implementations: a done record written before
    the read-back or accepted without its clearing, a resumed job that re-reads a half-deleted source, a provisional
    allocation that an event job writes into, and a region left half written that the retry takes for done. Both-states
    anchor: the uninterrupted two-pass store of the same golden. Reachability: the real allocation, jobs and final step
    twice; the injected raise fires (asserted). Killed by: any of the four.
    """
    method, when, nth, only, serial, needs_clearing = _WRITE_THROUGH[boundary]
    if needs_clearing and not clear:
        pytest.skip("the boundary is inside the clearing, which is off")
    a = _ready(golden_extractor, clear=clear)
    state = _kill(monkeypatch, method, when=when, nth=nth, only=only, serial=serial)
    with pytest.raises(_Killed):
        _run_write_through(a)
    assert state["fired"]
    _run_write_through(a)
    _assert_equals_the_reference(a, reference_store)


def _assert_every_planned_label_equals_the_plan(store: Path, group: str, plan: dict) -> None:
    """Every array of ``group`` that carries ``event_iloc`` has the planned length, and the new events' labels are
    the plan's."""
    import zarr

    first, target = int(plan["old_events"]), int(plan["target_events"])
    root = zarr.open_group(str(store), mode="r", path=group)
    carriers = 0
    for name, array in root.arrays():
        dims = list(getattr(array.metadata, "dimension_names", None) or ())
        if "event_iloc" in dims:
            carriers += 1
            assert array.shape[dims.index("event_iloc")] == target, f"{group}/{name} was left at another length"
    assert carriers, "the group has arrays along event_iloc"
    stored = xr.open_zarr(store, group=group, consolidated=False, chunks=None)
    want = plan["labels"]
    span = slice(first, first + len(want["event_iloc"]))
    assert [int(v) for v in stored["event_iloc"].values[span]] == list(want["event_iloc"])
    assert [str(v) for v in stored["event_id"].values[span]] == list(want["event_id"])
    assert [pd.Timestamp(v).isoformat() for v in stored["event_start_datetime"].values[span]] == [
        pd.Timestamp(s).isoformat() for s in want["event_start_datetime"]
    ]


def _extend_setup(golden_extractor):
    """An allocated analysis whose first series group holds only the events 0 and 1, so the next allocation extends
    it."""
    a = _ready(golden_extractor)
    a.process.allocate_timeseries_store(0)
    _truncate_to_events(_store(a), _GROUP, [0, 1])
    return a


def _retry_the_allocation(a) -> dict:
    """Retry after a kill: the record on disk is the provisional plan, and the retry completes it. Returns the plan."""
    prior = a.process._allocation_record_on_disk()
    assert prior is not None and prior["state"] == "provisional"
    plan = prior["plan"][_GROUP]
    assert plan["action"] == "extend" and plan["target_events"] > plan["old_events"]
    record = a.process.allocate_timeseries_store(0)
    assert record["state"] == "complete"
    assert a.process._allocation_record_on_disk()["state"] == "complete"
    return plan


def test_an_allocation_killed_after_each_arrays_metadata_write_during_an_extend_is_completed_by_the_retry(
    golden_extractor, monkeypatch, reference_store
):
    """Property: for a raise after each array's resize in turn (so the arrays of the group differ in length), the retry
    resizes the rest and ends with a complete record in which every array has the planned length and every planned label
    equals the plan; after the last one the jobs and the serial step finish a store equal to the two-pass store.

    Class: NEW CAPABILITY (DR-15, G21 Q1). Plausible wrong implementations: a retry that plans afresh from a group that
    no longer opens, one that takes an array at the target length for finished and skips its labels, and a record marked
    complete without reading the labels back. Both-states anchor: the plan the provisional record carries. Reachability:
    the real allocation, killed once after each of its resizes. Killed by: any of the three.
    """
    a = _extend_setup(golden_extractor)
    counter = _kill(monkeypatch, "_resize_event_array", when="before", nth=10**9)
    a.process.allocate_timeseries_store(0)
    arrays = counter["seen"]
    counter["restore"]()
    assert arrays >= 2, "an extension resizes more than one array, or there is no boundary between them"
    for k in range(1, arrays + 1):
        _truncate_to_events(_store(a), _GROUP, [0, 1])
        state = _kill(monkeypatch, "_resize_event_array", when="after", nth=k)
        with pytest.raises(_Killed):
            a.process.allocate_timeseries_store(0)
        assert state["fired"]
        state["restore"]()
        plan = _retry_the_allocation(a)
        _assert_every_planned_label_equals_the_plan(_store(a), _GROUP, plan)
    _run_write_through(a)
    _assert_equals_the_reference(a, reference_store)


# One entry per label boundary of an extend: (method, when, whether the new events' labels are still unwritten).
_LABEL_BOUNDARIES = {
    "after_every_resize_before_any_label": ("_write_planned_labels", "before", True),
    "after_the_event_iloc_labels_before_the_id_and_start_labels": ("_write_event_region", "before", True),
    "after_the_label_writes": ("_write_planned_labels", "after", False),
}


@pytest.mark.parametrize("boundary", list(_LABEL_BOUNDARIES))
def test_an_allocation_killed_between_lengthening_the_arrays_and_writing_their_labels_replays_every_label(
    golden_extractor, monkeypatch, reference_store, boundary
):
    """Property: with every array already lengthened, a raise before the planned labels are written, after only the
    ``event_iloc`` ones, or after all of them, is retried to a complete record in which every planned label, whatever
    the array's length was, equals the plan and reads back; the jobs and the serial step then finish a store equal to
    the two-pass store.

    Class: NEW CAPABILITY (DR-15, G21 Q1). Plausible wrong implementation: a retry that finds an array already at the
    target length and takes its labels for written. Both-states anchor: the new events' labels stood unwritten after the
    kill (asserted where the boundary leaves them so) and equal the plan after the retry. Reachability: the real
    allocation killed inside its label write. Killed by: that skip.
    """
    import zarr

    method, when, unwritten = _LABEL_BOUNDARIES[boundary]
    a = _extend_setup(golden_extractor)
    state = _kill(monkeypatch, method, when=when)
    with pytest.raises(_Killed):
        a.process.allocate_timeseries_store(0)
    assert state["fired"]
    state["restore"]()
    plan = a.process._allocation_record_on_disk()["plan"][_GROUP]
    if unwritten:
        first, target = int(plan["old_events"]), int(plan["target_events"])
        root = zarr.open_group(str(_store(a)), mode="r", path=_GROUP)
        assert [str(v) for v in root["event_id"][first:target]] != list(plan["labels"]["event_id"])
    plan = _retry_the_allocation(a)
    _assert_every_planned_label_equals_the_plan(_store(a), _GROUP, plan)
    _run_write_through(a)
    _assert_equals_the_reference(a, reference_store)
