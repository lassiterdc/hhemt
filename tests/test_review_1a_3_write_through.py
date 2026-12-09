"""Solver-free review regressions of the write-through series path (chunk 1a.3, design K4, DR-9 to DR-18).

Every test runs on the committed multi-sim golden tree. The reference store is a second extraction consolidated by the
two-pass ``consolidate_timeseries`` or ``consolidate_to_datatree``; the store under test is allocated by
``allocate_timeseries_store``, written event by event by ``write_event_series`` and finished by the serial step.
"""

from pathlib import Path

import pytest
import xarray as xr
import zarr

from hhemt.exceptions import ProcessingError
from hhemt.scenario import TRITONSWMM_scenario
from hhemt.store_equality import chunk_file_differences, compare_stores
from tests.test_write_through_consolidation import (
    _finalize,
    _ready,
    _second_ready,
    _store,
    _zarr_documents,
)

_GRID_GROUP = "tritonswmm/surface/timeseries"


def _source(analysis, event):
    return Path(TRITONSWMM_scenario(event, analysis).scen_paths.output_tritonswmm_triton_timeseries)


def _series_groups(analysis):
    return sorted(analysis.process._write_through_allocation()["groups"].values())


def _series_differences(lines, analysis):
    groups = _series_groups(analysis)
    return [line for line in lines if any(group in line for group in groups)]


def test_a_gridded_variable_outside_the_configured_set_fails_its_event_and_writes_nothing(golden_extractor):
    """DR-13 case 2 on the gridded group: an event whose source carries a variable the configured set does not
    predict fails naming it, writes no metadata, no done record and no array, and keeps its source; the two other
    events still write and the serial step then refuses naming the failed event. (Replaces the earlier round's
    expectation that a later event's extra variable ends in the two-pass store: no series data may be written for a
    variable outside the set.)
    """
    analysis = _ready(golden_extractor)
    path = _source(analysis, 1)
    source = xr.open_zarr(path, consolidated=None).load()
    source[["flood_depth"]].rename({"flood_depth": "additional_depth"}).to_zarr(path, mode="a", consolidated=True)
    analysis.process.allocate_timeseries_store(0)
    before = _zarr_documents(_store(analysis))
    with pytest.raises(ProcessingError) as err:
        analysis.process.write_event_series(1)
    assert "additional_depth" in str(err.value)
    assert _zarr_documents(_store(analysis)) == before
    assert path.exists()
    record = analysis.process._write_through_allocation()
    assert analysis.process._done_records(record)["event_index.1"] is None
    assert "additional_depth" not in list(
        zarr.open_group(str(_store(analysis)), mode="r", path=_GRID_GROUP).array_keys()
    )
    for event in (0, 2):
        assert analysis.process.write_event_series(event) is True
    with pytest.raises(ProcessingError) as refused:
        analysis.process._refuse_unverified_allocation(record)
    assert "event_index.1" in str(refused.value)


def test_an_in_place_update_of_a_source_chunk_after_the_done_record_is_written_again(golden_extractor, tmp_path):
    """DR-16 source binding: a done record whose source chunk was updated in place (the directory mtime does not move)
    no longer counts, so the event's job writes its slice again and the finished store equals the two-pass store of the
    updated sources.
    """
    analysis = _ready(golden_extractor)
    reference = _second_ready(tmp_path)
    analysis.process.allocate_timeseries_store(0)
    for event in (0, 1, 2):
        assert analysis.process.write_event_series(event) is True
    for arm in (analysis, reference):
        depth = zarr.open_group(str(_source(arm, 1)), mode="r+")["flood_depth"]
        depth[...] = depth[...] + 10
    reference.process.consolidate_timeseries()
    assert analysis.process.write_event_series(1) is True
    _finalize(analysis)
    assert compare_stores(_store(analysis), _store(reference)) == []


def test_a_repeated_allocation_of_a_finished_store_ends_indexed_and_equal_to_the_two_pass_store(
    golden_extractor, tmp_path
):
    """DR-10/DR-12: allocating again after every event is final removes the index; the serial step must rebuild it,
    leave every event's record final and the series groups equal to the two-pass ones.
    """
    from hhemt.utils import zarr_store_has_index

    analysis = _ready(golden_extractor)
    reference = _second_ready(tmp_path)
    reference.process.consolidate_to_datatree()
    analysis.process.allocate_timeseries_store(0)
    for event in (0, 1, 2):
        analysis.process.write_event_series(event)
    analysis.process.consolidate_to_datatree()
    assert zarr_store_has_index(_store(analysis))
    analysis.process.allocate_timeseries_store(0)
    assert not zarr_store_has_index(_store(analysis))
    for event in (0, 1, 2):
        assert analysis.process.write_event_series(event) is True
    analysis.process.consolidate_to_datatree()
    assert zarr_store_has_index(_store(analysis))
    record = analysis.process._write_through_allocation()
    assert analysis.process._unfinished_events(record) == []
    assert _series_differences(compare_stores(_store(reference), _store(analysis)), analysis) == []


def test_the_real_serial_step_over_an_allocated_store_equals_the_two_pass_serial_step(golden_extractor, tmp_path):
    """AC-K-4 through the real ``consolidate_to_datatree`` (not the test helper): the series groups of an allocated,
    event-written store equal those of a two-pass consolidation, chunk files included, with the allocation's template
    the last event and the events written in another order.
    """
    analysis = _ready(golden_extractor)
    reference = _second_ready(tmp_path)
    reference.process.consolidate_to_datatree()
    assert analysis.process.allocate_timeseries_store(2) is not None
    for event in (1, 2, 0):
        assert analysis.process.write_event_series(event) is True
    analysis.process.consolidate_to_datatree()
    assert _series_differences(compare_stores(_store(reference), _store(analysis)), analysis) == []
    assert _series_differences(chunk_file_differences(_store(reference), _store(analysis)), analysis) == []


def test_finalizing_twice_changes_nothing_and_leaves_every_event_final(golden_extractor):
    """DR-12: the final step's metadata work is idempotent (a kill inside it is repaired by running it again), and a
    finished store still passes the done-record check, so a reuse of it is not refused.
    """
    analysis = _ready(golden_extractor)
    analysis.process.allocate_timeseries_store(0)
    for event in (0, 1, 2):
        analysis.process.write_event_series(event)
    _finalize(analysis)
    once = _zarr_documents(_store(analysis))
    _finalize(analysis)
    assert _zarr_documents(_store(analysis)) == once
    record = analysis.process._write_through_allocation()
    assert analysis.process._unfinished_events(record) == []


def test_an_event_job_refuses_a_store_that_carries_its_consolidated_index(golden_extractor):
    """DR-10: an event job writes only into a store whose index the allocation removed; once an index exists, a region
    write would leave it describing arrays it never saw, so the job is refused and nothing is written.
    """
    from hhemt.utils import consolidate_zarr_store

    analysis = _ready(golden_extractor)
    analysis.process.allocate_timeseries_store(0)
    consolidate_zarr_store(_store(analysis))
    before = _zarr_documents(_store(analysis))
    with pytest.raises(ProcessingError):
        analysis.process.write_event_series(0)
    assert _zarr_documents(_store(analysis)) == before
    assert _source(analysis, 0).exists()


def test_clearing_on_the_serial_step_keeps_every_events_slice_and_equals_the_two_pass_store(golden_extractor, tmp_path):
    """DR-9/DR-12 with the clearing switch on: each event job clears its own scenario after its done record, the
    serial step then finds every record final, and the series groups equal the clearing-off two-pass store's.
    """
    analysis = _ready(golden_extractor, clear=True)
    reference = _second_ready(tmp_path)
    reference.process.consolidate_to_datatree()
    analysis.process.allocate_timeseries_store(0)
    for event in (0, 1, 2):
        assert analysis.process.write_event_series(event) is True
        assert not _source(analysis, event).exists()
    analysis.process.consolidate_to_datatree()
    assert _series_differences(compare_stores(_store(reference), _store(analysis)), analysis) == []


def test_a_finished_indexed_store_whose_done_record_was_lost_is_refused_on_the_reuse_path(golden_extractor):
    """DR-12: the done-record check runs before the reuse return, so a store with its stamps, log and index still
    current is not accepted once an event's record is gone.
    """
    analysis = _ready(golden_extractor)
    analysis.process.allocate_timeseries_store(0)
    for event in (0, 1, 2):
        analysis.process.write_event_series(event)
    analysis.process.consolidate_to_datatree()
    record = analysis.process._write_through_allocation()
    analysis.process._written_record_path("event_index.1").unlink()
    with pytest.raises(ProcessingError) as err:
        analysis.process.consolidate_to_datatree()
    assert "event_index.1" in str(err.value)
    assert analysis.process._unfinished_events(record) == ["event_index.1"]


def test_a_subset_reprocess_over_a_finished_store_writes_only_its_event_and_equals_the_two_pass_store(
    golden_extractor, tmp_path
):
    """DR-17 positive path, end to end: every other event is final, the allocation runs for the one scheduled event,
    that event's source was reprocessed (a chunk updated in place), and after its job and the serial step the series
    groups equal a two-pass consolidation of the updated sources.
    """
    analysis = _ready(golden_extractor)
    reference = _second_ready(tmp_path)
    analysis.process.allocate_timeseries_store(0)
    for event in (0, 1, 2):
        analysis.process.write_event_series(event)
    analysis.process.consolidate_to_datatree()
    for arm in (analysis, reference):
        depth = zarr.open_group(str(_source(arm, 1)), mode="r+")["flood_depth"]
        depth[...] = depth[...] + 10
    reference.process.consolidate_to_datatree()
    assert analysis.process.allocate_timeseries_store(1, [1]) is not None
    untouched = analysis.process._done_records(analysis.process._write_through_allocation())
    assert untouched["event_index.0"] is not None and untouched["event_index.2"] is not None
    assert analysis.process.write_event_series(1) is True
    analysis.process.consolidate_to_datatree()
    assert _series_differences(compare_stores(_store(reference), _store(analysis)), analysis) == []
