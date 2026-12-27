"""Reviewer probes of chunk 1a.2 (DR-1 to DR-5, AC-K-2): source layouts and resume cases the coder's tests do not reach.

Each test compares the consolidated group with the group the old xarray reindex writes, through ``store_equality``.
"""

from __future__ import annotations

import pytest

from tests.test_gridded_single_decode import (
    _TRI,
    _assert_equal_to_reference,
    _blocks,
    _group,
    _own,
    _ready,
    _rewrite,
)

pytestmark = pytest.mark.contract("gridded-decode-consolidation")


def test_a_source_stored_in_descending_time_order_equals_the_reindexed_group(golden_extractor, monkeypatch, tmp_path):
    """Property: a source whose timestep axis is stored in reverse order is placed by its times, as the old reindex
    did."""
    a = _ready(golden_extractor, monkeypatch)
    _rewrite(_own(a, 1), lambda ds: ds.isel(timestep=slice(None, None, -1)))
    a.process.consolidate_timeseries()
    _assert_equal_to_reference(a, tmp_path)


def test_a_source_with_gaps_between_its_steps_leaves_the_gaps_nan(golden_extractor, monkeypatch, tmp_path):
    """Property: a source holding every other reporting step is written with NaN between its steps."""
    a = _ready(golden_extractor, monkeypatch)
    _rewrite(_own(a, 1), lambda ds: ds.isel(timestep=slice(0, None, 2)))
    a.process.consolidate_timeseries()
    _assert_equal_to_reference(a, tmp_path)


def test_a_variable_the_rewritten_event_no_longer_has_is_cleared_in_the_group(golden_extractor, monkeypatch, tmp_path):
    """Property: an event consolidated with a variable and then rewritten from a source without it reads NaN there."""
    a = _ready(golden_extractor, monkeypatch)
    a.process.consolidate_timeseries()
    assert bool(_group(a)["unit_discharge_y"].sel(event_iloc=1).notnull().any()), "control"
    _rewrite(_own(a, 1), lambda ds: ds.drop_vars("unit_discharge_y"))
    a.process.consolidate_timeseries()
    assert bool(_group(a)["unit_discharge_y"].sel(event_iloc=1).isnull().all())
    assert _blocks(a, "unit_discharge_y", 1) == []
    assert bool(_group(a)["unit_discharge_y"].sel(event_iloc=0).notnull().any()), "control"
    _assert_equal_to_reference(a, tmp_path)


def test_a_present_verified_event_is_checked_without_any_write(golden_extractor, monkeypatch):
    """Property: a second consolidation of an unchanged store makes no write to the gridded group."""
    import hhemt.processing_analysis as pa

    a = _ready(golden_extractor, monkeypatch)
    a.process.consolidate_timeseries()
    calls: list[dict] = []
    real = pa.append_zarr

    def recording(ds, store, **kwargs):
        if kwargs.get("group") == _TRI:
            calls.append(kwargs)
        return real(ds, store, **kwargs)

    monkeypatch.setattr(pa, "append_zarr", recording)
    a.process.consolidate_timeseries()
    assert calls == []


def test_a_crash_between_the_extension_and_the_data_writes_resumes_to_the_reference(
    golden_extractor, monkeypatch, tmp_path
):
    """Property: a raise at the first data write of event 1 leaves the event extended and empty; a rerun completes
    it."""
    import hhemt.processing_analysis as pa

    a = _ready(golden_extractor, monkeypatch)
    real = pa.append_zarr

    def crashing(ds, store, **kwargs):
        event = (kwargs.get("region") or {}).get("event_iloc")
        if kwargs.get("group") == _TRI and event is not None and event.start == 1 and "flood_depth" in ds.data_vars:
            raise RuntimeError("injected")
        return real(ds, store, **kwargs)

    with monkeypatch.context() as patched:
        patched.setattr(pa, "append_zarr", crashing)
        with pytest.raises(RuntimeError, match="injected"):
            a.process.consolidate_timeseries()
    assert [int(v) for v in _group(a)["event_iloc"].values] == [0, 1]
    a.process.consolidate_timeseries()
    _assert_equal_to_reference(a, tmp_path)


def test_a_damaged_value_in_the_nan_tail_of_a_present_event_is_repaired(golden_extractor, monkeypatch, tmp_path):
    """Property: a finite value written past an event's last step is found by the check and removed by the rewrite."""
    import zarr

    a = _ready(golden_extractor, monkeypatch)
    _rewrite(_own(a, 1), lambda ds: ds.isel(timestep=slice(0, 4)))
    a.process.consolidate_timeseries()
    store = a.analysis_paths.analysis_datatree_zarr
    arr = zarr.open_group(store, path=_TRI, mode="r+")["flood_depth"]
    last = arr.shape[1] - 1
    arr[1, last, ...] = 7.0
    assert float(_group(a)["flood_depth"].sel(event_iloc=1).isel(elapsed_s=last).max()) == 7.0
    a.process.consolidate_timeseries()
    assert bool(_group(a)["flood_depth"].sel(event_iloc=1).isel(elapsed_s=last).isnull().all())
    _assert_equal_to_reference(a, tmp_path)
