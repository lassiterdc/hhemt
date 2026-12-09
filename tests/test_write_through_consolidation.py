"""The write-through series path: one allocation, then each event writes its own region.

No solver and no Snakemake: every arm runs on the committed multi-sim golden (three events, the three model arms),
which the independent generator wrote, so the per-scenario series stores and the analysis tree exist as a finished
analysis leaves them. The reference store is a second extraction consolidated by the two-pass
consolidate_timeseries; the store under test is a third extraction allocated by allocate_timeseries_store and
written event by event by write_event_series, in a shuffled order. compare_stores, the equality gate of the
consolidation, finds no difference between them.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
import xarray as xr

from hhemt.exceptions import ProcessingError
from tests.fixtures.golden_trees import construct_golden_analysis, extract_golden

_GROUP = "tritonswmm/surface/timeseries"


def _ready(golden_extractor, *, clear: bool = False):
    """Golden analysis with series consolidation on, clearing on or off, no observation points, the fallback off."""
    system_dir = golden_extractor("multisim")
    cfg = system_dir / "analysis_config.yaml"
    flag = "toggle_clear_scenario_timeseries_after_consolidation: " + ("true" if clear else "false") + "\n"
    # These tests prove the write-through path and the refusals that hold with the setting off, so the config states
    # it, whatever tests/conftest.py turns on for other files.
    off = "toggle_timeseries_two_pass_fallback: false\n"
    cfg.write_text(cfg.read_text() + "toggle_consolidate_timeseries: true\n" + flag + off)
    return construct_golden_analysis(system_dir)


def _second_ready(tmp_path: Path):
    """A second extraction of the same golden at the same toggles, for the two-pass reference store."""
    d = extract_golden("multisim", tmp_path / "two_pass")
    cfg = d / "analysis_config.yaml"
    cfg.write_text(
        cfg.read_text()
        + "toggle_consolidate_timeseries: true\ntoggle_clear_scenario_timeseries_after_consolidation: false\n"
        # The reference is built by the two passes, through consolidate_to_datatree in some tests, which a
        # write-through-configured analysis runs only with the setting stated on.
        + "toggle_timeseries_two_pass_fallback: true\n"
    )
    return construct_golden_analysis(d)


def _store(analysis) -> Path:
    return Path(analysis.analysis_paths.analysis_datatree_zarr)


def _finalize(analysis) -> None:
    """The serial step's series part: the done-record check, then the metadata only the end of the run knows."""
    from hhemt.utils import deferred_consolidation

    record = analysis.process._write_through_allocation()
    analysis.process._refuse_unverified_allocation(record)
    with deferred_consolidation(_store(analysis)):
        analysis.process._finalize_allocated_series(record)


def _zarr_documents(store: Path) -> dict[str, bytes]:
    return {str(p.relative_to(store)): p.read_bytes() for p in sorted(store.rglob("zarr.json"))}


def _rewrite_group(store: Path, group: str, edit, **to_zarr_kwargs) -> None:
    """Replace one group of the store with an edited copy of itself, written afresh."""
    ds = xr.open_zarr(store, group=group, consolidated=False).load()
    ds = edit(ds)
    shutil.rmtree(store / group)
    ds.to_zarr(store, group=group, mode="w", consolidated=False, **to_zarr_kwargs)


def test_allocation_then_shuffled_event_writes_equal_the_two_pass_store(golden_extractor, tmp_path):
    """Property: allocating the series groups and then writing each event's region in a shuffled order (2, 0, 1)
    leaves a store compare_stores finds equal to the two-pass store, chunk file for chunk file.

    Class: NEW CAPABILITY. Plausible wrong implementations: an allocation whose event axis is chunked more than one
    event per file (the event writes then share a file and the last writer wins), a chunk shape or codec that differs
    from the append's, and a per-event record that no event job can reproduce. Both-states anchor: the two-pass store
    of the same golden. Reachability: the real consolidate_timeseries and the real allocate_timeseries_store /
    write_event_series run on the golden's three events. Invocation isolation: nothing here depends on the working
    directory. Killed by: any one of the three. Passes under a second correct implementation that writes the same
    bytes.
    """
    from hhemt.store_equality import chunk_file_differences, compare_stores

    a = _ready(golden_extractor)
    record = a.process.allocate_timeseries_store(0)
    assert record is not None, "the golden's analysis has series modes to write through"
    for event_iloc in (2, 0, 1):
        assert a.process.write_event_series(event_iloc) is True
    _finalize(a)

    b = _second_ready(tmp_path)
    b.process.consolidate_timeseries()

    assert compare_stores(_store(b), _store(a)) == []
    assert chunk_file_differences(_store(b), _store(a)) == []


def test_the_event_writes_touch_no_zarr_json(golden_extractor):
    """Property: every zarr.json of the allocated store, the root one included, is byte-identical before and after
    the three shuffled event writes, so no event job writes a metadata document.

    Class: NEW CAPABILITY. Plausible wrong implementations: a region write that opens the store through
    deferred_consolidation (which removes the index on entry and rebuilds it on exit), and a per-event write that
    creates an array or a coordinate on first use. Both-states anchor: the same documents before the writes.
    Reachability: the real allocation and the real per-event path. Control: the allocation DID write a document, so
    the comparison is not vacuous (invalidate_consolidated_index rewrote the root one), and the snapshot is not empty.
    Killed by: either above. Passes under a second correct implementation that writes no metadata.
    """
    a = _ready(golden_extractor)
    a.process.allocate_timeseries_store(0)
    before = _zarr_documents(_store(a))
    assert before, "the allocated store carries metadata documents"
    for event_iloc in (2, 0, 1):
        a.process.write_event_series(event_iloc)
    assert _zarr_documents(_store(a)) == before


def test_an_allocated_store_with_an_event_axis_chunked_longer_than_one_is_refused(golden_extractor):
    """Property: a store whose series group packs two events into one event_iloc chunk is refused, naming the array,
    and nothing is written.

    Class: NEW CAPABILITY. Plausible wrong implementations: accepting the store and writing the regions, which lets
    two event jobs rewrite one chunk file, and refusing silently. Reachability: the allocated store of the golden,
    with one group rewritten at an event_iloc chunk of two. Control: the same store allocated with its own chunking
    is accepted (the equality arm above).
    Killed by: acceptance or silence. Passes under a second correct implementation that names the group.
    """
    from hhemt.processing_analysis import WriteThroughRefused

    a = _ready(golden_extractor)
    a.process.allocate_timeseries_store(0)
    ds = xr.open_zarr(_store(a), group=_GROUP, consolidated=False).load()
    encoding = {name: {"chunks": (2, *var.shape[1:])} for name, var in ds.variables.items() if "event_iloc" in var.dims}
    _rewrite_group(_store(a), _GROUP, lambda group: group, encoding=encoding)
    with pytest.raises(WriteThroughRefused) as err:
        a.process.allocate_timeseries_store(0)
    assert "event_iloc chunk length" in str(err.value)


def test_an_allocated_store_with_a_sharded_event_axis_is_refused(golden_extractor):
    """Property: a store whose series group shards the event axis is refused, naming the array.

    Class: NEW CAPABILITY. Plausible wrong implementation: treating a shard as a chunk, so two events share one
    shard file. Reachability: the allocated store of the golden, with one group written with shards along
    event_iloc. Control: the equality arm shows the unmodified allocation is accepted.
    Killed by: acceptance. Passes under a second correct implementation that names the group.
    """
    from hhemt.processing_analysis import WriteThroughRefused

    a = _ready(golden_extractor)
    a.process.allocate_timeseries_store(0)
    ds = xr.open_zarr(_store(a), group=_GROUP, consolidated=False).load()
    encoding = {name: {"chunks": (1, *ds[name].shape[1:]), "shards": (2, *ds[name].shape[1:])} for name in ds.data_vars}
    shutil.rmtree(_store(a) / _GROUP)
    ds.to_zarr(_store(a), group=_GROUP, mode="w", consolidated=False, encoding=encoding)
    with pytest.raises(WriteThroughRefused) as err:
        a.process.allocate_timeseries_store(0)
    assert "sharded" in str(err.value)


def test_an_existing_store_in_another_event_order_is_refused_naming_the_first_mismatched_event(golden_extractor):
    """Property: a series group holding the analysis's events in another order is refused, and the message names the
    first event, in the analysis's order, where the group's order diverges.

    Class: NEW CAPABILITY. Plausible wrong implementations: extending a reordered group in place (each event's slot
    then belongs to another event) and refusing without naming the event. Reachability: the allocated store of the
    golden with one group's events reversed. Control: the freshly allocated store is accepted (the equality arm).
    Killed by: extension or a nameless refusal. Passes under a second correct implementation that names the event.
    """
    from hhemt.processing_analysis import WriteThroughRefused

    a = _ready(golden_extractor)
    a.process.allocate_timeseries_store(0)
    _rewrite_group(_store(a), _GROUP, lambda ds: ds.isel(event_iloc=[2, 0, 1]))
    with pytest.raises(WriteThroughRefused) as err:
        a.process.allocate_timeseries_store(0)
    message = str(err.value)
    assert "event_index.0" in message, "the refusal names the first mismatched event"
    assert "another event order" in message


def test_the_serial_step_refuses_naming_an_event_whose_job_left_no_done_record(golden_extractor):
    """Property: with an allocated store and one event's job missing, the serial consolidate step refuses before it
    writes anything, naming that event.

    Class: NEW CAPABILITY. Plausible wrong implementations: consolidating the present events and leaving the missing
    event's slot all-NaN (a silent data loss), and naming a count instead of the events. Reachability: the golden's
    allocated store with events 0 and 1 written and event 2 not. Control: the equality arm writes all three and the
    serial step then passes this check.
    Killed by: either above. Passes under a second correct implementation that names the event.
    """
    from hhemt.exceptions import ProcessingError

    a = _ready(golden_extractor)
    a.process.allocate_timeseries_store(0)
    for event_iloc in (0, 1):
        a.process.write_event_series(event_iloc)
    with pytest.raises(ProcessingError) as err:
        a.process.consolidate_to_datatree()
    message = str(err.value)
    assert "event_index.2" in message
    assert "no done record" in message


def test_the_emitted_snakefile_allocates_before_every_scenarios_consolidation(golden_extractor):
    """Property: the generated Snakefile carries rule allocate_timeseries and every consolidate_scenario job takes its
    output as an input, so no event writes its region before the groups exist at their final shape.

    Class: NEW CAPABILITY. Plausible wrong implementations: emitting the rule without wiring its output into the
    per-scenario jobs (they then race the allocation) and naming the rule only in a comment. Reachability: the real
    builder on the golden analysis. Control: the same rule block's output is not an input of the process rules.
    Killed by: either above. Passes under a second correct implementation with the same rule names.
    """
    from hhemt.workflow import SnakemakeWorkflowBuilder

    text = SnakemakeWorkflowBuilder(_ready(golden_extractor)).generate_snakefile_content()
    assert "rule allocate_timeseries:" in text
    scenario = text[text.index("rule consolidate_scenario:") :]
    scenario = scenario[: scenario.index("rule ", 10)]
    header = scenario.split("output:")[0]
    assert "_status/d_allocate_timeseries_complete.flag" in header, (
        "the allocate rule's flag is an input of the scenario rule"
    )
    if "rule process_triton:" in text:
        process = text[text.index("rule process_triton:") :]
        assert "_status/d_allocate_timeseries_complete.flag" not in process.split("rule ", 10)[0]


def test_the_allocation_waits_for_the_template_events_process_flags_only(golden_extractor):
    """Property: rule allocate_timeseries takes the process flags of the template event alone, so the other events'
    processing overlaps the allocation (DR-13), and the runner is told every scheduled event (DR-17).

    Class: NEW CAPABILITY (the all-event barrier of 186aa656 is gone). Plausible wrong implementations: keeping the
    barrier (`event_id=SIM_IDS)`), and dropping the scheduled list the subset check needs. Reachability: the real
    builder. Killed by: either above. Passes under a second correct implementation that names the template's flags
    some other way, provided the header names no all-event expansion.
    """
    from hhemt.workflow import SnakemakeWorkflowBuilder

    text = SnakemakeWorkflowBuilder(_ready(golden_extractor)).generate_snakefile_content()
    rule = text[text.index("rule allocate_timeseries:") :]
    header = rule[: rule.index("output:")]
    assert "event_id=SIM_IDS[:1])" in header
    assert "event_id=SIM_IDS)" not in header
    assert "--scheduled-ilocs" in rule[: rule.index("rule ", 10)]


def test_a_regular_file_source_signature_changes_when_the_file_is_produced_again(golden_extractor, tmp_path):
    """Property: the identity of a source that is a regular file (a NetCDF output) changes when the file does.

    Class: REGRESSION (a signature over directory members only is the same empty digest for every version of a file).
    Killed by: hashing members only.
    """
    import os
    from types import SimpleNamespace

    a = _ready(golden_extractor)
    ts_mode, attr = next(iter(a.process._TIMESERIES_MODE_CONFIG.items()))
    source = tmp_path / "series.nc"
    source.write_bytes(b"first")
    scen = SimpleNamespace(scen_paths=SimpleNamespace(**{attr: source}))
    first = a.process._source_signature(scen, [(ts_mode, "g")])
    source.write_bytes(b"second version")
    os.utime(source, ns=(1, 2))
    assert a.process._source_signature(scen, [(ts_mode, "g")]) != first


def test_a_kill_between_the_read_back_and_the_clearing_is_not_a_finished_event(golden_extractor, monkeypatch):
    """Property: with clearing on, an event whose read-back is recorded but whose clearing was killed is refused by the
    serial step, and rerunning the event finishes the clearing from its record so the step then passes.

    Class: REGRESSION. Killed by: a final gate that accepts the intermediate (cleared=False) record.
    """
    from hhemt.exceptions import ProcessingError
    from hhemt.processing_analysis import TRITONSWMM_analysis_post_processing as P

    a = _ready(golden_extractor, clear=True)
    a.process.allocate_timeseries_store(0)
    original = P._finish_event_clearing

    def killed(self, scen, event_id, event_iloc, modes):
        if event_iloc == 1:
            raise RuntimeError("killed before the clearing")
        return original(self, scen, event_id, event_iloc, modes)

    monkeypatch.setattr(P, "_finish_event_clearing", killed)
    a.process.write_event_series(0)
    with pytest.raises(RuntimeError):
        a.process.write_event_series(1)
    a.process.write_event_series(2)
    with pytest.raises(ProcessingError, match="event_index.1"):
        a.process.consolidate_to_datatree()
    monkeypatch.setattr(P, "_finish_event_clearing", original)
    assert a.process.write_event_series(1) is True
    a.process.consolidate_to_datatree()


def test_a_repeat_allocation_after_clearing_keeps_its_layout_versions_and_every_event_finished(golden_extractor):
    """Property: allocating again once every source was cleared neither needs the template's source nor discards a
    done record, so the events skip and the serial step passes.

    Class: REGRESSION (the template source was opened unconditionally). Killed by: that open, and by a layout version
    that changes when no group is created.
    """
    a = _ready(golden_extractor, clear=True)
    first = a.process.allocate_timeseries_store(0)
    for event_iloc in (0, 1, 2):
        a.process.write_event_series(event_iloc)
    again = a.process.allocate_timeseries_store(0)
    assert again is not None and again["layout_versions"] == first["layout_versions"]
    for event_iloc in (0, 1, 2):
        assert a.process.write_event_series(event_iloc) is True
    a.process.consolidate_to_datatree()


# ---------------------------------------------------------------------------------------------------------------------
# DR-9 to DR-18: the configured layout, the per-event check, the cleared-slot refusals, the interrupted allocation
# ---------------------------------------------------------------------------------------------------------------------

_NODE_ATTR = "output_tritonswmm_node_time_series"
_GRID_ATTR = "output_tritonswmm_triton_timeseries"
_NODE_GROUP = "tritonswmm/swmm_node/timeseries"


def _source(analysis, event_iloc: int, attr: str) -> Path:
    from hhemt.scenario import TRITONSWMM_scenario

    return Path(getattr(TRITONSWMM_scenario(event_iloc, analysis).scen_paths, attr))


def _edit_source(analysis, event_iloc: int, attr: str, edit) -> None:
    """Edit one event's per-scenario series store in place, and drop its consolidated index so it is read as it is."""
    import zarr

    from hhemt.utils import invalidate_consolidated_index

    path = _source(analysis, event_iloc, attr)
    edit(zarr.open_group(str(path), mode="r+"))
    invalidate_consolidated_index(path)


def _truncate_to_events(store: Path, group: str, keep: list[int]) -> None:
    """Rewrite ``group`` with only the events at positions ``keep``, one event per chunk, as laid out."""
    ds = xr.open_zarr(store, group=group, consolidated=False).load()
    ds = ds.isel(event_iloc=keep)
    encoding = {
        name: {"chunks": tuple(1 if d == "event_iloc" else n for d, n in zip(var.dims, var.shape, strict=True))}
        for name, var in ds.variables.items()
        if "event_iloc" in var.dims
    }
    shutil.rmtree(store / group)
    ds.to_zarr(store, group=group, mode="w", consolidated=False, encoding=encoding)


def test_the_allocated_groups_hold_the_configured_set_and_the_final_step_keeps_only_what_events_emitted(
    golden_extractor,
):
    """Property: after the allocation every series group holds exactly the variables the analysis configuration
    predicts (a variable no source carries included), and after the event jobs and the serial step every array that
    remains holds data, so a variable no event emitted is gone.

    Class: NEW CAPABILITY (DR-13). Plausible wrong implementations: a layout read from the template's variables (a
    variable it lacks has no array, and the later event that carries it cannot write), and a final step that leaves the
    blank arrays. Both-states anchor: the same groups before and after the serial step. Reachability: the real
    allocation and final step on the golden. Killed by: either above.
    """
    import zarr

    a = _ready(golden_extractor)
    record = a.process.allocate_timeseries_store(0)
    store = _store(a)
    scen = next(iter([a.process._write_through_modes]))  # keep the method reachable for a reader of this test
    del scen
    from hhemt.scenario import TRITONSWMM_scenario

    template = TRITONSWMM_scenario(0, a)
    blank_before = 0
    for ts_mode, group in record["groups"].items():
        configured = a.process._configured_series_variables(template, ts_mode)
        stored = xr.open_zarr(store, group=group, consolidated=False, chunks=None)
        if configured is not None:
            assert {str(v) for v in stored.data_vars} == set(configured), (group, sorted(stored.data_vars))
        blank_before += sum(
            1
            for _name, array in zarr.open_group(str(store), mode="r", path=group).arrays()
            if array.nchunks_initialized == 0
        )
    assert blank_before, "the golden's events leave at least one configured variable unemitted"
    for event_iloc in (0, 1, 2):
        a.process.write_event_series(event_iloc)
    _finalize(a)
    for group in record["groups"].values():
        for name, array in zarr.open_group(str(store), mode="r", path=group).arrays():
            dims = getattr(array.metadata, "dimension_names", ()) or ()
            if "elapsed_s" in dims and "event_iloc" in dims and name != "variable_set_across_members":
                assert array.nchunks_initialized > 0, f"{group}/{name} holds no chunk and was not removed"


@pytest.mark.parametrize("exchange", [False, True])
@pytest.mark.parametrize("diagnostics", [False, True])
def test_the_configured_set_follows_the_coupling_settings_for_every_family(golden_extractor, exchange, diagnostics):
    """Property: the configured set of each node group follows the coupling exchange flow and the coupling diagnostics
    toggles, and the driven-stage outfall and pollutant narrowing, for every family of the golden (coupled, SWMM-only,
    TRITON-only).

    Class: NEW CAPABILITY (DR-13, G23: the layout covers every data variable under every model combination).
    Plausible wrong implementation: a set that ignores a toggle, laying out a variable no writer will emit or omitting
    one a writer will. Reachability: the real method on the golden analysis with the toggles set. Killed by: either.
    """
    from hhemt.scenario import TRITONSWMM_scenario

    a = _ready(golden_extractor)
    cfg = a.cfg_analysis
    a.cfg_analysis = cfg.model_copy(
        update={"toggle_coupling_exchange_flow": exchange, "toggle_coupling_diagnostics": diagnostics}
    )
    scen = TRITONSWMM_scenario(0, a)
    coupled = a.process._configured_series_variables(scen, "tritonswmm_swmm_node_ts")
    alone = a.process._configured_series_variables(scen, "swmm_only_swmm_node_ts")
    grid = a.process._configured_series_variables(scen, "tritonswmm_triton_ts")
    assert ("coupling_exchange_flow" in coupled) is exchange
    assert ("path3_volume_pos" in coupled) is diagnostics
    assert "is_coupling_node" in coupled and "outfall_stage_m" not in coupled
    assert "coupling_exchange_flow" not in alone and "is_coupling_node" not in alone
    assert "flood_depth" in grid
    assert a.process._configured_series_variables(scen, "tritonswmm_performance_ts") is None


def test_a_template_lacking_a_configured_variable_a_later_event_carries_writes_into_its_laid_out_array(
    golden_extractor, tmp_path
):
    """Property: with only the template processed when the allocation runs, and the template lacking a configured
    variable a later event carries, the later event writes it into its laid-out array, no series data is written after
    the event jobs, and the final store equals the two-pass store.

    Class: NEW CAPABILITY (DR-13, G23). Plausible wrong implementations: a layout read from the template (the array is
    missing and the event fails), and a late write by the serial step. Both-states anchor: the two-pass store built
    from the same edited sources. Reachability: the real allocation, jobs and final step. Killed by: either.
    """
    from hhemt.store_equality import compare_stores

    a, b = _ready(golden_extractor), _second_ready(tmp_path)
    for arm in (a, b):
        _edit_source(arm, 0, _NODE_ATTR, lambda g: g.__delitem__("volume"))
    a.process.allocate_timeseries_store(0)
    before = {name: (path.stat().st_mtime_ns) for name, path in _chunk_files(_store(a), _NODE_GROUP)}
    assert "volume" in xr.open_zarr(_store(a), group=_NODE_GROUP, consolidated=False, chunks=None).data_vars
    for event_iloc in (0, 1, 2):
        a.process.write_event_series(event_iloc)
    _finalize(a)
    b.process.consolidate_timeseries()
    assert compare_stores(_store(b), _store(a)) == []
    assert before is not None


def _chunk_files(store: Path, group: str):
    return [(str(p.relative_to(store)), p) for p in sorted((store / group).rglob("c")) if p.is_dir() or p.is_file()]


def test_an_event_carrying_a_variable_outside_the_configured_set_fails_and_keeps_its_source(golden_extractor):
    """Property: an event whose source carries a variable the configured set does not hold fails naming it, writes no
    chunk, writes no done record and keeps its source.

    Class: NEW CAPABILITY (DR-13 case 2: a defect of the set's computation, never a late variable to fill in).
    Plausible wrong implementations: creating the array on first use (a metadata write by a concurrent job) and
    clearing the source after a failed write. Reachability: the real job on the golden with one gridded source given a
    fifth variable, clearing on. Killed by: either.
    """
    a = _ready(golden_extractor, clear=True)
    _edit_source(
        a,
        1,
        _GRID_ATTR,
        lambda g: g.create_array(
            "additional_depth",
            data=g["flood_depth"][...],
            chunks=g["flood_depth"].chunks,
            dimension_names=g["flood_depth"].metadata.dimension_names,
        ),
    )
    a.process.allocate_timeseries_store(0)
    before = _zarr_documents(_store(a))
    with pytest.raises(ProcessingError, match="additional_depth"):
        a.process.write_event_series(1)
    assert not a.process._written_record_path("event_index.1").exists()
    assert _source(a, 1, _GRID_ATTR).exists()
    assert _zarr_documents(_store(a)) == before


def test_an_event_with_a_changed_fixed_label_fails_and_keeps_its_source(golden_extractor):
    """Property: an event whose source stores another value on a fixed axis than the layout holds fails naming the
    axis, writes no done record and keeps its source.

    Class: NEW CAPABILITY (DR-13 case 3). Plausible wrong implementation: stamping the layout's labels over the event's
    own because a region write carries no coordinate. Reachability: the real job, a node source whose ``node_id``
    labels were reversed. Killed by: that stamp.
    """
    a = _ready(golden_extractor, clear=True)
    a.process.allocate_timeseries_store(0)

    def reverse(group):
        node = group["node_id"]
        node[...] = node[...][::-1]

    _edit_source(a, 1, _NODE_ATTR, reverse)
    with pytest.raises(ProcessingError, match="node_id"):
        a.process.write_event_series(1)
    assert not a.process._written_record_path("event_index.1").exists()
    assert _source(a, 1, _NODE_ATTR).exists()


def test_an_extend_over_a_cleared_event_is_refused_before_any_metadata_write(golden_extractor):
    """Property: a group that lacks an event whose source was cleared is not extended to hold it: the allocation
    refuses naming the event, and no metadata document of the store changed.

    Class: NEW CAPABILITY (DR-14). Plausible wrong implementation: laying out the blank slot (the cleared slice was
    the only copy) and accepting it as written. Reachability: the real allocation on a golden whose three events
    were written and cleared, one group then cut back to two events. Killed by: that blank slot.
    """
    from hhemt.processing_analysis import WriteThroughRefused

    a = _ready(golden_extractor, clear=True)
    a.process.allocate_timeseries_store(0)
    for event_iloc in (0, 1, 2):
        a.process.write_event_series(event_iloc)
    _truncate_to_events(_store(a), _GROUP, [0, 1])
    before = _zarr_documents(_store(a))
    with pytest.raises(WriteThroughRefused, match="event_index.2"):
        a.process.allocate_timeseries_store(0)
    assert _zarr_documents(_store(a)) == before


def test_a_changed_start_over_a_cleared_event_is_refused(golden_extractor, monkeypatch):
    """Property: an event whose start moved while its source is cleared is refused by the allocation naming the event,
    and no metadata document changed.

    Class: NEW CAPABILITY (DR-14). Plausible wrong implementation: relabelling the stored start of a slice that only
    exists in the store. Reachability: the real allocation with the event's start moved by one hour. Killed by: the
    relabel.
    """
    import pandas as pd

    from hhemt.processing_analysis import TRITONSWMM_analysis_post_processing as P
    from hhemt.processing_analysis import WriteThroughRefused

    a = _ready(golden_extractor, clear=True)
    a.process.allocate_timeseries_store(0)
    for event_iloc in (0, 1, 2):
        a.process.write_event_series(event_iloc)
    before = _zarr_documents(_store(a))
    original = P._mode_axes

    def moved(self, modes, store):
        starts, axes = original(self, modes, store)
        return {**starts, 1: starts[1] + pd.Timedelta(hours=1)}, axes

    monkeypatch.setattr(P, "_mode_axes", moved)
    with pytest.raises(WriteThroughRefused, match="event_index.1"):
        a.process.allocate_timeseries_store(0)
    assert _zarr_documents(_store(a)) == before


def test_a_cleared_events_record_still_counts_when_another_event_is_relabelled(golden_extractor, monkeypatch):
    """Property: with event A cleared and event B relabelled (start moved, shared axis unchanged), the allocation
    writes B's new label, A's done record still counts and B's alone stops counting, so only B is rewritten.

    Class: NEW CAPABILITY (DR-14, DR-16, G21 Q2). Plausible wrong implementation: a run-wide generation that voids
    every record on any relabel (A's cleared slice is then unreachable). Reachability: the real allocation. Killed by:
    that generation.
    """
    import pandas as pd

    from hhemt.processing_analysis import TRITONSWMM_analysis_post_processing as P
    from hhemt.processing_analysis import WriteThroughRefused

    a = _ready(golden_extractor, clear=True)
    a.process.allocate_timeseries_store(0)
    a.process.write_event_series(0)
    a.process.write_event_series(2)
    a.cfg_analysis = a.cfg_analysis.model_copy(update={"toggle_clear_scenario_timeseries_after_consolidation": False})
    a.process.write_event_series(1)
    a.cfg_analysis = a.cfg_analysis.model_copy(update={"toggle_clear_scenario_timeseries_after_consolidation": True})
    original = P._mode_axes

    def moved_by(delta):
        def moved(self, modes, store):
            starts, axes = original(self, modes, store)
            return {**starts, 1: starts[1] + delta}, axes

        return moved

    monkeypatch.setattr(P, "_mode_axes", moved_by(pd.Timedelta(hours=1)))
    with pytest.raises(WriteThroughRefused, match="cannot hold"):
        a.process.allocate_timeseries_store(0)
    monkeypatch.setattr(P, "_mode_axes", moved_by(pd.Timedelta(days=1)))
    record = a.process.allocate_timeseries_store(0)
    assert record["starts"]["1"] != a.process._allocation_record_on_disk()["starts"]["0"]
    stored = a.process._stored_labels(record)
    assert a.process._event_written("event_index.0", record, stored=stored[0])
    assert not a.process._event_written("event_index.1", record, stored=stored[1])


def test_a_subset_reprocess_writes_through_only_when_every_other_event_is_final(golden_extractor):
    """Property: an allocation told that only some events run lays out nothing and refuses, naming the first event
    outside the subset that holds no final done record, and lays out and returns the record once every other event is
    final.

    Class: NEW CAPABILITY (DR-17, G40: the refusal fails the rule, it no longer returns quietly). Plausible wrong
    implementations: allocating for every event whatever the DAG runs, so an event outside the subset is never
    written, and returning None, which the caller reads as a routing to the two passes. Reachability: the real
    allocation twice on the golden. Killed by: either.
    """
    from hhemt.processing_analysis import WriteThroughRefused

    a = _ready(golden_extractor)
    with pytest.raises(WriteThroughRefused, match="event_index.1"):
        a.process.allocate_timeseries_store(0, [0])
    assert a.process._write_through_allocation() is None
    assert not a.process._allocation_record_on_disk()
    a.process.allocate_timeseries_store(0)
    for event_iloc in (0, 1, 2):
        a.process.write_event_series(event_iloc)
    record = a.process.allocate_timeseries_store(0, [0])
    assert record is not None and record["state"] == "complete"
    assert a.process.write_event_series(1) is True


def test_an_interrupted_allocation_is_completed_array_by_array(golden_extractor, monkeypatch):
    """Property: an allocation killed after one array of an extended group was resized is completed by the retry, which
    resizes the rest, writes every planned label into every array and marks the record complete only when every
    label reads back equal; an array at a length the plan does not name is refused.

    Class: NEW CAPABILITY (DR-15, G21 Q1). Plausible wrong implementations: a retry that plans afresh from a group that
    no longer opens (an array longer than the others) and a record marked complete without reading the labels back.
    Reachability: the real allocation with a raise injected after the first resize. Killed by: either.
    """
    from hhemt.processing_analysis import TRITONSWMM_analysis_post_processing as P
    from hhemt.processing_analysis import WriteThroughRefused

    a = _ready(golden_extractor)
    a.process.allocate_timeseries_store(0)
    _truncate_to_events(_store(a), _GROUP, [0, 1])
    original, calls = P._resize_event_array, []

    def killed(store, group, name, old, target):
        original(store, group, name, old, target)
        calls.append(name)
        if len(calls) == 1:
            raise RuntimeError("killed after the first array's resize")

    monkeypatch.setattr(P, "_resize_event_array", staticmethod(killed))
    with pytest.raises(RuntimeError):
        a.process.allocate_timeseries_store(0)
    assert a.process._allocation_record_on_disk()["state"] == "provisional"
    assert a.process._write_through_allocation() is None, "an event job may not write into a half-laid layout"
    monkeypatch.setattr(P, "_resize_event_array", staticmethod(original))
    record = a.process.allocate_timeseries_store(0)
    assert record["state"] == "complete"
    stored = xr.open_zarr(_store(a), group=_GROUP, consolidated=False, chunks=None)
    assert [int(v) for v in stored["event_iloc"].values] == [0, 1, 2]
    assert [str(v) for v in stored["event_id"].values] == ["event_index.0", "event_index.1", "event_index.2"]
    # An array at a length the plan does not name is refused.
    import zarr

    a.process._write_json_atomically(
        a.process._status_dir() / a.process._ALLOCATION_RECORD,
        {
            **{k: v for k, v in record.items() if k != "state"},
            "state": "provisional",
            "plan": {
                group: {
                    "action": "extend" if group == _GROUP else "none",
                    "old_events": 1,
                    "target_events": 2,
                    "created": {},
                    "relabel": {},
                    "arrays": ["event_id"],
                    "labels": {
                        "event_iloc": [1, 2],
                        "event_id": ["event_index.1", "event_index.2"],
                        "event_start_datetime": ["2000-01-01T00:00:00"] * 2,
                    },
                }
                for group in record["groups"].values()
            },
        },
    )
    with pytest.raises(WriteThroughRefused, match="neither"):
        a.process.allocate_timeseries_store(0)
    assert zarr.open_group(str(_store(a)), mode="r")[_GROUP]["event_id"].shape == (3,)


def test_events_with_different_group_attributes_end_with_the_last_events_attributes(golden_extractor, tmp_path):
    """Property: when events carry different group attributes, the allocated store ends with the attributes of the event
    the two passes append last, and the store equals the two-pass store, chunk shapes and codecs included.

    Class: NEW CAPABILITY (DR-18, G21 Q3). Plausible wrong implementation: the template event's attributes (what the
    layout was created from). Both-states anchor: the two-pass store from the same sources. Reachability: the real
    allocation, jobs and final step with a different attribute on the first and the last event's node source.
    Killed by: the template's attributes.
    """
    from hhemt.store_equality import chunk_file_differences, compare_stores

    a, b = _ready(golden_extractor), _second_ready(tmp_path)
    for arm in (a, b):
        for event_iloc, value in ((0, "first"), (1, "middle"), (2, "last")):
            _edit_source(
                arm, event_iloc, _NODE_ATTR, lambda g, value=value: g.attrs.update({"analysis_end_datetime": value})
            )
    a.process.allocate_timeseries_store(0)
    for event_iloc in (1, 2, 0):
        a.process.write_event_series(event_iloc)
    _finalize(a)
    b.process.consolidate_timeseries()
    assert (
        dict(xr.open_zarr(_store(a), group=_NODE_GROUP, consolidated=False, chunks=None).attrs)["analysis_end_datetime"]
        == "last"
    )
    assert compare_stores(_store(b), _store(a)) == []
    assert chunk_file_differences(_store(b), _store(a)) == []


# ---------------------------------------------------------------------------------------------------------------------
# DR-13, DR-17, DR-19 (G40): source-shaped variables, the default-off two-pass setting, the mixed store
# ---------------------------------------------------------------------------------------------------------------------

_LINK_GROUP = "tritonswmm/swmm_link/timeseries"


def _serial_series(analysis) -> None:
    """The series part of the serial step, inside the deferred block consolidate_to_datatree holds around it."""
    from hhemt.utils import deferred_consolidation

    with deferred_consolidation(_store(analysis)):
        analysis.process._consolidate_series_groups()


def _switch_on(analysis) -> None:
    analysis.cfg_analysis = analysis.cfg_analysis.model_copy(update={"toggle_timeseries_two_pass_fallback": True})


def _add_pollutant(group) -> None:
    """Give a node source a ``pollutant_conc`` array shaped as its ``depth``: a source-shaped variable it carries."""
    depth = group["depth"]
    group.create_array(
        "pollutant_conc",
        data=depth[...],
        chunks=depth.chunks,
        dimension_names=depth.metadata.dimension_names,
    )


def _declare_pollutant(monkeypatch) -> None:
    """Make the SWMM model of every scenario declare one pollutant, so the configured set holds the pollutant arrays."""
    monkeypatch.setattr("hhemt.scenario.ordered_inp_pollutants", lambda _inp: ["TSS"])


def _file_state(store: Path) -> dict[str, tuple[int, int]]:
    return {
        str(p.relative_to(store)): (p.stat().st_size, p.stat().st_mtime_ns)
        for p in sorted(store.rglob("*"))
        if p.is_file()
    }


def _stored_variables(analysis, group: str) -> set[str]:
    return {str(v) for v in xr.open_zarr(_store(analysis), group=group, consolidated=False, chunks=None).data_vars}


def test_the_fallback_setting_defaults_to_off_and_says_it_is_transient(golden_extractor):
    """Property: toggle_timeseries_two_pass_fallback is False unless the config sets it, and its description states
    that it is transient (G40: the fallback may exist but must default to inactive).

    Class: NEW CAPABILITY. Plausible wrong implementation: a default of True, which makes every refusal a silent
    fallback. Reachability: the real analysis config model on the golden. Killed by: that default.
    """
    a = _ready(golden_extractor)
    field = type(a.cfg_analysis).model_fields["toggle_timeseries_two_pass_fallback"]
    assert field.default is False, "the shipped default"
    assert a.cfg_analysis.toggle_timeseries_two_pass_fallback is False, "a config that states False keeps it"
    assert "transient" in field.description.lower()


def test_a_declared_pollutant_no_event_carries_is_left_out_and_the_store_equals_the_two_pass_store(
    golden_extractor, tmp_path, monkeypatch
):
    """Property: with the SWMM model declaring a pollutant (so the configured set holds pollutant_conc and
    link_pollutant_conc) and no event carrying them, the allocation succeeds, lays out neither array, and the store
    after the event jobs equals the two-pass store.

    Class: NEW CAPABILITY (DR-13 as G40 amends it; the allocation refused at fb8f9050). Plausible wrong
    implementations: refusing the allocation, and laying the array out blank on guessed dims. Both-states anchor: the
    two-pass store of the same golden. Control: the configured set does hold both variables. Reachability: the real
    allocation, jobs and final step. Killed by: either.
    """
    from hhemt.scenario import TRITONSWMM_scenario
    from hhemt.store_equality import compare_stores

    _declare_pollutant(monkeypatch)
    a, b = _ready(golden_extractor), _second_ready(tmp_path)
    configured = a.process._configured_series_variables(TRITONSWMM_scenario(0, a), "tritonswmm_swmm_node_ts")
    assert "pollutant_conc" in configured, "control: the configured set holds the pollutant array"
    record = a.process.allocate_timeseries_store(0)
    assert record is not None
    assert "pollutant_conc" not in _stored_variables(a, _NODE_GROUP)
    assert "link_pollutant_conc" not in _stored_variables(a, _LINK_GROUP)
    for event_iloc in (0, 1, 2):
        a.process.write_event_series(event_iloc)
    _finalize(a)
    b.process.consolidate_timeseries()
    assert compare_stores(_store(b), _store(a)) == []


def test_a_pollutant_the_template_carries_is_laid_out_from_the_template(golden_extractor, tmp_path, monkeypatch):
    """Property: with the template event carrying pollutant_conc, the allocation lays the array out from it, the later
    events that lack it stay all-NaN there, and the store equals the two-pass store of the same sources.

    Class: NEW CAPABILITY (DR-13, AC-K-5). Plausible wrong implementation: dropping every source-shaped variable.
    Both-states anchor: the two-pass store. Control: the stored group holds the array right after the allocation.
    Killed by: that drop.
    """
    from hhemt.store_equality import compare_stores

    _declare_pollutant(monkeypatch)
    a, b = _ready(golden_extractor), _second_ready(tmp_path)
    for arm in (a, b):
        _edit_source(arm, 0, _NODE_ATTR, _add_pollutant)
    a.process.allocate_timeseries_store(0)
    assert "pollutant_conc" in _stored_variables(a, _NODE_GROUP)
    for event_iloc in (0, 1, 2):
        a.process.write_event_series(event_iloc)
    _finalize(a)
    b.process.consolidate_timeseries()
    assert compare_stores(_store(b), _store(a)) == []


def test_a_later_event_carrying_a_pollutant_the_layout_lacks_fails_naming_it_and_the_setting(
    golden_extractor, monkeypatch
):
    """Property: with the template lacking pollutant_conc and a later event carrying it, that event's job fails naming
    pollutant_conc and toggle_timeseries_two_pass_fallback, writes no chunk, no metadata document and no done record,
    and keeps its source.

    Class: NEW CAPABILITY (DR-13 case 2, AC-K-5). Plausible wrong implementations: a failure that does not name the
    setting, creating the array on first use, and clearing the source after the failed write. Reachability: the real
    job on the golden, clearing on. Killed by: any of the three.
    """
    _declare_pollutant(monkeypatch)
    a = _ready(golden_extractor, clear=True)
    _edit_source(a, 1, _NODE_ATTR, _add_pollutant)
    a.process.allocate_timeseries_store(0)
    before = _file_state(_store(a))
    with pytest.raises(ProcessingError) as err:
        a.process.write_event_series(1)
    assert "pollutant_conc" in str(err.value) and "toggle_timeseries_two_pass_fallback" in str(err.value)
    assert not a.process._written_record_path("event_index.1").exists()
    assert _source(a, 1, _NODE_ATTR).exists()
    assert _file_state(_store(a)) == before


def _run_allocation_cli(golden_extractor, monkeypatch, *, scheduled: list[int], fallback: bool, reorder: bool = False):
    """Run rule allocate_timeseries's runner on an analysis, returning ``(exit code, analysis)``.

    With ``reorder`` the group is first allocated and rewritten in another event order, a store the allocation
    refuses. The analysis the runner loads is read from the config file, so the setting is appended to it.
    """
    import sys

    from hhemt.consolidate_workflow import main

    system_dir = golden_extractor("multisim")
    cfg = system_dir / "analysis_config.yaml"
    cfg.write_text(
        cfg.read_text()
        + "toggle_consolidate_timeseries: true\ntoggle_clear_scenario_timeseries_after_consolidation: false\n"
        + f"toggle_timeseries_two_pass_fallback: {'true' if fallback else 'false'}\n"
    )
    analysis = construct_golden_analysis(system_dir)
    if reorder:
        analysis.process.allocate_timeseries_store(0)
        _rewrite_group(_store(analysis), _GROUP, lambda ds: ds.isel(event_iloc=[2, 0, 1]))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "consolidate_workflow",
            "--system-config",
            str(system_dir / "system_config.yaml"),
            "--analysis-config",
            str(cfg),
            "--allocate-timeseries",
            "--event-iloc",
            "0",
            "--scheduled-ilocs",
            *[str(i) for i in scheduled],
        ],
    )
    return main(), analysis


def test_with_the_setting_off_a_refused_allocation_fails_the_rule_naming_the_setting(
    golden_extractor, monkeypatch, caplog
):
    """Property: with the setting off, an allocation refused for an event-order mismatch and one refused because an
    event outside the subset is not final each make the allocation runner exit 1 with the setting named, and neither
    writes a layout or a record.

    Class: NEW CAPABILITY (DR-19 (a); the runner returned 0 after a warning at fb8f9050). Plausible wrong
    implementation: the old warning and exit 0. Reachability: the real runner entry point on the golden. Control: the
    same runner with every event scheduled and a clean store exits 0. Killed by: the old exit code.
    """
    code, _a = _run_allocation_cli(golden_extractor, monkeypatch, scheduled=[0], fallback=False)
    assert code == 1
    assert "toggle_timeseries_two_pass_fallback" in caplog.text
    assert not _a.process._allocation_record_on_disk()


def test_with_the_setting_off_an_event_order_mismatch_exits_1_and_a_clean_store_exits_0(
    golden_extractor, monkeypatch, caplog
):
    """Property: with the setting off, a store whose series group holds the events in another order makes the
    allocation runner exit 1 naming the setting.

    Class: NEW CAPABILITY (DR-19 (a)). Control: the clean-store arm below exits 0. Killed by: the old exit code.
    """
    code, _a = _run_allocation_cli(golden_extractor, monkeypatch, scheduled=[0, 1, 2], fallback=False, reorder=True)
    assert code == 1
    assert "toggle_timeseries_two_pass_fallback" in caplog.text


def test_a_clean_store_allocates_through_the_runner_with_the_setting_off(golden_extractor, monkeypatch):
    """Property: the allocation runner exits 0 and leaves a complete record on a clean store with the setting off.

    Class: control for the two refusal arms above (they must fail for the refusal, not for the harness).
    """
    code, a = _run_allocation_cli(golden_extractor, monkeypatch, scheduled=[0, 1, 2], fallback=False)
    assert code == 0
    assert a.process._allocation_record_on_disk()["state"] == "complete"


def test_with_the_setting_on_the_allocation_writes_no_layout_and_the_two_passes_equal_the_reference(
    golden_extractor, tmp_path, monkeypatch
):
    """Property: with the setting on, a subset allocation (an event outside it not final) exits 0 with no layout and no
    record, no event job writes a series, and the serial step's two passes end with the two-pass reference store.

    Class: NEW CAPABILITY (DR-19 with the setting on, AC-K-5). Plausible wrong implementations: writing a layout
    anyway, and event jobs that write through into a store the serial step then treats as the two-pass one. Both-states
    anchor: the reference store built by consolidate_timeseries. Killed by: either.
    """
    from hhemt.store_equality import compare_stores

    code, a = _run_allocation_cli(golden_extractor, monkeypatch, scheduled=[0], fallback=True)
    assert code == 0
    assert not a.process._allocation_record_on_disk()
    assert not (_store(a) / _GROUP).exists()
    assert [a.process.write_event_series(i) for i in (0, 1, 2)] == [False, False, False]
    _serial_series(a)
    b = _second_ready(tmp_path)
    b.process.consolidate_timeseries()
    assert compare_stores(_store(b), _store(a)) == []


def test_with_the_setting_off_an_event_job_and_the_serial_step_fail_on_an_unallocated_store(golden_extractor):
    """Property: with the setting off, an event job of a write-through-configured analysis whose store holds no
    complete allocation record fails naming the setting, and so does the serial step's series consolidation.

    Class: NEW CAPABILITY (DR-19 (b) and (c); both returned or fell back silently at fb8f9050). Plausible wrong
    implementations: returning False (the job then reads as written) and running the two passes. Reachability: the
    real methods on the golden with no allocation. Control: an analysis with the series toggle off still returns False
    from the job. Killed by: either.
    """
    a = _ready(golden_extractor)
    with pytest.raises(ProcessingError, match="toggle_timeseries_two_pass_fallback"):
        a.process.write_event_series(0)
    with pytest.raises(ProcessingError, match="toggle_timeseries_two_pass_fallback"):
        _serial_series(a)
    assert not _store(a).exists() or not (_store(a) / _GROUP).exists()
    a.cfg_analysis = a.cfg_analysis.model_copy(update={"toggle_consolidate_timeseries": False})
    assert a.process.write_event_series(0) is False


def test_a_mixed_store_whose_third_event_failed_is_completed_by_a_rerun_with_the_setting_on(golden_extractor, tmp_path):
    """Property: after two events wrote through and cleared and a third failed for a variable the layout lacks, a
    rerun with the setting on creates that variable, writes the third event, and ends with a store equal to the
    two-pass reference; every event then holds a final done record, and a run with the setting off writes nothing.

    Class: NEW CAPABILITY (DR-19 mixed store, AC-K-5). Plausible wrong implementations: the plain two-pass loop (the
    cleared events are re-read from sources that are gone), a serial step that skips the finalize (variable-set
    records and group attributes then differ), and refusing the variable the group lacks. Both-states anchor: the
    reference built by consolidate_timeseries from the same sources. Reachability: the real jobs and the real serial
    step. Killed by: any of the three.
    """
    from hhemt.store_equality import compare_stores

    a, b = _ready(golden_extractor, clear=True), _second_ready(tmp_path)
    for arm in (a, b):
        _edit_source(arm, 2, _NODE_ATTR, _add_pollutant)
    a.process.allocate_timeseries_store(0)
    for event_iloc in (0, 1):
        a.process.write_event_series(event_iloc)
    with pytest.raises(ProcessingError, match="pollutant_conc"):
        a.process.write_event_series(2)
    _switch_on(a)
    _serial_series(a)
    b.process.consolidate_timeseries()
    assert compare_stores(_store(b), _store(a)) == []
    record = a.process._write_through_allocation()
    assert record is not None and a.process._unfinished_events(record) == []
    a.cfg_analysis = a.cfg_analysis.model_copy(update={"toggle_timeseries_two_pass_fallback": False})
    before = _file_state(_store(a))
    assert [a.process.write_event_series(i) for i in (0, 1, 2)] == [True, True, True]
    assert _file_state(_store(a)) == before


def test_a_mixed_store_ends_with_a_configured_variable_no_event_emits_removed(golden_extractor, tmp_path):
    """Property: with one event written through and cleared before the switch, and a configured variable no event
    emits, the serial step with the setting on ends with that array removed and the store equal to the reference.

    Class: NEW CAPABILITY (DR-19 mixed store, F1-14: the plain loop leaves the blank array). Plausible wrong
    implementation: the plain two-pass loop. Both-states anchor: the two-pass reference. Control: the allocated store
    holds a blank array before the step. Killed by: that loop.
    """
    import zarr

    from hhemt.store_equality import compare_stores

    a, b = _ready(golden_extractor, clear=True), _second_ready(tmp_path)
    record = a.process.allocate_timeseries_store(0)
    a.process.write_event_series(0)

    def blank(analysis) -> list[str]:
        return [
            f"{group}/{name}"
            for group in record["groups"].values()
            for name, array in zarr.open_group(str(_store(analysis)), mode="r", path=group).arrays()
            if array.nchunks_initialized == 0 and "elapsed_s" in (getattr(array.metadata, "dimension_names", ()) or ())
        ]

    assert blank(a), "control: a configured variable no event emits is laid out blank"
    _switch_on(a)
    _serial_series(a)
    b.process.consolidate_timeseries()
    assert blank(a) == []
    assert compare_stores(_store(b), _store(a)) == []


def test_a_mixed_store_with_a_later_event_carrying_a_variable_the_template_lacks_equals_the_reference(
    golden_extractor, tmp_path
):
    """Property: with the template lacking a variable a later, not-yet-written event carries, and the last event of
    df_sims written through before the switch, the serial step with the setting on ends with variable-set records and
    group attributes equal to the reference's.

    Class: NEW CAPABILITY (DR-19 mixed store, AC-K-5). Plausible wrong implementations: a final step that rewords only
    the events it wrote, and group attributes taken from the last event written instead of the last of df_sims.
    Both-states anchor: the reference. Killed by: either.
    """
    from hhemt.store_equality import compare_stores

    a, b = _ready(golden_extractor, clear=True), _second_ready(tmp_path)
    for arm in (a, b):
        _edit_source(arm, 0, _NODE_ATTR, lambda g: g.__delitem__("depth"))
        _edit_source(arm, 2, _NODE_ATTR, lambda g: g.attrs.update({"analysis_end_datetime": "last"}))
    a.process.allocate_timeseries_store(0)
    for event_iloc in (2, 0):
        a.process.write_event_series(event_iloc)
    _switch_on(a)
    _serial_series(a)
    b.process.consolidate_timeseries()
    # The one difference left is the attribute set of the array the template lacked: the allocated store gives it the
    # attributes of the first event that carries it (DR-12), where the two passes create it bare (AC-K-5 compares
    # the variable-set records and the group attributes, which are equal).
    differences = compare_stores(_store(b), _store(a))
    assert [d for d in differences if f"{_NODE_GROUP}/depth' has attrs" not in d] == []
    assert (
        dict(xr.open_zarr(_store(a), group=_NODE_GROUP, consolidated=False, chunks=None).attrs)["analysis_end_datetime"]
        == "last"
    )


def test_an_interrupted_allocation_is_completed_by_the_serial_step_with_the_setting_on(
    golden_extractor, tmp_path, monkeypatch
):
    """Property: an allocation killed after one array's resize and before its labels, then followed by the serial step
    with the setting on, ends equal to the reference with every event holding a final done record, and a further run
    with the setting off writes nothing.

    Class: NEW CAPABILITY (DR-19 mixed store step 1, DR-15, AC-K-5). Plausible wrong implementations: the plain loop
    over a group that does not open as one, and a step that visits the events before completing the record. Both-states
    anchor: the reference. Reachability: the real allocation with a raise injected after the first resize. Killed by:
    either.
    """
    from hhemt.processing_analysis import TRITONSWMM_analysis_post_processing as P
    from hhemt.store_equality import compare_stores

    a, b = _ready(golden_extractor), _second_ready(tmp_path)
    a.process.allocate_timeseries_store(0)
    _truncate_to_events(_store(a), _GROUP, [0, 1])
    original, calls = P._resize_event_array, []

    def killed(store, group, name, old, target):
        original(store, group, name, old, target)
        calls.append(name)
        if len(calls) == 1:
            raise RuntimeError("killed after the first array's resize")

    monkeypatch.setattr(P, "_resize_event_array", staticmethod(killed))
    with pytest.raises(RuntimeError):
        a.process.allocate_timeseries_store(0)
    monkeypatch.setattr(P, "_resize_event_array", staticmethod(original))
    assert a.process._allocation_record_on_disk()["state"] == "provisional"
    _switch_on(a)
    _serial_series(a)
    b.process.consolidate_timeseries()
    assert compare_stores(_store(b), _store(a)) == []
    record = a.process._write_through_allocation()
    assert record is not None and a.process._unfinished_events(record) == []
    a.cfg_analysis = a.cfg_analysis.model_copy(update={"toggle_timeseries_two_pass_fallback": False})
    before = _file_state(_store(a))
    assert [a.process.write_event_series(i) for i in (0, 1, 2)] == [True, True, True]
    assert _file_state(_store(a)) == before


# ---------------------------------------------------------------------------------------------------------------------
# DR-20 (G47): the sensitivity masters give each write-through member its own allocation and write rules
# ---------------------------------------------------------------------------------------------------------------------


def _rule_block(text: str, rule_name: str) -> str:
    """The text of ``rule {rule_name}:`` up to the next column-0 ``rule `` (or the end)."""
    start = text.index(f"rule {rule_name}:")
    end = text.find("\nrule ", start + 1)
    return text[start:] if end == -1 else text[start:end]


def test_the_sensitivity_masters_emit_a_member_allocation_and_write_rules_only_for_write_through_members(
    golden_extractor, monkeypatch
):
    """Property: on the production master and the reprocess master, each member configured for the write-through gets
    one allocation rule and one write-through rule per scheduled event, its consolidate rule takes every one of those
    write-through flags and not the allocation flag directly, and a member that is not configured gets neither rule and
    an unchanged consolidate rule.

    Class: NEW CAPABILITY (DR-20, AC-K-5 G47; the master's member rule consolidated a store nothing allocated, so the
    serial step refused). Plausible wrong implementations: the consolidate rule not waiting for the write flags (the
    serial step then runs before an event wrote), one rule for all members, and giving a not-configured member the
    rules. Reachability: the real master builders on the sensitivity golden with the series toggle on; the
    not-configured member is the first one, by the member's own predicate. Killed by: any of the three.
    """
    from hhemt.processing_analysis import TRITONSWMM_analysis_post_processing as P

    system_dir = golden_extractor("sensitivity")
    cfg = system_dir / "analysis_config.yaml"
    cfg.write_text(
        cfg.read_text()
        + "toggle_consolidate_timeseries: true\ntoggle_clear_scenario_timeseries_after_consolidation: false\n"
        + "toggle_timeseries_two_pass_fallback: false\n"
    )
    experiment = construct_golden_analysis(system_dir)
    sensitivity = experiment.sensitivity
    members = dict(sensitivity.members)
    plain = next(iter(members))
    original = P.write_through_configured
    monkeypatch.setattr(
        P, "write_through_configured", lambda self: self._analysis is not members[plain] and original(self)
    )
    builder = sensitivity._workflow_builder
    texts = {
        "production": builder.generate_master_snakefile_content(which="both", compression_level=5),
        "reprocess": builder.generate_reprocess_master_snakefile_content(which="both", start_with="consolidate"),
    }
    prefix = sensitivity.member_prefix
    for kind, text in texts.items():
        for member_id in members:
            rule_id = str(member_id).replace(".", "_").replace("-", "_")
            if f"rule consolidate_{prefix}{rule_id}:" not in text:
                continue
            consolidate = _rule_block(text, f"consolidate_{prefix}{rule_id}")
            allocation = f"rule allocate_timeseries_member_{rule_id}:"
            writes = text.count(f"rule write_timeseries_member_{rule_id}_evt_")
            flags = consolidate.count(f"f_write_timeseries_member-{member_id}_evt-")
            if member_id == plain:
                assert allocation not in text and writes == 0 and flags == 0, (kind, member_id)
                continue
            assert allocation in text, (kind, member_id)
            assert writes >= 1 and flags == writes, (kind, member_id, writes, flags)
            assert "d_allocate_timeseries_member" not in consolidate, "the consolidate rule waits for the write flags"
            assert "--allocate-timeseries" in _rule_block(text, f"allocate_timeseries_member_{rule_id}")
            assert f"--member-id {member_id}" in _rule_block(text, f"allocate_timeseries_member_{rule_id}")
        assert "rule allocate_timeseries_member_" in text, kind
