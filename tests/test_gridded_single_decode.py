"""A gridded event's source is decoded once per event and written only where it holds data (AC-K-2).

No solver and no Snakemake: every test runs on the committed multi-sim golden (a finished analysis tree written by the
independent generator, whose per-scenario ``TRITONSWMM_TRITON_tseries.zarr`` holds four ``(timestep, y, x)`` variables)
with the gridded store of one event rewritten where an arm needs a different length or variable set. The gate of
equality is ``hhemt.store_equality``: the group written by ``consolidate_timeseries`` is compared with a REFERENCE
group built the way the toolkit did before this change (the lazy padded slice of ``_timeseries_slice``, reindexed by
xarray to the full axis and evaluated by ``append_zarr``). Blocks are shrunk to two steps and spans to two blocks
through the byte constants, so the golden's events span several of each.
"""

from __future__ import annotations

import os
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from hhemt.store_equality import chunk_file_differences, compare_stores
from hhemt.utils import append_zarr, deferred_consolidation
from tests.fixtures.golden_trees import construct_golden_analysis

_TRI = "tritonswmm/surface/timeseries"
_MODE = "tritonswmm_triton_ts"
_STEPS_PER_BLOCK = 2
_BLOCKS_PER_SPAN = 2


def _ready(golden_extractor, monkeypatch):
    """Golden analysis restricted to the gridded mode, clearing off, blocks of two steps and spans of two blocks."""
    import hhemt.processing_analysis as pa

    cls = pa.TRITONSWMM_analysis_post_processing
    system_dir = golden_extractor("multisim")
    cfg = system_dir / "analysis_config.yaml"
    cfg.write_text(
        cfg.read_text()
        + "toggle_consolidate_timeseries: true\ntoggle_clear_scenario_timeseries_after_consolidation: false\n"
        + "toggle_timeseries_two_pass_fallback: true\n"
    )
    analysis = construct_golden_analysis(system_dir)
    monkeypatch.setattr(cls, "_TIMESERIES_MODE_CONFIG", {_MODE: cls._TIMESERIES_MODE_CONFIG[_MODE]})
    source = xr.open_zarr(_own(analysis, 0), consolidated=False)
    per_step = max(
        da.dtype.itemsize * int(np.prod([n for d, n in da.sizes.items() if d != "timestep"]))
        for da in source.data_vars.values()
    )
    monkeypatch.setattr(cls, "_TIMESERIES_BLOCK_BYTES", _STEPS_PER_BLOCK * per_step)
    monkeypatch.setattr(cls, "_TIMESERIES_VERIFY_SPAN_BYTES", _BLOCKS_PER_SPAN * _STEPS_PER_BLOCK * per_step)
    return analysis


def _scen(a, event_iloc: int):
    from hhemt.scenario import TRITONSWMM_scenario

    return TRITONSWMM_scenario(event_iloc, a)


def _own(a, event_iloc: int) -> Path:
    return Path(_scen(a, event_iloc).scen_paths.output_tritonswmm_triton_timeseries)


def _rewrite(path: Path, edit) -> None:
    """Replace the zarr store at ``path`` with ``edit(its dataset)``."""
    ds = xr.open_zarr(path, consolidated=False).load()
    ds = edit(ds)
    shutil.rmtree(path)
    ds.to_zarr(path, mode="w")


def _group(a) -> xr.Dataset:
    return xr.open_zarr(a.analysis_paths.analysis_datatree_zarr, group=_TRI, consolidated=False)


def _reference(a, path: Path) -> None:
    """The group as the toolkit wrote it before this change: the lazy padded slice, evaluated by ``append_zarr``."""
    pp = a.process
    starts, step, axis = pp._timeseries_axis()
    with deferred_consolidation(path):
        for event_iloc in a.df_sims.index:
            i = int(event_iloc)
            ds = pp._timeseries_slice(_scen(a, i), _MODE, i, starts[i], step, axis)
            ds = pp._widen_event_strings(pp._join_series_outer(path, _TRI, ds), _TRI)
            if pp._timeseries_group_state(path, _TRI) is None:
                append_zarr(ds, path, group=_TRI, consolidate=False, mode="a")
                continue
            ds = pp._fit_strings(path, _TRI, ds)
            pp._ensure_series_variables(path, _TRI, ds)
            append_zarr(ds, path, group=_TRI, consolidate=False, mode="a", append_dim="event_iloc")
    # The two passes stamp a surface group with the digest of the prepared grid once it is written.
    pp._stamp_surface_group(path, _TRI, pp._common_grid_id())


def _assert_equal_to_reference(a, tmp_path: Path) -> None:
    store = a.analysis_paths.analysis_datatree_zarr
    reference = tmp_path / "reference.zarr"
    if reference.exists():
        shutil.rmtree(reference)
    shutil.copytree(store, reference)
    shutil.rmtree(reference / _TRI)
    _reference(a, reference)
    assert compare_stores(reference, store) == []
    assert chunk_file_differences(reference, store) == []


def _blocks(a, name: str, position: int) -> list[int]:
    """The ``elapsed_s`` block numbers of ``name`` that have a chunk file for the event at ``position``."""
    base = Path(a.analysis_paths.analysis_datatree_zarr) / _TRI / name / "c" / str(position)
    if not base.is_dir():
        return []
    # A deleted chunk leaves its (empty) directories behind, so a block counts only when a file is left under it.
    return sorted(int(p.name) for p in base.iterdir() if any(f.is_file() for f in p.rglob("*")))


def _last_block(a, event_iloc: int) -> int:
    """The block holding the event's last source step, from the source and not from the store under test."""
    pp = a.process
    _starts, step, axis = pp._timeseries_axis()
    _source, index = pp._gridded_source_steps(_scen(a, event_iloc), _MODE, event_iloc, step, axis)
    return int(index.max()) // _STEPS_PER_BLOCK


@pytest.mark.parametrize("workers", ["one", "many"])
def test_each_source_step_is_decoded_once_per_event_and_the_group_equals_the_old_reindexed_group(
    golden_extractor, monkeypatch, tmp_path, workers
):
    """Property: consolidating the golden's three events of different lengths decodes each source time step of each
    variable exactly once per event, the lazy padded slice is never evaluated (its only write is the ``compute=False``
    extension), and the group equals the group the old xarray reindex wrote, chunk files included.

    Class: NEW CAPABILITY. Plausible wrong implementations: the landed double evaluation (every step decoded twice:
    the count shows 2), a decode per block (a step on a block edge decoded twice), a write of the padded slice with
    ``compute=True`` (the ``append_zarr`` spy sees it), a buffer laid out one step off (the group differs from the
    reference). Reachability: the real ``consolidate_timeseries``. Both-states anchor: event 1 is cut to four steps,
    so one event is shorter than the axis and two are not. Invocation isolation: one worker (affinity patched to one
    CPU, the serial decode) and the default pool both run, and give the same group.
    Killed by: the four above. Passes under a second correct implementation that decodes through another reader,
    provided each step is read once and the same chunks are written.
    """
    import hhemt.processing_analysis as pa

    cls = pa.TRITONSWMM_analysis_post_processing
    a = _ready(golden_extractor, monkeypatch)
    _rewrite(_own(a, 1), lambda ds: ds.isel(timestep=slice(0, 4)))
    lengths = {i: xr.open_zarr(_own(a, i), consolidated=False).sizes["timestep"] for i in (0, 1, 2)}
    assert lengths[1] == 4 and min(lengths[0], lengths[2]) > 3 * _STEPS_PER_BLOCK, lengths
    if workers == "one":
        monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: {0})

    decoded: dict[str, list[int]] = defaultdict(list)
    per_event: dict[int, dict[str, list[int]]] = {}
    real_decode, real_write = cls._decode_gridded_span, cls._write_gridded_event

    def counting(source, steps, out, scheduler):
        decoded[source.name].extend(int(s) for s in steps)
        return real_decode(source, steps, out, scheduler)

    def spying(self, scen, ts_mode, group, event_iloc, *rest):
        decoded.clear()
        ok = real_write(self, scen, ts_mode, group, event_iloc, *rest)
        per_event[event_iloc] = {name: sorted(steps) for name, steps in decoded.items()}
        return ok

    def never_equal(*_args, **_kwargs):
        raise AssertionError("a gridded slice went through the lazy read-back")

    calls: list[dict] = []
    real_append = pa.append_zarr

    def recording(ds, store, **kwargs):
        calls.append(kwargs)
        return real_append(ds, store, **kwargs)

    with monkeypatch.context() as patched:
        patched.setattr(cls, "_decode_gridded_span", staticmethod(counting))
        patched.setattr(cls, "_write_gridded_event", spying)
        patched.setattr(cls, "_stored_slice_equals", staticmethod(never_equal))
        patched.setattr(pa, "append_zarr", recording)
        a.process.consolidate_timeseries()

    assert sorted(per_event) == [0, 1, 2]
    for event_iloc, steps in per_event.items():
        assert sorted(steps) == ["flood_depth", "max_flood_depth", "unit_discharge_x", "unit_discharge_y"]
        for name, seen in steps.items():
            assert seen == list(range(lengths[event_iloc])), (event_iloc, name, "each step exactly once")
    data_calls = [c for c in calls if "region" not in c]
    assert len(data_calls) == 3 and all(c.get("compute") is False for c in data_calls), data_calls
    _assert_equal_to_reference(a, tmp_path)


def test_an_appended_event_writes_no_chunk_past_its_last_data_block_and_a_missing_variable_reads_nan(
    golden_extractor, monkeypatch, tmp_path
):
    """Property: after an append, an event's chunk files lie only in the blocks from its first step to its last, and a
    variable the event lacks has no chunk for it and reads NaN over the whole axis.

    Class: NEW CAPABILITY. Plausible wrong implementations: padding the event to the full axis with written NaN
    blocks (chunk files then exist past the last data block when the pad is not dropped as empty), writing the
    blocks of the whole axis for the variable the event lacks, or leaving the event's variable out of the
    extension (the group would then be one event short). Reachability: the real ``consolidate_timeseries``.
    Both-states anchor: event 1 (four steps, ends mid-axis) has chunks and a longer event has more of them; the
    lacking variable is carried by the two other events. Control: the last data block named by the SOURCE has a
    chunk file, so an implementation that writes nothing fails here and not only at the equality.
    Killed by: the three above. Passes under a second correct implementation that writes the same blocks in another
    order.
    """
    a = _ready(golden_extractor, monkeypatch)
    _rewrite(_own(a, 1), lambda ds: ds.isel(timestep=slice(0, 4)))
    _rewrite(_own(a, 2), lambda ds: ds.drop_vars("unit_discharge_y"))
    a.process.consolidate_timeseries()

    stored = _group(a)
    assert [int(v) for v in stored["event_iloc"].values] == [0, 1, 2]
    last = _last_block(a, 1)
    blocks = _blocks(a, "flood_depth", 1)
    assert blocks and max(blocks) == last, (blocks, last)
    assert last < _last_block(a, 0), "control: the longer event reaches a block the shorter one does not"
    assert _blocks(a, "unit_discharge_y", 2) == [], "a variable the event lacks writes no block on an append"
    assert bool(stored["unit_discharge_y"].sel(event_iloc=2).isnull().all())
    assert bool(stored["unit_discharge_y"].sel(event_iloc=0).notnull().any()), "control: the other events carry it"
    _assert_equal_to_reference(a, tmp_path)


def test_a_shorter_event_rewritten_over_a_longer_stale_slice_leaves_no_stale_chunk_and_the_check_covers_the_tail(
    golden_extractor, monkeypatch, tmp_path
):
    """Property: an event consolidated at its full length and then cut to a PREFIX of itself is found different by the
    check (the blocks that hold its data are equal; only the tail differs), is rewritten, and afterwards has no chunk
    file past its new last block and equals the group the old path writes for the cut source.

    Class: NEW CAPABILITY. Plausible wrong implementations: a read-back of the data-bearing blocks only (it reads the
    prefix, finds it equal and keeps the stale tail), a rewrite that writes the data blocks and clears nothing (the
    stale chunks stay), and a clearing that does not remove the chunk file. Reachability: two real
    ``consolidate_timeseries`` runs on one store. Both-states anchor: before the second run the stale tail holds
    finite values (asserted) and the plan says ``rewrite``; after it the tail is NaN and the plan says ``verified``.
    Killed by: the three above. Passes under a second correct implementation that rewrites the whole event.
    """
    a = _ready(golden_extractor, monkeypatch)
    a.process.consolidate_timeseries()
    cut_blocks = 3
    cut = cut_blocks * _STEPS_PER_BLOCK
    assert _last_block(a, 1) > cut_blocks, "the event must run well past the cut"
    before = _group(a)["flood_depth"].sel(event_iloc=1).isel(elapsed_s=slice(cut + 1, None))
    assert bool(before.notnull().any()), "control: the stale tail holds values"

    _rewrite(_own(a, 1), lambda ds: ds.isel(timestep=slice(0, cut)))
    pp = a.process
    starts, step, axis = pp._timeseries_axis()
    plan = pp._plan_timeseries_write(_scen(a, 1), _MODE, _TRI, 1, starts[1], step, axis, False)
    assert plan[0] == "rewrite", "the check must read the tail, where the stale chunks are"
    a.process.consolidate_timeseries()

    assert max(_blocks(a, "flood_depth", 1)) == _last_block(a, 1) == cut // _STEPS_PER_BLOCK
    assert bool(_group(a)["flood_depth"].sel(event_iloc=1).isel(elapsed_s=slice(cut + 1, None)).isnull().all())
    plan = pp._plan_timeseries_write(_scen(a, 1), _MODE, _TRI, 1, starts[1], step, axis, False)
    assert plan[0] == "verified"
    _assert_equal_to_reference(a, tmp_path)
