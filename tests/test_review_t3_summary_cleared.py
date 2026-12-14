"""Reviewer test: the per-scenario summary gate honours the model log's summary-clearing record.

No solver, no Snakemake and no analysis tree: ``_summary_usable`` is called on a duck-typed ``self`` that carries
only the model log's ``consolidated_summaries_cleared`` field and a real zarr store on disk.
"""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

from hhemt.process_simulation import TRITONSWMM_sim_post_processing as _PP

_STEM = "TRITONSWMM_SWMM_node_summary"
_OTHER_STEM = "TRITONSWMM_SWMM_link_summary"
_NO_FIELD = object()  # the log carries no such field at all


class _Field:
    def __init__(self, value):
        self._value = value

    def get(self):
        return self._value


class _Log:
    def __init__(self, record):
        if record is not _NO_FIELD:
            self.consolidated_summaries_cleared = _Field(record)


class _Proc:
    """A duck-typed ``self`` for the summary gate."""

    _summary_usable = _PP._summary_usable
    _summary_cleared_done = _PP._summary_cleared_done

    def __init__(self, record):
        self.log = _Log(record)

    def _open(self, f):
        return xr.open_zarr(f, consolidated=False)


def _record(state, *stems):
    return {"state": state, "stems": {s: {"g": ["v"]} for s in stems}}


def _write_store(path):
    xr.Dataset({"v": ("x", np.arange(3.0))}).to_zarr(path, mode="w", consolidated=False)


@pytest.mark.parametrize(
    ("record", "store_present", "expected"),
    [
        (_record("done", _STEM), False, True),
        (_record("done", _STEM, _OTHER_STEM), False, True),
        (None, False, False),
        (_NO_FIELD, False, False),
        (_record("pending", _STEM), False, False),
        (_record("done", _OTHER_STEM), False, False),
        ({"state": "done"}, False, False),
        ({"state": "bogus", "stems": {_STEM: {}}}, False, False),
        (None, True, True),
        (_record("done", _STEM), True, True),
    ],
    ids=[
        "done-names-stem-absent-store",
        "done-names-several-stems-absent-store",
        "no-record-absent-store",
        "no-log-field-absent-store",
        "pending-absent-store",
        "done-names-other-stem-absent-store",
        "malformed-record-no-stems",
        "malformed-record-unknown-state",
        "no-record-present-store",
        "done-record-present-store",
    ],
)
def test_summary_gate_reads_the_clearing_record_when_the_store_is_absent(tmp_path, record, store_present, expected):
    """Property: an absent per-scenario summary store reads as written exactly when the model log holds a well-formed
    ``done`` clearing record naming that store's stem; an absent store with no record, a ``pending`` record, a record
    naming only another stem, or a malformed record fails the gate. A present, openable store passes either way.

    Class: the cross product of record presence, state, stem coverage and well-formedness against store presence.
    Reachability: after a consolidation deletes the store and records ``done``, the workflow re-runs the gate on every
    pass. Why it is required: a gate that returns False for the deleted store re-plans and rebuilds a step whose data
    the consolidated tree already holds. Plausible wrong implementations: ignoring the record (the pre-change gate), or
    accepting any record or any state, which would let a ``pending`` crash or another stem's record mask a missing
    store. Both-states anchor: the ``done``-naming-stem row is True and the no-record row is False on one store path.
    """
    store = tmp_path / f"{_STEM}.zarr"
    if store_present:
        _write_store(store)
    assert _Proc(record)._summary_usable(store) is expected


def test_an_empty_store_directory_without_a_record_still_fails_the_gate(tmp_path):
    """Property: the record does not weaken the openability probe, since a mid-write directory with no record is not
    usable. Class: a store that exists as an empty directory. Why it is required: an interrupted write must still be
    rebuilt."""
    store = tmp_path / f"{_STEM}.zarr"
    store.mkdir()
    assert _Proc(None)._summary_usable(store) is False
