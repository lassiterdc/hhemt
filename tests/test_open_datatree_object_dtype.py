"""Reviewer checks of the shared consolidated-tree opener on object-dtype columns (AC-E1-1)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import xarray as xr

from hhemt.processing_analysis import TRITONSWMM_analysis_post_processing


class _Field:
    def get(self) -> bool:
        return True


def _open(store: Path) -> xr.DataTree:
    analysis = SimpleNamespace(
        analysis_paths=SimpleNamespace(analysis_datatree_zarr=store),
        log=SimpleNamespace(datatree_consolidation_complete=_Field()),
        _refresh_log=lambda: None,
    )
    return TRITONSWMM_analysis_post_processing.open_datatree(SimpleNamespace(_analysis=analysis))


def test_object_text_and_cftime_columns_open_and_numeric_data_is_readable(tmp_path: Path):
    store = tmp_path / "analysis_datatree.zarr"
    root = xr.Dataset(
        {"depth": (("event_iloc", "x"), np.arange(6.0).reshape(2, 3))},
        coords={"event_iloc": [0, 1], "x": [0, 1, 2], "event_start_datetime": ("event_iloc", [0, 1])},
    )
    root["event_start_datetime"].attrs = {"units": "hours since 2021-03-04", "calendar": "noleap"}
    coupled = xr.Dataset(
        {"flux": (("step", "edge"), np.ones((2, 2)))},
        coords={"step": [0, 1], "edge": np.array(["west", "east"], dtype=object)},
    )
    xr.DataTree.from_dict({"/": root, "/coupled": coupled}).to_zarr(store)

    tree = _open(store)
    assert list(tree["coupled"].ds["edge"].values) == ["west", "east"]
    assert tree["."].ds["event_start_datetime"].values[1].hour == 1
    np.testing.assert_array_equal(tree["coupled"].ds["flux"].values, np.ones((2, 2)))


def test_fixed_width_text_column_round_trips_unicode_dtype(tmp_path: Path):
    store = tmp_path / "analysis_datatree.zarr"
    names = np.asarray(["a", "long_node_name"], dtype="<U14")
    ds = xr.Dataset({"v": (("node_id",), [1.0, 2.0])}, coords={"node_id": names})
    xr.DataTree.from_dict({"/": ds}).to_zarr(store)

    got = _open(store)["."].ds["node_id"]
    assert got.dtype.kind == "U"
    assert list(got.values) == ["a", "long_node_name"]


def test_numeric_variable_chunk_count_matches_automatic_chunking_for_finely_stored_arrays(tmp_path: Path):
    """A variable stored in tiny zarr chunks must still open with automatic (coalesced) dask chunks."""
    store = tmp_path / "analysis_datatree.zarr"
    ds = xr.Dataset(
        {"a": (("t", "x"), np.zeros((2000, 1500)))},
        coords={"t": np.arange(2000), "x": np.arange(1500)},
    )
    ds["a"].encoding["chunks"] = (10, 50)
    xr.DataTree.from_dict({"/": ds}).to_zarr(store)

    expected = xr.open_datatree(store, engine="zarr", consolidated=False, chunks="auto")["."].ds["a"].chunks
    got = _open(store)["."].ds["a"].chunks
    assert [len(c) for c in got] == [len(c) for c in expected]
