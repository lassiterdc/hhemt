"""The shared consolidated-tree opener leaves object-dtype columns unchunked while chunking every numeric variable.

``open_datatree`` used to call ``xr.open_datatree(..., chunks="auto")``, which raises
``NotImplementedError: Can not use auto rechunking with object dtype`` as soon as any variable of the already-stored
tree has object dtype (a variable-width text column, or a cftime date column decoded by xarray). One such column
anywhere in the tree would stop every consumer from opening it. The opener now opens without chunking and dask-chunks
each non-object variable at its stored chunk shape, leaving object-dtype variables lazy and unchunked and never
coercing them to text.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import dask.array as da
import numpy as np
import pytest
import xarray as xr

from hhemt.processing_analysis import TRITONSWMM_analysis_post_processing


class _Field:
    def __init__(self, value: bool):
        self._value = value

    def get(self) -> bool:
        return self._value


def _post_processing(store: Path, *, consolidated: bool = True) -> SimpleNamespace:
    """A stand-in post-processing object carrying only what ``open_datatree``'s gate and opener read."""
    analysis = SimpleNamespace(
        analysis_paths=SimpleNamespace(analysis_datatree_zarr=store),
        log=SimpleNamespace(datatree_consolidation_complete=_Field(consolidated)),
        _refresh_log=lambda: None,
    )
    return SimpleNamespace(_analysis=analysis)


def _write_object_store(tmp_path: Path) -> Path:
    """A tree holding two object-dtype columns that ``chunks="auto"`` refuses, beside numeric variables."""
    store = tmp_path / "analysis_datatree.zarr"
    root = xr.Dataset(
        {"peak_depth_m": (("event_iloc", "x"), np.arange(6.0).reshape(2, 3))},
        coords={
            "event_iloc": [0, 1],
            "x": [0, 1, 2],
            "event_start_datetime": ("event_iloc", [0, 86400]),
        },
    )
    root["event_start_datetime"].attrs = {
        "units": "seconds since 2020-01-01 00:00:00",
        "calendar": "360_day",
    }
    coupled = xr.Dataset(
        {"flux_m3s": (("step", "edge"), np.arange(6.0).reshape(2, 3))},
        coords={
            "step": [0, 1],
            "edge": [0, 1, 2],
            "node_id": ("step", np.array(["n1", "far_node"], dtype=object)),
        },
    )
    xr.DataTree.from_dict({"/": root, "/coupled": coupled}).to_zarr(store)
    return store


def _write_numeric_store(tmp_path: Path) -> Path:
    store = tmp_path / "analysis_datatree.zarr"
    root = xr.Dataset(
        {"peak_depth_m": (("event_iloc", "x"), np.arange(6.0).reshape(2, 3))},
        coords={"event_iloc": [0, 1], "x": [0, 1, 2]},
    )
    xr.DataTree.from_dict({"/": root}).to_zarr(store)
    return store


def test_open_datatree_leaves_object_columns_unchunked_and_chunks_numeric_variables(tmp_path: Path):
    store = _write_object_store(tmp_path)
    with pytest.raises(NotImplementedError, match="object dtype"):
        xr.open_datatree(store, engine="zarr", consolidated=False, chunks="auto")

    tree = TRITONSWMM_analysis_post_processing.open_datatree(_post_processing(store))

    peak = tree["."].ds["peak_depth_m"]
    assert isinstance(peak.variable._data, da.Array)
    assert peak.chunks is not None
    np.testing.assert_array_equal(peak.values, np.arange(6.0).reshape(2, 3))

    flux = tree["coupled"].ds["flux_m3s"]
    assert isinstance(flux.variable._data, da.Array)
    assert flux.chunks is not None

    node_id = tree["coupled"].ds["node_id"]
    assert node_id.dtype == np.dtype("O")
    assert node_id.chunks is None
    assert not isinstance(node_id.variable._data, da.Array)
    assert list(node_id.values) == ["n1", "far_node"]

    when = tree["."].ds["event_start_datetime"]
    assert when.dtype == np.dtype("O")
    assert when.chunks is None
    assert not isinstance(when.variable._data, da.Array)
    assert np.asarray(when.values).dtype.kind not in "US", "cftime column was coerced to text"
    assert getattr(when.values[0], "calendar", None) == "360_day"
    assert when.values[0].year == 2020


def test_open_datatree_chunks_numeric_variables_of_an_object_free_tree(tmp_path: Path):
    store = _write_numeric_store(tmp_path)
    tree = TRITONSWMM_analysis_post_processing.open_datatree(_post_processing(store))

    peak = tree["."].ds["peak_depth_m"]
    assert isinstance(peak.variable._data, da.Array)
    assert peak.chunks is not None
    np.testing.assert_array_equal(peak.values, np.arange(6.0).reshape(2, 3))
    assert all(v.dtype.kind != "O" for v in tree["."].ds.variables.values())


def test_open_datatree_auto_sizes_finely_stored_numeric_variables(tmp_path: Path):
    """A numeric variable in small zarr chunks opens with dask's automatic chunking, not the stored chunks."""
    store = tmp_path / "analysis_datatree.zarr"
    ds = xr.Dataset(
        {"a": (("t", "x"), np.zeros((200, 150)))},
        coords={"t": np.arange(200), "x": np.arange(150)},
    )
    ds["a"].encoding["chunks"] = (10, 50)
    xr.DataTree.from_dict({"/": ds}).to_zarr(store)

    expected = xr.open_datatree(store, engine="zarr", consolidated=False, chunks="auto")["."].ds["a"].chunks
    tree = TRITONSWMM_analysis_post_processing.open_datatree(_post_processing(store))
    got = tree["."].ds["a"].chunks
    assert [len(c) for c in got] == [len(c) for c in expected]
    assert got == expected


def test_open_datatree_still_refuses_an_unconsolidated_tree(tmp_path: Path):
    store = _write_numeric_store(tmp_path)
    with pytest.raises(ValueError, match="DataTree zarr not present"):
        TRITONSWMM_analysis_post_processing.open_datatree(_post_processing(store, consolidated=False))
