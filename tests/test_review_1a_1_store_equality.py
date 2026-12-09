"""Reviewer probes of ``compare_stores`` and ``chunk_file_differences`` beyond the coder's AC-K-1 cases."""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr
import zarr

from hhemt.store_equality import chunk_file_differences, compare_stores

GROUP = "tseries"


def _ds() -> xr.Dataset:
    depth = np.arange(4 * 6 * 3, dtype="float64").reshape(4, 6, 3)
    return xr.Dataset(
        {
            "depth": (("event_iloc", "elapsed_s", "x"), depth, {"units": "m"}),
            "peak": (("event_iloc",), np.array([1.0, 2.0, 3.0, 4.0])),
        },
        coords={"event_iloc": np.arange(4), "elapsed_s": np.arange(6) * 60.0, "x": np.arange(3)},
    )


def _write(path: Path, ds: xr.Dataset | None = None, *, fmt: int = 3, chunks=(1, 3, 3), group=GROUP) -> Path:
    ds = _ds() if ds is None else ds
    enc = {"depth": {"chunks": chunks}} if "depth" in ds else {}
    ds.to_zarr(path, group=group, mode="w", consolidated=False, zarr_format=fmt, encoding=enc)
    return path


def _copy(first: Path, tmp_path: Path) -> Path:
    second = tmp_path / "b.zarr"
    shutil.copytree(first, second)
    return second


@pytest.mark.parametrize("fmt", [2, 3])
def test_both_zarr_formats_copy_equal_and_one_changed_value(tmp_path, fmt):
    first = _write(tmp_path / "a.zarr", fmt=fmt)
    second = _copy(first, tmp_path)
    assert compare_stores(first, second) == []
    zarr.open_array(str(second), path=f"{GROUP}/depth", mode="r+")[2, 3, 1] = -1.0
    found = compare_stores(first, second)
    assert len(found) == 1 and "different values" in found[0]


def test_changed_dimension_names_alone_is_one_difference(tmp_path):
    first = _write(tmp_path / "a.zarr")
    renamed = _ds().rename({"x": "y"})
    second = _write(tmp_path / "b.zarr", renamed)
    found = compare_stores(first, second)
    assert any("dims" in s and "depth" in s for s in found)


def test_changed_dtype_is_reported_once_without_value_noise(tmp_path):
    first = _write(tmp_path / "a.zarr")
    ds = _ds()
    ds["peak"] = ds["peak"].astype("float32")
    second = _write(tmp_path / "b.zarr", ds)
    found = compare_stores(first, second)
    assert len(found) == 1 and "dtype" in found[0] and "peak" in found[0]


def test_changed_shape_is_reported_once_without_value_noise(tmp_path):
    first = _write(tmp_path / "a.zarr")
    second = _write(tmp_path / "b.zarr", _ds().isel(event_iloc=slice(0, 3)))
    found = compare_stores(first, second)
    assert any("shape" in s and "depth" in s for s in found)
    assert not any("different values" in s for s in found)


def test_same_values_different_chunking_is_exactly_one_difference(tmp_path):
    first = _write(tmp_path / "a.zarr", chunks=(1, 3, 3))
    second = _write(tmp_path / "b.zarr", chunks=(4, 6, 3))
    found = compare_stores(first, second)
    assert len(found) == 1 and "chunk shape" in found[0]


def test_changed_fill_value_is_one_difference(tmp_path):
    for name, fill in (("a.zarr", 0.0), ("b.zarr", -9999.0)):
        zarr.create_array(str(tmp_path / name), name="v", shape=(4,), chunks=(2,), dtype="float64", fill_value=fill)
    found = compare_stores(tmp_path / "a.zarr", tmp_path / "b.zarr")
    assert any("fill value" in sentence and "'v'" in sentence for sentence in found)


def test_changed_group_attrs_is_one_difference(tmp_path):
    first = _write(tmp_path / "a.zarr")
    second = _copy(first, tmp_path)
    zarr.open_group(str(second), path=GROUP, mode="r+").attrs["title"] = "x"
    found = compare_stores(first, second)
    assert len(found) == 1 and "attrs" in found[0]


def test_changed_root_attrs_is_one_difference(tmp_path):
    first = _write(tmp_path / "a.zarr")
    second = _copy(first, tmp_path)
    zarr.open_group(str(second), mode="r+").attrs["title"] = "x"
    found = compare_stores(first, second)
    assert len(found) == 1 and "root group" in found[0]


def test_changed_coordinate_value_is_one_difference(tmp_path):
    first = _write(tmp_path / "a.zarr")
    second = _copy(first, tmp_path)
    zarr.open_array(str(second), path=f"{GROUP}/elapsed_s", mode="r+")[2] = 7.0
    found = compare_stores(first, second)
    assert len(found) == 1 and "elapsed_s" in found[0]


def test_extra_variable_in_second_names_the_first_as_lacking_it(tmp_path):
    first = _write(tmp_path / "a.zarr", _ds().drop_vars("peak"))
    second = _write(tmp_path / "b.zarr")
    found = compare_stores(first, second)
    assert len(found) == 1 and "peak" in found[0] and "missing from the first" in found[0]


def test_missing_nested_group_is_named_in_both_directions(tmp_path):
    first = _write(tmp_path / "a.zarr")
    _ds().to_zarr(first, group="other/inner", mode="w", consolidated=False, zarr_format=3)
    second = _copy(first, tmp_path)
    shutil.rmtree(second / "other" / "inner")
    found = compare_stores(first, second)
    assert any("other/inner" in s and "missing from the second" in s for s in found)
    assert any("other/inner" in s and "missing from the first" in s for s in compare_stores(second, first))


def test_many_differing_blocks_is_still_one_sentence(tmp_path):
    first = _write(tmp_path / "a.zarr")
    second = _copy(first, tmp_path)
    arr = zarr.open_array(str(second), path=f"{GROUP}/depth", mode="r+")
    arr[:] = arr[:] + 1.0
    found = compare_stores(first, second)
    assert len(found) == 1 and "different values" in found[0]


def test_string_datetime_and_nat_columns_compare(tmp_path):
    ds = xr.Dataset(
        {
            "name": (("event_iloc",), np.array(["a", "bb", "ccc"], dtype="<U3")),
            "when": (("event_iloc",), pd.to_datetime(["2020-01-01", None, "2020-01-03"]).values),
        },
        coords={"event_iloc": np.arange(3)},
    )
    first = _write(tmp_path / "a.zarr", ds)
    second = _write(tmp_path / "b.zarr", ds)
    assert compare_stores(first, second) == []
    changed = ds.copy(deep=True)
    changed["name"] = (("event_iloc",), np.array(["a", "bb", "zzz"], dtype="<U3"))
    third = _write(tmp_path / "c.zarr", changed)
    found = compare_stores(first, third)
    assert len(found) == 1 and "name" in found[0]


def test_scalar_and_empty_arrays_compare(tmp_path):
    ds = xr.Dataset(
        {"s": ((), np.float64(3.0)), "e": (("n",), np.zeros(0))},
    )
    first = _write(tmp_path / "a.zarr", ds)
    second = _write(tmp_path / "b.zarr", ds)
    assert compare_stores(first, second) == []
    ds2 = ds.copy(deep=True)
    ds2["s"] = ((), np.float64(4.0))
    third = _write(tmp_path / "c.zarr", ds2)
    found = compare_stores(first, third)
    assert len(found) == 1 and "tseries/s" in found[0]


def test_sharded_arrays_compare_per_shard(tmp_path):
    ds = _ds()
    for name in ("a.zarr", "b.zarr"):
        ds.to_zarr(
            tmp_path / name,
            group=GROUP,
            mode="w",
            consolidated=False,
            zarr_format=3,
            encoding={"depth": {"chunks": (1, 3, 3), "shards": (2, 6, 3)}},
        )
    first, second = tmp_path / "a.zarr", tmp_path / "b.zarr"
    assert compare_stores(first, second) == []
    zarr.open_array(str(second), path=f"{GROUP}/depth", mode="r+")[3, 5, 2] = 1e9
    found = compare_stores(first, second)
    assert len(found) == 1 and "different values" in found[0]


def test_chunk_differences_report_extra_chunk_in_second(tmp_path):
    first = _write(tmp_path / "a.zarr")
    second = _copy(first, tmp_path)
    chunk = next(p for p in sorted((first / GROUP / "depth" / "c").rglob("*")) if p.is_file())
    chunk.unlink()
    found = chunk_file_differences(first, second)
    assert len(found) == 1 and "is in the second store and missing from the first" in found[0]


def test_chunk_differences_ignore_a_consolidated_index(tmp_path):
    first = _write(tmp_path / "a.zarr")
    second = _copy(first, tmp_path)
    zarr.consolidate_metadata(str(second))
    assert chunk_file_differences(first, second) == []


def test_compare_stores_does_not_modify_either_store(tmp_path):
    first = _write(tmp_path / "a.zarr")
    second = _copy(first, tmp_path)

    def snapshot(root: Path):
        return {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file()}

    before = (snapshot(first), snapshot(second))
    compare_stores(first, second)
    chunk_file_differences(first, second)
    assert (snapshot(first), snapshot(second)) == before
