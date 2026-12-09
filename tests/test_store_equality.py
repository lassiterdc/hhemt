"""AC-K-1: ``compare_stores`` and ``chunk_file_differences`` over small zarr stores built in a temporary folder."""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pytest
import xarray as xr
import zarr

from hhemt.store_equality import chunk_file_differences, compare_stores

GROUP = "tseries"


def _dataset() -> xr.Dataset:
    depth = np.arange(4 * 6 * 3, dtype="float64").reshape(4, 6, 3)
    depth[1, 2, 1] = np.nan
    return xr.Dataset(
        {
            "depth": (("event_iloc", "elapsed_s", "x"), depth, {"units": "m"}),
            "peak": (("event_iloc",), np.array([1.0, 2.0, 3.0, 4.0])),
        },
        coords={"event_iloc": np.arange(4), "elapsed_s": np.arange(6) * 60.0, "x": np.arange(3)},
    )


def _write(
    path: Path, ds: xr.Dataset | None = None, *, chunks: tuple[int, int, int] = (1, 3, 3), compressors=None
) -> Path:
    ds = _dataset() if ds is None else ds
    encoding = {"depth": {"chunks": chunks}}
    if compressors is not None:
        encoding["depth"]["compressors"] = compressors
    ds.to_zarr(path, group=GROUP, mode="w", consolidated=False, zarr_format=3, encoding=encoding)
    return path


@pytest.fixture
def pair(tmp_path: Path) -> tuple[Path, Path]:
    first = _write(tmp_path / "a.zarr")
    second = tmp_path / "b.zarr"
    shutil.copytree(first, second)
    return first, second


def _depth_chunk(store: Path) -> Path:
    return next(p for p in sorted((store / GROUP / "depth" / "c").rglob("*")) if p.is_file())


def test_a_store_and_its_copy_are_equal(pair):
    first, second = pair
    assert compare_stores(first, second) == []
    assert chunk_file_differences(first, second) == []


def test_a_store_with_a_consolidated_index_equals_the_same_store_without_one(pair):
    first, second = pair
    zarr.consolidate_metadata(str(second))
    assert compare_stores(first, second) == []


def test_a_changed_value_is_one_difference(pair):
    first, second = pair
    arr = zarr.open_array(str(second), path=f"{GROUP}/depth", mode="r+")
    arr[0, 0, 0] = 999.0
    found = compare_stores(first, second)
    assert len(found) == 1 and "depth" in found[0] and "different values" in found[0]


def test_a_nan_replaced_by_a_number_is_one_difference(pair):
    first, second = pair
    arr = zarr.open_array(str(second), path=f"{GROUP}/depth", mode="r+")
    assert np.isnan(arr[1, 2, 1])
    arr[1, 2, 1] = 0.0
    found = compare_stores(first, second)
    assert len(found) == 1 and "different values" in found[0]


def test_nan_on_both_sides_is_not_a_difference(pair):
    first, second = pair
    arr = zarr.open_array(str(second), path=f"{GROUP}/depth", mode="r+")
    arr[1, 2, 1] = np.nan
    assert compare_stores(first, second) == []


def test_a_changed_attr_is_one_difference(pair):
    first, second = pair
    zarr.open_array(str(second), path=f"{GROUP}/depth", mode="r+").attrs["units"] = "ft"
    found = compare_stores(first, second)
    assert len(found) == 1 and "attrs" in found[0] and "depth" in found[0]


def test_a_changed_chunk_shape_is_one_difference(tmp_path):
    first = _write(tmp_path / "a.zarr", chunks=(1, 3, 3))
    second = _write(tmp_path / "b.zarr", chunks=(1, 2, 3))
    found = compare_stores(first, second)
    assert len(found) == 1 and "chunk shape" in found[0] and "depth" in found[0]


def test_a_changed_codec_is_one_difference(tmp_path):
    first = _write(tmp_path / "a.zarr", compressors=zarr.codecs.ZstdCodec(level=0))
    second = _write(tmp_path / "b.zarr", compressors=zarr.codecs.ZstdCodec(level=5))
    found = compare_stores(first, second)
    assert len(found) == 1 and "codecs" in found[0] and "depth" in found[0]


def test_a_missing_variable_is_one_difference(tmp_path):
    first = _write(tmp_path / "a.zarr")
    second = _write(tmp_path / "b.zarr", _dataset().drop_vars("peak"))
    found = compare_stores(first, second)
    assert len(found) == 1 and "peak" in found[0] and "missing from the second" in found[0]
    assert compare_stores(second, first)[0].endswith("missing from the first.")


def test_a_missing_group_is_named(pair):
    first, second = pair
    shutil.rmtree(second / GROUP)
    found = compare_stores(first, second)
    assert any(f"group {GROUP!r}" in sentence.lower() for sentence in found)


def test_a_removed_chunk_key_is_named(pair):
    first, second = pair
    removed = _depth_chunk(second)
    key = removed.relative_to(second).as_posix()
    removed.unlink()
    found = chunk_file_differences(first, second)
    assert found == [f"Chunk {key!r} is in the first store and missing from the second."]


def test_a_changed_chunk_is_named(pair):
    first, second = pair
    changed = _depth_chunk(second)
    key = changed.relative_to(second).as_posix()
    changed.write_bytes(changed.read_bytes() + b"\x00")
    found = chunk_file_differences(first, second)
    assert found == [f"Chunk {key!r} holds different bytes in the first store and the second."]


def test_metadata_documents_are_not_chunks(pair):
    first, second = pair
    (second / GROUP / "depth" / "zarr.json").write_text("{}", encoding="utf-8")
    assert chunk_file_differences(first, second) == []
