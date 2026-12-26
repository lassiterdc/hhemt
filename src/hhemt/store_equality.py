"""Equality of two zarr stores, group by group, array by array.

``compare_stores`` is the gate a change to the series consolidation must pass: it reports one sentence per difference
between two stores and returns an empty list when they are equal. ``chunk_file_differences`` lists, beside it, the
chunk files present in one store and not the other and the chunk files whose bytes differ.

Both read a store opened unindexed (``use_consolidated=False``), so a store with no consolidated index (one inside a
``deferred_consolidation`` block, or one an allocation has just invalidated) is compared as it stands on disk.
"""

from __future__ import annotations

import filecmp
import itertools
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import zarr

#: Documents a store keeps beside its chunk files; they are metadata, never chunks.
_METADATA_DOCUMENTS = frozenset({"zarr.json", ".zarray", ".zattrs", ".zgroup", ".zmetadata"})


def _describe(path: str) -> str:
    return f"group {path!r}" if path else "the root group"


def _canonical(value: Any) -> str:
    """A text form of a JSON-like value in which equal values (NaN included) are equal text."""
    return json.dumps(value, sort_keys=True, default=str)


def _codecs(array: zarr.Array) -> str:
    """The codec pipeline of ``array`` as canonical text, whichever zarr format the store uses."""
    metadata = array.metadata.to_dict()
    if "codecs" in metadata:
        return _canonical(metadata["codecs"])
    return _canonical({key: metadata.get(key) for key in ("compressor", "filters")})


def _read_unit(array: zarr.Array) -> tuple[int, ...]:
    """The shape of the stored pieces of ``array``: its shard shape when it is sharded, else its chunk shape."""
    return tuple(array.shards or array.chunks)


def _regions(shape: tuple[int, ...], unit: tuple[int, ...]):
    """Every stored piece of an array of ``shape`` as a tuple of slices, in storage order."""
    if not shape:
        yield (Ellipsis,)
        return
    counts = [-(-size // step) if size else 0 for size, step in zip(shape, unit, strict=True)]
    for index in itertools.product(*(range(n) for n in counts)):
        yield tuple(
            slice(i * step, min((i + 1) * step, size)) for i, step, size in zip(index, unit, shape, strict=True)
        )


def _walk(group: zarr.Group, path: str = "") -> tuple[dict[str, zarr.Group], dict[str, zarr.Array]]:
    """Every group and every array under ``group``, keyed by their path from the store root."""
    groups: dict[str, zarr.Group] = {path: group}
    arrays: dict[str, zarr.Array] = {}
    for name, array in group.arrays():
        arrays[f"{path}/{name}" if path else name] = array
    for name, child in group.groups():
        child_groups, child_arrays = _walk(child, f"{path}/{name}" if path else name)
        groups.update(child_groups)
        arrays.update(child_arrays)
    return groups, arrays


def _open(store: str | Path) -> zarr.Group:
    return zarr.open_group(str(store), mode="r", use_consolidated=False)


def _dimension_names(array: zarr.Array) -> tuple[str, ...] | None:
    """The dimension names of ``array``: the format 3 field, else a format 2 array's ``_ARRAY_DIMENSIONS`` attr."""
    names = getattr(array.metadata, "dimension_names", None)
    if names is None:
        names = array.attrs.get("_ARRAY_DIMENSIONS")
    return tuple(names) if isinstance(names, (list, tuple)) else None


def _array_differences(path: str, a: zarr.Array, b: zarr.Array) -> list[str]:
    """The sentences naming how array ``path`` differs between the two stores, values last."""
    found: list[str] = []
    shape_a, shape_b = tuple(a.shape), tuple(b.shape)
    if shape_a != shape_b:
        found.append(f"Array {path!r} has shape {shape_a} in the first store and {shape_b} in the second.")
    dims_a, dims_b = _dimension_names(a), _dimension_names(b)
    if dims_a != dims_b:
        found.append(f"Array {path!r} has dims {dims_a} in the first store and {dims_b} in the second.")
    if str(a.dtype) != str(b.dtype):
        found.append(f"Array {path!r} has dtype {a.dtype} in the first store and {b.dtype} in the second.")
    if tuple(a.chunks) != tuple(b.chunks) or (a.shards or None) != (b.shards or None):
        found.append(
            f"Array {path!r} has chunk shape {tuple(a.chunks)} (shards {a.shards}) in the first store "
            f"and {tuple(b.chunks)} (shards {b.shards}) in the second."
        )
    if _codecs(a) != _codecs(b):
        found.append(f"Array {path!r} has codecs {_codecs(a)} in the first store and {_codecs(b)} in the second.")
    if _canonical(a.attrs.asdict()) != _canonical(b.attrs.asdict()):
        found.append(
            f"Array {path!r} has attrs {_canonical(a.attrs.asdict())} in the first store "
            f"and {_canonical(b.attrs.asdict())} in the second."
        )
    if repr(a.fill_value) != repr(b.fill_value):
        found.append(
            f"Array {path!r} has fill value {a.fill_value!r} in the first store and {b.fill_value!r} in the second."
        )
    if shape_a == shape_b and str(a.dtype) == str(b.dtype):
        found.extend(_value_differences(path, a, b))
    return found


def _value_differences(path: str, a: zarr.Array, b: zarr.Array) -> list[str]:
    """One sentence when the values of array ``path`` differ, read one stored piece at a time."""
    from hhemt.processing_analysis import TRITONSWMM_analysis_post_processing

    equal = TRITONSWMM_analysis_post_processing._arrays_equal
    differing = 0
    first: tuple[slice, ...] | None = None
    for region in _regions(tuple(a.shape), _read_unit(a)):
        if not equal(np.asarray(a[region]), np.asarray(b[region])):
            differing += 1
            first = first or region
    if not differing:
        return []
    assert first is not None  # set with the first differing block
    where = "the whole array" if first == (Ellipsis,) else f"the block starting at {tuple(s.start for s in first)}"
    return [
        f"Array {path!r} holds different values in {differing} block(s) of the first store and the second, "
        f"the first of them {where}."
    ]


def compare_stores(a: str | Path, b: str | Path) -> list[str]:
    """One sentence per difference between the zarr stores ``a`` and ``b``; an empty list when they are equal.

    Per group the comparison covers the member groups and arrays present on each side, the group's attrs, and for
    every array its dims, dtype, shape, chunk (and shard) shape, codecs, attrs and fill value; the values of an
    array present in both with the same shape and dtype are then compared one stored piece at a time, NaN-aware
    (``_arrays_equal``), so no array larger than one chunk or shard is read whole. Both stores are opened without
    their consolidated index.
    """
    groups_a, arrays_a = _walk(_open(a))
    groups_b, arrays_b = _walk(_open(b))
    found: list[str] = []
    for path in sorted(groups_a.keys() | groups_b.keys()):
        if path not in groups_b:
            found.append(f"{_describe(path).capitalize()} is in the first store and missing from the second.")
        elif path not in groups_a:
            found.append(f"{_describe(path).capitalize()} is in the second store and missing from the first.")
        elif _canonical(groups_a[path].attrs.asdict()) != _canonical(groups_b[path].attrs.asdict()):
            found.append(
                f"{_describe(path).capitalize()} has attrs {_canonical(groups_a[path].attrs.asdict())} in the first "
                f"store and {_canonical(groups_b[path].attrs.asdict())} in the second."
            )
    for path in sorted(arrays_a.keys() | arrays_b.keys()):
        if path not in arrays_b:
            found.append(f"Array {path!r} is in the first store and missing from the second.")
        elif path not in arrays_a:
            found.append(f"Array {path!r} is in the second store and missing from the first.")
        else:
            found.extend(_array_differences(path, arrays_a[path], arrays_b[path]))
    return found


def _chunk_keys(store: str | Path) -> set[str]:
    """The path, relative to ``store``, of every chunk file in it (every file that is not a metadata document)."""
    root = Path(store)
    return {
        Path(directory, name).relative_to(root).as_posix()
        for directory, _, names in os.walk(root)
        for name in names
        if name not in _METADATA_DOCUMENTS
    }


def chunk_file_differences(a: str | Path, b: str | Path) -> list[str]:
    """The chunk keys present in one store and not the other, and the keys present in both whose bytes differ.

    A chunk key is the path of a chunk file relative to the store root. One sentence per key, in key order.
    """
    keys_a, keys_b = _chunk_keys(a), _chunk_keys(b)
    found: list[str] = []
    for key in sorted(keys_a - keys_b):
        found.append(f"Chunk {key!r} is in the first store and missing from the second.")
    for key in sorted(keys_b - keys_a):
        found.append(f"Chunk {key!r} is in the second store and missing from the first.")
    for key in sorted(keys_a & keys_b):
        if not filecmp.cmp(Path(a, key), Path(b, key), shallow=False):
            found.append(f"Chunk {key!r} holds different bytes in the first store and the second.")
    return found
