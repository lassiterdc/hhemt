"""Reviewer checks of the HDF5 arm of the zero-user-info scan (chunk 1a.1, DR-1 to DR-5).

Properties pinned, all decided by the file's own structure and never by data content:

* A numeric dataset's STORED payload that spells a producer value is not refused (contiguous, chunked,
  chunked and deflated, any numeric kind, a userblock of 0 or 512 bytes, bare or inside a zip, tar or gzip).
* The same text in any non-numeric region (attributes, names, strings, compound and fixed-length string
  datasets, compact payload, userblock, trailing bytes) IS refused, in every one of those forms.
* A member h5py cannot open, or a missing ``chunk_iter``, falls back to scanning the bytes.
* ``_blocks_outside`` forms no match across a withheld span and loses none across a block boundary.

SOLVER-FREE: real HDF5 files over ``tmp_path`` and the real ``scan_binary_member``; nothing is compiled or run.
Producer-looking values are built from fragments, never written as literals (the repository's anonymization
guard scans this file).
"""

from __future__ import annotations

import gzip
import io
import logging
import tarfile
import zipfile
from pathlib import Path

import h5py
import numpy as np
import pytest

from hhemt.bundle import _reprex_gate as G

PLANTED = "/" + "home" + "/" + "someone" + "/" + "data"
ADDRESS = "someone" + "@" + "example" + "." + "invalid"
#: Text that both layer-(a) classes refuse, followed by filler so the payload is not mostly the text.
_TEXT = (" " + PLANTED + " " + ADDRESS + " " + "x" * 64).encode()
_PATH_CLASS = "per-user absolute path pattern"


@pytest.fixture(autouse=True)
def _no_private_list(monkeypatch):
    monkeypatch.delenv("HHEMT_REPREX_BLOCKLIST", raising=False)


def _scan(raw_or_handle, member: str = "m.nc") -> set[str]:
    """The set of layer-(a) classes the real ``scan_binary_member`` reports for the member."""
    handle = io.BytesIO(raw_or_handle) if isinstance(raw_or_handle, bytes) else raw_or_handle
    scanner = G.ZeroUserInfoScanner.for_consume()
    G.scan_binary_member(scanner, member, handle)
    return {_klass(hit) for hit in scanner.hits}


def _klass(hit) -> str:
    """The hit's class name, without the "(value not shown)" suffix the hit's detail carries."""
    return hit.detail.removesuffix(" (value not shown)")


def _control(raw: bytes) -> set[str]:
    """What the whole-member text scan says about ``raw``: proves the instrument sees the text in these bytes."""
    scanner = G.ZeroUserInfoScanner.for_consume()
    scanner.record("m.nc", raw)
    return {_klass(hit) for hit in scanner.hits}


def _spelled() -> np.ndarray:
    """A float64 array whose bytes ARE the text (built, never sampled)."""
    raw = _TEXT + b"\0" * (-len(_TEXT) % 8)
    return np.frombuffer(raw, dtype="<f8").copy()


_BOTH = _control(_TEXT)


def _build(path: Path, *, layout: str, userblock: int = 0, dtype: str = "<f8", extra=None) -> bytes:
    """One HDF5 file with a ``payload`` dataset that spells the text, laid out as ``layout``."""
    data = _spelled()
    if dtype != "<f8":
        data = data.view(dtype)
    with h5py.File(path, "w", userblock_size=userblock) as hdf:
        if layout == "contiguous":
            hdf.create_dataset("payload", data=data)
        elif layout == "chunked":
            hdf.create_dataset("payload", data=data, chunks=(len(data),))
        elif layout == "chunked-many":
            hdf.create_dataset("payload", data=data, chunks=(max(1, len(data) // 5),))
        elif layout == "deflated":
            hdf.create_dataset("payload", data=data, chunks=(len(data),), compression="gzip")
        else:
            raise AssertionError(layout)
        if extra is not None:
            extra(hdf)
    return path.read_bytes()


_LAYOUTS = [
    ("contiguous", "<f8", True),
    ("chunked", "<f8", True),
    ("chunked-many", "<f8", True),
    ("chunked", "<i4", True),
    ("contiguous", "<u2", True),
    ("deflated", "<f8", False),
]


@pytest.mark.parametrize("userblock", [0, 512])
@pytest.mark.parametrize(("layout", "dtype", "visible"), _LAYOUTS)
def test_payload_that_spells_producer_values_is_not_refused(tmp_path, layout, dtype, visible, userblock):
    """Property: the stored payload of a numeric dataset is withheld, wherever the file puts it.

    Both-states anchor: the control scan of the same bytes hits (where the text is visible in the file), the
    arm does not. Killed by: a span that is off by the userblock, or any scan of the numeric payload.
    """
    raw = _build(tmp_path / "m.nc", layout=layout, userblock=userblock, dtype=dtype)
    if visible:
        assert _control(raw) == _BOTH
    assert _scan(raw) == set()


@pytest.mark.parametrize("userblock", [0, 512, 4096])
@pytest.mark.parametrize("layout", ["contiguous", "chunked"])
def test_reported_span_is_exactly_the_stored_payload(tmp_path, layout, userblock):
    """Property: the span the helper returns covers the payload bytes and nothing outside them.

    Reads the file at the returned span and compares with the array's own bytes, so a span shifted by a
    userblock, or one that is too wide or too narrow, fails. (An unfiltered single chunk stores the array verbatim.)
    """
    data = _spelled()
    raw = _build(tmp_path / "m.nc", layout=layout, userblock=userblock)
    spans = G._hdf5_numeric_payload_spans(io.BytesIO(raw))
    assert spans is not None
    assert len(spans) == 1
    start, end = spans[0]
    assert raw[start:end] == data.tobytes()


_PLANTS = {
    "global attribute": lambda hdf: hdf.attrs.__setitem__("history", PLANTED),
    "dataset attribute": lambda hdf: hdf["payload"].attrs.__setitem__("history", PLANTED),
    "vlen string dataset": lambda hdf: hdf.create_dataset("s", data=[PLANTED], dtype=h5py.string_dtype()),
    "fixed-length bytes dataset": lambda hdf: hdf.create_dataset("b", data=np.array([PLANTED.encode()], dtype="S64")),
    "char array of one-byte cells": lambda hdf: hdf.create_dataset(
        "c", data=np.frombuffer(PLANTED.encode(), dtype="S1")
    ),
    "compound with a string member": lambda hdf: hdf.create_dataset(
        "k", data=np.array([(1, PLANTED.encode())], dtype=[("n", "<i4"), ("s", "S64")])
    ),
    "address in a group name": lambda hdf: hdf.create_group(ADDRESS),
}


@pytest.mark.parametrize("userblock", [0, 512])
@pytest.mark.parametrize("layout", ["contiguous", "chunked", "deflated"])
@pytest.mark.parametrize("plant", sorted(_PLANTS))
def test_text_outside_the_numeric_payload_is_refused(tmp_path, plant, layout, userblock):
    """Property: the same member, with the producer value placed in a region that is not numeric payload, refuses.

    The unplanted twin (above) is clean, so the hit is attributable to the plant. Killed by: a span too wide,
    a walk that forgets a region.
    """
    raw = _build(tmp_path / "m.nc", layout=layout, userblock=userblock, extra=_PLANTS[plant])
    assert _scan(raw) != set()


def test_text_in_the_userblock_is_refused(tmp_path):
    """The userblock is outside every dataset: text written there refuses."""
    path = tmp_path / "m.nc"
    _build(path, layout="contiguous", userblock=512)
    with open(path, "r+b") as fh:
        fh.write(PLANTED.encode())
    assert _PATH_CLASS in _scan(path.read_bytes())


def test_text_after_the_last_object_is_refused(tmp_path):
    """Bytes appended after the file's last object are outside every dataset: they refuse."""
    raw = _build(tmp_path / "m.nc", layout="chunked")
    assert _scan(raw) == set()
    assert _PATH_CLASS in _scan(raw + b"\0" * 16 + PLANTED.encode())


def test_compact_layout_payload_is_refused(tmp_path):
    """A COMPACT uint8 dataset keeps its payload inside the object header, so it is scanned (DR-2)."""
    path = tmp_path / "m.nc"
    text = PLANTED.encode()
    with h5py.File(path, "w") as hdf:
        dcpl = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
        dcpl.set_layout(h5py.h5d.COMPACT)
        space = h5py.h5s.create_simple((len(text),))
        did = h5py.h5d.create(hdf.id, b"compact", h5py.h5t.NATIVE_UINT8, space, dcpl)
        h5py.Dataset(did)[...] = np.frombuffer(text, dtype="u1")
    assert _PATH_CLASS in _scan(path.read_bytes())


_KIND_TABLE = [
    ("<i4", True),
    ("<u8", True),
    ("<f4", True),
    ("<c16", True),
    ("?", True),
    ("S16", False),
    ("O-vlen", False),
    ("compound", False),
]


@pytest.mark.parametrize(("kind", "withheld"), _KIND_TABLE, ids=[k for k, _ in _KIND_TABLE])
def test_only_numeric_kinds_contribute_a_span(tmp_path, kind, withheld):
    """Property: a span exists for the numeric kinds and for no other kind (the complement is scanned)."""
    path = tmp_path / "m.nc"
    with h5py.File(path, "w") as hdf:
        if kind == "O-vlen":
            hdf.create_dataset("d", data=["a", "bb"], dtype=h5py.string_dtype())
        elif kind == "compound":
            hdf.create_dataset("d", data=np.zeros(4, dtype=[("n", "<i4"), ("s", "S8")]))
        else:
            hdf.create_dataset("d", data=np.ones(64, dtype=kind))
    spans = G._hdf5_numeric_payload_spans(io.BytesIO(path.read_bytes()))
    assert spans is not None
    assert bool(spans) is withheld


# ---------------------------------------------------------------------------------------
# Containers: the nested (spooled) path
# ---------------------------------------------------------------------------------------


def _zip(raw: bytes) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("in/w.nc", raw)
    return buf.getvalue()


def _tar(raw: bytes) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tf:
        info = tarfile.TarInfo("w.nc")
        info.size = len(raw)
        tf.addfile(info, io.BytesIO(raw))
    return buf.getvalue()


_WRAPS = {"zip": _zip, "tar": _tar, "gzip": gzip.compress, "bare": lambda raw: raw}


@pytest.mark.parametrize("userblock", [0, 512])
@pytest.mark.parametrize("wrap", sorted(_WRAPS))
def test_member_inside_a_container_is_decided_the_same_way(tmp_path, wrap, userblock):
    """Property: the verdict does not depend on how the member is wrapped."""
    clean = _build(tmp_path / "a.nc", layout="chunked", userblock=userblock)
    planted = _build(tmp_path / "b.nc", layout="chunked", userblock=userblock, extra=_PLANTS["global attribute"])
    assert _scan(_WRAPS[wrap](clean), member="c.bin") == set()
    assert _PATH_CLASS in _scan(_WRAPS[wrap](planted), member="c.bin")


def test_a_spool_that_rolls_to_disk_and_many_blocks_decide_the_same_way(tmp_path, monkeypatch):
    """With a tiny block size the spool (64 blocks) rolls to disk and each gap spans several blocks."""
    monkeypatch.setattr(G, "_BLOCK_BYTES", 4096)
    big = np.zeros(80_000, dtype="<f8")  # 640 KB of payload, above the 256 KB spool limit
    big[: len(_spelled())] = _spelled()

    def build(path: Path, plant: bool) -> bytes:
        with h5py.File(path, "w") as hdf:
            hdf.create_dataset("payload", data=big, chunks=(8_000,))
            hdf.create_dataset("pad", data=np.arange(50_000, dtype="<i8"))
            if plant:
                hdf.attrs["history"] = PLANTED
        return path.read_bytes()

    assert _scan(gzip.compress(build(tmp_path / "a.nc", False))) == set()
    assert _PATH_CLASS in _scan(gzip.compress(build(tmp_path / "b.nc", True)))


# ---------------------------------------------------------------------------------------
# Fail-closed arms
# ---------------------------------------------------------------------------------------


def test_a_member_h5py_cannot_open_is_scanned_whole(tmp_path):
    """A truncated member that h5py refuses is scanned whole, so its payload text refuses as before."""
    raw = _build(tmp_path / "m.nc", layout="contiguous")
    truncated = raw[: len(raw) - 16]
    with pytest.raises(OSError):
        h5py.File(io.BytesIO(truncated), "r")
    assert G._hdf5_numeric_payload_spans(io.BytesIO(truncated)) is None
    assert _scan(truncated) == _BOTH


def test_a_signature_without_a_file_behind_it_is_scanned_whole():
    """The signature followed by filler is not an HDF5 file: the whole member is scanned."""
    raw = G._HDF5_SIGNATURE + b"\0" * 200 + PLANTED.encode()
    assert _scan(raw) == {_PATH_CLASS}


def test_a_chunked_dataset_whose_chunks_cannot_be_listed_is_scanned_and_warned(tmp_path, monkeypatch, caplog):
    """Without ``chunk_iter`` the payload is scanned (fail closed) and one warning names the count."""
    raw = _build(tmp_path / "m.nc", layout="chunked")
    monkeypatch.setattr(G, "_chunk_spans", lambda _dataset_id: None)
    with caplog.at_level(logging.WARNING, logger=G.logger.name):
        assert _scan(raw) == _BOTH
    warned = [r.getMessage() for r in caplog.records if "could not be located" in r.getMessage()]
    assert warned == ["1 numeric HDF5 dataset(s) could not be located; their bytes are scanned"]


def test_chunk_spans_without_chunk_iter_is_none_and_not_an_error():
    """A dataset id with no ``chunk_iter`` (an h5py built on an old HDF5) yields None, never an exception."""

    class NoChunkIter:
        pass

    assert G._chunk_spans(NoChunkIter()) is None


# ---------------------------------------------------------------------------------------
# The format-agnostic seam
# ---------------------------------------------------------------------------------------


def test_merge_spans_sorts_merges_and_drops_empty():
    assert G._merge_spans([(10, 20), (0, 5), (5, 8), (15, 30), (40, 40), (50, 49)]) == [(0, 8), (10, 30)]
    assert G._merge_spans([]) == []


@pytest.mark.parametrize("block", [8, 33, 64, 4096])
def test_blocks_outside_loses_no_match_across_a_block_boundary_and_forms_none_across_a_span(monkeypatch, block):
    """Property: a needle wholly inside a gap is found whatever the block size; one split by a span is not.

    The expectation is computed from the gaps (the data with each span cut out), not from the implementation.
    """
    monkeypatch.setattr(G, "_BLOCK_BYTES", block)
    needle = b"NEEDLE-0123456789"
    overlap = len(needle)
    fill = bytes(b for b in range(1, 200) if b != 0xAA)  # never the span's byte
    for offset in range(0, 40):
        data = (fill * 2)[:offset] + needle + (fill * 3)[: 300 - offset - len(needle)]
        data += b"\xaa" * 100 + fill * 2  # the span is (300, 400)
        assert any(needle in b for b in G._blocks_outside(io.BytesIO(data), [(300, 400)], overlap))
    head, tail = needle[:6], needle[6:]
    data = fill + head + b"\xaa" * 100 + tail + fill
    spans = [(len(fill) + len(head), len(fill) + len(head) + 100)]
    assert not any(needle in b for b in G._blocks_outside(io.BytesIO(data), spans, overlap))
    assert not any(b"\xaa" in b for b in G._blocks_outside(io.BytesIO(data), spans, overlap))
    data = fill + b"\xaa" * 100 + fill + needle
    assert any(needle in b for b in G._blocks_outside(io.BytesIO(data), [(len(fill), len(fill) + 100)], overlap))


@pytest.mark.parametrize(
    ("offset", "expected"),
    [(0, 0), (512, 512), (1024, 1024), (2048, 2048), (768, None), (100, None)],
)
def test_superblock_is_found_only_at_the_offsets_the_format_allows(offset, expected):
    raw = b"\0" * offset + G._HDF5_SIGNATURE + b"\0" * 64
    assert G._hdf5_superblock_offset(io.BytesIO(raw)) == expected


@pytest.mark.parametrize("raw", [b"", b"\x89HDF", b"\0" * 5000])
def test_no_superblock_in_a_short_or_unrelated_member(raw):
    assert G._hdf5_superblock_offset(io.BytesIO(raw)) is None


def test_rename_is_complete():
    """AC-C1-2 as a behaviour: the old name is gone and the shared set is the numeric kinds."""
    assert not hasattr(G, "_V2_" + "SKIPPED_KINDS")
    assert frozenset("biufcMm") == G._NUMERIC_PAYLOAD_KINDS


# ---------------------------------------------------------------------------------------
# DR-8: the error boundary of the structure inspection (amend round)
# ---------------------------------------------------------------------------------------

_STRUCTURE_ERRORS = [OSError, KeyError, RuntimeError, OverflowError, ValueError, UnicodeDecodeError]


def _raiser(exc_type, message: str):
    """A callable that raises ``exc_type`` carrying ``message`` (a UnicodeDecodeError takes its own arguments)."""

    def raise_it(*_args, **_kwargs):
        if exc_type is UnicodeDecodeError:
            raise UnicodeDecodeError("utf-8", message.encode(), 0, 1, "invalid start byte")
        raise exc_type(message)

    return raise_it


def _fallback_warnings(caplog) -> list[str]:
    return [r.getMessage() for r in caplog.records if "scanned whole" in r.getMessage()]


@pytest.mark.parametrize("exc_type", _STRUCTURE_ERRORS)
@pytest.mark.parametrize("where", ["open", "visit"])
def test_a_structure_error_from_h5py_scans_the_member_whole_with_one_warning_and_no_message(
    tmp_path, monkeypatch, caplog, exc_type, where
):
    """Property: each of the five error types, out of the open or out of the visit, falls back to the whole scan.

    The raised message carries the planted path, so the warning is checked to name the class and never the message.
    A TypeError is NOT in this list (see the propagation test below).
    """
    raw = _build(tmp_path / "m.nc", layout="chunked")
    if where == "open":
        monkeypatch.setattr(h5py, "File", _raiser(exc_type, PLANTED))
    else:
        monkeypatch.setattr(G, "_chunk_spans", _raiser(exc_type, PLANTED))
    with caplog.at_level(logging.WARNING, logger=G.logger.name):
        assert G._hdf5_numeric_payload_spans(io.BytesIO(raw)) is None
        assert _scan(raw) == _BOTH
    warned = _fallback_warnings(caplog)
    assert len(warned) == 2  # one per call above, so exactly one per fallback
    assert all(exc_type.__name__ in w for w in warned)
    assert PLANTED not in caplog.text
    assert not any("could not be located" in r.getMessage() for r in caplog.records)


@pytest.mark.parametrize(
    "spans", [[(0, 10**30)], [(-1, 8)], [(20, 10)], [(10, 10**30)]], ids=["past-end", "negative", "inverted", "far"]
)
def test_a_located_span_outside_the_member_scans_it_whole_with_one_warning(tmp_path, monkeypatch, caplog, spans):
    """Property: a span that is not ``0 <= start <= end <= size`` is a damaged structure, never trusted."""
    raw = _build(tmp_path / "m.nc", layout="chunked")
    monkeypatch.setattr(G, "_chunk_spans", lambda _dataset_id: spans)
    with caplog.at_level(logging.WARNING, logger=G.logger.name):
        assert _scan(raw) == _BOTH
    assert _fallback_warnings(caplog) == [
        "HDF5 structure could not be read (span outside member); the member is scanned whole"
    ]


def test_a_span_ending_exactly_at_the_end_of_the_member_is_accepted(tmp_path, monkeypatch):
    """The bound is inclusive: a span that ends at the member's size is valid and is withheld."""
    raw = _build(tmp_path / "m.nc", layout="chunked")
    monkeypatch.setattr(G, "_chunk_spans", lambda _dataset_id: [(len(raw) - 8, len(raw))])
    assert G._hdf5_numeric_payload_spans(io.BytesIO(raw)) == [(len(raw) - 8, len(raw))]


@pytest.mark.parametrize("exc_type", [TypeError, AttributeError, IndexError, AssertionError, NameError])
def test_an_unrelated_error_inside_the_inspection_propagates(tmp_path, monkeypatch, exc_type):
    """Property: an implementation defect is not hidden by the fallback (the rule that bounds the catch)."""
    raw = _build(tmp_path / "m.nc", layout="chunked")
    monkeypatch.setattr(G, "_chunk_spans", _raiser(exc_type, "defect"))
    with pytest.raises(exc_type):
        _scan(raw)


def test_a_structure_error_raised_by_the_helpers_own_phase_2_logic_propagates(tmp_path, monkeypatch):
    """Phase 2 (the merge) is outside the ``try``: even a caught TYPE raised there is a defect and propagates."""
    raw = _build(tmp_path / "m.nc", layout="chunked")
    monkeypatch.setattr(G, "_merge_spans", _raiser(RuntimeError, "defect"))
    with pytest.raises(RuntimeError):
        _scan(raw)


def test_a_type_error_from_one_datasets_dtype_is_absorbed_and_its_bytes_are_scanned(tmp_path, monkeypatch):
    """The one kept narrow arm: an inexpressible dtype leaves the dataset not provably numeric, so it is scanned."""
    raw = _build(tmp_path / "m.nc", layout="chunked")

    def bad_dtype(_self):
        raise TypeError("no numpy equivalent")

    monkeypatch.setattr(h5py.Dataset, "dtype", property(bad_dtype))
    assert G._hdf5_numeric_payload_spans(io.BytesIO(raw)) == []
    assert _scan(raw) == _BOTH


def test_damaged_members_never_raise_and_a_fallback_equals_the_whole_member_scan(tmp_path):
    """Deterministic byte-flip sweep (seeded): the real h5py raises the real error types; none escapes.

    A member whose helper returned None must give exactly the verdict of the whole-member text scan; one whose
    helper returned spans must raise nothing. The sweep must reach the fallback at least once, or it proves nothing.
    """
    import random

    base = _build(tmp_path / "m.nc", layout="chunked-many", extra=_PLANTS["global attribute"])
    rng = random.Random(5)
    fell_back = 0
    for _ in range(300):
        damaged = bytearray(base)
        for _flip in range(rng.choice([1, 2, 4])):
            damaged[rng.randrange(min(len(damaged), 6000))] ^= rng.randrange(1, 256)
        damaged = bytes(damaged)
        spans = G._hdf5_numeric_payload_spans(io.BytesIO(damaged))
        if spans is None:
            fell_back += 1
            assert _scan(damaged) == _control(damaged)
    assert fell_back > 0
