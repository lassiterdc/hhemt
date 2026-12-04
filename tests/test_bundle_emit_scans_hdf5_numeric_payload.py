"""The zero-user-info scan of an HDF5 or NetCDF4 member withholds the stored payload of its numeric datasets only.

``scan_binary_member`` used to read an HDF5 member whole, so a float64 array whose bytes happen to spell an
address or a per-user path refused the emit (a false positive that depends on the data, not on the producer).
The member is now scanned OUTSIDE the stored payload of every dataset whose ``dtype.kind`` is in
``_NUMERIC_PAYLOAD_KINDS`` and nowhere else is withheld: attributes, names, headers, heaps, every non-numeric
dataset, the userblock and any byte the structure does not attribute stay under the scan. A member whose structure
cannot be read, or whose located byte ranges cannot be trusted, is scanned whole. This module pins that contract.

SOLVER-FREE: every case builds real HDF5 and NetCDF4 files in memory or over ``tmp_path`` and calls
``scan_binary_member``, ``_emit_bundle_zip`` or the scanner itself. No case compiles or runs a solver, and the
module uses no ``*_compiled`` or ``synthetic_*_completed`` fixture.

No case depends on a random seed, a data distribution, a file size or a match count: a payload is BUILT to spell
the pattern, and the same member is also scanned whole as the both-states anchor. Producer-looking values are
BUILT FROM FRAGMENTS below, never written as literals, because the repository's anonymization guard scans this
file.

Each test docstring states Property, Class, Reachability, Both-states anchor, Invocation isolated, What kills it,
and a second correct implementation under which it still passes.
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
import xarray as xr

from hhemt.bundle import _reprex_gate as G
from hhemt.bundle._emit import _emit_bundle_zip
from hhemt.exceptions import ProcessingError

# --------------------------------------------------------------------------------------
# Producer-shaped values, built from fragments (see module docstring)
# --------------------------------------------------------------------------------------


def _unix(root: str, user: str, rest: str = "x") -> str:
    """A path under a per-user root, assembled so no literal of the form appears in this file."""
    return "/" + root + "/" + user + "/" + rest


PLANTED = _unix("home", "someone", "data")
ADDRESS = "user" + "@" + "example" + "." + "org"
#: What the numeric payloads below spell: one address, a space, one per-user path.
SPELLED = (ADDRESS + " " + PLANTED).encode()
#: Byte offset of ``SPELLED`` inside a built payload (a payload is NULs around the text).
_SPELLED_AT = 80
BENIGN = "created elsewhere"

#: The failures h5py raises for a damaged member, restated here so an anchor does not move with the code under test.
_H5_ERRORS = (OSError, KeyError, RuntimeError, OverflowError, ValueError)

EMAIL = "email"
PATH = "path"


@pytest.fixture(autouse=True)
def _no_private_list(monkeypatch):
    """Layer (c) off: every case is decided by layer (a), the address and per-user path classes."""
    monkeypatch.delenv("HHEMT_REPREX_BLOCKLIST", raising=False)


def payload_bytes(n_items: int = 400, item_bytes: int = 8) -> bytes:
    """``n_items * item_bytes`` bytes, NUL except for ``SPELLED`` at a fixed offset (built, not sampled)."""
    buf = bytearray(n_items * item_bytes)
    buf[_SPELLED_AT : _SPELLED_AT + len(SPELLED)] = SPELLED
    return bytes(buf)


def _classes(scanner: G.ZeroUserInfoScanner) -> set[str]:
    """The hit classes the scanner recorded, as ``EMAIL`` / ``PATH`` (never a value)."""
    out = set()
    for hit in scanner.hits:
        if "email-address" in hit.detail:
            out.add(EMAIL)
        elif "per-user absolute path" in hit.detail:
            out.add(PATH)
        else:  # pragma: no cover - a class the module does not expect is a failure, not a skip
            raise AssertionError(f"unexpected hit class: {hit.detail}")
    return out


def scan(data: bytes) -> set[str]:
    """The classes ``scan_binary_member`` reports for the member ``data``."""
    scanner = G.ZeroUserInfoScanner.for_consume()
    G.scan_binary_member(scanner, "m.nc", io.BytesIO(data))
    return _classes(scanner)


def whole(data: bytes) -> set[str]:
    """The classes a scan of every byte of ``data`` reports: the both-states anchor and the fail-closed verdict."""
    scanner = G.ZeroUserInfoScanner.for_consume()
    scanner.record("m.nc", data)
    return _classes(scanner)


def build(fn, **file_kwargs) -> bytes:
    """The bytes of an HDF5 file ``fn(file)`` writes into an in-memory ``h5py.File``."""
    buf = io.BytesIO()
    with h5py.File(buf, "w", **file_kwargs) as f:
        fn(f)
    return buf.getvalue()


def damaged_member_bytes() -> bytes:
    """An HDF5 member that h5py OPENS but cannot VISIT, holding a planted per-user path in a global attribute.

    Deterministic, no seed: the 8 bytes at offset +24 of the first ``HEAP`` signature (the local heap's data-segment
    address) are overwritten with 0xFFFFFFFF, which h5py reports as an address overflow while visiting the
    members. The asserts are the anchor that the member is damaged-but-openable and not merely unreadable.
    """

    def write(f):
        f.attrs["history"] = "created in " + PLANTED
        f.create_dataset("v", data=np.arange(4.0))

    data = bytearray(build(write))
    heap = data.find(b"HEAP")
    assert heap >= 0, "unit: a small h5py-written file carries a local heap"
    data[heap + 24 : heap + 32] = (0xFFFFFFFF).to_bytes(8, "little")
    out = bytes(data)
    with h5py.File(io.BytesIO(out), "r") as f:  # opens
        with pytest.raises(_H5_ERRORS):
            f.visititems(lambda _name, _obj: None)  # visiting raises
    return out


def weather_netcdf(path: Path, *, history: str | None = None) -> Path:
    """A NetCDF4 (HDF5) member whose float64 variable stores ``SPELLED``; ``history`` adds that attribute."""
    path.parent.mkdir(parents=True, exist_ok=True)
    values = np.frombuffer(payload_bytes(), dtype="<f8").copy()
    attrs = {} if history is None else {"history": history}
    xr.Dataset({"v": ("x", values)}, attrs=attrs).to_netcdf(path, engine="netcdf4")
    return path


# --------------------------------------------------------------------------------------
# AC-C3-1: a numeric payload spelling an address and a path yields no hit
# --------------------------------------------------------------------------------------


def _float64_contiguous(f):
    f.create_dataset("x", data=np.frombuffer(payload_bytes(), dtype="<f8"))


def _float64_chunked(f):
    f.create_dataset("x", data=np.frombuffer(payload_bytes(), dtype="<f8"), chunks=(100,))


def _float64_chunked_maxshape(f):
    f.create_dataset("x", data=np.frombuffer(payload_bytes(), dtype="<f8"), chunks=(100,), maxshape=(None,))


def _int32_chunked(f):
    f.create_dataset("x", data=np.frombuffer(payload_bytes(800, 4), dtype="<i4"), chunks=(100,))


def _float64_gzip_chunk_written_unfiltered(f):
    """A gzip-declared dataset whose one chunk is written with the filter skipped: stored bytes are the built bytes."""
    dset = f.create_dataset("x", shape=(400,), dtype="<f8", chunks=(400,), compression="gzip")
    dset.id.write_direct_chunk((0,), payload_bytes(), filter_mask=1)


_LAYOUTS = {
    "float64_contiguous": _float64_contiguous,
    "float64_chunked": _float64_chunked,
    "float64_chunked_maxshape": _float64_chunked_maxshape,
    "int32_chunked": _int32_chunked,
    "float64_gzip_chunk_unfiltered": _float64_gzip_chunk_written_unfiltered,
}


def _in_zip(data: bytes) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("in/w.nc", data)
    return buf.getvalue()


def _in_tar(data: bytes) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tf:
        info = tarfile.TarInfo("w.nc")
        info.size = len(data)
        tf.addfile(info, io.BytesIO(data))
    return buf.getvalue()


_CONTAINERS = {"bare": lambda data: data, "zip": _in_zip, "tar": _in_tar, "gzip": gzip.compress}


@pytest.mark.parametrize("container", list(_CONTAINERS))
@pytest.mark.parametrize("layout", list(_LAYOUTS))
def test_numeric_payload_that_spells_an_address_and_a_path_yields_no_hit(layout, container):
    """Property: a numeric dataset whose STORED bytes spell an address and a per-user path yields zero hits, for
        every storage layout (contiguous, chunked, chunked with ``maxshape``, int32 chunked, a gzip-declared chunk
        written with the filter skipped), bare and inside a zip, a tar and a gzip stream.

    Class: REGRESSION - red on the parent, which reads every HDF5 member whole and refuses all of these.
    Reachability: any weather or forcing NetCDF4 a bundle declares as an input holds float arrays; whether their
        bytes spell an address is a property of the data, so the refusal is a false positive on a clean member.
    Both-states anchor: the payload bytes are asserted PRESENT in the member's raw bytes, and a scan of every byte
        of the same member reports BOTH classes, so the zero-hit verdict can only come from withholding the payload.
    Invocation isolated: ``scan_binary_member`` over a fresh scanner and an in-memory handle per case; layer (c) off.
    What kills it: scanning the member whole; withholding by hit count, by member name or by content; failing to
        recurse into a container with the HDF5 arm.
    Second correct implementation: reading the member's own datasets through h5py and scanning only the values of
        non-numeric ones plus the file's attributes.
    """
    member = build(_LAYOUTS[layout])
    assert SPELLED in member, "unit: the built payload is stored verbatim"
    assert whole(member) == {EMAIL, PATH}, "anchor: a whole-member scan finds both classes"
    assert scan(_CONTAINERS[container](member)) == set()


def _many_small_datasets(text: str | None):
    def write(f):
        if text is not None:
            f.attrs["history"] = text
        for i in range(300):
            f.create_dataset(f"d{i:03d}", data=np.arange(8.0) + i)

    return build(write)


@pytest.mark.parametrize("planted", [False, True], ids=["unplanted", "planted_attribute"])
def test_numeric_payload_member_of_300_datasets_gives_the_same_hits_bare_and_nested(planted):
    """Property: a member of 300 small float64 datasets gives the same hits bare, inside a deflated zip and inside
        a gzip stream (correctness only: no time is asserted), with and without a planted attribute.

    Class: REGRESSION for the nested-handle path (a deflated entry is not seekable at constant cost, so the arm
        spools it first); a wrong spool would change what h5py reads, and so the verdict.
    Reachability: a bundle can carry a many-variable NetCDF4 inside an archive.
    Both-states anchor: the planted and unplanted members differ only in one attribute, and the hit set follows it.
    Invocation isolated: ``scan_binary_member`` over a fresh scanner per nesting.
    What kills it: a spool that drops or reorders bytes; a nested arm that scans the compressed bytes.
    Second correct implementation: extracting every container to disk and scanning the extracted member.
    """
    member = _many_small_datasets("created in " + PLANTED if planted else None)
    expected = {PATH} if planted else set()
    assert scan(member) == expected
    assert scan(_in_zip(member)) == expected
    assert scan(gzip.compress(member)) == expected


# --------------------------------------------------------------------------------------
# AC-C3-2: text in every non-numeric region still yields its hit
# --------------------------------------------------------------------------------------


def _global_attribute(text: str) -> bytes:
    def write(f):
        f.attrs["history"] = text
        f.create_dataset("v", data=np.arange(4.0))

    return build(write)


def _dataset_attribute(text: str) -> bytes:
    def write(f):
        f.create_dataset("v", data=np.arange(4.0)).attrs["note"] = text

    return build(write)


def _vlen_string_dataset(text: str) -> bytes:
    def write(f):
        f.create_dataset("s", data=[text], dtype=h5py.string_dtype())

    return build(write)


def _fixed_length_bytes_dataset(text: str) -> bytes:
    def write(f):
        f.create_dataset("s", data=np.array([text.encode()], dtype="S60"))

    return build(write)


def _compound_with_string_member(text: str) -> bytes:
    def write(f):
        rows = np.zeros(3, dtype=[("t", "S60"), ("n", "i4")])
        rows["t"][0] = text.encode()
        f.create_dataset("rows", data=rows)

    return build(write)


def _userblock_text(text: str) -> bytes:
    def write(f):
        f.create_dataset("v", data=np.arange(4.0))

    data = bytearray(build(write, userblock_size=512))
    data[: len(text.encode())] = text.encode()
    return bytes(data)


def _bytes_after_the_last_object(text: str) -> bytes:
    def write(f):
        f.create_dataset("v", data=np.arange(4.0))

    return build(write) + text.encode()


def _compact_uint8_payload(text: str) -> bytes:
    """A COMPACT-layout uint8 dataset: its payload sits inside the object header, so it is never located."""

    def write(f):
        dcpl = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
        dcpl.set_layout(h5py.h5d.COMPACT)
        f.create_dataset("c", data=np.frombuffer(text.encode(), dtype="u1"), dcpl=dcpl)

    return build(write)


_NON_NUMERIC_REGIONS = {
    "global_attribute": _global_attribute,
    "dataset_attribute": _dataset_attribute,
    "vlen_string_dataset": _vlen_string_dataset,
    "fixed_length_bytes_dataset": _fixed_length_bytes_dataset,
    "compound_with_string_member": _compound_with_string_member,
    "userblock": _userblock_text,
    "bytes_after_the_last_object": _bytes_after_the_last_object,
    "compact_uint8_payload": _compact_uint8_payload,
}


@pytest.mark.parametrize("region", list(_NON_NUMERIC_REGIONS))
def test_non_numeric_region_text_still_yields_its_hit(region):
    """Property: a per-user path placed in each region the numeric-payload exclusion does NOT cover (a global
        attribute, a dataset attribute, a variable-length string value, a fixed-length bytes dataset, a compound
        dtype's string member, a 512-byte userblock, bytes after the last object, a compact-layout uint8 payload)
        yields the path hit, and the same member built with benign text yields none.

    Class: REGRESSION for the fail-closed rule (a byte leaves the scan only with positive proof; every other byte
        is scanned). A walk that read a fixed list of regions would miss the ones it forgot.
    Reachability: producer tools write paths into ``history``, attribute values, string variables and the file
        tail; a MATLAB v7.3 file carries a userblock.
    Both-states anchor: the planted text is asserted PRESENT in the member's raw bytes, and the benign build of the
        same layout is asserted clean.
    Invocation isolated: ``scan_binary_member`` over a fresh scanner and an in-memory handle per region.
    What kills it: withholding anything but numeric stored payload; withholding a whole dataset or an object header.
    Second correct implementation: scanning each region through h5py's own readers (attributes, names, string values).
    """
    build_region = _NON_NUMERIC_REGIONS[region]
    planted = build_region("created in " + PLANTED)
    assert PLANTED.encode() in planted, "unit: the text is stored verbatim in this region"
    assert scan(planted) == {PATH}
    assert scan(build_region(BENIGN)) == set()


def test_non_numeric_text_beside_a_numeric_payload_reports_the_text_class_only():
    """Property: a member holding a global attribute with a per-user path AND a numeric payload spelling an address
        reports the path class and not the address class: the hit is the planted text's, never the payload's.

    Class: REGRESSION (the two regions are told apart inside one member).
    Reachability: a weather file with a ``history`` attribute and ordinary float arrays.
    Both-states anchor: a whole-member scan of the same bytes reports both classes.
    Invocation isolated: one member, one fresh scanner.
    What kills it: withholding the attribute with the payload; scanning the payload with the attribute.
    Second correct implementation: scanning attributes through h5py and never reading the numeric payload at all.
    """

    def write(f):
        f.attrs["history"] = "created in " + PLANTED
        f.create_dataset("x", data=np.frombuffer(payload_bytes(), dtype="<f8"), chunks=(100,))

    member = build(write)
    assert whole(member) == {EMAIL, PATH}
    assert scan(member) == {PATH}


# --------------------------------------------------------------------------------------
# AC-C3-3: the helper fails closed
# --------------------------------------------------------------------------------------


def _warnings(caplog) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.name == G.logger.name and r.levelno == logging.WARNING]


def _planted_member_with_payload() -> bytes:
    """A member with a planted per-user path in an attribute and a chunked numeric payload spelling an address."""

    def write(f):
        f.attrs["history"] = "created in " + PLANTED
        f.create_dataset("x", data=np.frombuffer(payload_bytes(), dtype="<f8"), chunks=(100,))

    return build(write)


def test_fail_closed_truncated_member_is_scanned_whole_and_hits_as_before(caplog):
    """Property: a member truncated so h5py cannot open it is scanned whole: the helper returns None, the verdict
        equals the whole-member verdict (the planted path is found), and ONE warning per fallback names the failure
        class and no member text.

    Class: REGRESSION for DR-2/DR-8 (an unreadable structure falls back to today's verdict, not to a pass).
    Reachability: a bundle input can be a partial copy of a NetCDF4 file.
    Both-states anchor: the intact member opens and gives a span list; the truncated bytes do not open (asserted by
        opening them with h5py) and give None.
    Invocation isolated: one in-memory handle per member; ``caplog`` scoped to the gate's logger.
    What kills it: a helper that returns an empty span list on failure (a silent pass); one that raises.
    Second correct implementation: re-reading the member as a plain file whenever h5py raises.
    """
    intact = _global_attribute("created in " + PLANTED)
    assert G._hdf5_numeric_payload_spans(io.BytesIO(intact)) is not None
    truncated = intact[: len(intact) // 2]
    assert PLANTED.encode() in truncated, "unit: the planted text survives the truncation"
    with pytest.raises(_H5_ERRORS):
        h5py.File(io.BytesIO(truncated), "r")
    with caplog.at_level(logging.WARNING, logger=G.logger.name):
        assert G._hdf5_numeric_payload_spans(io.BytesIO(truncated)) is None
        assert scan(truncated) == whole(truncated) == {PATH}
    messages = _warnings(caplog)
    assert len(messages) == 2, "one warning per fallback (the helper ran twice above)"
    assert all("scanned whole" in m and PLANTED not in m for m in messages)


def test_fail_closed_signature_then_garbage_and_an_address_is_scanned_whole():
    """Property: a member that is the HDF5 signature, then NUL garbage, then an address is recognised as HDF5, h5py
        cannot open it, and it is scanned whole: the address is found.

    Class: REGRESSION for DR-2 (a recognised member whose structure cannot be read is never withheld from).
    Reachability: a corrupt or hostile input that carries the signature.
    Both-states anchor: the same bytes without the signature are an opaque binary and give the same verdict.
    Invocation isolated: one in-memory handle per member.
    What kills it: treating a recognised signature as proof that its payload is numeric.
    Second correct implementation: refusing any member that carries the signature and does not open.
    """
    member = G._HDF5_SIGNATURE + b"\x00" * 200 + ADDRESS.encode()
    assert G._hdf5_superblock_offset(io.BytesIO(member)) == 0
    assert scan(member) == whole(member) == {EMAIL}
    assert scan(member[len(G._HDF5_SIGNATURE) :]) == {EMAIL}


def test_fail_closed_without_chunk_iter_scans_the_chunked_payload_and_warns_once(monkeypatch, caplog):
    """Property: when ``_chunk_spans`` reports no chunk listing (h5py built on an HDF5 without ``chunk_iter``), a
        chunked numeric dataset is scanned over its payload: the address in it is found, nothing raises, and one
        warning counts the datasets that could not be located.

    Class: REGRESSION for DR-4 (a missing capability is never a silent loss of the fix, and never a crash).
    Reachability: an environment built outside the declared bounds (a conda h5py linked to HDF5 1.12.2).
    Both-states anchor: the unpatched helper withholds the payload (no hit) on the same member.
    Invocation isolated: ``monkeypatch`` replaces ``G._chunk_spans`` for this test only.
    What kills it: treating an unlocated dataset as numeric and withholding it; raising on the missing attribute.
    Second correct implementation: probing ``hasattr(h5py.h5d.DatasetID, 'chunk_iter')`` once at import.
    """

    def write(f):
        f.create_dataset("x", data=np.frombuffer(payload_bytes(), dtype="<f8"), chunks=(100,))

    member = build(write)
    assert scan(member) == set()
    monkeypatch.setattr(G, "_chunk_spans", lambda _dataset_id: None)
    with caplog.at_level(logging.WARNING, logger=G.logger.name):
        assert scan(member) == {EMAIL, PATH}
    messages = _warnings(caplog)
    assert len(messages) == 1 and messages[0].startswith("1 numeric HDF5 dataset(s) could not be located")


def test_userblock_member_is_recognised_and_its_numeric_payload_is_withheld():
    """Property: a member whose superblock sits at offset 512 (a userblock) is recognised as HDF5 although it does
        not begin with the signature, and the numeric payload spelling an address and a path is withheld.

    Class: REGRESSION for DR-1 point 1 (a ``head.startswith(signature)`` test misses a MATLAB v7.3 file).
    Reachability: a MATLAB v7.3 MAT-file carries a 512-byte userblock.
    Both-states anchor: the member's first 8 bytes are NOT the signature, and a whole-member scan finds both classes.
    Invocation isolated: one in-memory handle.
    What kills it: recognising only offset 0; withholding nothing for a userblock member.
    Second correct implementation: recognising by trying ``h5py.File`` on every opaque binary member.
    """

    def write(f):
        f.create_dataset("x", data=np.frombuffer(payload_bytes(), dtype="<f8"))

    member = build(write, userblock_size=512)
    assert not member.startswith(G._HDF5_SIGNATURE)
    assert G._hdf5_superblock_offset(io.BytesIO(member)) == 512
    assert whole(member) == {EMAIL, PATH}
    assert scan(member) == set()


def test_fail_closed_damaged_but_openable_member_is_scanned_whole_and_does_not_raise(caplog):
    """Property: a member h5py opens but cannot visit (the local heap's data-segment address overwritten), holding a
        planted per-user path in a global attribute, is scanned whole and refused as before, instead of raising;
        ONE warning per fallback names the exception class and no member text.

    Class: REGRESSION for DR-8 (the built helper let RuntimeError, OverflowError and ValueError escape from h5py).
    Reachability: a bundle input damaged in transit; about one in ten single-byte flips of a small file raised.
    Both-states anchor: ``damaged_member_bytes`` asserts, by opening the member with h5py, that it opens and that
        visiting it raises; the whole-member scan of the same bytes gives the verdict the scan must equal.
    Invocation isolated: deterministic bytes (``bytes.find(b"HEAP")``, no seed); one in-memory handle.
    What kills it: an ``except`` narrower than the five types; catching around the helper's own logic as well.
    Second correct implementation: catching every h5py error type through a base class if h5py had one.
    """
    member = damaged_member_bytes()
    with caplog.at_level(logging.WARNING, logger=G.logger.name):
        assert G._hdf5_numeric_payload_spans(io.BytesIO(member)) is None
        assert scan(member) == whole(member) == {PATH}
    messages = _warnings(caplog)
    assert len(messages) == 2 and all("scanned whole" in m and PLANTED not in m for m in messages)
    assert all("RuntimeError" in m for m in messages), "the warning names the failure class"


def test_fail_closed_span_past_the_member_size_makes_the_helper_return_none(monkeypatch, caplog):
    """Property: when ``_chunk_spans`` returns a span past the member's size (a damaged header naming an address far
        beyond the end), the helper returns None and the whole-member verdict stands (both classes found), with ONE
        warning per fallback that says the span lay outside the member.

    Class: REGRESSION for DR-8 point 2 (the live ``_gap_blocks`` raised ``OverflowError`` out of ``handle.seek``).
    Reachability: a damaged chunk index can report an offset past the end of the file.
    Both-states anchor: the unpatched helper returns a span list and withholds the payload (only the path remains).
    Invocation isolated: ``monkeypatch`` replaces ``G._chunk_spans`` for this test only.
    What kills it: using located spans without checking them against the member's size.
    Second correct implementation: clamping each span to the member size instead of refusing the list.
    """
    member = _planted_member_with_payload()
    assert scan(member) == {PATH}
    monkeypatch.setattr(G, "_chunk_spans", lambda _dataset_id: [(10, 2**62)])
    with caplog.at_level(logging.WARNING, logger=G.logger.name):
        assert G._hdf5_numeric_payload_spans(io.BytesIO(member)) is None
        assert scan(member) == whole(member) == {EMAIL, PATH}
    messages = _warnings(caplog)
    assert len(messages) == 2 and all("span outside member" in m for m in messages)


def _chunked_x_and_plain_y(f):
    f.create_dataset("x", data=np.frombuffer(payload_bytes(), dtype="<f8"), chunks=(100,))
    f.create_dataset("y", data=np.arange(4.0))


def test_fail_closed_dtype_typeerror_scans_that_dataset_and_raises_nothing(monkeypatch):
    """Property: when h5py raises ``TypeError`` from ``Dataset.dtype`` for one chunked numeric dataset (an HDF5 type
        class numpy cannot express), that dataset is treated as not provably numeric: its payload is scanned, the
        address in it is found, and nothing raises.

    Class: REGRESSION for DR-8 point 1 (the narrow ``obj.dtype.kind`` arm; dropping it makes the member raise).
    Reachability: an HDF5 type class h5py has no numpy equivalent for. The patch exercises the routing; a real
        file that reaches it is unconfirmed, as the Design records.
    Both-states anchor: the unpatched member withholds the same payload (no hit).
    Invocation isolated: ``monkeypatch`` replaces ``h5py.Dataset.dtype`` for this test only, raising for ``/x``.
    What kills it: an arm that lets the TypeError propagate; one that withholds the dataset.
    Second correct implementation: catching the TypeError at the visit callback and scanning the whole dataset's range.
    """
    member = build(_chunked_x_and_plain_y)
    assert scan(member) == set()
    original = h5py.Dataset.dtype

    def dtype(self):
        if self.name == "/x":
            raise TypeError("No NumPy equivalent for TypeTimeID exists")
        return original.fget(self)

    monkeypatch.setattr(h5py.Dataset, "dtype", property(dtype))
    assert scan(member) == {EMAIL, PATH}


def test_fail_closed_typeerror_in_chunk_spans_propagates(monkeypatch):
    """Property: a ``TypeError`` raised inside ``_chunk_spans`` (a defect in the toolkit's own code, not a damaged
        member) propagates out of the scan; it is not turned into a whole-member verdict.

    Class: REGRESSION for DR-8 (an implementation defect is not hidden by the fallback). The two TypeErrors are
        told apart by SITE: the dtype arm wraps one expression and nothing else.
    Reachability: any future edit to the helper that introduces a bug.
    Both-states anchor: the same member scans clean (no raise) when ``_chunk_spans`` is not patched.
    Invocation isolated: ``monkeypatch`` replaces ``G._chunk_spans`` for this test only.
    What kills it: a catch-all around phase 1 that includes ``TypeError``.
    Second correct implementation: re-raising any exception whose innermost traceback frame is outside h5py.
    """
    member = build(_chunked_x_and_plain_y)
    assert scan(member) == set()

    def boom(_dataset_id):
        raise TypeError("injected defect")

    monkeypatch.setattr(G, "_chunk_spans", boom)
    with pytest.raises(TypeError, match="injected defect"):
        scan(member)


# --------------------------------------------------------------------------------------
# AC-C3-4: the emit reaches the same verdict
# --------------------------------------------------------------------------------------


def _scanner() -> G.ZeroUserInfoScanner:
    return G.ZeroUserInfoScanner.for_consume()


def test_emit_passes_a_netcdf_weather_member_whose_numeric_payload_spells_an_address_and_refuses_a_planted_history(
    tmp_path,
):
    """Property: ``_emit_bundle_zip`` over a staging tree holding a NetCDF4 weather member whose numeric payload
        spells an address and a path passes; the same tree with a per-user path in a ``history`` attribute refuses,
        naming ``external/weather.nc`` and never the value.

    Class: REGRESSION - red on the parent, which refuses the unplanted member (a false positive).
    Reachability: the real emit calls ``scan_binary_member`` for every NUL-sniffed declared input.
    Both-states anchor: the payload is asserted present in the member's raw bytes and found by a whole-member scan;
        the two trees differ only in the ``history`` attribute.
    Invocation isolated: ``_emit_bundle_zip`` over a fresh staging tree per case; layer (c) off.
    What kills it: scanning the NetCDF4 member whole; skipping the member; withholding its attributes.
    Second correct implementation: reading global attributes through xarray for a known format.
    """
    clean = tmp_path / "clean" / "staging"
    member = weather_netcdf(clean / "external" / "weather.nc")
    assert SPELLED in member.read_bytes()
    assert whole(member.read_bytes()) == {EMAIL, PATH}
    scanner = _scanner()
    _emit_bundle_zip(clean, tmp_path / "ok.zip", scanner=scanner)
    assert scanner.hits == [] and (tmp_path / "ok.zip").exists()

    planted = tmp_path / "planted" / "staging"
    weather_netcdf(planted / "external" / "weather.nc", history="created in " + PLANTED)
    with pytest.raises(ProcessingError) as info:
        _emit_bundle_zip(planted, tmp_path / "refused.zip", scanner=_scanner())
    assert "external/weather.nc" in str(info.value) and PLANTED not in str(info.value)
    assert "per-user absolute path" in str(info.value) and "email-address" not in str(info.value)


def test_emit_refuses_a_damaged_openable_member_with_a_processing_error_naming_it(tmp_path):
    """Property: ``_emit_bundle_zip`` over a staging tree holding the damaged-but-openable member as
        ``external/weather.nc`` raises ``ProcessingError`` naming that member, never a raw ``RuntimeError``.

    Class: REGRESSION for DR-8 (the built helper's raw ``RuntimeError`` reached the emit, which has no handler).
    Reachability: a declared input damaged in transit.
    Both-states anchor: ``damaged_member_bytes`` asserts that h5py opens the member and raises on visiting it; the
        refusal is the whole-member verdict (the planted path class).
    Invocation isolated: ``_emit_bundle_zip`` over a fresh staging tree; deterministic bytes.
    What kills it: an exception boundary narrower than the five types; one that hides the failure as a pass.
    Second correct implementation: refusing any member h5py cannot visit, with the same member name in the message.
    """
    staging = tmp_path / "staging"
    (staging / "external").mkdir(parents=True)
    (staging / "external" / "weather.nc").write_bytes(damaged_member_bytes())
    with pytest.raises(ProcessingError) as info:
        _emit_bundle_zip(staging, tmp_path / "refused.zip", scanner=_scanner())
    assert "external/weather.nc" in str(info.value) and PLANTED not in str(info.value)
    assert "per-user absolute path" in str(info.value)
