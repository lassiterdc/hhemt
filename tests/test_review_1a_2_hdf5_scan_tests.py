"""Reviewer pins for chunk 1a.2: gaps the coder's HDF5 numeric-payload tests leave open (DR-7, DR-8).

SOLVER-FREE: byte scans over in-memory HDF5 members only; no solver compile or run, no ``*_compiled`` or
``synthetic_*_completed`` fixture.

Producer-looking values are built from fragments (the anonymization guard scans every tracked file).
"""

from __future__ import annotations

import io
import logging

import h5py
import pytest

from hhemt.bundle import _reprex_gate as G
from tests.test_bundle_emit_scans_hdf5_numeric_payload import (
    ADDRESS,
    EMAIL,
    PATH,
    PLANTED,
    _chunked_x_and_plain_y,
    _classes,
    build,
    damaged_member_bytes,
    scan,
    whole,
)


@pytest.fixture(autouse=True)
def _no_private_list(monkeypatch):
    monkeypatch.delenv("HHEMT_REPREX_BLOCKLIST", raising=False)


def _warnings(caplog) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.name == G.logger.name and r.levelno == logging.WARNING]


@pytest.mark.parametrize("exc_type", [OSError, KeyError, RuntimeError, OverflowError, ValueError, UnicodeDecodeError])
def test_each_of_the_five_structure_errors_from_the_visit_falls_back_to_a_whole_scan(monkeypatch, caplog, exc_type):
    """Property: every type of DR-8's tuple (UnicodeDecodeError rides on ValueError) raised by h5py while visiting a
        member makes the helper return None, log one warning naming the TYPE and no message text, and the member
        is scanned whole (the address and path inside the numeric payload are then found).

    Class: REGRESSION for DR-8 point 1 (the boundary is by type; each type of the tuple is a plausible h5py raise).
    Reachability: one-to-four-byte flips of a member raise RuntimeError, OverflowError or ValueError out of h5py.
    Both-states anchor: unpatched, the same member withholds the payload (no hit).
    Invocation isolated: ``monkeypatch`` replaces ``h5py.File.visititems`` for this test only.
    What kills it: dropping any single type from the tuple (the coder's cases only pin RuntimeError and OSError).
    Second correct implementation: catching the five types through a tuple built elsewhere.
    """
    member = build(_chunked_x_and_plain_y)
    assert scan(member) == set()

    def boom(self, func):
        if exc_type is UnicodeDecodeError:
            raise UnicodeDecodeError("utf-8", b"\xff", 0, 1, "reason " + PLANTED)
        raise exc_type("reason " + PLANTED)

    monkeypatch.setattr(h5py.File, "visititems", boom)
    with caplog.at_level(logging.WARNING, logger=G.logger.name):
        assert G._hdf5_numeric_payload_spans(io.BytesIO(member)) is None
        assert scan(member) == whole(member) == {EMAIL, PATH}
    messages = _warnings(caplog)
    assert len(messages) == 2 and all(exc_type.__name__ in m and "scanned whole" in m for m in messages)
    assert all(PLANTED not in m and "reason" not in m for m in messages), "no exception text from the member"


@pytest.mark.parametrize("exc_type", [TypeError, AttributeError, IndexError, AssertionError, NameError, ImportError])
def test_a_defect_class_exception_from_the_phase_one_visit_propagates(monkeypatch, exc_type):
    """Property: the exception classes DR-8 says are NOT caught propagate out of the scan from the visit.

    Class: REGRESSION for DR-8 point 1 (an implementation defect is never hidden by the fallback).
    Reachability: any future edit to the helper that introduces a bug.
    Both-states anchor: the unpatched member scans clean.
    Invocation isolated: ``monkeypatch`` replaces ``h5py.File.visititems`` for this test only.
    What kills it: widening the except to Exception or adding any of these types.
    Second correct implementation: re-raising any exception whose innermost frame is outside h5py.
    """
    member = build(_chunked_x_and_plain_y)
    assert scan(member) == set()

    def boom(self, func):
        raise exc_type("injected defect")

    monkeypatch.setattr(h5py.File, "visititems", boom)
    with pytest.raises(exc_type, match="injected defect"):
        scan(member)


def test_an_attribute_error_from_the_dtype_read_is_not_absorbed_by_the_narrow_dtype_arm(monkeypatch):
    """Property: only TypeError from the single ``obj.dtype.kind`` read is absorbed; any other class from it
        propagates.

    Class: REGRESSION for DR-8 point 1 (the narrow arm is scoped by type AND by site).
    Reachability: any future edit that makes the dtype read raise a defect.
    Both-states anchor: unpatched, the member scans clean.
    Invocation isolated: ``monkeypatch`` replaces ``h5py.Dataset.dtype`` for this test only.
    What kills it: an ``except Exception`` around the dtype read.
    Second correct implementation: catching TypeError at the callback boundary.
    """
    member = build(_chunked_x_and_plain_y)
    assert scan(member) == set()
    original = h5py.Dataset.dtype

    def dtype(self):
        if self.name == "/x":
            raise AttributeError("injected defect")
        return original.fget(self)

    monkeypatch.setattr(h5py.Dataset, "dtype", property(dtype))
    with pytest.raises(AttributeError, match="injected defect"):
        scan(member)


def test_the_fallback_warning_carries_no_exception_text_for_a_real_damaged_member(caplog):
    """Property: the warning of a real damaged-member fallback names the type and quotes neither file bytes nor
        the exception message (a message can quote file bytes).

    Class: REGRESSION for DR-8 point 3.
    Reachability: any damaged member; the message text of an h5py error can quote bytes of the file.
    Both-states anchor: ``damaged_member_bytes`` asserts the member opens and visiting it raises a message that
        carries the words checked below.
    Invocation isolated: deterministic bytes, one in-memory handle.
    What kills it: logging ``str(exc)`` instead of the type name.
    Second correct implementation: logging the type name and a fixed phrase only.
    """
    member = damaged_member_bytes()
    with h5py.File(io.BytesIO(member), "r") as f:
        with pytest.raises(RuntimeError) as raised:
            f.visititems(lambda _name, _obj: None)
    assert "visitation" in str(raised.value)
    with caplog.at_level(logging.WARNING, logger=G.logger.name):
        assert G._hdf5_numeric_payload_spans(io.BytesIO(member)) is None
    messages = _warnings(caplog)
    assert len(messages) == 1 and "RuntimeError" in messages[0]
    assert "visitation" not in messages[0] and "4294967295" not in messages[0]


def _recorded(data: bytes, spans: list[tuple[int, int]]) -> set[str]:
    scanner = G.ZeroUserInfoScanner.for_consume()
    scanner.record_blocks("m.nc", G._blocks_outside(io.BytesIO(data), spans, scanner.overlap_chars()))
    return _classes(scanner)


def test_a_match_is_never_formed_across_a_withheld_span():
    """Property: the tail of one gap and the head of the next do not join into a hit across a withheld span
        (SR3): the first bytes of an address, a withheld run, then the rest of it yield no address hit although
        the bytes either side of the span read as one.

    Class: REGRESSION for the ``_blocks_outside`` carry reset at each gap.
    Reachability: a numeric payload sitting between two text-bearing regions of a member.
    Both-states anchor: with no span the same bytes spell the address.
    Invocation isolated: ``_blocks_outside`` over an in-memory handle.
    What kills it: carrying the overlap from one gap into the next; scanning the member with the span removed.
    Second correct implementation: scanning each gap as its own member.
    """
    text = ADDRESS.encode()
    cut = 8
    data = b"\x00" * 16 + text[:cut] + b"\xaa" * 64 + text[cut:] + b"\x00" * 16
    start = 16 + cut
    joined = data[:start] + data[start + 64 :]
    assert _recorded(joined, []) == {EMAIL}, "anchor: with the withheld run removed the bytes spell the address"
    assert _recorded(data, [(start, start + 64)]) == set()


def test_a_match_straddling_a_block_boundary_inside_a_gap_is_still_found():
    """Property: an address that straddles the block size inside one gap, and one in the gap after a withheld
        span, is found (the overlap carries within a gap).

    Class: REGRESSION for ``_gap_blocks`` overlap.
    Reachability: a text region longer than one read block.
    Both-states anchor: the same bytes with no span are found by the same call.
    Invocation isolated: ``_blocks_outside`` over an in-memory handle.
    What kills it: a zero overlap inside a gap.
    Second correct implementation: reading each gap whole.
    """
    text = ADDRESS.encode()
    block = G._BLOCK_BYTES
    for lead in (6, 8):  # each split leaves neither half an address on its own
        straddle = b"\x00" * (block - lead) + text + b"\x00" * 64
        assert _recorded(straddle, []) == {EMAIL}
        spaced = b"\x00" * 32 + b"\xaa" * 16 + straddle
        assert _recorded(spaced, [(32, 48)]) == {EMAIL}
