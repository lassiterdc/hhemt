"""Reviewer tests for read_exchange_hold: a real solver capture and independently written refusals.

The real capture directory is named by the environment variable EXCHANGE_HOLD_CAPTURE_DIR (exchange_hold.bin,
coupling_nodes.txt, driven_o1.txt, hydraulics_exchange_replay.bin copied from the solver chunk's Rivanna run).
"""

from __future__ import annotations

import os
import struct
from pathlib import Path

import numpy as np
import pytest

from hhemt.coupling_diagnostics import read_exchange_hold
from hhemt.exceptions import ProcessingError

CAPTURE = Path(os.environ.get("EXCHANGE_HOLD_CAPTURE_DIR", "/nonexistent"))
MAGIC = 0x45484331  # "EHC1", swmm_triton.h MAGIC_EXCHANGE_HOLD


def _names(src: Path, dst: Path) -> Path:
    # the fixture's side files carry ';' comment lines; the toolkit writes plain name lists
    dst.write_text("".join(ln + "\n" for ln in src.read_text().splitlines() if ln.strip() and not ln.startswith(";")))
    return dst


@pytest.mark.skipif(not (CAPTURE / "exchange_hold.bin").exists(), reason="real capture not present")
def test_real_capture_decodes(tmp_path):
    nodes = _names(CAPTURE / "coupling_nodes.txt", tmp_path / "n.txt")
    outs = _names(CAPTURE / "driven_o1.txt", tmp_path / "o.txt")
    ds = read_exchange_hold(CAPTURE / "exchange_hold.bin", nodes, outs)
    assert list(ds.node_id.values) == ["A", "B", "C", "S1", "S2"]
    assert list(ds.outfall_id.values) == ["O1"]
    # fixture.json: global cell = row * 48 + col; S1 and S2 share (52, 24)
    assert ds.cell_index.values.tolist() == [40 * 48 + 10, 40 * 48 + 24, 40 * 48 + 38, 52 * 48 + 24, 52 * 48 + 24]
    # replay side-file: 12-byte header then one record of 8 * (1 + 5) bytes per SWMM step: 93
    side = (CAPTURE / "hydraulics_exchange_replay.bin").stat().st_size
    assert ds.sizes["step"] == (side - 12) // (8 * 6) == 93
    assert (ds.new_depth_m.isel(step=0) == 0).all()
    assert (ds.hold_m >= 0).all() and (ds.scale > 0).all() and (ds.scale <= 1).all()
    assert (ds.dt > 0).all()
    assert (np.diff(ds.simtime.values) > 0).all()
    # S1 and S2 share a cell, so they read the same pre-exchange depth
    assert np.array_equal(ds.hold_m.sel(node_id="S1").values, ds.hold_m.sel(node_id="S2").values)
    assert ds.hold_m.dtype == np.float64


def _file(tmp_path, *, header=(MAGIC, 1, 8, 2, 1), cells=(3, 3), nrec=2, trunc=0, extra=0, n_names=(2, 1)):
    nodes = tmp_path / "n.txt"
    outs = tmp_path / "o.txt"
    nodes.write_text("".join(f"n{i}\n" for i in range(n_names[0])))
    outs.write_text("".join(f"o{i}\n" for i in range(n_names[1])))
    body = struct.pack(f"<{len(header)}i", *header) + np.asarray(cells, dtype="<i4").tobytes()
    for _ in range(nrec):
        body += np.arange(2 + 3 * 2 + 1, dtype="<f8").tobytes()
    body = body[: len(body) - trunc] + b"\0" * extra
    p = tmp_path / "x.bin"
    p.write_bytes(body)
    return p, nodes, outs


def test_valid_minimal_decodes(tmp_path):
    ds = read_exchange_hold(*_file(tmp_path))
    assert ds.sizes["step"] == 2
    assert ds.simtime.values.tolist() == [0.0, 0.0]
    assert ds.dt.values.tolist() == [1.0, 1.0]
    assert ds.hold_m.values[0].tolist() == [2.0, 3.0]
    assert ds.new_depth_m.values[0].tolist() == [4.0, 5.0]
    assert ds.scale.values[0].tolist() == [6.0, 7.0]
    assert ds.outfall_hold_m.values[0].tolist() == [8.0]


@pytest.mark.parametrize(
    "kw",
    [
        {"header": (MAGIC + 1, 1, 8, 2, 1)},
        {"header": (MAGIC, 2, 8, 2, 1)},
        {"header": (MAGIC, 1, 4, 2, 1)},
        {"header": (MAGIC, 1, 8, 3, 1), "cells": (3, 3, 3)},
        {"header": (MAGIC, 1, 8, 2, 2)},
        {"n_names": (3, 1)},
        {"n_names": (2, 0)},
        {"trunc": 8},
        {"extra": 3},
        {"nrec": 0, "trunc": 4},
    ],
)
def test_refusals(tmp_path, kw):
    with pytest.raises(ProcessingError):
        read_exchange_hold(*_file(tmp_path, **kw))


def test_header_only_and_short_files(tmp_path):
    p, n, o = _file(tmp_path, nrec=0)
    assert read_exchange_hold(p, n, o).sizes["step"] == 0
    p.write_bytes(p.read_bytes()[:7])
    with pytest.raises(ProcessingError):
        read_exchange_hold(p, n, o)
