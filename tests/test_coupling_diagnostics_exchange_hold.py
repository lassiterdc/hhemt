"""read_exchange_hold decodes fabricated exchange_hold.bin files laid out as the solver writes them."""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
import pytest

from hhemt.coupling_diagnostics import MAGIC_EXCHANGE_HOLD, read_exchange_hold
from hhemt.exceptions import ProcessingError


def _write(
    tmp_path: Path,
    nodes: list[str],
    outfalls: list[str],
    cells: list[int],
    records: list[tuple],
    *,
    magic: int = MAGIC_EXCHANGE_HOLD,
    version: int = 1,
    width: int = 8,
    n_nodes: int | None = None,
    n_outfalls: int | None = None,
    cell_block: bytes | None = None,
    trailing: bytes = b"",
) -> tuple[Path, Path, Path]:
    """Fabricate a file: records are (simtime, dt, hold[], new_depth[], scale[], outfall_hold[])."""
    nodes_file = tmp_path / "coupling_nodes.txt"
    outfalls_file = tmp_path / "outfall_stage.nodes"
    nodes_file.write_text("".join(f"{n}\n" for n in nodes))
    outfalls_file.write_text("".join(f"{n}\n" for n in outfalls))
    data = struct.pack(
        "<5i",
        magic,
        version,
        width,
        len(nodes) if n_nodes is None else n_nodes,
        len(outfalls) if n_outfalls is None else n_outfalls,
    )
    data += np.asarray(cells, dtype="<i4").tobytes() if cell_block is None else cell_block
    for simtime, dt, hold, new_depth, scale, out_hold in records:
        data += struct.pack("<2d", simtime, dt)
        data += np.asarray([*hold, *new_depth, *scale, *out_hold], dtype="<f8").tobytes()
    path = tmp_path / "exchange_hold.bin"
    path.write_bytes(data + trailing)
    return path, nodes_file, outfalls_file


RECORDS = [
    (10.0, 0.5, [0.10, 0.20, 0.30], [1.1, 1.2, 1.3], [1.0, 0.5, 0.25], [0.7, 0.8]),
    (10.5, 0.25, [0.01, 0.02, 0.03], [2.1, 2.2, 2.3], [1.0, 0.9, 0.8], [0.6, 0.0]),
]


def test_decodes_values_on_their_ids_with_shared_cell(tmp_path):
    # n1 and n2 share cell 7 and carry a scale below 1.
    path, nodes, outfalls = _write(tmp_path, ["n1", "n2", "n3"], ["o1", "o2"], [7, 7, 42], RECORDS)
    ds = read_exchange_hold(path, nodes, outfalls)

    assert ds["cell_index"].dims == ("node_id",)
    assert ds["cell_index"].values.tolist() == [7, 7, 42]
    assert list(ds["node_id"].values) == ["n1", "n2", "n3"]
    assert list(ds["outfall_id"].values) == ["o1", "o2"]
    assert ds["simtime"].dims == ("step",) and ds["dt"].dims == ("step",)
    assert ds["simtime"].values.tolist() == [10.0, 10.5]
    assert ds["dt"].values.tolist() == [0.5, 0.25]
    for name in ("hold_m", "new_depth_m", "scale"):
        assert ds[name].dims == ("step", "node_id")
    assert ds["outfall_hold_m"].dims == ("step", "outfall_id")
    np.testing.assert_array_equal(ds["hold_m"].values, [[0.10, 0.20, 0.30], [0.01, 0.02, 0.03]])
    np.testing.assert_array_equal(ds["new_depth_m"].values, [[1.1, 1.2, 1.3], [2.1, 2.2, 2.3]])
    np.testing.assert_array_equal(ds["scale"].values, [[1.0, 0.5, 0.25], [1.0, 0.9, 0.8]])
    assert float(ds["scale"].sel(node_id="n2").isel(step=0)) < 1
    np.testing.assert_array_equal(ds["outfall_hold_m"].values, [[0.7, 0.8], [0.6, 0.0]])


def test_zero_outfalls(tmp_path):
    records = [(1.0, 0.1, [0.5, 0.6], [1.0, 2.0], [1.0, 1.0], [])]
    path, nodes, outfalls = _write(tmp_path, ["a", "b"], [], [3, 4], records)
    ds = read_exchange_hold(path, nodes, outfalls)
    assert ds["outfall_hold_m"].shape == (1, 0)
    np.testing.assert_array_equal(ds["hold_m"].values, [[0.5, 0.6]])
    assert ds["cell_index"].values.tolist() == [3, 4]


@pytest.mark.parametrize(
    "overrides, fragment",
    [
        ({"magic": 0x44535031}, "magic"),
        ({"version": 2}, "version"),
        ({"width": 4}, "value_width"),
        ({"n_nodes": 2}, "n_nodes"),
        ({"n_outfalls": 1}, "n_outfalls"),
        ({"cell_block": b"\x01\x00\x00\x00\x02\x00"}, "cell_index"),
        ({"trailing": b"\x00" * 5}, "whole number"),
    ],
)
def test_refuses_malformed_files(tmp_path, overrides, fragment):
    records = RECORDS if "cell_block" not in overrides else []
    path, nodes, outfalls = _write(tmp_path, ["n1", "n2", "n3"], ["o1", "o2"], [7, 7, 42], records, **overrides)
    with pytest.raises(ProcessingError, match=fragment):
        read_exchange_hold(path, nodes, outfalls)
