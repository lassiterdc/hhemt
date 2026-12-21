"""Every text coordinate the coupling-diagnostics readers build is fixed-width unicode, not an object array.

An object-dtype text column cannot be opened by any xarray reader that asks for automatic dask chunking
("Can not use auto rechunking with object dtype"), so one object column anywhere in the consolidated tree makes
every consumer of ``open_datatree`` fail. The readers know every name when they build the dataset, so each text
coordinate is stored as ``<U{max name length}`` and the full names survive round-tripping through zarr.

Each file under test is written here from its documented byte layout with hand-chosen names long enough that a
short or fixed default width would truncate one of them.
"""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
import xarray as xr

from hhemt.coupling_diagnostics import (
    MAGIC_EDGE_FLUX,
    MAGIC_EXCHANGE_APPLIED,
    MAGIC_EXCHANGE_HOLD,
    MAGIC_OUTFALL_STAGE,
    MAGIC_SWMM_CONDUIT_ATTRIBUTION,
    MAGIC_SWMM_LINK_FLOW_DIAG,
    MAGIC_SWMM_NODE_PATH3,
    MAGIC_SWMM_NODE_PATH3_STEP,
    MAGIC_SWMM_NODE_TRACE,
    MAGIC_SWMM_NODE_VOLUME,
    MAGIC_SWMM_NODE_VOLUME_V2,
    read_edge_flux,
    read_exchange_applied,
    read_exchange_hold,
    read_outfall_stage,
    read_swmm_conduit_attribution,
    read_swmm_link_flow_diag,
    read_swmm_node_path3,
    read_swmm_node_path3_step,
    read_swmm_node_trace,
    read_swmm_node_volume,
)

NODES = ("J1", "very_long_node_name", "S3")
LINKS = ("C1", "a_much_longer_link")
OUTFALLS = ("OF1", "outfall_0002_long")
POINT_NAMES = ("n1", "distant_coupling_node")


def _write(path: Path, *parts: bytes) -> Path:
    path.write_bytes(b"".join(parts))
    return path


def _names(path: Path, names: tuple[str, ...]) -> Path:
    path.write_text("\n".join(names) + "\n")
    return path


def _header(magic: int, n_items: int) -> bytes:
    return struct.pack("<4i", magic, 1, 8, n_items)


def _assert_fixed_width(ds: xr.Dataset, column: str, expected: tuple[str, ...]) -> None:
    values = np.asarray(ds[column].values)
    assert values.dtype.kind == "U", f"{column} is {values.dtype}, not fixed-width unicode"
    assert values.dtype == np.dtype(f"<U{max(len(name) for name in expected)}")
    assert list(values) == list(expected)
    assert all(v.dtype.kind != "O" for v in ds.variables.values()), "a reader left an object-dtype variable"


def test_node_path3_and_step_node_id_are_fixed_width(tmp_path: Path):
    body = struct.pack("<d", 120.0)
    body += struct.pack("<3d", 1.0, 2.0, 3.0) + struct.pack("<3d", -1.0, -2.0, -3.0) + struct.pack("<3i", 0, 1, 2)
    nodes = _names(tmp_path / "nodes.txt", NODES)

    path3 = read_swmm_node_path3(_write(tmp_path / "path3.bin", _header(MAGIC_SWMM_NODE_PATH3, 3), body), nodes)
    _assert_fixed_width(path3, "node_id", NODES)

    step_body = struct.pack("<dd", 5.0, 0.5) + struct.pack("<3d", 1.0, 2.0, 3.0)
    step = read_swmm_node_path3_step(
        _write(tmp_path / "step.bin", _header(MAGIC_SWMM_NODE_PATH3_STEP, 3), step_body), nodes
    )
    _assert_fixed_width(step, "node_id", NODES)


def test_node_volume_and_trace_node_id_are_fixed_width(tmp_path: Path):
    nodes = _names(tmp_path / "nodes.txt", NODES)

    v1_body = struct.pack("<d", 60.0)
    for _ in range(5):
        v1_body += struct.pack("<3d", 1.0, 2.0, 3.0)
    for _ in range(3):
        v1_body += struct.pack("<3i", 0, 1, 2)
    v1 = read_swmm_node_volume(_write(tmp_path / "v1.bin", _header(MAGIC_SWMM_NODE_VOLUME, 3), v1_body), nodes)
    _assert_fixed_width(v1, "node_id", NODES)

    v2_body = struct.pack("<d", 120.0)
    for _ in range(11):
        v2_body += struct.pack("<3d", 1.0, 2.0, 3.0)
    for _ in range(3):
        v2_body += struct.pack("<3i", 0, 1, 2)
    v2 = read_swmm_node_volume(_write(tmp_path / "v2.bin", _header(MAGIC_SWMM_NODE_VOLUME_V2, 3), v2_body), nodes)
    _assert_fixed_width(v2, "node_id", NODES)

    trace_body = struct.pack("<ddii", 10.0, 0.5, 3, 0)
    for branch in range(3):
        trace_body += struct.pack("<ii", branch, 0) + struct.pack("<18d", *[float(i) for i in range(18)])
    trace = read_swmm_node_trace(_write(tmp_path / "trace.bin", _header(MAGIC_SWMM_NODE_TRACE, 3), trace_body), nodes)
    _assert_fixed_width(trace, "node_id", NODES)


def test_conduit_attribution_and_link_flow_link_id_are_fixed_width(tmp_path: Path):
    links = _names(tmp_path / "links.txt", LINKS)

    dca_body = struct.pack("<dii", 60.0, 4, 0)
    for _ in range(9):
        dca_body += struct.pack("<2d", 1.0, 2.0)
    attribution = read_swmm_conduit_attribution(
        _write(tmp_path / "dca.bin", _header(MAGIC_SWMM_CONDUIT_ATTRIBUTION, 2), dca_body), links
    )
    _assert_fixed_width(attribution, "link_id", LINKS)

    lfd_body = struct.pack("<d", 1.0) + struct.pack("<2d", 10.0, 20.0)
    link_flow = read_swmm_link_flow_diag(
        _write(tmp_path / "lfd.bin", _header(MAGIC_SWMM_LINK_FLOW_DIAG, 2), lfd_body), links
    )
    _assert_fixed_width(link_flow, "link_id", LINKS)


def test_exchange_applied_outfall_stage_and_hold_ids_are_fixed_width(tmp_path: Path):
    nodes = _names(tmp_path / "nodes.txt", POINT_NAMES)
    outfalls = _names(tmp_path / "outfalls.txt", OUTFALLS)

    applied_body = struct.pack("<6i", MAGIC_EXCHANGE_APPLIED, 1, 8, 2, 1, 1)
    applied_body += struct.pack("<d", 5.0) + struct.pack("<2d", 1.0, 2.0)
    applied_body += struct.pack("<d", 60.0) + struct.pack("<2d", 7.0, 8.0) + struct.pack("<2d", 9.0, 10.0)
    applied = read_exchange_applied(_write(tmp_path / "applied.bin", applied_body), nodes)
    _assert_fixed_width(applied, "node_id", POINT_NAMES)

    stage_body = struct.pack("<dd", 5.0, 0.5)
    stage_body += struct.pack("<2d", 0.1, 0.2) + struct.pack("<2d", 1.0, 2.0) + struct.pack("<2d", 0.0, -0.5)
    stage = read_outfall_stage(_write(tmp_path / "stage.bin", _header(MAGIC_OUTFALL_STAGE, 2), stage_body), nodes)
    _assert_fixed_width(stage, "node_id", POINT_NAMES)

    hold_body = struct.pack("<5i", MAGIC_EXCHANGE_HOLD, 1, 8, 2, 2)
    hold_body += struct.pack("<2i", 3, 4)
    hold_body += (
        struct.pack("<dd", 5.0, 0.5)
        + struct.pack("<2d", 0.1, 0.2)
        + struct.pack("<2d", 0.3, 0.4)
        + struct.pack("<2d", 1.0, 1.0)
        + struct.pack("<2d", 0.5, 0.6)
    )
    hold = read_exchange_hold(_write(tmp_path / "hold.bin", hold_body), nodes, outfalls)
    _assert_fixed_width(hold, "node_id", POINT_NAMES)
    _assert_fixed_width(hold, "outfall_id", OUTFALLS)


def test_edge_flux_edge_ids_are_fixed_width_and_open_under_auto_chunking(tmp_path: Path):
    body = struct.pack("<ddddd", 3.0, 1.0, 2.0, 3.0, 4.0)
    edge = read_edge_flux(_write(tmp_path / "edge_flux.bin", _header(MAGIC_EDGE_FLUX, 4), body))
    _assert_fixed_width(edge, "edge", ("west", "east", "south", "north"))

    nodes = _names(tmp_path / "nodes.txt", NODES)
    node_body = struct.pack("<d", 120.0)
    node_body += struct.pack("<3d", 1.0, 2.0, 3.0) + struct.pack("<3d", -1.0, -2.0, -3.0) + struct.pack("<3i", 0, 1, 2)
    nodes_ds = read_swmm_node_path3(_write(tmp_path / "path3.bin", _header(MAGIC_SWMM_NODE_PATH3, 3), node_body), nodes)

    store = tmp_path / "analysis_datatree.zarr"
    xr.DataTree.from_dict({"/": edge, "/nodes": nodes_ds}).to_zarr(store)
    tree = xr.open_datatree(store, engine="zarr", consolidated=False, chunks="auto")
    assert tree["."].ds["edge"].dtype == edge["edge"].dtype
    assert tree["nodes"].ds["node_id"].dtype == nodes_ds["node_id"].dtype
