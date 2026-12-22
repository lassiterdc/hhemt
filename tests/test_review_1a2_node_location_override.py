"""Reviewer probes: read_back_node_connection must never answer for a node it cannot identify."""

from __future__ import annotations

import h5py
import numpy as np
import pytest

from hhemt.adapters.hecras2dpipe import read_back_node_connection
from hhemt.exceptions import ProcessingError


def _geometry(path, node_ids: list[int], sublayers: list[int], names: list[bytes]):
    """A geometry HDF whose pipe nodes are ``names`` (attribute rows 0..n-1) and whose connectivity table holds one
    (Node ID, Sublayer ID) record per entry of ``node_ids``; Node Indices equals Node ID elementwise, as measured on
    the stored Norfolk runs."""
    with h5py.File(path, "w") as hdf:
        table = np.zeros(len(names), dtype=[("Name", "S12"), ("System Name", "S5")])
        table["Name"] = names
        table["System Name"] = b"Norfolk"
        hdf.create_dataset("Geometry/Pipe Nodes/Attributes", data=table)
        network = hdf.create_group("Geometry/Pipe Networks/Norfolk")
        connection = np.zeros(len(node_ids), dtype=[("Node ID", "i4"), ("Sublayer ID", "i4")])
        connection["Node ID"] = node_ids
        connection["Sublayer ID"] = sublayers
        network.create_dataset("Node Surface Connectivity", data=connection)
        network.create_dataset("Node Indices", data=np.asarray(node_ids, dtype="i4"))
        area = hdf.create_group("Geometry/2D Flow Areas/Perimeter 1")
        area.create_dataset("Cells Minimum Elevation", data=np.arange(100, dtype="float32"))
        hdf["Geometry/2D Flow Areas"].create_dataset(
            "Attributes", data=np.array([(b"Perimeter 1",)], dtype=[("Name", "S16")])
        )


@pytest.mark.contract("hecras-node-location-override")
def test_a_node_with_no_connection_record_is_refused_not_answered_with_its_neighbours_cell(tmp_path):
    # Node IDs are the attribute rows (0-based). Node "B" (row 1) has no record; "C" (row 2) connects to cell 40.
    path = tmp_path / "g.hdf"
    _geometry(path, node_ids=[0, 2], sublayers=[10, 40], names=[b"A", b"B", b"C"])
    assert read_back_node_connection(path, "C") == (40, 40.0)
    with pytest.raises(ProcessingError):
        read_back_node_connection(path, "B")


@pytest.mark.contract("hecras-node-location-override")
def test_every_node_reads_back_its_own_cell_when_ids_are_the_attribute_rows(tmp_path):
    path = tmp_path / "g.hdf"
    _geometry(path, node_ids=[0, 1, 2], sublayers=[10, 20, 30], names=[b"A", b"B", b"C"])
    assert [read_back_node_connection(path, name)[0] for name in ("A", "B", "C")] == [10, 20, 30]
