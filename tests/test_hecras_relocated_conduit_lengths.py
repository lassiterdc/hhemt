"""AC-27-1: a SWMM conduit joined to a relocated pipe node is written with the length of its relocated polyline.

HEC-RAS computes a pipe from its declared Conduit Length. The shared build is driven end to end with the stand-in
preparation stage of ``tests/test_hecras2dpipe_adapter.py``; the tables are read back from the geometry HDF.
"""

from __future__ import annotations

import math
from itertools import pairwise
from pathlib import Path

import h5py
import pytest

import hhemt.system  # noqa: F401
from hhemt.adapters import _hecras_family as family
from hhemt.adapters import registry
from hhemt.exceptions import ConfigurationError
from tests.test_hecras2dpipe_adapter import (
    GEOMETRY_HDF,
    KEY,
    _build,
    _folder,
    _hec_stage,
    _network_files,
    _system,
)

pytestmark = pytest.mark.contract("hecras-node-location-override")

#: SHA-256 of ``src/hhemt/adapters/_hecras_pipe.py`` at commit 23f0a2d1eb, before the length rule.
PRE_RULE_TRANSLATOR_SHA256 = "c575d8c766aa1336e4cfac8e2845e8c3879cc2f6015833dc4ab08091ebe4a59a"


def _written_conduits(folder: Path) -> dict[str, dict]:
    """Conduit name to its ``Attributes`` row plus ``path``, the polyline the geometry HDF holds for it."""
    with h5py.File(folder / GEOMETRY_HDF) as hdf:
        group = hdf["Geometry/Pipe Conduits"]
        table, info, points = group["Attributes"][:], group["Polyline Info"][:], group["Polyline Points"][:]
    conduits = {}
    for row, (start, count, _, _) in zip(table, info, strict=True):
        record = {field: row[field] for field in table.dtype.names}
        record["path"] = [(float(x), float(y)) for x, y in points[start : start + count]]
        conduits[bytes(row["Name"]).decode().strip()] = record
    return conduits


def _attributes(conduit: dict) -> dict:
    return {field: value for field, value in conduit.items() if field != "path"}


def _build_conduits(tmp_path: Path, inp, csvs, overrides=None) -> dict[str, dict]:
    return _written_conduits(_build(_system(tmp_path, inp, csvs, node_overrides=overrides), _hec_stage()))


def _assert_length_follows_path(conduit: dict) -> None:
    length = float(conduit["Conduit Length"])
    assert length == pytest.approx(sum(math.dist(a, b) for a, b in pairwise(conduit["path"])), abs=1e-6)
    fall = float(conduit["US Elevation"]) - float(conduit["DS Elevation"])
    assert float(conduit["Slope"]) == pytest.approx(fall / length, rel=1e-6)


def test_a_conduit_at_a_relocated_node_is_written_with_the_length_of_its_path(tmp_path):
    inp, csvs = _network_files(tmp_path, storage=True)
    before = _build_conduits(tmp_path, inp, csvs)
    after = _build_conduits(tmp_path, inp, csvs, {"J1": [-30.0, 40.0]})

    _assert_length_follows_path(after["C1"])
    assert float(after["C1"]["Conduit Length"]) == pytest.approx(math.hypot(130.0, 40.0))
    assert _attributes(after["C2"]) == _attributes(before["C2"])
    assert float(before["C2"]["Conduit Length"]) == 100.0


def test_the_length_counts_the_vertex_path_and_not_the_straight_line(tmp_path):
    inp, csvs = _network_files(tmp_path)
    inp.write_text(inp.read_text() + "[VERTICES]\nC1 100 40\n")
    conduit = _build_conduits(tmp_path, inp, csvs, {"J1": [0.0, 40.0]})["C1"]

    _assert_length_follows_path(conduit)
    assert float(conduit["Conduit Length"]) == pytest.approx(100.0 + math.hypot(100.0, 40.0))


def test_a_relocated_node_relengths_the_conduit_into_it_and_the_conduit_out_of_it(tmp_path):
    inp, csvs = _network_files(tmp_path, storage=True)
    after = _build_conduits(tmp_path, inp, csvs, {"S1": [100.0, 30.0]})

    for name in ("C1", "C2"):
        _assert_length_follows_path(after[name])
        assert float(after[name]["Conduit Length"]) == pytest.approx(math.hypot(100.0, 30.0))


def test_an_override_that_leaves_a_conduit_no_length_refuses_the_build_before_the_network_is_written(tmp_path):
    inp, csvs = _network_files(tmp_path)
    system = _system(tmp_path, inp, csvs, node_overrides={"J1": [200.0, 0.0]})
    run_stage = _hec_stage()

    with pytest.raises(ConfigurationError) as refusal:
        _build(system, run_stage)

    for named in ("'C1'", "'J1'", "'O1'"):
        assert named in str(refusal.value)
    assert run_stage.calls == []
    geometry = _folder(system) / GEOMETRY_HDF
    if geometry.exists():
        with h5py.File(geometry) as hdf:
            assert "Geometry/Pipe Conduits" not in hdf


def test_a_shared_build_made_before_the_length_rule_is_not_reused(tmp_path):
    inp, csvs = _network_files(tmp_path)
    system = _system(tmp_path, inp, csvs, node_overrides={"J1": [125.0, 0.0]})
    adapter = registry.get(KEY)
    pre_rule = [
        f"translator:{PRE_RULE_TRANSLATOR_SHA256}" if entry.startswith("translator:") else entry
        for entry in adapter.shared_stamp_extra(system)
    ]
    mesh, grid = family._mesh_settings(system.cfg_system), family.prepared_grid(system)

    assert family.shared_build_dir(system, mesh, grid, adapter.inflow_source(), pre_rule) != _folder(system)
