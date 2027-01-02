"""AC-K3-1, reviewer: the pond check on a node published off the pond, and on a terrain with gaps."""

import json

import h5py
import pytest

from hhemt.adapters.hecras2dpipe import SURFACE_STORAGE_RECORD
from hhemt.exceptions import ConfigurationError
from tests import test_hecras2dpipe_adapter as pipe_tests
from tests import test_hecras_pipe_surface_storage as own

pytestmark = pytest.mark.contract("hecras-pipe-surface-storage")


def test_a_node_published_on_the_bank_and_moved_onto_its_pond_is_accepted(tmp_path):
    # The published point S1 = (x 100) is moved onto the pond's far column; the pond is still the one at the point.
    folder = pipe_tests._build(own._system(tmp_path, {"S1": 20.0}, node_x=115.0), own._compiled_stage())

    assert pipe_tests.family.shared_build_complete(folder)
    with h5py.File(folder / pipe_tests.GEOMETRY_HDF) as hdf:
        points = hdf["Geometry/Pipe Nodes/Points"][:]
    assert 115.0 in points[:, 0]
    record = json.loads((folder / SURFACE_STORAGE_RECORD).read_text())["S1"]
    assert record["surface_volume_m3"] == pytest.approx(3000.0)


def test_a_gap_in_the_terrain_beside_the_pond_adds_no_pond_volume(tmp_path, monkeypatch):
    # A nodata column joins no ground to the pond: counted as ground it would add volume.
    monkeypatch.setattr(own, "GROUND", [*own.GROUND[:17], -9999.0, *own.GROUND[18:]])
    system = own._system(tmp_path, {"S1": 20.0})
    dem = tmp_path / "dem.asc"
    assert "-9999.0" in dem.read_text()

    folder = pipe_tests._build(system, own._compiled_stage())

    record = json.loads((folder / SURFACE_STORAGE_RECORD).read_text())["S1"]
    assert record["surface_volume_m3"] == pytest.approx(3000.0)


def test_one_refusal_names_each_fault_of_an_opening(tmp_path):
    system = own._system(tmp_path, {"S1": 20.0}, surcharge="true", crest=9.5)
    with pytest.raises(ConfigurationError) as refusal:
        pipe_tests._build(system, own._compiled_stage())
    assert "surcharge_only" in str(refusal.value)
    assert "above the lowest ground" in str(refusal.value)
