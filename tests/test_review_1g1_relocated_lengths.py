"""Which conduits the relocated-length rule reaches, on a network with barrels, an orifice and an outfall stub."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

import hhemt.system  # noqa: F401
from hhemt.adapters import registry
from tests.test_hecras2dpipe_adapter import CONDUIT_HEADER, KEY, _system

pytestmark = pytest.mark.contract("hecras-node-location-override")

INP = """[OPTIONS]
FLOW_UNITS CMS
LINK_OFFSETS DEPTH
[JUNCTIONS]
J1 12 3 0 0 0
J2 12 3 0 0 0
[OUTFALLS]
O1 5 FREE NO
[CONDUITS]
C1 J1 O1 100 0.013 0 0 0 0
C2 J2 O1 100 0.013 0 0 0 0
[ORIFICES]
R1 J1 J2 SIDE 0 0.65 NO
[XSECTIONS]
C1 CIRCULAR 1 0 0 0 2
C2 CIRCULAR 1 0 0 0 1
R1 CIRCULAR 0.5 0 0 0
[COORDINATES]
J1 0 0
J2 100 50
O1 200 0
"""


def _files(tmp_path: Path, text: str = INP) -> tuple[Path, dict[str, Path]]:
    inp = tmp_path / "pipes.inp"
    inp.write_text(text)
    tables = {
        "junction_node": "name,base_area\nJ1,4\nJ2,4\n",
        "outfall_node": "name,base_area\nO1,0\n",
        "normal_depth_outfall": "name,friction_slope\nO1,0.001\n",
        "conduit": f"{CONDUIT_HEADER}\nC1,Base,Hydraulic,5,0.1,0.2\nC2,Base,Hydraulic,5,0.1,0.2\n",
    }
    csvs = {}
    for name, text in tables.items():
        csvs[name] = tmp_path / f"{name}.csv"
        csvs[name].write_text(text)
    return inp, csvs


def _network(tmp_path: Path, overrides=None, *, apply: bool = True, text: str = INP):
    inp, csvs = _files(tmp_path, text)
    system = _system(tmp_path, inp, csvs, node_overrides=overrides)
    return registry.get(KEY)._translate(system, apply_location_overrides=apply)


def _lengths(network) -> dict[str, float]:
    return {conduit.name: conduit.length_m for conduit in network.conduits}


def test_every_barrel_follows_its_moved_node_and_the_orifice_and_stub_keep_their_lengths(tmp_path):
    before = _lengths(_network(tmp_path))
    network = _network(tmp_path, {"J1": [0.0, 30.0]})
    after = _lengths(network)
    confluence = network.node("O1_confl")
    moved = math.dist((0.0, 30.0), (confluence.x, confluence.y))

    assert after["C1"] == pytest.approx(moved)
    assert after["C1__barrel_2"] == pytest.approx(moved)
    assert {name: after[name] for name in ("C2", "R1", "O1_stub")} == {
        name: before[name] for name in ("C2", "R1", "O1_stub")
    }


def test_a_moved_confluence_junction_relengths_the_swmm_conduits_and_not_the_stub(tmp_path):
    network = _network(tmp_path, {"O1_confl": [180.0, 0.0]})
    after = _lengths(network)

    assert after["C1"] == pytest.approx(180.0)
    assert after["C2"] == pytest.approx(math.hypot(80.0, 50.0))
    assert after["O1_stub"] == 1.0
    assert after["R1"] == 1.0


def test_the_unapplied_translation_keeps_the_swmm_lengths(tmp_path):
    after = _lengths(_network(tmp_path, {"J1": [0.0, 30.0]}, apply=False))

    assert after["C1"] == after["C2"] == 100.0


def test_an_empty_override_table_keeps_the_swmm_length_where_the_drawn_path_differs(tmp_path):
    network = _network(tmp_path, {})
    confluence = network.node("O1_confl")

    assert math.dist((100.0, 50.0), (confluence.x, confluence.y)) > 105.0
    assert _lengths(network)["C2"] == 100.0


def test_a_us_unit_file_takes_the_path_length_without_the_foot_factor(tmp_path):
    """Coordinates are in the system CRS (meters), so only the file's own lengths are converted from feet."""
    network = _network(tmp_path, {"J1": [0.0, 30.0]}, text=INP.replace("FLOW_UNITS CMS", "FLOW_UNITS CFS"))
    after = _lengths(network)
    confluence = network.node("O1_confl")

    assert after["C1"] == pytest.approx(math.dist((0.0, 30.0), (confluence.x, confluence.y)))
    assert after["C2"] == pytest.approx(100.0 * 0.3048)
