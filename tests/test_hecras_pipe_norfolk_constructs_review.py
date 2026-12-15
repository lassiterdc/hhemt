"""Reviewer checks of chunk 1e.1: the Norfolk model's orifice, two-barrel conduits and depth-varying storage nodes.

The expected values here are worked independently of ``_hecras_pipe``: SWMM's own storage-volume routine is ported from
``table_getStorageVolume`` (SWMM 5.2 ``table.c``) and the orifice loss budget is rebuilt from Manning's equation.
"""

from __future__ import annotations

import random
from decimal import Decimal
from pathlib import Path

import h5py
import numpy as np
import pytest

from hhemt.adapters import _hecras_pipe as hp

NORFOLK_INP = Path(__file__).resolve().parents[1] / "test_data" / "swmm_refactoring_reference" / "hydraulics.inp"
G = 9.80665

pytestmark = pytest.mark.skipif(not NORFOLK_INP.exists(), reason="the Norfolk reference SWMM file is not present")


# --- an independent port of SWMM's storage volume ---------------------------------------------------------------------


def swmm_volume(points: list[tuple[float, float]], depth: float) -> float:
    """``table_getStorageVolume``: end-area volume of a (depth, area) curve, last segment extrapolated."""
    x1, a1 = points[0]
    if depth <= x1:
        return 0.0 if x1 < 1e-6 else a1 / x1 * depth * depth / 2.0
    volume, dx, dy = 0.0, 0.0, 0.0
    for x2, a2 in points[1:]:
        if x2 >= depth:
            area = a1 + (depth - x1) * (a2 - a1) / (x2 - x1)
            return volume + (a1 + area) / 2.0 * (depth - x1)
        dx, dy = x2 - x1, a2 - a1
        volume += (a1 + a2) / 2.0 * dx
        x1, a1 = x2, a2
    if dx > 1e-6:
        slope = dy / dx
        area = a1 + slope * (depth - x1)
        volume += (a1 + area) / 2.0 * (depth - x1) if area >= 0 else -a1 * a1 / slope / 2.0
    return volume


# --- the real Norfolk model ---------------------------------------------------------------------------------------


def _norfolk_csvs(tmp_path: Path, sections: dict[str, list[tuple[str, ...]]]) -> dict[str, Path | None]:
    def write(name: str, header: str, rows: list[str]) -> Path:
        path = tmp_path / name
        path.write_text("\n".join([header, *rows]) + "\n")
        return path

    return {
        "junction_node": write("j.csv", "name,base_area", [f"{r[0]},4" for r in sections["JUNCTIONS"]]),
        "outfall_node": write("o.csv", "name,base_area", [f"{r[0]},0" for r in sections["OUTFALLS"]]),
        "normal_depth_outfall": write("n.csv", "name,friction_slope", [f"{r[0]},0.001" for r in sections["OUTFALLS"]]),
        "conduit": write(
            "c.csv",
            "name,system_name,modeling_approach,mesh_cell_length,us_backflow_loss,ds_backflow_loss",
            [f"{r[0]},Base,Hydraulic,5,0.1,0.2" for r in sections["CONDUITS"]],
        ),
        "top_inlet": None,
        "side_inlet": None,
    }


@pytest.fixture(scope="module")
def norfolk(tmp_path_factory: pytest.TempPathFactory):
    tmp_path = tmp_path_factory.mktemp("norfolk")
    sections = hp._read_sections(NORFOLK_INP)
    return sections, hp.translate_pipe_network(NORFOLK_INP, _norfolk_csvs(tmp_path, sections))


def _curve(sections: dict[str, list[tuple[str, ...]]], name: str) -> list[tuple[float, float]]:
    """The (depth, area) points of one ``[CURVES]`` curve; the first row of a curve carries its type word."""
    points = []
    for row in sections["CURVES"]:
        if row[0] != name:
            continue
        tokens = row[2:] if len(row) > 3 else row[1:]
        points.append((float(tokens[0]), float(tokens[1])))
    return points


def test_the_norfolk_model_is_translated_rather_than_refused(norfolk) -> None:
    _, translation = norfolk
    assert translation.findings == (), "\n".join(f.message for f in translation.findings)
    assert translation.network is not None


def test_every_swmm_link_of_norfolk_is_present_with_its_barrel_count(norfolk) -> None:
    sections, translation = norfolk
    xs = {r[0]: r for r in sections["XSECTIONS"]}
    expected: list[str] = []
    for row in sections["CONDUITS"]:
        barrels = int(float(xs[row[0]][6])) if len(xs[row[0]]) > 6 else 1
        expected += [row[0]] + [f"{row[0]}__barrel_{k}" for k in range(2, barrels + 1)]
    expected += [r[0] for r in sections["ORIFICES"]]
    names = [c.name for c in translation.network.conduits]
    assert sorted(names) == sorted(expected)
    assert len(set(names)) == len(names)
    assert {"1444__barrel_2", "1445__barrel_2"} <= set(names)


def test_the_connection_strings_written_to_the_hdf_match_the_conduit_table(norfolk, tmp_path: Path) -> None:
    _, translation = norfolk
    network = translation.network
    path = tmp_path / "g.hdf"
    hp.write_pipe_network_hdf(network, path, terrain_elevation_m={n.name: n.invert_m + 3.0 for n in network.nodes})
    with h5py.File(path, "r") as hdf:
        nodes = hdf["Geometry/Pipe Nodes/Attributes"][:]
        conduits = hdf["Geometry/Pipe Conduits/Attributes"][:]
    us = [x.decode() for x in conduits["US Node"]]
    ds = [x.decode() for x in conduits["DS Node"]]
    for row in nodes:
        name = row["Name"].decode()
        assert row["Condtui Connections (US:DS)"].decode() == f"{ds.count(name)}:{us.count(name)}"
        assert int(row["Total Connection Count"]) == ds.count(name) + us.count(name)
    assert len({x.decode() for x in conduits["Name"]}) == len(conduits)


def test_the_two_barrels_are_identical_and_join_the_same_two_nodes(norfolk) -> None:
    _, translation = norfolk
    by_name = {c.name: c for c in translation.network.conduits}
    for name in ("1444", "1445"):
        first, second = by_name[name], by_name[f"{name}__barrel_2"]
        mine = {f: getattr(first, f) for f in first.__dataclass_fields__ if f not in ("name", "barrel")}
        other = {f: getattr(second, f) for f in second.__dataclass_fields__ if f not in ("name", "barrel")}
        assert mine == other
        assert (first.barrel, second.barrel) == (1, 2)


@pytest.mark.parametrize(("node", "curve", "depth"), [("F134155", "p3", 0.412), ("T66", "p1", 1.657)])
def test_a_norfolk_storage_node_keeps_swmms_volume_at_full_depth(norfolk, node: str, curve: str, depth: float) -> None:
    sections, translation = norfolk
    area = translation.network.node(node).base_area_m2
    assert area * depth == pytest.approx(swmm_volume(_curve(sections, curve), depth), rel=1e-9)


def test_the_norfolk_pond_s1_is_lowered_to_the_ratio_target_times_its_smaller_neighbour(norfolk) -> None:
    """S1's SWMM volume is far above its neighbour's; the pond rule lowers its area, so its full-depth volume shrinks.

    Every junction of the fixture has a base area of 4 m^2, so the rule's value for S1 is
    ``PIPE_BASE_AREA_RATIO_TARGET * 4`` and its volume at full depth is that area times the 1.524 m of depth.
    """
    sections, translation = norfolk
    depth = 1.524
    swmm = swmm_volume(_curve(sections, "p2"), depth)
    area = translation.network.node("S1").base_area_m2
    assert area == pytest.approx(hp.PIPE_BASE_AREA_RATIO_TARGET * 4.0)
    assert area * depth == pytest.approx(hp.PIPE_BASE_AREA_RATIO_TARGET * 4.0 * depth)
    assert area * depth < swmm
    assert swmm / depth > 4.0 * hp.PIPE_BASE_AREA_RATIO_LIMIT


def _norfolk_756(norfolk):
    sections, translation = norfolk
    row = next(r for r in sections["ORIFICES"] if r[0] == "756")
    discharge = float(row[5])
    diameter = float(next(r for r in sections["XSECTIONS"] if r[0] == "756")[2])
    orifice = next(c for c in translation.network.conduits if c.name == "756")
    return row, discharge, diameter, orifice, {n.name: n for n in translation.network.nodes}


def test_the_norfolk_orifice_entrance_loss_is_capped_at_one_so_full_bore_head_loss_is_below_swmms(norfolk) -> None:
    row, discharge, diameter, orifice, nodes = _norfolk_756(norfolk)
    # Manning head loss over the velocity head, of the full Box surrogate (R = A/P).
    radius = orifice.span_m * orifice.rise_m / (2.0 * (orifice.span_m + orifice.rise_m))
    friction = 2 * G * orifice.mannings_n**2 * orifice.length_m / radius ** (4.0 / 3.0)
    # HEC-RAS bounds a loss coefficient to 1; 1/Cd^2 - 1 = 1.37 for 756, so the cap binds and the total is below 1/Cd^2.
    assert orifice.us_entrance_loss == 1.0
    assert 2.0 < orifice.us_entrance_loss + orifice.ds_exit_loss + friction < 1.0 / discharge**2
    crest = nodes[row[1]].invert_m + float(row[4])
    assert orifice.us_elevation_m == pytest.approx(crest)
    assert orifice.ds_elevation_m == pytest.approx(crest)
    assert nodes[row[2]].invert_m + orifice.ds_offset_m == pytest.approx(crest)
    assert orifice.shape == "Box"
    assert orifice.rise_m * orifice.span_m == pytest.approx(np.pi / 4.0 * diameter**2)


def test_the_norfolk_orifice_passes_swmms_weir_flow_over_the_depths_its_node_can_hold(norfolk) -> None:
    """SWMM runs 756 as a weir (node depth <= 0.412 m < 0.457 m); the surrogate's entrance-controlled flow must match.

    Both sides worked here independently: the weir law Q = Cd*A*sqrt(g)/D * h**1.5 (SWMM ``cWeir * f**1.5`` with
    ``cWeir = Cd*A*sqrt(2g)*sqrt(D/2)``), and the Box's inlet-control flow as the maximum over the entrance depth ``y``
    (at most the rise) of ``span*y*sqrt(2g(h - y)/(1 + Ke))``. The model is the coder's [INFERENCE: not a HEC-RAS run].
    """
    _, discharge, diameter, orifice, _ = _norfolk_756(norfolk)
    area = np.pi / 4.0 * diameter**2
    for head in np.linspace(0.02, 0.412, 40):
        y = np.linspace(1e-6, min(head, orifice.rise_m), 100001)
        surrogate = float(np.max(orifice.span_m * y * np.sqrt(2 * G * (head - y) / (1 + orifice.us_entrance_loss))))
        weir = discharge * area * np.sqrt(G) / diameter * head**1.5
        assert surrogate / weir == pytest.approx(1.0, abs=0.012), head


# --- the tabular and functional area integrals against SWMM's routine ---------------------------------------------


def test_tabular_equivalent_area_matches_the_ported_swmm_volume_for_random_curves() -> None:
    rng = random.Random(20261213)
    checked = 0
    for _ in range(300):
        depths = sorted({0.0, *(round(rng.uniform(0.05, 3.0), 3) for _ in range(rng.randint(1, 5)))})
        areas = [round(rng.uniform(1.0, 500.0), 2) for _ in depths]
        full = round(rng.uniform(0.1, 4.0), 3)
        points = list(zip(depths, areas, strict=True))
        curves = {"C": [(Decimal(repr(x)), Decimal(repr(y))) for x, y in points]}
        area, reason = hp.storage_base_area(("S", "0", repr(full), "0", "TABULAR", "C"), curves)
        if area is None:
            # A refusal is legitimate only where the curve ends below the full depth (the extrapolation cases).
            assert points[-1][0] < full, (points, full, reason)
            continue
        checked += 1
        assert area * full == pytest.approx(swmm_volume(points, full), rel=1e-9), (points, full)
    assert checked > 100


def test_functional_equivalent_area_matches_numerical_integration() -> None:
    trapezoid = getattr(np, "trapezoid", None) or np.trapz  # noqa: NPY201
    for a1, a2, a0, full in [(2.0, 1.0, 4.0, 2.0), (3.0, 0.5, 1.0, 1.7), (1.5, 2.5, 0.0, 1.2), (5.0, 0.2, 2.0, 0.9)]:
        row = ("S", "0", repr(full), "0", "FUNCTIONAL", repr(a1), repr(a2), repr(a0))
        area, reason = hp.storage_base_area(row, {})
        assert area is not None, reason
        depths = np.linspace(0.0, full, 400001)
        volume = trapezoid(a0 + a1 * depths**a2, depths)
        assert area * full == pytest.approx(volume, rel=2e-3)


# --- results keyed by SWMM names ---------------------------------------------------------------------------------


def test_the_barrel_suffix_is_stripped_only_from_a_barrel_of_an_existing_conduit() -> None:
    assert hp.swmm_link_name("1444__barrel_2", known=["1444", "1444__barrel_2"]) == "1444"
    assert hp.swmm_link_name("756", known=["756", "1444"]) == "756"
    assert hp.swmm_link_name("1444__barrel_2", known=["1444__barrel_2"]) == "1444__barrel_2"
