"""The three SWMM constructs of the Norfolk model that HEC-RAS's pipe network holds only by mapping (chunk 1e.1).

The Norfolk ``hague_model.inp`` held six findings: the ``[ORIFICES]`` object 756, the two-barrel conduits 1444 and 1445
and the depth-varying storage nodes F134155, S1 and T66. The file lives on Rivanna, so each construct is embodied
here in a small synthetic SWMM file and the expected values are worked by hand, independently of the translator's code.
"""

from __future__ import annotations

import math
from pathlib import Path

import h5py
import numpy as np
import pytest

from hhemt.adapters import _hecras_pipe as hp
from hhemt.adapters._hecras_pipe_results import LINK_DIM, read_pipe_results

FOOT = 0.3048
G = 9.80665

CONDUIT_HEADER = "name,system_name,modeling_approach,mesh_cell_length,us_backflow_loss,ds_backflow_loss"


def _csv(path: Path, header: str, rows: list[str]) -> Path:
    path.write_text("\n".join([header, *rows]) + "\n")
    return path


def _csvs(tmp_path: Path, junctions: list[str], conduits: list[str]) -> dict[str, Path | None]:
    return {
        "junction_node": _csv(tmp_path / "j.csv", "name,base_area", [f"{j},4" for j in junctions]),
        "outfall_node": _csv(tmp_path / "o.csv", "name,base_area", ["O1,0"]),
        "normal_depth_outfall": _csv(tmp_path / "n.csv", "name,friction_slope", ["O1,0.001"]),
        "conduit": _csv(tmp_path / "c.csv", CONDUIT_HEADER, conduits),
        "top_inlet": None,
        "side_inlet": None,
    }


def _build(
    tmp_path: Path,
    *,
    options: str = "FLOW_UNITS CMS\nLINK_OFFSETS DEPTH",
    c1_name: str = "C1",
    c1_offsets: str = "0 0",
    barrels: str = "1",
    orifice: str | None = "OR1 J2 O1 SIDE 0.5 0.65 NO",
    orifice_xsection: str = "OR1 CIRCULAR 0.5 0 0 0",
    storage: str | None = None,
    extra: str = "",
) -> tuple[Path, dict[str, Path | None]]:
    """``J1 -C1-> J2 -OR1-> O1``; ``J2`` is a storage node (shape ``storage``) with ``C2`` to ``O1`` when given."""
    lines = ["[OPTIONS]", options, "[JUNCTIONS]", "J1 12 3 0 0 0"]
    if storage is None:
        lines.append("J2 10 3 0 0 0")
    lines += ["[OUTFALLS]", "O1 5 FREE NO"]
    if storage is not None:
        lines += ["[STORAGE]", f"J2 10 2 0 {storage}"]
    lines += ["[CONDUITS]", f"{c1_name} J1 J2 100 0.013 {c1_offsets} 0 0"]
    if storage is not None:
        lines.append("C2 J2 O1 100 0.013 0 0 0 0")
    if orifice is not None:
        lines += ["[ORIFICES]", orifice]
    lines += ["[XSECTIONS]", f"{c1_name} CIRCULAR 1 0 0 0 {barrels}"]
    if storage is not None:
        lines.append("C2 CIRCULAR 1 0 0 0 1")
    if orifice is not None:
        lines.append(orifice_xsection)
    lines += ["[COORDINATES]", "J1 0 0", "J2 100 0", "O1 200 0", extra]
    inp = tmp_path / "m.inp"
    inp.write_text("\n".join(lines) + "\n")
    conduits = [f"{c1_name},Base,Hydraulic,5,0.1,0.2"] + (["C2,Base,Hydraulic,5,0.1,0.2"] if storage else [])
    return inp, _csvs(tmp_path, ["J1"] + ([] if storage else ["J2"]), conduits)


def _translate(tmp_path: Path, **kwargs) -> hp.PipeTranslation:
    inp, csvs = _build(tmp_path, **kwargs)
    return hp.translate_pipe_network(inp, csvs)


def _accepted(translation: hp.PipeTranslation) -> hp.PipeNetwork:
    text = "\n".join(f.message for f in translation.findings)
    assert translation.findings == (), text
    assert translation.network is not None
    return translation.network


def _refused(translation: hp.PipeTranslation, *needles: str) -> str:
    assert translation.network is None
    text = "\n".join(f.message for f in translation.findings)
    assert translation.findings
    for needle in needles:
        assert needle in text, f"{needle!r} not in:\n{text}"
    return text


def _conduit(network: hp.PipeNetwork, name: str) -> hp.PipeConduit:
    return next(c for c in network.conduits if c.name == name)


# --- multi-barrel conduits -------------------------------------------------------------------------------------------


def test_barrels_become_identical_parallel_conduits(tmp_path: Path) -> None:
    network = _accepted(_translate(tmp_path, barrels="3", orifice=None, storage="CYLINDRICAL 2 2 0"))
    barrels = [c for c in network.conduits if c.swmm_link == "C1"]
    assert [c.name for c in barrels] == ["C1", "C1__barrel_2", "C1__barrel_3"]
    assert [c.barrel for c in barrels] == [1, 2, 3]
    first = barrels[0]
    for other in barrels[1:]:
        assert (other.us_node, other.ds_node, other.length_m, other.rise_m, other.us_elevation_m) == (
            first.us_node,
            first.ds_node,
            first.length_m,
            first.rise_m,
            first.us_elevation_m,
        )
    # Every barrel is a connection of its end nodes: J1 has 3 out, J2 has 3 in and the one conduit C2 out.
    assert (network.node("J1").conduits_in, network.node("J1").conduits_out) == (0, 3)
    assert (network.node("J2").conduits_in, network.node("J2").conduits_out) == (3, 1)


def test_one_barrel_is_a_single_conduit(tmp_path: Path) -> None:
    network = _accepted(_translate(tmp_path, barrels="1", orifice=None, storage="CYLINDRICAL 2 2 0"))
    assert [c.name for c in network.conduits] == ["C1", "C2"]


@pytest.mark.parametrize("barrels", ["0", "1.5", "two"])
def test_a_barrel_count_that_is_not_a_whole_number_is_refused(tmp_path: Path, barrels: str) -> None:
    _refused(_translate(tmp_path, barrels=barrels, orifice=None, storage="CYLINDRICAL 2 2 0"), "C1", "barrel")


def test_barrel_names_over_the_length_limit_or_colliding_with_the_suffix_are_refused(tmp_path: Path) -> None:
    long_name = "L" * 60  # fits on its own, not with "__barrel_2"
    _refused(_translate(tmp_path, c1_name=long_name, barrels="2", orifice=None, storage="CYLINDRICAL 2 2 0"), long_name)
    _refused(_translate(tmp_path, c1_name="A__barrel_2", orifice=None, storage="CYLINDRICAL 2 2 0"), "A__barrel_2")


def test_barrel_names_are_written_to_the_geometry_hdf(tmp_path: Path) -> None:
    network = _accepted(_translate(tmp_path, barrels="2", orifice=None, storage="CYLINDRICAL 2 2 0"))
    hdf = tmp_path / "g.hdf"
    hp.write_pipe_network_hdf(network, hdf, terrain_elevation_m={n.name: 20.0 for n in network.nodes})
    with h5py.File(hdf) as f:
        names = [n.decode().strip() for n in f["Geometry/Pipe Conduits/Attributes"][()]["Name"]]
    assert names == ["C1", "C1__barrel_2", "C2"]


# --- orifices --------------------------------------------------------------------------------------------------------


def _box_friction_term(conduit: hp.PipeConduit) -> float:
    """The surrogate Box's friction head over the velocity head ``v**2/(2g)``, worked from Manning's equation."""
    radius = conduit.span_m * conduit.rise_m / (2.0 * (conduit.span_m + conduit.rise_m))
    return 2.0 * G * hp.ORIFICE_SURROGATE_MANNINGS_N**2 * hp.ORIFICE_SURROGATE_LENGTH_M / radius ** (4.0 / 3.0)


def _swmm_orifice_flow(depth: float, opening: float, area: float, discharge: float) -> float:
    """SWMM's orifice flow at ``depth`` over the crest (link.c ``orifice_getFlow``): a weir below the opening."""
    if depth < opening:
        return discharge * area * math.sqrt(2.0 * G) * math.sqrt(opening / 2.0) * (depth / opening) ** 1.5
    return discharge * area * math.sqrt(2.0 * G * (depth - opening / 2.0))


def _surrogate_flow(conduit: hp.PipeConduit, depth: float) -> float:
    """The steady entrance-controlled flow of the surrogate Box, free discharge, at ``depth`` over its crest.

    Flow enters the Box at the depth ``y`` (at most the rise) that maximises ``span*y*sqrt(2g(h - y)/(1 + Ke))``,
    found here on a fine grid rather than from the closed form the translator is derived with.
    """
    y = np.linspace(1e-6, min(depth, conduit.rise_m), 200001)
    return float(np.max(conduit.span_m * y * np.sqrt(2.0 * G * (depth - y) / (1.0 + conduit.us_entrance_loss))))


def test_an_orifice_becomes_a_level_conduit_with_the_orifice_equation_head_loss(tmp_path: Path) -> None:
    network = _accepted(_translate(tmp_path))
    orifice = _conduit(network, "OR1")
    assert (orifice.swmm_kind, orifice.swmm_link, orifice.system_name) == ("orifice", "OR1", "Base")
    # The surrogate is a Box of the opening's area (its span is set by the weir regime, below).
    assert orifice.shape == "Box"
    assert orifice.rise_m * orifice.span_m == pytest.approx(math.pi / 4.0 * 0.5**2)
    # The crest is the upstream invert plus the offset, at both ends (a level opening).
    assert orifice.us_elevation_m == pytest.approx(10.5)
    assert orifice.ds_elevation_m == pytest.approx(10.5)
    assert orifice.us_offset_m == pytest.approx(0.5)
    assert orifice.ds_offset_m == pytest.approx(5.5)  # above the outfall invert of 5
    assert orifice.length_m == hp.ORIFICE_SURROGATE_LENGTH_M
    assert orifice.flap_gate is False
    # SWMM: Q = Cd*A*sqrt(2 g h), so h = v^2/(2 g) / Cd^2: the conduit's head over the velocity head, the entrance loss
    # plus the exit loss plus friction, should equal 1/Cd^2. HEC-RAS bounds a loss coefficient to 1, so for Cd = 0.65
    # (1/Cd^2 - 1 = 1.37) the entrance loss is capped and the total falls short of 1/Cd^2.
    total = orifice.us_entrance_loss + orifice.ds_exit_loss + _box_friction_term(orifice)
    assert orifice.us_entrance_loss == 1.0
    assert 2.0 < total < 1.0 / 0.65**2
    assert orifice.ds_exit_loss == 1.0
    # Reverse flow mirrors the forward coefficients.
    assert (orifice.us_backflow_loss, orifice.ds_backflow_loss) == (1.0, orifice.us_entrance_loss)
    # The orifice counts as a connection of its nodes.
    assert (network.node("J2").conduits_in, network.node("J2").conduits_out) == (1, 1)
    assert network.node("O1").conduits_in == 1


@pytest.mark.parametrize(
    ("orifice", "xsection", "opening", "area", "discharge"),
    [
        ("OR1 J2 O1 SIDE 0.5 0.65 NO", "OR1 CIRCULAR 0.5 0 0 0", 0.5, math.pi / 4.0 * 0.5**2, 0.65),
        ("OR1 J2 O1 SIDE 0 0.65 NO", "OR1 CIRCULAR 0.457 0 0 0", 0.457, math.pi / 4.0 * 0.457**2, 0.65),  # Norfolk 756
        ("OR1 J2 O1 SIDE 0.5 0.6 YES", "OR1 RECT_CLOSED 0.4 0.8 0 0", 0.4, 0.4 * 0.8, 0.6),
        ("OR1 J2 O1 SIDE 0.5 0.9 NO", "OR1 RECT_CLOSED 0.3 1.2 0 0", 0.3, 0.3 * 1.2, 0.9),
    ],
)
def test_a_partly_full_orifice_flows_as_swmms_weir_regime_does(
    tmp_path: Path, orifice: str, xsection: str, opening: float, area: float, discharge: float
) -> None:
    """SWMM runs an orifice whose opening is not covered as a weir (Norfolk's 756 never reaches full bore)."""
    surrogate = _conduit(_accepted(_translate(tmp_path, orifice=orifice, orifice_xsection=xsection)), "OR1")
    assert surrogate.rise_m * surrogate.span_m == pytest.approx(area)
    # Exact while the entrance depth 2h/3 fits the Box, that is up to h = 1.5 * rise.
    exact_to = min(opening, 1.5 * surrogate.rise_m)
    assert exact_to > 0.8 * opening
    for fraction in (0.02, 0.1, 0.25, 0.5, 0.75, 0.8):
        depth = fraction * opening
        assert _surrogate_flow(surrogate, depth) == pytest.approx(
            _swmm_orifice_flow(depth, opening, area, discharge), rel=1e-6
        ), fraction
    # Above that the Box chokes, a loss of at most a few percent up to the opening's height.
    for fraction in (0.9, 0.99):
        depth = fraction * opening
        ratio = _surrogate_flow(surrogate, depth) / _swmm_orifice_flow(depth, opening, area, discharge)
        assert 0.94 < ratio <= 1.0 + 1e-9, (fraction, ratio)


def test_a_circular_surrogate_would_miss_the_weir_regime_by_a_wide_margin() -> None:
    """The justification of the Box: the same entrance-controlled model on the circular opening of orifice 756."""
    diameter, discharge = 0.457, 0.65
    area = math.pi / 4.0 * diameter**2
    entrance = 1.0 / discharge**2 - 1.0 - 0.05
    radius = diameter / 2.0

    def circular_flow(depth: float) -> float:
        y = np.linspace(1e-5, depth, 20001)
        theta = 2.0 * np.arccos(1.0 - y / radius)
        wetted = radius**2 / 2.0 * (theta - np.sin(theta))
        return float(np.max(wetted * np.sqrt(2.0 * G * (depth - y) / (1.0 + entrance))))

    ratios = [
        circular_flow(f * diameter) / _swmm_orifice_flow(f * diameter, diameter, area, discharge)
        for f in (0.1, 0.25, 0.5, 0.75, 0.9)
    ]
    assert max(ratios) < 0.6 and min(ratios) < 0.25


def test_the_full_bore_flow_stays_close_to_swmms_orifice_equation(tmp_path: Path) -> None:
    surrogate = _conduit(_accepted(_translate(tmp_path)), "OR1")
    area = math.pi / 4.0 * 0.5**2
    for fraction in (0.9, 0.99, 1.0, 1.1, 1.5, 2.0, 5.0, 10.0):
        depth = fraction * 0.5
        ratio = _surrogate_flow(surrogate, depth) / _swmm_orifice_flow(depth, 0.5, area, 0.65)
        # The entrance loss is capped at 1 (HEC-RAS), so at Cd 0.65 the surrogate passes up to ~9 percent more.
        assert 0.95 < ratio < 1.10, (fraction, ratio)


def test_a_discharge_coefficient_of_one_floors_the_entrance_loss_at_zero(tmp_path: Path) -> None:
    network = _accepted(_translate(tmp_path, orifice="OR1 J2 O1 SIDE 0.5 1 NO"))
    assert _conduit(network, "OR1").us_entrance_loss == 0.0


def test_a_rectangular_orifice_keeps_its_area_and_a_flap_gate_is_kept(tmp_path: Path) -> None:
    network = _accepted(
        _translate(tmp_path, orifice="OR1 J2 O1 BOTTOM 0.5 0.6 YES", orifice_xsection="OR1 RECT_CLOSED 0.4 0.8 0 0")
    )
    orifice = _conduit(network, "OR1")
    assert (orifice.shape, orifice.flap_gate) == ("Box", True)
    assert orifice.rise_m * orifice.span_m == pytest.approx(0.4 * 0.8)
    # 1/Cd^2 - 1 = 1.78 exceeds HEC-RAS's bound of 1 on a loss coefficient, so the entrance loss is capped.
    assert orifice.us_entrance_loss == 1.0
    assert 2.0 < orifice.us_entrance_loss + 1.0 + _box_friction_term(orifice) < 1.0 / 0.6**2


def test_orifice_lengths_and_offset_follow_the_file_units_and_offset_mode(tmp_path: Path) -> None:
    feet = _accepted(_translate(tmp_path, options="FLOW_UNITS CFS\nLINK_OFFSETS DEPTH"))
    orifice = _conduit(feet, "OR1")
    assert orifice.rise_m * orifice.span_m == pytest.approx(math.pi / 4.0 * (0.5 * FOOT) ** 2)
    assert orifice.us_elevation_m == pytest.approx(10.5 * FOOT)
    by_elevation = _accepted(
        _translate(
            tmp_path,
            options="FLOW_UNITS CMS\nLINK_OFFSETS ELEVATION",
            c1_offsets="12 10",
            orifice="OR1 J2 O1 SIDE 10.5 0.65 NO",
        )
    )
    assert _conduit(by_elevation, "OR1").us_offset_m == pytest.approx(0.5)


@pytest.mark.parametrize(
    ("kwargs", "needle"),
    [
        ({"orifice": "OR1 J2 O1 SIDE 0.5 0 NO"}, "discharge coefficient"),
        ({"orifice": "OR1 J2 O1 SIDE 0.5 1.5 NO"}, "discharge coefficient"),
        ({"orifice": "OR1 J2 O1 TOP 0.5 0.65 NO"}, "TOP"),
        ({"orifice": "OR1 J2 NOWHERE SIDE 0.5 0.65 NO"}, "NOWHERE"),
        ({"orifice": "OR1 J2 O1 SIDE"}, "fewer than six"),
        ({"orifice_xsection": "OR1 TRIANGULAR 1 1 0 0"}, "TRIANGULAR"),
        ({"orifice_xsection": "OR1 ARCH 1 1 0 0"}, "CIRCULAR or RECT_CLOSED"),
        ({"orifice_xsection": "OR9 CIRCULAR 0.5 0 0 0"}, "no [XSECTIONS] row"),
        ({"orifice": "OR1 O1 J2 SIDE 0 0.65 NO"}, "below the invert"),  # crest at the outfall invert 5, J2's is 10
    ],
)
def test_unsupported_orifices_are_refused_naming_the_orifice(tmp_path: Path, kwargs: dict, needle: str) -> None:
    text = _refused(_translate(tmp_path, **kwargs), "OR1", needle)
    assert "[ORIFICES]" in text


def test_an_orifice_set_by_a_control_rule_is_refused(tmp_path: Path) -> None:
    rule = "[CONTROLS]\nRULE R1\nIF NODE J1 DEPTH > 1\nTHEN ORIFICE OR1 SETTING = 0.5"
    _refused(_translate(tmp_path, extra=rule), "OR1", "[CONTROLS]")


def test_an_orifice_takes_the_system_of_its_nodes_and_is_refused_where_there_is_none_or_two(tmp_path: Path) -> None:
    inp, csvs = _build(tmp_path)
    csvs["conduit"] = _csv(tmp_path / "c2.csv", CONDUIT_HEADER, ["C1,Other,Hydraulic,5,0.1,0.2"])
    assert {c.system_name for c in _accepted(hp.translate_pipe_network(inp, csvs)).conduits} == {"Other"}

    def two_conduits(orifice: str) -> hp.PipeTranslation:
        path = tmp_path / "t.inp"
        path.write_text(
            "[OPTIONS]\nFLOW_UNITS CMS\nLINK_OFFSETS DEPTH\n"
            "[JUNCTIONS]\nJA 12 3 0 0 0\nJB 11 3 0 0 0\nJC 10 3 0 0 0\nJD 9 3 0 0 0\n"
            "[OUTFALLS]\nO1 5 FREE NO\n"
            "[CONDUITS]\nCA JA JB 100 0.013 0 0 0 0\nCB JC JD 100 0.013 0 0 0 0\n"
            f"[ORIFICES]\n{orifice}\n"
            "[XSECTIONS]\nCA CIRCULAR 1 0 0 0 1\nCB CIRCULAR 1 0 0 0 1\nOR1 CIRCULAR 0.5 0 0 0\n"
            "[COORDINATES]\nJA 0 0\nJB 1 0\nJC 2 0\nJD 3 0\nO1 4 0\n"
        )
        rows = _csvs(
            tmp_path,
            ["JA", "JB", "JC", "JD"],
            ["CA,SysA,Hydraulic,5,0.1,0.2", "CB,SysB,Hydraulic,5,0.1,0.2"],
        )
        return hp.translate_pipe_network(path, rows)

    assert _accepted(two_conduits("OR1 JB O1 SIDE 0 0.65 NO")).node("O1").system_name == "SysA"
    text = _refused(two_conduits("OR1 JB JC SIDE 0 0.65 NO"), "OR1", "SysA", "SysB")
    assert "[ORIFICES]" in text


# --- storage nodes with a depth-varying area ----------------------------------------------------------------------


def _storage_model(tmp_path: Path, storage: str, curve: list[tuple[float, float]] | None, depth: int, **kwargs):
    extra = ""
    if curve is not None:
        extra = "[CURVES]\n" + "\n".join(f"SC {'Storage ' if i == 0 else ''}{x} {y}" for i, (x, y) in enumerate(curve))
    inp, csvs = _build(tmp_path, orifice=None, storage=storage, extra=extra, **kwargs)
    inp.write_text(inp.read_text().replace("J2 10 2 0", f"J2 10 {depth} 0"))
    return hp.translate_pipe_network(inp, csvs)


def _area(tmp_path: Path, storage: str, curve: list[tuple[float, float]] | None = None, depth: int = 2) -> float:
    return _accepted(_storage_model(tmp_path, storage, curve, depth)).node("J2").base_area_m2


def test_a_tabular_curve_is_replaced_by_its_volume_equivalent_area(tmp_path: Path) -> None:
    # Area rises linearly from 10 to 20 over the depth 1: V = 15, so V/D = 15.
    assert _area(tmp_path, "TABULAR SC", [(0, 10), (1, 20)], depth=1) == pytest.approx(15.0)
    # Two segments: (0,10)-(1,10) holds 10 and (1,10)-(2,30) holds 20; V(2) = 30, V/D = 15.
    assert _area(tmp_path, "TABULAR SC", [(0, 10), (1, 10), (2, 30)], depth=2) == pytest.approx(15.0)
    # A full depth inside a segment integrates only to the full depth: the area is 20 at depth 1, V = 15, V/D = 15.
    assert _area(tmp_path, "TABULAR SC", [(0, 10), (2, 30)], depth=1) == pytest.approx(15.0)


def test_a_tabular_curve_ending_below_full_depth_extrapolates_with_its_last_slope(tmp_path: Path) -> None:
    # Curve to depth 1 (10 to 20), full depth 2: the area reaches 30 at depth 2. V = 15 + (20 + 30)/2 = 40, V/D = 20.
    assert _area(tmp_path, "TABULAR SC", [(0, 10), (1, 20)], depth=2) == pytest.approx(20.0)


def test_a_functional_area_with_a_power_is_integrated(tmp_path: Path) -> None:
    # A(d) = A0 + A1*d**A2 with A1 = 2, A2 = 1, A0 = 4 over D = 2: V = 4*2 + 2*2**2/2 = 12, V/D = 6.
    assert _area(tmp_path, "FUNCTIONAL 2 1 4") == pytest.approx(6.0)
    # A2 = 0.5: V/D = A0 + A1*D**0.5/1.5.
    assert _area(tmp_path, "FUNCTIONAL 2 0.5 4") == pytest.approx(4 + 2 * math.sqrt(2) / 1.5)


def test_storage_area_stays_in_square_metres_for_a_us_file(tmp_path: Path) -> None:
    network = _accepted(
        _storage_model(tmp_path, "TABULAR SC", [(0, 10), (2, 30)], 2, options="FLOW_UNITS CFS\nLINK_OFFSETS DEPTH")
    )
    assert network.node("J2").base_area_m2 == pytest.approx(20.0 * FOOT**2)  # V(2) = 40 ft3 over 2 ft


@pytest.mark.parametrize(
    ("storage", "curve", "depth"),
    [
        ("TABULAR SC", [(0.5, 10), (1, 20)], 1),  # does not start at depth 0
        ("TABULAR SC", [(0, 10), (1, 20), (0.5, 30)], 2),  # depths do not increase
        ("TABULAR SC", [(0, 10), (1, 5)], 4),  # extrapolates to a negative area
        ("TABULAR SC", [(0, 10)], 1),
        ("FUNCTIONAL -3 2 4", None, 2),  # A(D) = 4 - 12 is negative
        ("FUNCTIONAL 2 -1 4", None, 2),  # exponent at -1
        ("CONICAL 2 3 1.5", None, 2),
        ("PYRAMIDAL 2 3 1.5", None, 2),
        ("PARABOLOID 2 3 0", None, 2),
    ],
)
def test_storage_that_cannot_be_reduced_to_one_area_is_still_refused(
    tmp_path: Path, storage: str, curve: list[tuple[float, float]] | None, depth: int
) -> None:
    _refused(_storage_model(tmp_path, storage, curve, depth), "J2")


# --- results keyed by the SWMM names -------------------------------------------------------------------------------


def test_the_results_reader_keys_barrels_and_orifices_by_their_swmm_names(tmp_path: Path) -> None:
    network = _accepted(_translate(tmp_path, barrels="2"))
    plan = tmp_path / "plan.hdf"
    hp.write_pipe_network_hdf(network, plan, terrain_elevation_m={n.name: 20.0 for n in network.nodes})
    assert [c.name for c in network.conduits] == ["C1", "C1__barrel_2", "OR1"]
    series = "Results/Unsteady/Output/Output Blocks/Base Output/Unsteady Time Series/Pipe Networks/Base"
    with h5py.File(plan, "a") as hdf:
        hdf.attrs["Units System"] = "SI Units"
        hdf[f"{series}/Nodes/Water Surface"] = np.full((2, len(network.nodes)), 11.0)
        # The barrels carry 3 and 4 at time 0 (7 together) and -1 and -2 at time 1; OR1 carries 2 and then -9.
        flows = np.array([[3.0, 4.0, 2.0], [-1.0, -2.0, -9.0]])
        hdf[f"{series}/Pipes/Pipe Flow US"] = flows
        hdf[f"{series}/Pipes/Pipe Flow DS"] = flows
    _, links = read_pipe_results(plan)
    assert list(links[LINK_DIM].values) == ["C1", "OR1"]
    np.testing.assert_allclose(links["max_flow"].values, [7.0, 9.0])


def test_a_barrel_suffix_is_stripped_only_when_the_parent_conduit_exists() -> None:
    assert hp.swmm_link_name("X__barrel_2", known=["X__barrel_2"]) == "X__barrel_2"
    assert hp.swmm_link_name("X__barrel_2", known=["X", "X__barrel_2"]) == "X"
    assert hp.swmm_link_name("C1") == "C1"
