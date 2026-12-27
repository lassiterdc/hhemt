"""The SWMM-to-HEC-RAS pipe-network translator (chunk B1: DR-3, DR-5, DR-6, DR-10, DR-12; AC-B1-1).

The Davis tests compare the translation of ``tests/fixtures/hecras/davis`` with the geometry tables HEC-RAS 7.0.2 itself
wrote for HEC's Davis pipe example (kept in the A1 plan-HDF fixture), converted to SI. The refusal tests each build a
small SWMM file that triggers one rule and assert the refusal names the object.
"""

from __future__ import annotations

import csv
import dataclasses
import json
import math
from datetime import datetime
from pathlib import Path

import h5py
import numpy as np
import pytest

from hhemt.adapters import _hecras_pipe as hp

FIXTURES = Path(__file__).parent / "fixtures" / "hecras"
DAVIS = FIXTURES / "davis"
FOOT = 0.3048

# ----------------------------------------------------------------------------------------------------------------
# Davis
# ----------------------------------------------------------------------------------------------------------------


def _davis_csvs() -> dict[str, Path | None]:
    return {
        kind: DAVIS / f"{kind}.csv"
        for kind in ("junction_node", "outfall_node", "normal_depth_outfall", "top_inlet", "side_inlet", "conduit")
    }


@pytest.fixture(scope="module")
def davis_network() -> hp.PipeNetwork:
    translation = hp.translate_pipe_network(DAVIS / "davis.inp", _davis_csvs())
    assert translation.findings == ()
    assert translation.network is not None
    return translation.network


@pytest.fixture(scope="module")
def davis_hdf(davis_network: hp.PipeNetwork, tmp_path_factory: pytest.TempPathFactory) -> Path:
    with (DAVIS / "terrain_elevation.csv").open() as handle:
        terrain = {row["name"]: float(row["terrain_elevation"]) * FOOT for row in csv.DictReader(handle)}
    path = tmp_path_factory.mktemp("davis") / "geometry.hdf"
    # A pipe group already present is replaced, so a stale one is no obstacle.
    with h5py.File(path, "w") as hdf:
        hdf.create_group("Geometry/Pipe Nodes").create_dataset("stale", data=[1])
    hp.write_pipe_network_hdf(davis_network, path, terrain_elevation_m=terrain)
    return path


def test_davis_translates_with_no_finding_and_every_element(davis_network: hp.PipeNetwork) -> None:
    assert (len(davis_network.nodes), len(davis_network.conduits)) == (133, 132)
    assert davis_network.system_names == ("Davis",)
    assert sum(n.top_inlet is not None for n in davis_network.nodes) == 131
    assert not any(n.side_inlet for n in davis_network.nodes)


def test_davis_hdf_matches_the_tables_hec_ras_wrote_in_si(davis_hdf: Path) -> None:
    shipped = h5py.File(FIXTURES / "hecras_7_0_2_davis_pipe.p01.hdf")
    ours = h5py.File(davis_hdf)

    # Nodes: every field equals HEC's value (feet to meters where it is a length or an area).
    want_n = shipped["Geometry/Pipe Nodes/Attributes"][()]
    got_n = ours["Geometry/Pipe Nodes/Attributes"][()]
    assert got_n.dtype.names == want_n.dtype.names
    assert {k: got_n.dtype[k] for k in got_n.dtype.names} == {k: want_n.dtype[k] for k in want_n.dtype.names}
    assert list(got_n["Name"]) == list(want_n["Name"])
    for field in ("System Name", "Node Type", "Node Status", "Condtui Connections (US:DS)", "Top Inlet Type"):
        assert list(got_n[field]) == list(want_n[field]), field
    assert list(got_n["Total Connection Count"]) == list(want_n["Total Connection Count"])
    for field, scale in (
        ("Invert Elevation", FOOT),
        ("Base Area", FOOT**2),
        ("Terrain Elevation", FOOT),
        ("Top Inlet Elevation", FOOT),
    ):
        np.testing.assert_allclose(got_n[field], want_n[field] * scale, rtol=1e-6, atol=1e-5, equal_nan=True)
    assert np.isnan(got_n["Terrain Elevation Override"]).all()

    # Conduits: the same, except Slope (see test_conduit_slope_is_rise_over_written_length) and the unused Major Group.
    want_c = shipped["Geometry/Pipe Conduits/Attributes"][()]
    got_c = ours["Geometry/Pipe Conduits/Attributes"][()]
    assert got_c.dtype.names == want_c.dtype.names
    for field in got_c.dtype.names:
        if field != "Major Group":
            assert got_c.dtype[field] == want_c.dtype[field], field
    for field in ("Name", "System Name", "US Node", "DS Node", "Modeling Approach", "Shape", "DS Gate Type"):
        assert list(got_c[field]) == list(want_c[field]), field
    for field, scale in (
        ("Conduit Length", FOOT),
        ("Max Cell Length", FOOT),
        ("Rise", FOOT),
        ("Span", FOOT),
        ("US Offset", FOOT),
        ("DS Offset", FOOT),
        ("US Elevation", FOOT),
        ("DS Elevation", FOOT),
        ("Manning's n", 1.0),
        ("US Entrance Loss Coefficient", 1.0),
        ("DS Exit Loss Coefficient", 1.0),
        ("US Backflow Loss Coefficient", 1.0),
        ("DS Backflow Loss Coefficient", 1.0),
    ):
        np.testing.assert_allclose(got_c[field], want_c[field] * scale, rtol=1e-6, atol=1e-5, err_msg=field)
    assert list(got_c["DS Flap Gate"]) == list(want_c["DS Flap Gate"])

    # The inlet library row HEC stores for the nodes' type, in SI.
    top = ours["Geometry/Pipe Nodes/Top Inlets/Attributes"][()]
    assert list(top["Name"]) == [b"Top Inlet 1"]
    assert top["Weir Length"][0] == pytest.approx(3 * FOOT)
    assert top["Orifice Area"][0] == pytest.approx(1 * FOOT**2)
    assert top["Weir Coef"][0] == pytest.approx(3.3)
    assert top["Orifice Coef"][0] == pytest.approx(0.67)
    assert list(top["Surcharge Only"]) == [b"False"]
    assert ours["Geometry/Pipe Nodes/Top Inlets/Points Points"].shape == (131, 2)
    np.testing.assert_array_equal(ours["Geometry/Pipe Nodes/Top Inlets/Points Info"][()], [[0, 131]])


def test_davis_hdf_layout_is_the_recorded_chunked_gzip_layout(davis_hdf: Path) -> None:
    forms = json.loads((FIXTURES / "pipe_example_forms.json").read_text())
    recorded = {e["path"]: e for e in forms["hdf_writer_probe"]["fact_c_layout"]}
    with h5py.File(davis_hdf) as hdf:
        written: dict[str, h5py.Dataset] = {}
        hdf.visititems(lambda name, obj: written.__setitem__(name, obj) if isinstance(obj, h5py.Dataset) else None)
        # No stale dataset survives, and every dataset HEC compiles from is chunked and compressed.
        assert "Geometry/Pipe Nodes/stale" not in written
        assert all(d.chunks is not None and d.compression == "gzip" for d in written.values())
        # HEC writes terrain profiles and the network grid tables at compilation; every other recorded dataset is
        # ours, at the recorded path, with the recorded dtype and chunk shape.
        for path, entry in recorded.items():
            if "Terrain Profiles" in path or "/Davis/" in path:
                continue
            if "Side Inlets" in path:
                continue  # Davis's side-inlet library row is carried by no node, so no CSV row can create it
            assert path in written, path
            dataset = written[path]
            if isinstance(entry["dtype"], str):
                assert dataset.dtype == np.dtype(entry["dtype"]), path
            assert len(dataset.chunks) == len(entry["chunks"]), path
            if len(entry["chunks"]) == 2:
                assert dataset.chunks[1] == entry["chunks"][1], path
        # The network group exists before preparation, empty, with the attributes the plan's pipe settings need.
        member = hdf["Geometry/Pipe Networks/Davis"]
        assert len(member) == 0
        assert {"Data Date", "Property Tables Last Computed", "Version"} <= set(member.attrs)
        assert list(hdf["Geometry/Pipe Networks/Attributes"][()]["Name"]) == [b"Davis"]


def test_conduit_slope_is_rise_over_written_length(davis_hdf: Path, davis_network: hp.PipeNetwork) -> None:
    """Slope is derived from the elevations and length the file carries.

    HEC's shipped Davis Slope is not that (it differs from the stored elevation difference over the stored length by up
    to several percent, so it cannot be compared); HEC-RAS reads Slope as written and derives nothing (probe fact b).
    """
    with h5py.File(davis_hdf) as hdf:
        conduits = hdf["Geometry/Pipe Conduits/Attributes"][()]
    by_name = {c.name: c for c in davis_network.conduits}
    for row in conduits:
        c = by_name[row["Name"].decode()]
        assert row["Slope"] == pytest.approx((c.us_elevation_m - c.ds_elevation_m) / c.length_m, rel=1e-5)


# ----------------------------------------------------------------------------------------------------------------
# Small models
# ----------------------------------------------------------------------------------------------------------------

TOP_HEADER = [
    "node",
    "name",
    "top_inlet_elevation",
    "weir_length",
    "weir_coefficient",
    "orifice_area",
    "orifice_coefficient",
    "surcharge_only",
]
SIDE_HEADER = [
    "node",
    "name",
    "side_inlet_elevation",
    "shape",
    "rise",
    "span",
    "weir_coefficient",
    "orifice_coefficient",
    "surcharge_only",
]
CONDUIT_HEADER = [
    "name",
    "system_name",
    "modeling_approach",
    "mesh_cell_length",
    "us_backflow_loss",
    "ds_backflow_loss",
]


def _write_csv(path: Path, header: list[str], rows: list[list[str]]) -> Path:
    path.write_text("\n".join([",".join(header), *(",".join(r) for r in rows)]) + "\n")
    return path


class Mini:
    """A J1 -> [S1] -> O1 SWMM file; every part a test varies is an argument."""

    def __init__(
        self,
        tmp_path: Path,
        *,
        options: str = "FLOW_UNITS CMS\nLINK_OFFSETS DEPTH",
        storage: str | None = None,
        offsets: tuple[str, str] = ("0", "0"),
        invert: float = 12.0,
        shape: str = "CIRCULAR 1 0 0 0 1",
        extra: str = "",
        junction_rows: list[list[str]] | None = None,
        top_rows: list[list[str]] | None = None,
        side_rows: list[list[str]] | None = None,
        conduit_rows: list[list[str]] | None = None,
    ) -> None:
        down = "O1" if storage is None else "S1"
        lines = [
            "[OPTIONS]",
            options,
            "[JUNCTIONS]",
            f"J1 {invert} 3 0 0 0",
            "[OUTFALLS]",
            "O1 5 FREE NO",
        ]
        if storage is not None:
            lines += ["[STORAGE]", f"S1 8 2 0 {storage}"]
        lines += ["[CONDUITS]", f"C1 J1 {down} 100 0.013 {offsets[0]} {offsets[1]} 0 0"]
        if storage is not None:
            lines.append("C2 S1 O1 100 0.013 0 0 0 0")
        lines += ["[XSECTIONS]", f"C1 {shape}"]
        if storage is not None:
            lines.append("C2 CIRCULAR 1 0 0 0 1")
        lines += ["[COORDINATES]", "J1 0 0", "O1 200 0"]
        if storage is not None:
            lines.append("S1 100 0")
        lines.append(extra)
        self.inp = tmp_path / "m.inp"
        self.inp.write_text("\n".join(lines) + "\n")
        default_conduits = [["C1", "Base", "Hydraulic", "5", "0.1", "0.2"]]
        if storage is not None:
            default_conduits.append(["C2", "Base", "Hydraulic", "5", "0.1", "0.2"])
        self.csvs: dict[str, Path | None] = {
            "junction_node": _write_csv(
                tmp_path / "j.csv", ["name", "base_area"], [["J1", "4"]] if junction_rows is None else junction_rows
            ),
            "outfall_node": _write_csv(tmp_path / "o.csv", ["name", "base_area"], [["O1", "0"]]),
            "normal_depth_outfall": _write_csv(tmp_path / "n.csv", ["name", "friction_slope"], [["O1", "0.001"]]),
            "conduit": _write_csv(
                tmp_path / "c.csv", CONDUIT_HEADER, default_conduits if conduit_rows is None else conduit_rows
            ),
            "top_inlet": None if top_rows is None else _write_csv(tmp_path / "t.csv", TOP_HEADER, top_rows),
            "side_inlet": None if side_rows is None else _write_csv(tmp_path / "s.csv", SIDE_HEADER, side_rows),
        }

    def translate(self) -> hp.PipeTranslation:
        return hp.translate_pipe_network(self.inp, self.csvs)


def _messages(translation: hp.PipeTranslation) -> str:
    return "\n".join(f"{f.field}: {f.message}" for f in translation.findings)


def _accepted(translation: hp.PipeTranslation) -> hp.PipeNetwork:
    assert translation.findings == (), _messages(translation)
    assert translation.network is not None
    return translation.network


def _refused(translation: hp.PipeTranslation, *names: str) -> str:
    assert translation.network is None
    text = _messages(translation)
    assert translation.findings, "a refusal carries a finding"
    for name in names:
        assert name in text, f"{name!r} not named in:\n{text}"
    return text


def test_a_valid_small_model_translates(tmp_path: Path) -> None:
    network = _accepted(Mini(tmp_path).translate())
    assert [n.name for n in network.nodes] == ["J1", "O1"]
    assert {n.name: n.node_type for n in network.nodes} == {"J1": "Start", "O1": "External"}
    assert [(o.node, o.kind, o.friction_slope) for o in network.outfalls] == [("O1", "normal_depth", 0.001)]


# --- ADR-24 preflight refusals ---------------------------------------------------------------------------------


def test_name_over_64_characters_is_refused_naming_it(tmp_path: Path) -> None:
    long_name = "N" * 65
    m = Mini(tmp_path)
    m.inp.write_text(m.inp.read_text().replace("J1", long_name))
    m.csvs["junction_node"] = _write_csv(tmp_path / "j2.csv", ["name", "base_area"], [[long_name, "4"]])
    _refused(m.translate(), long_name)


def test_node_without_coordinates_is_refused_naming_it(tmp_path: Path) -> None:
    m = Mini(tmp_path)
    m.inp.write_text(m.inp.read_text().replace("J1 0 0", ""))
    _refused(m.translate(), "J1", "COORDINATES")


@pytest.mark.parametrize(
    ("section", "row", "name"),
    [
        ("PUMPS", "P1 J1 O1 CURVE1 ON 0 0", "P1"),
        ("ORIFICES", "OR1 J1 O1 SIDE 0 0.65", "OR1"),
        ("WEIRS", "W1 J1 O1 TRANSVERSE 0 3.3", "W1"),
        ("OUTLETS", "OL1 J1 O1 0 TABULAR/DEPTH X", "OL1"),
        ("DIVIDERS", "DV 5 OVERFLOW 0 0 0 0 0", "DV"),
    ],
)
def test_an_untranslated_swmm_object_is_refused_naming_it(tmp_path: Path, section: str, row: str, name: str) -> None:
    text = _refused(Mini(tmp_path, extra=f"[{section}]\n{row}").translate(), name)
    assert section in text


def test_unsupplied_values_are_refused_naming_the_element(tmp_path: Path) -> None:
    _refused(Mini(tmp_path, junction_rows=[]).translate(), "J1")  # a CSV with no row for J1
    blank = [["C1", "Base", "Hydraulic", "", "0.1", "0.2"]]
    _refused(Mini(tmp_path, conduit_rows=blank).translate(), "mesh_cell_length")
    m = Mini(tmp_path)
    m.csvs["junction_node"] = None  # a kind that may not be empty, with no CSV at all
    _refused(m.translate(), "junction_node")
    m = Mini(tmp_path)
    m.csvs["normal_depth_outfall"] = _write_csv(tmp_path / "n2.csv", ["name", "friction_slope"], [])
    _refused(m.translate(), "O1")


def test_a_conduit_shape_without_a_hec_equivalent_is_refused(tmp_path: Path) -> None:
    _refused(Mini(tmp_path, shape="TRIANGULAR 1 1 0 0 1").translate(), "C1", "TRIANGULAR")


def test_two_barrels_become_two_conduits_between_the_same_nodes(tmp_path: Path) -> None:
    network = _accepted(Mini(tmp_path, shape="CIRCULAR 1 0 0 0 2").translate())
    barrels = [c for c in network.conduits if c.swmm_link == "C1"]
    assert [c.name for c in barrels] == ["C1", "C1__barrel_2"]
    assert {(c.us_node, c.ds_node, c.rise_m, c.length_m) for c in barrels} == {
        (barrels[0].us_node, barrels[0].ds_node, barrels[0].rise_m, barrels[0].length_m)
    }
    # Both barrels end at the outfall's confluence junction, which one stub conduit joins to the outfall.
    assert (network.node("J1").conduits_out, network.node("O1_confl").conduits_in) == (2, 2)
    assert network.node("O1").conduits_in == 1


# --- DR-5 inlet rows -------------------------------------------------------------------------------------------

_TOP = ["J1", "Top 1", "12.5", "1", "3.3", "0.5", "0.67", "False"]
_SIDE = ["J1", "Side 1", "12.5", "Box", "0.5", "3", "3.0", "0.67", "False"]


def test_inlet_kinds_may_be_absent_or_header_only(tmp_path: Path) -> None:
    for top, side in ((None, None), ([], [])):
        network = _accepted(Mini(tmp_path, top_rows=top, side_rows=side).translate())
        assert all(n.top_inlet is None and n.side_inlet is None for n in network.nodes)
        assert network.node("J1").node_status == "US Junction"


def test_inlet_rows_attach_to_their_node_in_si(tmp_path: Path) -> None:
    m = Mini(tmp_path, options="FLOW_UNITS CFS\nLINK_OFFSETS DEPTH", top_rows=[_TOP], side_rows=[_SIDE])
    node = _accepted(m.translate()).node("J1")
    assert node.node_status == "US Junction -with top and side inlet "
    assert node.top_inlet is not None and node.side_inlet is not None
    assert node.top_inlet.elevation_m == pytest.approx(12.5 * FOOT)
    assert node.top_inlet.weir_length_m == pytest.approx(FOOT)
    assert node.top_inlet.orifice_area_m2 == pytest.approx(0.5 * FOOT**2)
    assert node.top_inlet.weir_coefficient == 3.3  # a coefficient is not converted
    assert node.side_inlet.rise_m == pytest.approx(0.5 * FOOT)
    assert node.side_inlet.span_m == pytest.approx(3 * FOOT)


@pytest.mark.parametrize(
    ("kind", "rows", "needle"),
    [
        ("top", [["O1", *_TOP[1:]]], "'O1'"),  # an outfall is no inlet carrier
        ("top", [["NOPE", *_TOP[1:]]], "'NOPE'"),
        ("top", [_TOP, _TOP], "'J1'"),  # one node named by two rows of one kind
        ("top", [[*_TOP[:2], "", *_TOP[3:]]], "top_inlet_elevation"),  # a supplied row needs every value
        ("top", [[*_TOP[:4], "", *_TOP[5:]]], "weir_coefficient"),
        ("top", [[*_TOP[:7], "maybe"]], "surcharge_only"),
        ("side", [[*_SIDE[:3], "Oval", *_SIDE[4:]]], "Oval"),
        ("side", [[*_SIDE[:4], "-1", *_SIDE[5:]]], "rise"),
    ],
)
def test_inlet_row_refusals_name_the_row(tmp_path: Path, kind: str, rows: list[list[str]], needle: str) -> None:
    m = Mini(tmp_path, top_rows=rows if kind == "top" else None, side_rows=rows if kind == "side" else None)
    _refused(m.translate(), needle)


def test_one_inlet_name_with_two_sets_of_values_is_refused(tmp_path: Path) -> None:
    other = ["S1", "Top 1", "9", "2", "3.3", "0.5", "0.67", "False"]
    m = Mini(tmp_path, storage="CYLINDRICAL 5 5 0", top_rows=[_TOP, other])
    _refused(m.translate(), "Top 1")


# --- DR-6 storage ----------------------------------------------------------------------------------------------


def _curve(points: list[tuple[float, float]]) -> str:
    return "[CURVES]\n" + "\n".join(f"SC {'Storage ' if i == 0 else ''}{x} {y}" for i, (x, y) in enumerate(points))


def _storage(tmp_path: Path, shape_text: str, curve: list[tuple[float, float]] | None = None, depth: int = 2):
    m = Mini(tmp_path, storage=shape_text, extra="" if curve is None else _curve(curve))
    m.inp.write_text(m.inp.read_text().replace("S1 8 2 0", f"S1 8 {depth} 0"))
    return m.translate()


def _storage_area(translation: hp.PipeTranslation) -> float:
    return _accepted(translation).node("S1").base_area_m2


def test_a_65_knot_tabular_curve_is_integrated_to_its_volume_equivalent_area(tmp_path: Path) -> None:
    # Trapezoids of 9-11 and 11-9 each average 10, so V(1) = 10 over depth 1, however many knots the curve has.
    alternating = [(i / 64, 9.0 if i % 2 == 0 else 11.0) for i in range(65)]
    assert _storage_area(_storage(tmp_path, "TABULAR SC", alternating, depth=1)) == pytest.approx(10.0)
    constant = [(i / 64, 10.0) for i in range(65)]
    assert _storage_area(_storage(tmp_path, "TABULAR SC", constant, depth=1)) == pytest.approx(10.0)


def test_functional_storage(tmp_path: Path) -> None:
    # A(d) = A0 + A1*d**A2 over D = 2, written as the volume-equivalent area V(D)/D.
    assert _storage_area(_storage(tmp_path, "FUNCTIONAL 0 1.5 7")) == pytest.approx(7.0)  # A1 = 0
    assert _storage_area(_storage(tmp_path, "FUNCTIONAL 2 0 7")) == pytest.approx(9.0)  # A2 = 0: A0 + A1
    # A1 = 2, A2 = 1, A0 = 7: V = 7*2 + 2*2**2/2 = 18.
    assert _storage_area(_storage(tmp_path, "FUNCTIONAL 2 1 7")) == pytest.approx(9.0)
    _refused(_storage(tmp_path, "FUNCTIONAL 0 0 0"), "S1")  # no area at all


def test_tabular_curve_forms(tmp_path: Path) -> None:
    def at_depth_one(curve: list[tuple[float, float]]) -> hp.PipeTranslation:
        return _storage(tmp_path, "TABULAR SC", curve, depth=1)

    _refused(at_depth_one([(0.0, 10.0)]), "S1")  # one point: no segment, V(D) = 0
    assert _storage_area(at_depth_one([(0.0, 10.0), (1.0, 10.0)])) == pytest.approx(10.0)
    # Every point below the full depth, the last segment wide enough to extrapolate with zero slope.
    assert _storage_area(at_depth_one([(0.0, 10.0), (0.5, 10.0)])) == pytest.approx(10.0)
    _refused(at_depth_one([(0.5, 10.0), (1.0, 10.0)]), "S1")  # does not start at depth 0
    # The area changes below full depth: V = 10*0.5 + (10 + 12)/2*0.5 = 10.5.
    assert _storage_area(at_depth_one([(0.0, 10.0), (0.5, 10.0), (1.0, 12.0)])) == pytest.approx(10.5)
    assert _storage_area(at_depth_one([(0.0, 10.0), (1.0, 12.0)])) == pytest.approx(11.0)


def test_cylindrical_conical_pyramidal_paraboloid(tmp_path: Path) -> None:
    assert _storage_area(_storage(tmp_path, "CYLINDRICAL 2 3 0")) == pytest.approx(math.pi / 4 * 6)
    assert _storage_area(_storage(tmp_path, "PYRAMIDAL 2 3 0")) == pytest.approx(6.0)
    assert _storage_area(_storage(tmp_path, "CONICAL 2 3 0")) > 0
    for shape in ("CONICAL", "PYRAMIDAL"):
        _refused(_storage(tmp_path, f"{shape} 2 3 1.5"), "S1")
    _refused(_storage(tmp_path, "PARABOLOID 2 3 0"), "S1", "PARABOLOID")


def test_storage_area_is_converted_to_square_meters(tmp_path: Path) -> None:
    m = Mini(tmp_path, options="FLOW_UNITS CFS\nLINK_OFFSETS DEPTH", storage="PYRAMIDAL 10 10 0")
    assert _accepted(m.translate()).node("S1").base_area_m2 == pytest.approx(100 * FOOT**2)


def test_junction_outfall_and_storage_model_validates_two_and_derives_one(tmp_path: Path) -> None:
    network = _accepted(Mini(tmp_path, storage="CYLINDRICAL 4 4 0").translate())
    by = {n.name: n for n in network.nodes}
    assert by["J1"].base_area_m2 == 4.0  # supplied junction value
    assert by["O1"].base_area_m2 == 0.0  # supplied outfall value
    assert by["S1"].base_area_m2 == pytest.approx(math.pi * 4)  # derived: a storage node needs no CSV row
    assert (by["S1"].node_type, by["O1"].node_type) == ("Junction", "External")
    # A junction-kind row naming the storage node names no junction of the file.
    m = Mini(tmp_path, storage="CYLINDRICAL 4 4 0", junction_rows=[["J1", "4"], ["S1", "9"]])
    _refused(m.translate(), "S1")


# --- DR-10 offsets and units -----------------------------------------------------------------------------------

_ELEVATION = "FLOW_UNITS CMS\nLINK_OFFSETS ELEVATION"


def _ends(m: Mini) -> tuple[float, float]:
    conduit = _accepted(m.translate()).conduits[0]
    return conduit.us_elevation_m, conduit.ds_elevation_m


def test_depth_and_elevation_offsets_give_the_same_conduit_end(tmp_path: Path) -> None:
    assert _ends(Mini(tmp_path, offsets=("0", "0")))[0] == 12.0  # DEPTH 0
    assert _ends(Mini(tmp_path, options=_ELEVATION, offsets=("12", "5")))[0] == 12.0  # ELEVATION 12 at invert 12
    assert _ends(Mini(tmp_path, options=_ELEVATION, offsets=("*", "5")))[0] == 12.0  # the MISSING marker is zero height
    assert _ends(Mini(tmp_path, offsets=("12", "0")))[0] == 24.0  # DEPTH 12 is 12 above the invert
    assert _ends(Mini(tmp_path, options=_ELEVATION, offsets=("15", "5")))[0] == 15.0
    conduit = _accepted(Mini(tmp_path, options=_ELEVATION, offsets=("12", "5")).translate()).conduits[0]
    assert conduit.us_offset_m == 0.0


def test_elevation_offset_below_the_node_invert_is_refused(tmp_path: Path) -> None:
    _refused(Mini(tmp_path, options=_ELEVATION, offsets=("11", "5")).translate(), "C1", "J1")


def test_cfs_model_converts_to_si(tmp_path: Path) -> None:
    m = Mini(
        tmp_path,
        options="FLOW_UNITS CFS\nLINK_OFFSETS DEPTH",
        offsets=("2", "0"),
        shape="RECT_CLOSED 3 4 0 0 1",
    )
    network = _accepted(m.translate())
    c, j = network.conduits[0], network.node("J1")
    assert c.length_m == pytest.approx(100 * FOOT)
    assert (c.rise_m, c.span_m, c.shape) == (pytest.approx(3 * FOOT), pytest.approx(4 * FOOT), "Box")
    assert j.invert_m == pytest.approx(12 * FOOT)
    assert c.us_offset_m == pytest.approx(2 * FOOT)
    assert c.us_elevation_m == pytest.approx(14 * FOOT)
    assert c.max_cell_length_m == pytest.approx(5 * FOOT)  # the CSV's lengths are in the SWMM file's units
    assert c.mannings_n == 0.013
    assert j.base_area_m2 == pytest.approx(4 * FOOT**2)


def test_unknown_flow_units_and_link_offsets_are_refused(tmp_path: Path) -> None:
    _refused(Mini(tmp_path, options="FLOW_UNITS GALLONS").translate(), "GALLONS")
    _refused(Mini(tmp_path, options="FLOW_UNITS CMS\nLINK_OFFSETS SIDEWAYS").translate(), "SIDEWAYS")


# --- Outfall boundaries ----------------------------------------------------------------------------------------


def test_outfall_boundaries_carry_their_stage_series_in_si(tmp_path: Path) -> None:
    extra = "[TIMESERIES]\nTS 0 1.0 2 3.0\n[CURVES]\nTD Tidal 0 1 12 3 24 1"
    expected = {
        "fixed": [2.5 * FOOT] * 3,
        "tidal": [1.0 * FOOT, (1 + 2 / 12) * FOOT, (1 + 4 / 12) * FOOT],
        "timeseries": [1.0 * FOOT, 2.0 * FOOT, 3.0 * FOOT],
    }
    for outfall, kind in (("FIXED 2.5", "fixed"), ("TIDAL TD", "tidal"), ("TIMESERIES TS", "timeseries")):
        m = Mini(tmp_path, options="FLOW_UNITS CFS\nLINK_OFFSETS DEPTH", extra=extra)
        m.inp.write_text(m.inp.read_text().replace("O1 5 FREE NO", f"O1 5 {outfall} NO"))
        (boundary,) = _accepted(m.translate()).outfalls
        assert boundary.kind == kind
        np.testing.assert_allclose(boundary.stage_series_m(datetime(2020, 1, 1), 3, 3600), expected[kind])


def test_normal_depth_outfall_has_no_stage_series(tmp_path: Path) -> None:
    (boundary,) = _accepted(Mini(tmp_path).translate()).outfalls
    with pytest.raises(ValueError, match="O1"):
        boundary.stage_series_m(datetime(2020, 1, 1), 2, 60)


def test_an_outfall_without_a_stage_is_refused(tmp_path: Path) -> None:
    m = Mini(tmp_path)
    m.inp.write_text(m.inp.read_text().replace("O1 5 FREE NO", "O1 5 FIXED notanumber NO"))
    _refused(m.translate(), "O1")


# --- Per-event hydrographs (finding F1) -------------------------------------------------------------------------


def _snap_to_50_unit_cell(x: float, y: float) -> tuple[float, float]:
    """The centre of the 50-unit DEM cell holding (x, y): where the toolkit's hydrograph writer places a node."""
    return math.floor(x / 50) * 50 + 25.0, math.floor(y / 50) * 50 + 25.0


def _hyg_pair(tmp_path: Path, columns: dict[tuple[float, float], list[float]]) -> tuple[Path, Path]:
    """A ``tseries.hyg`` / ``loc.txt`` pair in the toolkit's format: hour column, then one column per cell position."""
    hours = [0.0, 0.1, 0.2]
    series = tmp_path / "tseries.hyg"
    series.write_text(
        "%Runoff for sim 0\n%Time(hr) Discharge (m3/s)\n"
        + "\n".join(",".join([str(h), *(str(col[i]) for col in columns.values())]) for i, h in enumerate(hours))
        + "\n"
    )
    locs = tmp_path / "loc.txt"
    locs.write_text("%X-Location,Y-Location\n" + "".join(f"{x},{y}\n" for x, y in columns) + "")
    return series, locs


def test_a_hydrograph_column_at_a_dem_cell_centre_is_the_flow_of_the_runoff_node_in_that_cell(tmp_path: Path) -> None:
    """Input class: every real event, whose columns sit at DEM cell centres and not at the nodes' own positions.

    Why: ``swmm_runoff_modeling.hydrograph_frame`` keys each column at the cell centre nearest its nodes
    (``return_df_of_nodes_grouped_by_DEM_gridcell``), so a match on the node's own coordinates raises for any node
    that is not exactly at a cell centre. Interface premise: ``cell_centre_of(x, y)`` is a keyword argument giving the
    centre of the DEM cell that holds a point; the test enforces it. Kills it: matching columns to nodes by the
    node's own position. Shape row: B1's does-clause, "builds per-event flow hydrograph series per runoff-receiving
    node".
    """
    network = _accepted(Mini(tmp_path, storage="CYLINDRICAL 4 4 0").translate())
    network = dataclasses.replace(network, runoff_nodes=("J1", "S1"))
    series, locs = _hyg_pair(tmp_path, {(25.0, 25.0): [1.0, 2.0, 1.0], (125.0, 25.0): [0.5, 0.5, 0.5]})
    got = hp.node_hydrographs(network, series, locs, cell_centre_of=_snap_to_50_unit_cell)
    assert got.interval_s == 360
    assert dict(got.series) == {"J1": [1.0, 2.0, 1.0], "S1": [0.5, 0.5, 0.5]}


def test_two_runoff_nodes_in_one_dem_cell_split_the_cell_column_equally(tmp_path: Path) -> None:
    """Input class: runoff-receiving nodes whose DEM cell is the same (real Norfolk events have them).

    Why: the hydrograph pair holds one summed column per cell. PROVISIONAL rule: the cell's column is split equally
    between its nodes, so the cell's volume is conserved. Premise as above. Kills it: assigning the whole column to
    one node, or to every node (volume doubled). Shape row: B1's does-clause.
    """
    network = _accepted(Mini(tmp_path, storage="CYLINDRICAL 4 4 0").translate())
    network = dataclasses.replace(network, runoff_nodes=("J1", "S1"))
    series, locs = _hyg_pair(tmp_path, {(25.0, 25.0): [1.0, 2.0, 1.0]})

    def one_cell(x: float, y: float) -> tuple[float, float]:
        return 25.0, 25.0

    got = hp.node_hydrographs(network, series, locs, cell_centre_of=one_cell)
    assert dict(got.series) == {"J1": [0.5, 1.0, 0.5], "S1": [0.5, 1.0, 0.5]}
    assert [a + b for a, b in zip(got.series["J1"], got.series["S1"], strict=True)] == [1.0, 2.0, 1.0]


# ----------------------------------------------------------------------------------------------------------------
# Base-area ratio cap
# ----------------------------------------------------------------------------------------------------------------


def _ratio_network(areas: dict[str, float], kinds: dict[str, str], pairs: list[tuple[str, str]]) -> hp.PipeNetwork:
    nodes = tuple(
        hp.PipeNode(n, "S", kinds.get(n, "junction"), "Junction", "None", 1, 1, 0.0, a, 0.0, 0.0)
        for n, a in areas.items()
    )
    conduits = tuple(
        hp.PipeConduit(
            f"c{i}", "S", us, ds, "Normal", 5.6, 5.6, "Ellipse", 1.0, 1.5, 0.013, 0, 0, 0, 0, 0, 0, 0, 0, False
        )
        for i, (us, ds) in enumerate(pairs)
    )
    return hp.PipeNetwork(nodes=nodes, conduits=conduits)


def test_base_area_ratio_cap_lowers_the_pond_to_ratio_90_and_leaves_the_junctions() -> None:
    """Norfolk's S1 (10143.68 m^2) beside F143594 (3.3445 m^2, ratio 3033) falls to 90x F143594; the junctions stay."""
    areas = {"S1": 10143.68, "F143594": 3.344509, "F143591": 3.344509}
    network = hp._cap_base_area_ratio(
        _ratio_network(areas, {"S1": "storage"}, [("S1", "F143594"), ("F143594", "F143591")])
    )
    assert network.node("S1").base_area_m2 == pytest.approx(3.344509 * hp.PIPE_BASE_AREA_RATIO_TARGET)
    assert network.node("S1").base_area_m2 == pytest.approx(301.0, abs=0.1)
    assert network.node("F143594").base_area_m2 == 3.344509
    assert network.node("F143591").base_area_m2 == 3.344509


def test_base_area_ratio_cap_leaves_pairs_under_the_limit_and_skips_conduits_at_an_outfall() -> None:
    areas = {"T66": 867.63, "J": 3.344509, "O": 1.0}
    network = _ratio_network(areas, {"O": "outfall"}, [("T66", "J"), ("T66", "O")])
    assert hp._cap_base_area_ratio(network) is network  # 259 and 868 are under 1000
    huge = _ratio_network({"S": 1.0e6, "O": 1.0}, {"O": "outfall"}, [("S", "O")])
    assert hp._cap_base_area_ratio(huge).node("O").base_area_m2 == 1.0
    assert hp._cap_base_area_ratio(huge).node("S").base_area_m2 == 1.0e6  # a conduit at an outfall is skipped


# ----------------------------------------------------------------------------------------------------------------
# Pipe-node minimum-area table (DR-3)
# ----------------------------------------------------------------------------------------------------------------


def _pond_beside_a_junction(tmp_path: Path) -> Mini:
    """J1 (4 m^2) -> S1 (a 100 m x 100 m pyramid, 10000 m^2) -> O1: the cap lowers S1 to 90 x 4 = 360 m^2."""
    return Mini(tmp_path, storage="PYRAMIDAL 100 100 0")


def _areas(translation: hp.PipeTranslation) -> dict[str, float]:
    return {n.name: n.base_area_m2 for n in _accepted(translation).nodes}


def test_a_minimum_area_raises_only_the_named_node_and_leaves_every_other_node_as_capped(tmp_path: Path) -> None:
    m = _pond_beside_a_junction(tmp_path)
    unfloored = _areas(m.translate())
    assert unfloored == {"J1": 4.0, "S1": pytest.approx(360.0), "O1": 0.0}
    floored = _areas(hp.translate_pipe_network(m.inp, m.csvs, {"J1": 10.0}))
    assert floored == {"J1": 10.0, "S1": pytest.approx(360.0), "O1": 0.0}


def test_a_minimum_area_is_applied_after_the_cap_so_a_raised_node_does_not_change_what_the_cap_lowers(
    tmp_path: Path,
) -> None:
    m = _pond_beside_a_junction(tmp_path)
    # Floored before the cap, J1 = 500 would put the pair at ratio 20 and leave S1 at 10000; after the cap S1 is 360.
    areas = _areas(hp.translate_pipe_network(m.inp, m.csvs, {"J1": 500.0}))
    assert areas["J1"] == 500.0
    assert areas["S1"] == pytest.approx(360.0)


def test_a_minimum_area_never_lowers_a_node(tmp_path: Path) -> None:
    m = _pond_beside_a_junction(tmp_path)
    assert _areas(hp.translate_pipe_network(m.inp, m.csvs, {"J1": 1.0, "S1": 50.0}))["J1"] == 4.0
    assert _areas(hp.translate_pipe_network(m.inp, m.csvs, {"S1": 50.0}))["S1"] == pytest.approx(360.0)


def test_an_empty_or_absent_minimum_area_table_changes_nothing(tmp_path: Path) -> None:
    m = _pond_beside_a_junction(tmp_path)
    expected = _accepted(m.translate())
    assert _accepted(hp.translate_pipe_network(m.inp, m.csvs, {})) == expected
    assert _accepted(hp.translate_pipe_network(m.inp, m.csvs, None)) == expected


def test_a_minimum_area_for_a_name_that_is_no_node_is_refused_naming_it_with_the_table_as_the_field(
    tmp_path: Path,
) -> None:
    m = _pond_beside_a_junction(tmp_path)
    translation = hp.translate_pipe_network(m.inp, m.csvs, {"J1": 10.0, "F143594X": 10.0, "J2X": 5.0})
    _refused(translation, "F143594X", "J2X")
    assert {f.field for f in translation.findings} == {"hecras_pipe_node_min_area_m2"}
    assert len(translation.findings) == 2  # the real node J1 is not a finding


@pytest.mark.contract("geometry-string-column-refusal")
@pytest.mark.parametrize("value", [None, 1])
def test_a_non_string_in_a_string_column_is_refused_and_never_written_as_text(value: object) -> None:
    with pytest.raises(TypeError, match="not a string"):
        hp._structured([("Name", "S")], [("ok",), (value,)])
