"""AC-K3-1: a pond on the 2D surface is stored once, and its small pipe node reaches it."""

import json
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

from hhemt import validation
from hhemt.adapters import registry
from hhemt.adapters._hecras_pipe import translate_pipe_network
from hhemt.adapters.hecras2dpipe import SURFACE_STORAGE_RECORD
from hhemt.exceptions import ConfigurationError
from hhemt.surface.locator import SurfaceProducts
from tests import test_hecras2dpipe_adapter as pipe_tests

pytestmark = pytest.mark.contract("hecras-pipe-surface-storage")

FIELD = "hecras_pipe_surface_storage_node_area_m2"
KEY = "hecras2dpipe"
#: S1 has invert 8 m and depth 2 m, so its full level is 10 m. Columns 14 to 16 are the pond that holds S1's point
#: (column 15) at 9 m; column 5 is a separate hollow at 8.5 m.
GROUND = [20.0] * 30
GROUND[14:17] = [9.0, 9.0, 9.0]
GROUND[5] = 8.5


def _files(tmp_path: Path, *, crest: float = 9.0, surcharge: str = "false", inlet: bool = True):
    row = f"S1,T1,{crest},20,3,20,0.67,{surcharge}" if inlet else None
    return pipe_tests._network_files(tmp_path, storage=True, top_inlet_row=row)


def _system(tmp_path: Path, mapping: dict[str, float], *, node_x: float | None = None, **files):
    inp, csvs = _files(tmp_path, **files)
    system = pipe_tests._system(
        tmp_path,
        inp,
        csvs,
        dem_row=" ".join(str(z) for z in GROUND),
        node_overrides={} if node_x is None else {"S1": [node_x, 0.0]},
    )
    setattr(system.cfg_system, FIELD, mapping)
    return system


def _compiled_stage():
    """The connected preparation stand-in, with the mesh cells' corners as HEC-RAS compiles them."""
    base = pipe_tests._connected_hec_stage()

    def run_stage(system, key, stage, **kwargs):
        code = base(system, key, stage, **kwargs)
        grid = pipe_tests.family.prepared_grid(system)
        size = grid.cell_size_m
        points, corners = [], []
        for row in range(grid.nrows):
            for col in range(grid.ncols):
                x, y = grid.x_min + col * size, grid.y_max - row * size
                corners.append(range(len(points), len(points) + 4))
                points += [(x, y), (x + size, y), (x + size, y - size), (x, y - size)]
        with h5py.File(Path(kwargs["workdir"]) / pipe_tests.GEOMETRY_HDF, "r+") as hdf:
            area = hdf["Geometry/2D Flow Areas/Perimeter 1"]
            # Each cell's lowest ground is the ground of its column, as the terrain gives it.
            area["Cells Minimum Elevation"][...] = np.tile(np.asarray(GROUND, dtype="f4"), grid.nrows)[
                : area["Cells Minimum Elevation"].size
            ]
            area.create_dataset("FacePoints Coordinate", data=np.asarray(points))
            area.create_dataset("Cells FacePoint Indexes", data=np.asarray([list(c) for c in corners], dtype="i4"))
        return code

    run_stage.calls = base.calls
    return run_stage


def test_a_mapped_node_is_a_small_junction_with_its_inlet_and_the_record_holds_both_volumes(tmp_path):
    folder = pipe_tests._build(_system(tmp_path, {"S1": 20.0}), _compiled_stage())

    with h5py.File(folder / pipe_tests.GEOMETRY_HDF) as hdf:
        table = hdf["Geometry/Pipe Nodes/Attributes"][:]
    node = {bytes(r["Name"]).decode(): r for r in table}["S1"]
    assert node["Base Area"] == 20.0
    assert node["Invert Elevation"] == 8.0
    assert bytes(node["Top Inlet Type"]).decode() == "T1"

    record = json.loads((folder / SURFACE_STORAGE_RECORD).read_text())["S1"]
    # 10 rows of three 10 m pixels, 1 m below the full level; the separate hollow of column 5 is not the pond.
    assert record["surface_volume_m3"] == pytest.approx(3000.0)
    assert record["swmm_volume_m3"] == pytest.approx(200.0)
    assert record["crest_m"] == 9.0


@pytest.mark.parametrize(
    ("kwargs", "reason"),
    [
        ({"surcharge": "true"}, "surcharge_only"),
        ({"crest": 9.06}, "above the lowest ground"),
        ({"crest": 7.9}, "below its invert"),
        ({"crest": 8.5, "node_x": 5.0}, "holds none of the ground"),
    ],
    ids=["one-way", "raised-crest", "buried-crest", "cell-in-another-hollow"],
)
def test_an_opening_that_does_not_reach_its_pond_leaves_the_build_incomplete(tmp_path, kwargs, reason):
    # node_x moves S1 to x = 5 m, column 5: low ground below the full level that is not connected to the pond.
    system = _system(tmp_path, {"S1": 20.0}, **kwargs)
    folder = pipe_tests._folder(system)
    with pytest.raises(ConfigurationError, match=reason):
        pipe_tests._build(system, _compiled_stage())
    assert not pipe_tests.family.shared_build_complete(folder)
    assert not (folder / SURFACE_STORAGE_RECORD).exists()


@pytest.mark.parametrize(
    ("mapping", "inlet", "named"),
    [({"J1": 20.0}, True, "J1"), ({"S9": 20.0}, True, "S9"), ({"S1": 20.0}, False, "no top inlet")],
    ids=["junction", "unknown", "no-inlet"],
)
def test_the_translator_refuses_a_name_it_cannot_make_a_surface_node(tmp_path, mapping, inlet, named):
    inp, csvs = _files(tmp_path, inlet=inlet)
    translation = translate_pipe_network(inp, csvs, None, mapping)
    assert translation.network is None
    assert [f.field for f in translation.findings] == [FIELD]
    assert named in translation.findings[0].message


def test_an_empty_map_keeps_the_storage_node_and_its_area(tmp_path):
    inp, csvs = _files(tmp_path)
    network = translate_pipe_network(inp, csvs, None, {}).network
    assert (network.node("S1").swmm_kind, network.node("S1").base_area_m2) == ("storage", 100.0)
    assert network.surface_storage == ()


def test_the_map_is_a_new_shared_build(tmp_path):
    folders = {pipe_tests._folder(_system(tmp_path, mapping)) for mapping in ({}, {"S1": 20.0}, {"S1": 30.0})}
    assert len(folders) == 3


def test_a_non_empty_map_reads_the_terrain_without_storage_fill():
    stanza = SimpleNamespace(storage=object())
    uses = [
        SurfaceProducts.uses_storage_fill(
            SimpleNamespace(surface_preparation=stanza, **{FIELD: mapping}), registry.descriptor(key)
        )
        for mapping in ({}, {"S1": 20.0})
        for key in (KEY, "hecras2dloose")
    ]
    assert uses == [True, True, False, True]


@pytest.mark.parametrize(
    ("filled", "inlet_nodes", "refused"),
    [(["S1"], ["S1"], []), (["S1", "T66"], ["S1"], ["T66"]), (["S1"], ["J1"], ["S1"])],
    ids=["complete", "fill-polygon-outside-map", "no-inlet-row"],
)
def test_preflight_refuses_a_pond_stored_nowhere_and_a_node_with_no_inlet_row(
    tmp_path, monkeypatch, filled, inlet_nodes, refused
):
    top = tmp_path / "top.csv"
    top.write_text("node,name\n" + "".join(f"{node},T1\n" for node in inlet_nodes))
    monkeypatch.setattr(
        "hhemt.surface.storage.read_storage_dispositions",
        lambda config, **kwargs: ([SimpleNamespace(node_name=n) for n in filled], []),
    )
    monkeypatch.setattr(validation, "_licensed_adapter_descriptors", lambda cfg: [(KEY, registry.descriptor(KEY))])
    cfg_system = SimpleNamespace(
        surface_preparation=SimpleNamespace(storage=object()),
        crs=SimpleNamespace(horizontal_epsg=32617),
        supplementary_inputs={KEY: {"pipe_network": {"top_inlet": str(top)}}},
        **{FIELD: {"S1": 20.0}},
    )
    result = validation.ValidationResult()
    validation._validate_surface_held_storage(cfg_system, SimpleNamespace(), result)
    assert [error.message.rsplit(": ", 1)[1] for error in result.errors] == refused
