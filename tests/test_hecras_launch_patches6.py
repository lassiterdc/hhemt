"""Sixth set of Rivanna launch patches of the Norfolk HEC-RAS ensemble, upstreamed: an outfall that receives several
conduits is split behind one stub conduit (the solver crashes on a multi-conduit External node), and a plan HDF left
holding a Results group by a killed solve makes the preparation stage INCOMPLETE (the solver refuses an existing
output).

Every check runs on stand-ins; no Wine, image or solver runs.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace

import h5py

from hhemt.adapters import _hecras_pipe as hp
from hhemt.adapters import base, registry

# --- the outfall split ----------------------------------------------------------------------------------------------


def _node(name: str, kind: str, x: float, y: float, *, invert: float = 1.0, conduits_in=0, conduits_out=0):
    node_type = "External" if kind == "outfall" else "Junction"
    return hp.PipeNode(
        name=name,
        system_name="S",
        swmm_kind=kind,
        node_type=node_type,
        node_status=hp._node_status(node_type, False, False),
        conduits_in=conduits_in,
        conduits_out=conduits_out,
        invert_m=invert,
        base_area_m2=2.0,
        x=x,
        y=y,
    )


def _conduit(name: str, us: hp.PipeNode, ds: hp.PipeNode, *, rise=1.0, span=1.0):
    return hp.PipeConduit(
        name=name,
        system_name="S",
        us_node=us.name,
        ds_node=ds.name,
        modeling_approach="Hydraulic",
        length_m=math.hypot(ds.x - us.x, ds.y - us.y),
        max_cell_length_m=10.0,
        shape="Circular",
        rise_m=rise,
        span_m=span,
        mannings_n=0.013,
        us_offset_m=0.2,
        ds_offset_m=0.3,
        us_elevation_m=us.invert_m + 0.2,
        ds_elevation_m=ds.invert_m + 0.3,
        us_entrance_loss=0.5,
        ds_exit_loss=1.0,
        us_backflow_loss=1.0,
        ds_backflow_loss=0.5,
        flap_gate=True,
        vertices=((us.x, us.y), (ds.x, ds.y)),
        swmm_link=name,
    )


def _two_into_one_outfall() -> hp.PipeNetwork:
    a, b = _node("A", "junction", 0.0, 10.0, conduits_out=1), _node("B", "junction", 0.0, -10.0, conduits_out=1)
    out = _node("O", "outfall", 20.0, 0.0, invert=0.5, conduits_in=2)
    c = _node("C", "junction", 40.0, 0.0, conduits_out=1)
    solo_out = _node("P", "outfall", 60.0, 0.0, conduits_in=1)
    conduits = (
        _conduit("CA", a, out, rise=0.6, span=0.6),
        _conduit("CB", b, out, rise=1.2, span=1.2),
        _conduit("CS", c, solo_out),
    )
    return hp.PipeNetwork(nodes=(a, b, out, c, solo_out), conduits=conduits)


def test_a_multi_conduit_outfall_receives_exactly_one_stub_and_every_original_conduit_is_kept():
    network = _two_into_one_outfall()
    split = hp._split_outfall_confluences(network)

    incoming = [c for c in split.conduits if c.ds_node == "O"]
    assert [c.name for c in incoming] == ["O_stub"]
    assert {c.name for c in network.conduits} <= {c.name for c in split.conduits}
    assert len(split.conduits) == len(network.conduits) + 1
    # The flow of both original conduits still reaches the outfall, through the confluence junction, the only way in.
    assert {c.name for c in split.conduits if c.ds_node == "O_confl"} == {"CA", "CB"}
    assert {c.us_node for c in incoming} == {"O_confl"}
    junction = split.node("O_confl")
    assert (junction.swmm_kind, junction.conduits_in, junction.conduits_out) == ("junction", 2, 1)
    assert split.node("O").conduits_in == 1
    assert [n.name for n in split.nodes if n.swmm_kind == "outfall"] == ["O", "P"]


def test_the_stub_has_the_largest_incoming_section_and_the_outfall_invert_and_stands_for_no_swmm_link():
    split = hp._split_outfall_confluences(_two_into_one_outfall())
    stub = next(c for c in split.conduits if c.name == "O_stub")
    assert (stub.rise_m, stub.span_m) == (1.2, 1.2)
    assert stub.length_m == hp.OUTFALL_STUB_LENGTH_M
    assert stub.us_elevation_m == stub.ds_elevation_m == 0.5
    assert stub.us_offset_m == stub.ds_offset_m == 0.0
    assert not stub.flap_gate
    assert stub.swmm_link == ""
    # The confluence sits one stub length from the outfall, and every inflowing conduit now ends there.
    junction = split.node("O_confl")
    assert math.isclose(math.hypot(junction.x - 20.0, junction.y), hp.OUTFALL_STUB_LENGTH_M)
    for name in ("CA", "CB"):
        assert next(c for c in split.conduits if c.name == name).vertices[-1] == (junction.x, junction.y)


def test_an_outfall_with_a_single_conduit_is_untouched():
    network = _two_into_one_outfall()
    split = hp._split_outfall_confluences(network)
    assert next(c for c in split.conduits if c.name == "CS") == next(c for c in network.conduits if c.name == "CS")
    assert split.node("P") == network.node("P")
    solo = hp.PipeNetwork(
        nodes=tuple(n for n in network.nodes if n.name in {"C", "P"}),
        conduits=tuple(c for c in network.conduits if c.name == "CS"),
    )
    assert hp._split_outfall_confluences(solo) == solo


# --- judge_completion: a stale Results group ------------------------------------------------------------------------


def _run(tmp_path: Path):
    logfile = tmp_path / "model.log"
    run = SimpleNamespace(
        _scenario=SimpleNamespace(scen_paths=SimpleNamespace(sim_folder=tmp_path / "sim")),
        _analysis_level_model_logfile=lambda key: logfile,
    )
    return run, logfile


def _prepared(folder: Path, *, results: bool) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "prepare_result.json").write_text(json.dumps({"steps": [{"ok": True}]}))
    for name in ("proj.b01", "proj.x01"):
        (folder / name).write_bytes(b"x")
    with h5py.File(folder / "proj.p01.tmp.hdf", "w") as hdf:
        if results:
            hdf.create_group("Results")


def test_a_plan_hdf_with_results_and_no_finish_line_makes_the_preparation_incomplete(tmp_path):
    run, logfile = _run(tmp_path)
    folder = tmp_path / "sim" / "out_hecras2d"
    judge = registry.get("hecras2d").judge_completion

    _prepared(folder, results=False)
    assert judge(run, 0) is base.CompletionVerdict.COMPLETE  # a fresh plan HDF, no results: unchanged

    _prepared(folder, results=True)
    assert judge(run, 0) is base.CompletionVerdict.INCOMPLETE  # killed solve: results, no finish line
    logfile.write_text("aborted\n")
    assert judge(run, 0) is base.CompletionVerdict.INCOMPLETE

    logfile.write_text("... Finished Unsteady Flow Simulation\n")
    assert judge(run, 0) is base.CompletionVerdict.COMPLETE  # a finished solve leaves its results alone
    assert judge(run, 1) is base.CompletionVerdict.COMPLETE
