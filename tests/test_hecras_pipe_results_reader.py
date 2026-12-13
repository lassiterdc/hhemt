"""The HEC-RAS pipe results reader over the recorded Davis plan HDF and small synthetic plans."""

from __future__ import annotations

import shutil
from pathlib import Path

import h5py
import numpy as np
import pytest

from hhemt.adapters._hecras_pipe_results import LINK_DIM, NODE_DIM, read_pipe_results
from hhemt.exceptions import ProcessingError

FIXTURES = Path(__file__).parent / "fixtures" / "hecras"
DAVIS = FIXTURES / "hecras_7_0_2_davis_pipe.p01.hdf"
NO_PIPES = FIXTURES / "hecras_7_0_2_event_C.p01.hdf"

NODES = "Geometry/Pipe Nodes/Attributes"
CONDUITS = "Geometry/Pipe Conduits/Attributes"
SERIES = "Results/Unsteady/Output/Output Blocks/Base Output/Unsteady Time Series/Pipe Networks"
FT = 0.3048


def _names(group: str) -> list[str]:
    with h5py.File(DAVIS, "r") as hdf:
        return [n.decode().strip() for n in hdf[group][:]["Name"]]


def _colmax(a: np.ndarray) -> np.ndarray:
    """Column maximum, NaN for a column with no finite value (independent of the reader's helper)."""
    out = np.full(a.shape[1], np.nan)
    for j in range(a.shape[1]):
        col = a[:, j][np.isfinite(a[:, j])]
        if col.size:
            out[j] = col.max()
    return out


def test_davis_keys_are_the_geometry_names():
    nodes, links = read_pipe_results(DAVIS)
    assert sorted(nodes[NODE_DIM].values) == sorted(_names(NODES))
    assert list(links[LINK_DIM].values) == _names(CONDUITS)
    assert set(nodes.data_vars) == {"max_hgl", "max_depth"}
    assert set(links.data_vars) == {"max_flow"}


def test_davis_values_match_independent_recomputation_in_si():
    nodes, links = read_pipe_results(DAVIS)
    with h5py.File(DAVIS, "r") as hdf:
        base = f"{SERIES}/Davis"
        wse = hdf[f"{base}/Nodes/Water Surface"][:].astype("float64")
        us = hdf[f"{base}/Pipes/Pipe Flow US"][:].astype("float64")
        ds = hdf[f"{base}/Pipes/Pipe Flow DS"][:].astype("float64")
        table = hdf[NODES][:]
    by_name = dict(zip(_names(NODES), table["Invert Elevation"].astype("float64"), strict=True))
    invert = np.array([by_name[n] for n in nodes[NODE_DIM].values])
    hgl = _colmax(wse) * FT
    np.testing.assert_allclose(nodes["max_hgl"].values, hgl, rtol=1e-12, equal_nan=True)
    np.testing.assert_allclose(nodes["max_depth"].values, hgl - invert * FT, rtol=1e-9, atol=1e-9, equal_nan=True)
    flow = np.fmax(_colmax(np.abs(us)), _colmax(np.abs(ds))) * FT**3
    np.testing.assert_allclose(links["max_flow"].values, flow, rtol=1e-12, equal_nan=True)
    assert np.isfinite(nodes["max_hgl"].values).any()
    assert np.isfinite(links["max_flow"].values).any()


def test_davis_node_names_label_the_columns_whose_datum_is_their_invert():
    """Per node, water surface minus solver depth is the node's invert; a mislabelled column breaks it."""
    nodes, _ = read_pipe_results(DAVIS)
    with h5py.File(DAVIS, "r") as hdf:
        base = f"{SERIES}/Davis/Nodes"
        datum = np.nanmedian(
            hdf[f"{base}/Water Surface"][:].astype("float64") - hdf[f"{base}/Depth"][:].astype("float64"), axis=0
        )
        table = hdf[NODES][:]
    invert = dict(zip(_names(NODES), table["Invert Elevation"].astype("float64"), strict=True))
    expected = np.array([invert[n] for n in nodes[NODE_DIM].values])
    finite = np.isfinite(datum)
    assert finite.sum() == len(datum) - 1
    np.testing.assert_allclose(datum[finite], expected[finite], atol=1e-3)


def test_davis_depth_agrees_with_the_solver_depth_dataset():
    """max_depth (surface maximum minus invert) equals the solver's own maximum Depth where both are finite."""
    nodes, _ = read_pipe_results(DAVIS)
    with h5py.File(DAVIS, "r") as hdf:
        depth = hdf[f"{SERIES}/Davis/Nodes/Depth"][:].astype("float64")
    solver = _colmax(depth) * FT
    got = nodes["max_depth"].values
    ok = np.isfinite(solver) & np.isfinite(got)
    assert ok.any()
    np.testing.assert_allclose(got[ok], solver[ok], atol=1e-3)


def _plan(path: Path, *, units: bytes = b"SI Units", wse=None, us=None, ds=None, networks=("Net",), invert=(1.0, 2.0)):
    """A minimal pipe plan: two nodes, two conduits; ``None`` for a series omits that dataset."""
    node_t = np.dtype([("Name", "S8"), ("Invert Elevation", "f8")])
    link_t = np.dtype([("Name", "S8")])
    with h5py.File(path, "w") as hdf:
        hdf.attrs["Units System"] = units
        hdf[NODES] = np.array([(b"NA", invert[0]), (b"NB", invert[1])], dtype=node_t)
        hdf[CONDUITS] = np.array([(b"C1",), (b"C2",)], dtype=link_t)
        for net in networks:
            base = f"{SERIES}/{net}"
            for name, data in (("Nodes/Water Surface", wse), ("Pipes/Pipe Flow US", us), ("Pipes/Pipe Flow DS", ds)):
                if data is not None:
                    hdf[f"{base}/{name}"] = np.asarray(data, dtype="f8")
    return path


def test_flow_is_largest_magnitude_over_both_ends(tmp_path):
    p = _plan(
        tmp_path / "a.hdf",
        wse=[[1.5, 2.5], [3.0, 2.0]],
        us=[[1.0, -4.0], [-2.0, 1.0]],
        ds=[[0.5, 1.0], [3.0, -6.0]],
    )
    _, links = read_pipe_results(p)
    np.testing.assert_allclose(links["max_flow"].values, [3.0, 6.0])


def test_us_customary_converts_to_si_and_si_is_untouched(tmp_path):
    kw = dict(wse=[[5.0, 6.0]], us=[[10.0, 20.0]], ds=[[1.0, 2.0]])
    nodes, links = read_pipe_results(_plan(tmp_path / "us.hdf", units=b"US Customary", **kw))
    np.testing.assert_allclose(nodes["max_hgl"].values, np.array([5.0, 6.0]) * FT)
    np.testing.assert_allclose(nodes["max_depth"].values, (np.array([5.0, 6.0]) - [1.0, 2.0]) * FT)
    np.testing.assert_allclose(links["max_flow"].values, np.array([10.0, 20.0]) * FT**3)
    nodes, links = read_pipe_results(_plan(tmp_path / "si.hdf", units=b"SI Units", **kw))
    np.testing.assert_allclose(nodes["max_hgl"].values, [5.0, 6.0])
    np.testing.assert_allclose(nodes["max_depth"].values, [4.0, 4.0])
    np.testing.assert_allclose(links["max_flow"].values, [10.0, 20.0])


def test_non_finite_element_is_nan_not_zero(tmp_path):
    p = _plan(
        tmp_path / "n.hdf",
        wse=[[np.nan, 2.5], [np.nan, 3.0]],
        us=[[np.nan, 1.0], [np.nan, 2.0]],
        ds=[[np.nan, -1.0], [np.nan, -3.0]],
    )
    nodes, links = read_pipe_results(p)
    assert np.isnan(nodes["max_hgl"].values[0]) and np.isnan(nodes["max_depth"].values[0])
    assert nodes["max_hgl"].values[1] == 3.0
    assert np.isnan(links["max_flow"].values[0])
    assert links["max_flow"].values[1] == 3.0


def test_removed_datasets_leave_variables_absent(tmp_path):
    nodes, links = read_pipe_results(_plan(tmp_path / "nowse.hdf", us=[[1.0, 2.0]], ds=[[1.0, 2.0]]))
    assert list(nodes.data_vars) == []
    assert "max_flow" in links
    nodes, links = read_pipe_results(_plan(tmp_path / "noflow.hdf", wse=[[1.0, 2.0]]))
    assert "max_hgl" in nodes and "max_depth" in nodes
    assert list(links.data_vars) == []
    assert list(links[LINK_DIM].values) == ["C1", "C2"]


def test_one_flow_end_alone_still_yields_max_flow(tmp_path):
    _, links = read_pipe_results(_plan(tmp_path / "us_only.hdf", us=[[1.0, -7.0]]))
    np.testing.assert_allclose(links["max_flow"].values, [1.0, 7.0])


def test_flow_datasets_removed_from_the_davis_copy(tmp_path):
    copy = tmp_path / "davis.hdf"
    shutil.copy(DAVIS, copy)
    with h5py.File(copy, "a") as hdf:
        for name in ("Pipes/Pipe Flow US", "Pipes/Pipe Flow DS"):
            del hdf[f"{SERIES}/Davis/{name}"]
    nodes, links = read_pipe_results(copy)
    assert "max_hgl" in nodes
    assert "max_flow" not in links


def test_network_selection(tmp_path):
    p = _plan(tmp_path / "two.hdf", networks=("A", "B"), wse=[[1.0, 2.0]])
    with pytest.raises(ProcessingError, match="name the network"):
        read_pipe_results(p)
    nodes, _ = read_pipe_results(p, network="B")
    assert "max_hgl" in nodes
    with pytest.raises(ProcessingError, match="no pipe network"):
        read_pipe_results(p, network="C")


def test_refusals(tmp_path):
    with pytest.raises(ProcessingError):
        read_pipe_results(tmp_path / "missing.hdf")
    junk = tmp_path / "junk.hdf"
    junk.write_bytes(b"not hdf5")
    with pytest.raises(ProcessingError, match="HDF5"):
        read_pipe_results(junk)
    with pytest.raises(ProcessingError, match="pipe network"):
        read_pipe_results(NO_PIPES)
    with pytest.raises(ProcessingError, match="Units System"):
        read_pipe_results(_plan(tmp_path / "u.hdf", units=b"Imperial", wse=[[1.0, 2.0]]))
    with pytest.raises(ProcessingError, match="shape"):
        read_pipe_results(_plan(tmp_path / "s.hdf", wse=[[1.0, 2.0, 3.0]]))
    dup = _plan(tmp_path / "d.hdf", wse=[[1.0, 2.0]])
    with h5py.File(dup, "a") as hdf:
        del hdf[CONDUITS]
        hdf[CONDUITS] = np.array([(b"C1",), (b"C1",)], dtype=[("Name", "S8")])
    with pytest.raises(ProcessingError, match="twice"):
        read_pipe_results(dup)
