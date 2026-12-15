"""The HEC-RAS pipe results reader: a solved plan's pipe node and conduit maxima as SWMM-shaped summaries (DR-7).

The reader opens the plan HDF with h5py (no ``ras-commander``) and returns the two per-scenario summary datasets
``hecras2dpipe`` consolidates, in the groups and under the variable names TRITON-SWMM's node and link summaries use,
dimensioned ``node_id`` and ``link_id`` with the SWMM names of the elements.

Measured layout of a 7.0.2 plan HDF that holds a pipe network (``tests/fixtures/hecras/pipe_example_forms.json``,
``plan_hdf_result_datasets``, and the Davis plan HDF fixture), with ``N`` = ``Geometry/Pipe Nodes/Attributes``,
``C`` = ``Geometry/Pipe Conduits/Attributes`` and ``S`` =
``Results/Unsteady/Output/Output Blocks/Base Output/Unsteady Time Series/Pipe Networks/{network}``::

    N                         (n_nodes,)   compound; Name, Invert Elevation; the solver copies the geometry attributes
    C                         (n_links,)   compound; Name
    S/Nodes/Water Surface     (n_t, n_nodes)   node water surface elevation
    S/Pipes/Pipe Flow US      (n_t, n_links)   flow at the upstream end
    S/Pipes/Pipe Flow DS      (n_t, n_links)   flow at the downstream end

Column ``i`` of every conduit dataset is row ``i`` of ``C``. The node datasets are NOT in the row order of ``N``: the
solver orders them by first appearance walking ``C`` row by row, ``US Node`` then ``DS Node``, and that order is
the one the Davis plan HDF proves (``Water Surface - Depth`` of column ``i`` equals the invert of the node so named
for every finite column). An element HEC-RAS does not compute (the Davis pump connection and its node) is
non-finite at every output time; its maxima are NaN here and are never replaced by zero.

Variables written (table T-RESULTS), all in SI whatever the plan's unit system:

* ``swmm_node``: ``max_hgl``, the maximum water surface elevation (the SWMM node summary's maximum hydraulic grade line,
  depth plus invert) and ``max_depth``, ``max_hgl`` minus the node's invert elevation.
* ``swmm_link``: ``max_flow``, the largest flow magnitude over the output times at either conduit end (the SWMM link
  summary's ``max_flow`` is a magnitude, not the largest signed value).

HEC-RAS writes no full-flow capacity dataset, so ``max_over_full_flow`` is never written. A dataset a plan does not hold
leaves the variables derived from it absent, never zero.

A multi-barrel SWMM conduit is several HEC-RAS conduits (``name``, ``name__barrel_2`` ...; ``_hecras_pipe`` docstring):
the link summary is keyed by the SWMM name and its ``max_flow`` is the largest magnitude of the barrels' summed flow. An
orifice is one conduit under its SWMM name.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import h5py
import numpy as np
import xarray as xr

from hhemt.adapters._hecras_pipe import swmm_link_name
from hhemt.exceptions import ProcessingError

_OPERATION = "read a HEC-RAS pipe network plan HDF"

NODE_DIM = "node_id"
LINK_DIM = "link_id"

_NODES = "Geometry/Pipe Nodes/Attributes"
_CONDUITS = "Geometry/Pipe Conduits/Attributes"
_SERIES = "Results/Unsteady/Output/Output Blocks/Base Output/Unsteady Time Series/Pipe Networks"

_FOOT_M = 0.3048
_CFS_M3S = _FOOT_M**3

#: Meters per length unit and cubic meters per second per flow unit, by the plan HDF's ``Units System`` attribute.
_UNIT_FACTORS: dict[str, tuple[float, float]] = {
    "US Customary": (_FOOT_M, _CFS_M3S),
    "SI Units": (1.0, 1.0),
}


def _refuse(path: Path, reason: str) -> ProcessingError:
    return ProcessingError(_OPERATION, path, reason)


def _text(value) -> str:
    return value.decode("utf-8", "replace") if isinstance(value, bytes) else str(value)


def _names(table: np.ndarray, path: Path, group: str) -> list[str]:
    if table.dtype.names is None or "Name" not in table.dtype.names:
        raise _refuse(path, f"{group} has no Name field; it is not a pipe network geometry table")
    names = [_text(n).strip() for n in table["Name"]]
    if len(set(names)) != len(names):
        raise _refuse(path, f"{group} names an element twice, so its results have no unique key")
    return names


def _solver_node_order(nodes: np.ndarray, conduits: np.ndarray, path: Path) -> tuple[list[str], np.ndarray]:
    """The node names and inverts in the column order of the node result datasets.

    The solver orders them by first appearance walking the conduit table, ``US Node`` then ``DS Node``. A conduit table
    that carries no end-node fields (a hand-built plan, never a HEC-RAS one) leaves no order to derive, so the geometry
    row order is used.
    """
    table = _names(nodes, path, _NODES)
    if not all(field in (conduits.dtype.names or ()) for field in ("US Node", "DS Node")):
        return table, nodes["Invert Elevation"].astype("float64")
    invert = dict(zip(table, nodes["Invert Elevation"].astype("float64"), strict=True))
    order: list[str] = []
    seen: set[str] = set()
    for row in conduits:
        for field in ("US Node", "DS Node"):
            name = _text(row[field]).strip()
            if name not in invert:
                raise _refuse(path, f"conduit end {name!r} is not a node of {_NODES}")
            if name not in seen:
                seen.add(name)
                order.append(name)
    if len(order) != len(table):
        raise _refuse(
            path, f"{len(table) - len(order)} nodes of {_NODES} are on no conduit, so their result column is unknown"
        )
    return order, np.array([invert[n] for n in order])


def _network(hdf: h5py.File, path: Path, network: str | None) -> str:
    """The pipe network whose results are read: the named one, or the only one the plan holds."""
    if _SERIES not in hdf:
        raise _refuse(path, "the plan HDF holds no pipe network results; it is not a solved HEC-RAS pipe network plan")
    held = list(hdf[_SERIES])
    if network is None:
        if len(held) != 1:
            raise _refuse(path, f"the plan HDF holds {len(held)} pipe networks {held}; name the network to read")
        return held[0]
    if network not in held:
        raise _refuse(path, f"the plan HDF has no pipe network {network!r}; it holds {held}")
    return network


def _column_max(array: np.ndarray, *, magnitude: bool = False) -> np.ndarray:
    """Maximum over the time axis, NaN for a column with no finite value (no warning, no zero)."""
    values = np.abs(array) if magnitude else array
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmax(values, axis=0)


def _series(group: h5py.Group, name: str, path: Path, width: int) -> np.ndarray | None:
    if name not in group:
        return None
    data = group[name][:].astype("float64")
    if data.ndim != 2 or data.shape[1] != width:
        raise _refuse(path, f"dataset {name!r} has shape {data.shape}, not (times, {width}) elements")
    return data


def _barrel_groups(link_names: list[str]) -> dict[str, list[int]]:
    """SWMM link name to the columns of its HEC-RAS conduits, in order of first appearance.

    A multi-barrel SWMM conduit is written as parallel conduits (``name``, ``name__barrel_2`` ...), and an orifice as
    one conduit under its own name, so every other link is a group of one column.
    """
    known = set(link_names)
    groups: dict[str, list[int]] = {}
    for column, name in enumerate(link_names):
        groups.setdefault(swmm_link_name(name, known), []).append(column)
    return groups


def _sum_barrels(flow: np.ndarray, groups: dict[str, list[int]]) -> np.ndarray:
    """``flow`` (times, conduits) as (times, SWMM links): the barrels of one link carry its flow together."""
    combined = flow[:, [columns[0] for columns in groups.values()]]
    for index, columns in enumerate(groups.values()):
        if len(columns) > 1:
            combined[:, index] = flow[:, columns].sum(axis=1)
    return combined


def read_pipe_results(path: str | Path, *, network: str | None = None) -> tuple[xr.Dataset, xr.Dataset]:
    """The solved plan at ``path`` as its (node summary, link summary) datasets, keyed by SWMM names, in SI.

    The node summary carries ``max_hgl`` and ``max_depth`` on ``node_id``; the link summary carries ``max_flow`` on
    ``link_id``. A variable whose source dataset the plan does not hold is absent from its dataset. ``network`` names
    the pipe network when the plan holds more than one.
    """
    path = Path(path)
    try:
        hdf = h5py.File(path, "r")
    except OSError as exc:
        raise _refuse(path, f"the file does not open as an HDF5 plan file: {exc}") from exc
    with hdf:
        for table in (_NODES, _CONDUITS):
            if table not in hdf:
                raise _refuse(path, f"the plan HDF has no dataset {table!r}; it is not a HEC-RAS pipe network plan")
        nodes = hdf[_NODES][:]
        conduits = hdf[_CONDUITS][:]
        link_names = _names(conduits, path, _CONDUITS)
        if "Invert Elevation" not in (nodes.dtype.names or ()):
            raise _refuse(path, f"{_NODES} has no Invert Elevation field, so node depth has no datum")
        node_names, invert = _solver_node_order(nodes, conduits, path)
        units = _text(hdf.attrs.get("Units System", ""))
        if units not in _UNIT_FACTORS:
            raise _refuse(path, f"the plan HDF's Units System {units!r} is not one of {sorted(_UNIT_FACTORS)}")
        length, flow = _UNIT_FACTORS[units]
        group = hdf[f"{_SERIES}/{_network(hdf, path, network)}"]

        surface = _series(group, "Nodes/Water Surface", path, len(node_names))
        flow_us = _series(group, "Pipes/Pipe Flow US", path, len(link_names))
        flow_ds = _series(group, "Pipes/Pipe Flow DS", path, len(link_names))

    node_summary = xr.Dataset(coords={NODE_DIM: np.asarray(node_names, dtype=object)})
    if surface is not None:
        head = _column_max(surface) * length
        node_summary["max_hgl"] = ((NODE_DIM,), head)
        node_summary["max_depth"] = ((NODE_DIM,), head - invert * length)

    groups = _barrel_groups(link_names)
    link_summary = xr.Dataset(coords={LINK_DIM: np.asarray(list(groups), dtype=object)})
    ends = [_column_max(_sum_barrels(f, groups), magnitude=True) for f in (flow_us, flow_ds) if f is not None]
    if ends:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            peak = np.fmax.reduce(ends)
        link_summary["max_flow"] = ((LINK_DIM,), peak * flow)
    return node_summary, link_summary
