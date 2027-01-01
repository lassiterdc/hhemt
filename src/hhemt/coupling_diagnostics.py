"""Decode the coupled solver's optional diagnostic capture files into xarray Datasets.

When the toolkit asks the solver for coupling diagnostics, TRITON writes a handful of extra files
beside its normal outputs: a per-step record of what the SWMM solve did (how many trials it took,
which nodes failed to converge, how much volume the path-3 flooding term booked), a per-node
account of the same over each print interval, per-step link flows, the open-edge flux of the
surface domain and its balance, wet-cell counts per rank, and the cell that limited each time
step. This module turns each of those files into a Dataset the scenario and analysis stores can
carry, without holding more of a file in memory than its format forces.

Binary file layout, as the solver writes it (little-endian, no padding)::

    header : int32 magic ; int32 version ; int32 value_width ; int32 n_items   (16 bytes)
    body   : records, laid out per file (see each reader)

``version`` is 1 and ``value_width`` is 8 in every file, and each file kind has its own magic
(``MAGIC_*`` below); a reader refuses a header that differs in any of the three. ``n_items`` is
the node count of ``swmm_node_path3.bin``, ``swmm_node_path3_step.bin``, ``swmm_node_volume.bin``
and ``swmm_node_trace.bin``, the link count of ``swmm_link_flow_diag.bin`` and
``swmm_conduit_attribution.bin`` (checked against the sidecar name list written beside the file),
4 for ``edge_flux.bin`` and 0 for ``swmm_step_diag.bin`` and ``dt_limiter.bin``. These values are
fixed by the solver's capture-file format.

``swmm_node_volume.bin`` is written in four versions sharing one reader: DNV1 (``MAGIC_SWMM_NODE_VOLUME``,
8 + 52n bytes per record), DNV2 (``MAGIC_SWMM_NODE_VOLUME_V2``, 8 + 100n bytes per record), DNV3
(``MAGIC_SWMM_NODE_VOLUME_V3``, 8 + 112n bytes per record: DNV2 plus the two agreement columns of a ponding run)
and DNV4 (``MAGIC_SWMM_NODE_VOLUME_V4``, 8 + 116n bytes per record: DNV2 plus the two carried-water columns of a
``swmm_node_volume_exact`` run). The magic in the header decides the record layout, so a hold's DNV1 files stay
readable.

``swmm_node_trace.bin`` (DNT1, ``24 + 152n`` bytes per routing step), ``swmm_conduit_attribution.bin``
(DCA1, ``16 + 72m`` bytes per print interval) and ``swmm_exchange_applied.bin`` (DEA1, a step section
then a window section) are the captures M1, M2 and M5 add. Their record sizes come from the shared
``*_record_bytes`` functions below, which the writers use too.

Text files carry a header row that starts with ``%`` (the ``performance.txt`` style), names
separated by commas. The readers require the exact column names the solver writes and have no headerless form.

Units. The SWMM capture files (path-3 and link volumes, link flows, the node-volume terms, the
conduit-attribution terms and the applied-exchange terms) are stored unconverted in the engine's
ft3 and cfs and are converted on read with ``FT3_TO_M3_FACTOR``, except the lazy
``swmm_node_path3_step.bin`` view and the node trace, which keeps engine units and states the
factor as an attribute. The TRITON-side files are SI on disk and are not converted:
``edge_flux.bin`` in m3/s, ``domain_balance.csv`` terms in m3, ``dt_limiter.bin`` depth in m,
celerity in m/s and dt in s, and ``outfall_stage.bin`` stage in m and flows in m3/s.

``outfall_stage.bin`` is written only when the analysis lists a driven-stage open-water outfall (the solver key
``swmm_driven_outfalls``). Its ``n_items`` is the number of driven outfalls, checked against the sidecar
``outfall_stage.nodes`` written beside it, which names them in list order.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from .coupling_exchange import FT3_TO_M3_FACTOR
from .exceptions import ProcessingError

__all__ = [
    "DIAG_HEADER_BYTES",
    "DT_LIMITER_REASONS",
    "DiagHeader",
    "OutfallIntervalMeans",
    "outfall_stage_interval_means",
    "read_dt_limiter",
    "MAGIC_EXCHANGE_APPLIED",
    "MAGIC_EXCHANGE_HOLD",
    "MAGIC_DT_LIMITER",
    "MAGIC_EDGE_FLUX",
    "MAGIC_OUTFALL_STAGE",
    "MAGIC_SWMM_CONDUIT_ATTRIBUTION",
    "MAGIC_SWMM_LINK_FLOW_DIAG",
    "MAGIC_SWMM_NODE_PATH3",
    "MAGIC_SWMM_NODE_PATH3_STEP",
    "MAGIC_SWMM_NODE_TRACE",
    "MAGIC_SWMM_NODE_VOLUME",
    "MAGIC_SWMM_NODE_VOLUME_V2",
    "MAGIC_SWMM_NODE_VOLUME_V3",
    "MAGIC_SWMM_STEP_DIAG",
    "MAGIC_SWMM_STEP_DIAG_V2",
    "conduit_attribution_record_bytes",
    "exchange_applied_step_record_bytes",
    "exchange_applied_window_record_bytes",
    "node_trace_record_bytes",
    "node_volume_record_bytes",
    "read_diag_header",
    "read_domain_balance",
    "read_edge_flux",
    "read_node_names",
    "read_exchange_applied",
    "read_exchange_hold",
    "read_outfall_stage",
    "read_swmm_conduit_attribution",
    "read_swmm_link_flow_diag",
    "read_swmm_node_path3",
    "read_swmm_node_path3_step",
    "read_swmm_node_trace",
    "read_swmm_node_volume",
    "read_swmm_step_diag",
    "read_wet_cells",
    "nonconverged_steps_per_node",
]

DIAG_HEADER_BYTES = 16
_DIAG_VERSION = 1
_DIAG_VALUE_WIDTH = 8

# Per-file magics (ASCII "DSP1" and so on), fixed by the solver's capture-file format.
MAGIC_SWMM_STEP_DIAG = 0x44535031
MAGIC_SWMM_NODE_PATH3 = 0x44504E33
MAGIC_SWMM_NODE_PATH3_STEP = 0x44505333
MAGIC_SWMM_NODE_VOLUME = 0x444E5631  # "DNV1": the per-node volume account of DR-1
MAGIC_SWMM_NODE_VOLUME_V2 = 0x444E5632  # "DNV2": DNV1 plus q_lost, d_drop, c_floor and the gind terms
MAGIC_SWMM_NODE_VOLUME_V3 = 0x444E5633  # "DNV3": DNV2 plus the agreement columns of the ponding switches
MAGIC_SWMM_NODE_VOLUME_V4 = 0x444E5634  # "DNV4": DNV2 plus the carried water of swmm_node_volume_exact
MAGIC_SWMM_NODE_TRACE = 0x444E5431  # "DNT1": the per-routing-step node trace
MAGIC_SWMM_CONDUIT_ATTRIBUTION = 0x44434131  # "DCA1": per-conduit attribution snapshots
MAGIC_EXCHANGE_APPLIED = 0x44454131  # "DEA1": the open-loop driver's applied exchange
MAGIC_SWMM_LINK_FLOW_DIAG = 0x444C4631
MAGIC_EDGE_FLUX = 0x44454631
MAGIC_DT_LIMITER = 0x44444C31
MAGIC_OUTFALL_STAGE = 0x444F5331  # "DOS1"
MAGIC_EXCHANGE_HOLD = 0x45484331  # "EHC1"
MAGIC_SWMM_STEP_DIAG_V2 = 0x44535032  # "DSP2": swmm_step_diag.bin written with swmm_substep on
# EHC1: magic, version, value_width, n_nodes, n_outfalls.
_EXCHANGE_HOLD_HEADER_BYTES = 20
# DEA1: magic, version, value_width, n_nodes, n_steps, n_windows.
_EXCHANGE_APPLIED_HEADER_BYTES = 24

_NODE_VOLUME_V1_HEADER_BYTES = 8  # f64 t_end
_NODE_VOLUME_V1_PER_NODE_BYTES = 52  # 5 f64 and 3 i32
_NODE_VOLUME_V2_PER_NODE_BYTES = 100  # 11 f64 and 3 i32
_NODE_VOLUME_V3_PER_NODE_BYTES = 112  # DNV2 plus 1 f64 and 1 i32
_NODE_VOLUME_V4_PER_NODE_BYTES = 116  # DNV2 plus 2 f64
_FT_TO_M = 0.3048
_NODE_TRACE_STEP_HEADER_BYTES = 24  # f64 t_end, f64 dt, i32 trials, i32 reserved
_NODE_TRACE_PER_NODE_BYTES = 152  # 2 i32 and 18 f64
_CONDUIT_ATTRIBUTION_HEADER_BYTES = 16  # f64 t_end, i32 n_steps, i32 reserved
_CONDUIT_ATTRIBUTION_PER_LINK_BYTES = 72  # 9 f64
_EXCHANGE_APPLIED_STEP_HEADER_BYTES = 8  # f64 t_end
_EXCHANGE_APPLIED_WINDOW_HEADER_BYTES = 8  # f64 w_end


def node_volume_record_bytes(n_nodes: int, *, version: int = 2) -> int:
    """Bytes of one ``swmm_node_volume.bin`` record; ``version`` 1 to 4 is DNV1 to DNV4."""
    if version == 1:
        return _NODE_VOLUME_V1_HEADER_BYTES + _NODE_VOLUME_V1_PER_NODE_BYTES * n_nodes
    if version == 2:
        return _NODE_VOLUME_V1_HEADER_BYTES + _NODE_VOLUME_V2_PER_NODE_BYTES * n_nodes
    if version == 3:
        return _NODE_VOLUME_V1_HEADER_BYTES + _NODE_VOLUME_V3_PER_NODE_BYTES * n_nodes
    if version == 4:
        return _NODE_VOLUME_V1_HEADER_BYTES + _NODE_VOLUME_V4_PER_NODE_BYTES * n_nodes
    raise ValueError(f"swmm_node_volume.bin version {version!r} is not one of 1, 2, 3 and 4")


def node_trace_record_bytes(n_nodes: int) -> int:
    """Bytes of one ``swmm_node_trace.bin`` record for ``n_nodes`` traced nodes (24 + 152n)."""
    return _NODE_TRACE_STEP_HEADER_BYTES + _NODE_TRACE_PER_NODE_BYTES * n_nodes


def conduit_attribution_record_bytes(n_links: int) -> int:
    """Bytes of one ``swmm_conduit_attribution.bin`` record for ``n_links`` conduits (16 + 72m)."""
    return _CONDUIT_ATTRIBUTION_HEADER_BYTES + _CONDUIT_ATTRIBUTION_PER_LINK_BYTES * n_links


def exchange_applied_step_record_bytes(n_nodes: int) -> int:
    """Bytes of one DEA1 per-step applied-exchange record (8 + 8c)."""
    return _EXCHANGE_APPLIED_STEP_HEADER_BYTES + 8 * n_nodes


def exchange_applied_window_record_bytes(n_nodes: int) -> int:
    """Bytes of one DEA1 per-window directional-volume record (8 + 16c)."""
    return _EXCHANGE_APPLIED_WINDOW_HEADER_BYTES + 16 * n_nodes


# Reason codes of a ``dt_limiter.bin`` record: why the step took the length it took.
DT_LIMITER_REASONS: dict[int, str] = {
    0: "cell_limited",
    1: "clipped_to_print_instant",
    2: "init_dt_fallback",
}

_STEP_RECORD = struct.Struct("<ddiiddd")  # simtime, dt, trials, n_nonconv, p3_pos, p3_neg, link_volume
# DSP2: the DSP1 fields, then n_substeps, n_nonconv_substeps, swmm_clock_s (the count offset stays 20).
_STEP_RECORD_V2 = struct.Struct("<ddiidddiid")
_NODE_STEP_DTYPE_FIELDS = (("simtime", "<f8"), ("dt", "<f8"))
_EDGE_FLUX_DTYPE = np.dtype([("simtime", "<f8"), ("west", "<f8"), ("east", "<f8"), ("south", "<f8"), ("north", "<f8")])
_DT_LIMITER_DTYPE = np.dtype(
    [
        ("simtime", "<f8"),
        ("dt", "<f8"),
        ("rank", "<i4"),
        ("grow", "<i4"),
        ("gcol", "<i4"),
        ("reason", "<i4"),
        ("h", "<f8"),
        ("celerity", "<f8"),
    ]
)

_WET_CELLS_COLUMNS = ("print_id", "simtime", "rank", "wet_mean", "wet_at_print")
# The two terms the solver adds to ``domain_balance.csv`` when a driven-stage outfall is listed, after
# ``swmm_exchange_m3`` and before the edge terms. With none listed the header has neither.
_OUTFALL_BALANCE_COLUMNS = ("outfall_backflow_m3", "outfall_backflow_deficit_m3")
_DOMAIN_BALANCE_TIME_COLUMN = "t_end"
_DOMAIN_BALANCE_COLUMNS = (
    "t_end",
    "d_storage_m3",
    "runoff_m3",
    "inflow_m3",
    "extbc_m3",
    "clamp_m3",
    "swmm_exchange_m3",
    "edge_west_m3",
    "edge_east_m3",
    "edge_south_m3",
    "edge_north_m3",
    "residual_m3",
)
_DOMAIN_BALANCE_COLUMNS_WITH_OUTFALL = (
    *_DOMAIN_BALANCE_COLUMNS[: _DOMAIN_BALANCE_COLUMNS.index("swmm_exchange_m3") + 1],
    *_OUTFALL_BALANCE_COLUMNS,
    *_DOMAIN_BALANCE_COLUMNS[_DOMAIN_BALANCE_COLUMNS.index("swmm_exchange_m3") + 1 :],
)
# The volume a flood head limit (``swmm_flood_head_cap``) returned to the surface, signed positive into the domain.
# With the key on the solver writes it before the edge terms, with and without the outfall columns.
_SPILL_RETURN_COLUMN = "swmm_spill_return_m3"
#: The four headers ``domain_balance.csv`` can carry.
_DOMAIN_BALANCE_HEADERS = (
    _DOMAIN_BALANCE_COLUMNS,
    _DOMAIN_BALANCE_COLUMNS_WITH_OUTFALL,
    *(
        (*columns[: columns.index("edge_west_m3")], _SPILL_RETURN_COLUMN, *columns[columns.index("edge_west_m3") :])
        for columns in (_DOMAIN_BALANCE_COLUMNS, _DOMAIN_BALANCE_COLUMNS_WITH_OUTFALL)
    ),
)


@dataclass(frozen=True)
class DiagHeader:
    """The four int32 fields every diagnostic binary file starts with.

    Attributes
    ----------
    magic, version, value_width, n_items : int
        As written by the solver; see the module docstring for what is and is not checked.
    """

    magic: int
    version: int
    value_width: int
    n_items: int


def read_diag_header(path: str | Path, magic: int, n_items: int | None = None) -> DiagHeader:
    """Read the 16-byte header of a diagnostic binary file and refuse one that is not the expected kind.

    Parameters
    ----------
    path : str or pathlib.Path
        The diagnostic file.
    magic : int
        The magic of the file kind being read (one of the ``MAGIC_*`` constants).
    n_items : int, optional
        When given, the header's ``n_items`` must equal it (the fixed widths of the solver's format).

    Raises
    ------
    ProcessingError
        If the file is shorter than its header, or the magic, the version (must be 1), the value
        width (must be 8) or a given ``n_items`` differs.
    """
    path = Path(path)
    size = path.stat().st_size
    if size < DIAG_HEADER_BYTES:
        raise ProcessingError(
            "decode diagnostic file", path, f"{size} bytes is shorter than the {DIAG_HEADER_BYTES}-byte header"
        )
    found = DiagHeader(*(int(v) for v in np.fromfile(path, dtype="<i4", count=4)))
    problems = []
    if found.magic != magic:
        problems.append(f"magic {found.magic:#010x}, expected {magic:#010x}")
    if found.version != _DIAG_VERSION:
        problems.append(f"version {found.version}, expected {_DIAG_VERSION}")
    if found.value_width != _DIAG_VALUE_WIDTH:
        problems.append(f"value_width {found.value_width}, expected {_DIAG_VALUE_WIDTH}")
    if n_items is not None and found.n_items != n_items:
        problems.append(f"n_items {found.n_items}, expected {n_items}")
    if problems:
        raise ProcessingError("decode diagnostic file", path, "header has " + "; ".join(problems))
    return found


def read_node_names(path: str | Path) -> tuple[str, ...]:
    """Read a sidecar name list (``swmm_node_diag.nodes`` or ``swmm_link_flow_diag.links``).

    Names are one per line in the order the matching binary file stores them. A blank line is
    skipped, and a repeated name is refused because a repeat would make two columns answer to one
    label.

    Raises
    ------
    ProcessingError
        If a name repeats.
    """
    path = Path(path)
    names = tuple(line.strip() for line in path.read_text().splitlines() if line.strip())
    if len(set(names)) != len(names):
        raise ProcessingError("decode diagnostic sidecar", path, "the name list repeats a name")
    return names


def _fixed_width_names(names: tuple[str, ...] | list[str]) -> np.ndarray:
    """Return ``names`` as a fixed-width unicode array whose width is the longest name.

    A variable-width object array cannot be opened by any xarray reader asking for automatic dask
    chunking (dask cannot estimate the byte size of an object array). The names are all known when
    the dataset is built, so store them with numpy's fixed-width unicode dtype instead.
    """
    width = max(1, max((len(name) for name in names), default=1))
    return np.asarray(names, dtype=f"<U{width}")


def _check_regular_body(path: Path, header_bytes: int, record_bytes: int) -> int:
    """Return the whole-record count of a fixed-size-record file, refusing a partial trailing record."""
    body = path.stat().st_size - header_bytes
    if body % record_bytes:
        raise ProcessingError(
            "decode diagnostic file",
            path,
            f"{body} body bytes is not a whole number of {record_bytes}-byte records "
            f"({body % record_bytes} trailing bytes)",
        )
    return body // record_bytes


def _check_sidecar_width(path: Path, header: DiagHeader, names: tuple[str, ...]) -> None:
    """Refuse a file whose header width differs from its sidecar's name count."""
    if header.n_items != len(names):
        raise ProcessingError(
            "decode diagnostic file",
            path,
            f"header n_items is {header.n_items} but the sidecar lists {len(names)} name(s)",
        )


def read_swmm_step_diag(path: str | Path) -> xr.Dataset:
    """Decode ``swmm_step_diag.bin``, the per-SWMM-step record, into a Dataset on dim ``swmm_step``.

    Each step is a 48-byte record ``{f64 simtime, f64 dt, i32 trials, i32 n_nonconv, f64 p3_pos,
    f64 p3_neg, f64 link_volume}`` followed by ``n_nonconv`` int32 node indices. A file written with
    sub-stepping on carries the ``DSP2`` magic and a 64-byte record, the same fields followed by
    ``{i32 n_substeps, i32 n_nonconv_substeps, f64 swmm_clock_s}``; those three decode as the variables
    ``swmm_step_n_substeps``, ``swmm_step_n_nonconv_substeps`` and ``swmm_step_swmm_clock`` (seconds, the SWMM
    routing clock at the end of the step) and are absent from the Dataset of a ``DSP1`` file. With sub-stepping
    on, a record describes a whole coupled step: ``swmm_step_trials`` is the sum over its sub-steps and
    ``swmm_step_nonconverged_nodes`` counts the nodes non-converged at the end of any sub-step. The block length
    varies per step, so the file is walked once from the front and cannot be memory-mapped as an
    array; the walk accumulates each field in a Python list, which measured about 9.6 times the
    file's size in peak memory on a 500,000-step file.

    ``simtime`` is the END time of the step, the stamp the solver's resume positioning reads.
    Volumes are converted to m3 (see the module docstring). The non-converged node indices are
    returned flat on dim ``nonconverged_entry``; step ``k`` owns the ``swmm_step_nonconverged_nodes[k]``
    entries after those of steps ``0..k-1``.

    Raises
    ------
    ProcessingError
        If the file ends inside a record or inside a node block, or a record carries a negative
        node count.
    """
    path = Path(path)
    # The magic decides the record layout: DSP2 (sub-stepping on) appends three fields to the DSP1 fixed part, and
    # any other first word goes to the DSP1 check, which refuses it by name.
    first = np.fromfile(path, dtype="<i4", count=1)
    substep = bool(first.size) and int(first[0]) == MAGIC_SWMM_STEP_DIAG_V2
    read_diag_header(path, MAGIC_SWMM_STEP_DIAG_V2 if substep else MAGIC_SWMM_STEP_DIAG, 0)
    record = _STEP_RECORD_V2 if substep else _STEP_RECORD
    record_bytes = record.size
    raw = np.memmap(path, dtype="u1", mode="r")
    size = raw.size
    view = memoryview(raw)
    simtime: list[float] = []
    dt: list[float] = []
    trials: list[int] = []
    n_nonconv: list[int] = []
    p3_pos: list[float] = []
    p3_neg: list[float] = []
    link_volume: list[float] = []
    n_substeps: list[int] = []
    n_nonconv_substeps: list[int] = []
    swmm_clock: list[float] = []
    node_blocks: list[np.ndarray] = []
    pos = DIAG_HEADER_BYTES
    while pos < size:
        if pos + record_bytes > size:
            raise ProcessingError(
                "decode swmm step diagnostics", path, f"record {len(simtime)} is cut off at byte {size}"
            )
        fields = record.unpack_from(view, pos)
        t, step_dt, n_trials, n_bad, pos_sum, neg_sum, link_sum = fields[:7]
        if n_bad < 0:
            raise ProcessingError(
                "decode swmm step diagnostics", path, f"record {len(simtime)} carries a negative node count {n_bad}"
            )
        block_end = pos + record_bytes + 4 * n_bad
        if block_end > size:
            raise ProcessingError(
                "decode swmm step diagnostics",
                path,
                f"the node block of record {len(simtime)} is cut off at byte {size}",
            )
        if n_bad:
            node_blocks.append(np.frombuffer(view, dtype="<i4", count=n_bad, offset=pos + record_bytes).copy())
        simtime.append(t)
        dt.append(step_dt)
        trials.append(n_trials)
        n_nonconv.append(n_bad)
        p3_pos.append(pos_sum)
        p3_neg.append(neg_sum)
        link_volume.append(link_sum)
        if substep:
            n_substeps.append(fields[7])
            n_nonconv_substeps.append(fields[8])
            swmm_clock.append(fields[9])
        pos = block_end
    del view
    nonconverged = np.concatenate(node_blocks) if node_blocks else np.zeros(0, dtype="<i4")
    n_steps = len(simtime)
    data_vars = {
        "swmm_step_dt": ("swmm_step", np.asarray(dt)),
        "swmm_step_trials": ("swmm_step", np.asarray(trials, dtype="int32")),
        "swmm_step_nonconverged_nodes": ("swmm_step", np.asarray(n_nonconv, dtype="int32")),
        "swmm_step_path3_volume_pos": ("swmm_step", np.asarray(p3_pos) * FT3_TO_M3_FACTOR),
        "swmm_step_path3_volume_neg": ("swmm_step", np.asarray(p3_neg) * FT3_TO_M3_FACTOR),
        "swmm_step_link_volume": ("swmm_step", np.asarray(link_volume) * FT3_TO_M3_FACTOR),
        "nonconverged_node_index": ("nonconverged_entry", nonconverged),
    }
    if substep:
        data_vars["swmm_step_n_substeps"] = ("swmm_step", np.asarray(n_substeps, dtype="int32"))
        data_vars["swmm_step_n_nonconv_substeps"] = ("swmm_step", np.asarray(n_nonconv_substeps, dtype="int32"))
        data_vars["swmm_step_swmm_clock"] = ("swmm_step", np.asarray(swmm_clock))
    ds = xr.Dataset(
        data_vars,
        coords={"swmm_step": np.arange(n_steps), "simtime": ("swmm_step", np.asarray(simtime))},
    )
    for name, units, long_name in (
        ("swmm_step_dt", "s", "Length of the coupled SWMM step"),
        ("swmm_step_trials", "1", "Dynamic-wave trials the SWMM step used"),
        ("swmm_step_nonconverged_nodes", "1", "Non-outfall nodes left non-converged after the last trial"),
        ("swmm_step_path3_volume_pos", "m3", "Domain sum of the positive part of the path-3 flooding volume"),
        ("swmm_step_path3_volume_neg", "m3", "Domain sum of the negative part of the path-3 flooding volume"),
        ("swmm_step_link_volume", "m3", "Domain sum of link volume at the end of the step"),
    ):
        ds[name].attrs.update(units=units, long_name=long_name)
    if substep:
        for name, units, long_name in (
            ("swmm_step_n_substeps", "1", "SWMM routing sub-steps the coupled step took"),
            (
                "swmm_step_n_nonconv_substeps",
                "1",
                "Sub-steps of the coupled step that ended with any non-outfall node non-converged",
            ),
            ("swmm_step_swmm_clock", "s", "SWMM routing clock at the end of the coupled step"),
        ):
            ds[name].attrs.update(units=units, long_name=long_name)
    ds["nonconverged_node_index"].attrs.update(
        units="1", long_name="SWMM node index of a node left non-converged, step by step in file order"
    )
    ds["simtime"].attrs.update(units="s", long_name="End time of the SWMM step, seconds since the start of the run")
    return ds


def nonconverged_steps_per_node(ds_step: xr.Dataset, n_nodes: int) -> np.ndarray:
    """Count, per SWMM node index, the steps the node ended non-converged.

    Parameters
    ----------
    ds_step : xarray.Dataset
        The result of :func:`read_swmm_step_diag`.
    n_nodes : int
        The model's node count; an index at or beyond it is refused rather than silently dropped.

    Returns
    -------
    numpy.ndarray
        Shape ``(n_nodes,)``, int64.

    Raises
    ------
    ProcessingError
        If a recorded index is negative or not below ``n_nodes``.
    """
    index = ds_step["nonconverged_node_index"].values
    if index.size and (index.min() < 0 or index.max() >= n_nodes):
        raise ProcessingError(
            "count non-converged steps per node",
            None,
            f"node index range [{int(index.min())}, {int(index.max())}] is outside [0, {n_nodes})",
        )
    return np.bincount(index, minlength=n_nodes).astype("int64")


def read_swmm_node_path3(path: str | Path, nodes_file: str | Path) -> xr.Dataset:
    """Decode ``swmm_node_path3.bin``, the per-node path-3 account per print interval.

    Each record is ``{f64 t_end, f64[n] pos, f64[n] neg, i32[n] n_nonconv}`` for the ``n``
    non-outfall nodes in the order ``nodes_file`` lists them. Returns a Dataset on dims
    ``(timestep, node_id)`` whose ``time_s`` coordinate is the interval end; volumes are m3.

    Raises
    ------
    ProcessingError
        If the header's ``n_items`` differs from the name count, or the file ends inside a record.
    """
    path = Path(path)
    header = read_diag_header(path, MAGIC_SWMM_NODE_PATH3)
    names = read_node_names(nodes_file)
    _check_sidecar_width(path, header, names)
    n = len(names)
    dtype = np.dtype([("t_end", "<f8"), ("pos", "<f8", (n,)), ("neg", "<f8", (n,)), ("n_nonconv", "<i4", (n,))])
    n_records = _check_regular_body(path, DIAG_HEADER_BYTES, dtype.itemsize)
    records = np.memmap(path, dtype=dtype, mode="r", offset=DIAG_HEADER_BYTES, shape=(n_records,))
    ds = xr.Dataset(
        {
            "path3_volume_pos": (("timestep", "node_id"), np.asarray(records["pos"]) * FT3_TO_M3_FACTOR),
            "path3_volume_neg": (("timestep", "node_id"), np.asarray(records["neg"]) * FT3_TO_M3_FACTOR),
            "nonconverged_steps": (("timestep", "node_id"), np.asarray(records["n_nonconv"])),
        },
        coords={
            "timestep": np.arange(n_records),
            "node_id": _fixed_width_names(names),
            "time_s": ("timestep", np.asarray(records["t_end"])),
        },
    )
    ds["path3_volume_pos"].attrs.update(units="m3", long_name="Sum of the positive part of the path-3 volume")
    ds["path3_volume_neg"].attrs.update(units="m3", long_name="Sum of the negative part of the path-3 volume")
    ds["nonconverged_steps"].attrs.update(units="1", long_name="SWMM steps the node ended the interval non-converged")
    ds["time_s"].attrs.update(units="s", long_name="End of the print interval, seconds since the start of the run")
    return ds


def read_swmm_node_path3_step(path: str | Path, nodes_file: str | Path) -> xr.Dataset:
    """Open ``swmm_node_path3_step.bin`` lazily: per step, per node signed path-3 volume.

    Each record is ``{f64 simtime, f64 dt, f64[n] volume}``. The file is large (gigabytes at the
    experiment's size), so the returned ``path3_volume_step`` variable is a view on a read-only
    memory map: nothing is read until a slice is taken, and a slice is converted to m3 by the
    caller's arithmetic on the ``FT3_TO_M3_FACTOR`` attribute rather than copying the file here.

    Raises
    ------
    ProcessingError
        If the header's ``n_items`` differs from the name count, or the file ends inside a record.
    """
    path = Path(path)
    header = read_diag_header(path, MAGIC_SWMM_NODE_PATH3_STEP)
    names = read_node_names(nodes_file)
    _check_sidecar_width(path, header, names)
    n = len(names)
    dtype = np.dtype([*_NODE_STEP_DTYPE_FIELDS, ("volume", "<f8", (n,))])
    n_records = _check_regular_body(path, DIAG_HEADER_BYTES, dtype.itemsize)
    records = np.memmap(path, dtype=dtype, mode="r", offset=DIAG_HEADER_BYTES, shape=(n_records,))
    ds = xr.Dataset(
        {"path3_volume_step": (("swmm_step", "node_id"), records["volume"])},
        coords={
            "swmm_step": np.arange(n_records),
            "node_id": _fixed_width_names(names),
            "simtime": ("swmm_step", np.asarray(records["simtime"])),
            "dt": ("swmm_step", np.asarray(records["dt"])),
        },
    )
    ds["path3_volume_step"].attrs.update(
        units="ft3",
        long_name="Signed path-3 flooding volume of the node in the step, in the SWMM engine's internal unit",
        to_m3_factor=FT3_TO_M3_FACTOR,
    )
    return ds


def _read_swmm_node_volume_v1(path: Path, nodes_file: str | Path) -> xr.Dataset:
    """Decode the DNV1 record layout (``MAGIC_SWMM_NODE_VOLUME``); called by :func:`read_swmm_node_volume`."""
    header = read_diag_header(path, MAGIC_SWMM_NODE_VOLUME)
    names = read_node_names(nodes_file)
    _check_sidecar_width(path, header, names)
    n = len(names)
    dtype = np.dtype(
        [
            ("t_end", "<f8"),
            ("d_v", "<f8", (n,)),
            ("d_node_volume", "<f8", (n,)),
            ("link_storage", "<f8", (n,)),
            ("inflow_volume", "<f8", (n,)),
            ("outflow_volume", "<f8", (n,)),
            ("steps_normal", "<i4", (n,)),
            ("steps_surcharged", "<i4", (n,)),
            ("steps_flooded", "<i4", (n,)),
        ]
    )
    if dtype.itemsize != node_volume_record_bytes(n, version=1):
        raise ProcessingError(
            "decode diagnostic file", path, "DNV1 record dtype disagrees with node_volume_record_bytes"
        )
    n_records = _check_regular_body(path, DIAG_HEADER_BYTES, dtype.itemsize)
    records = np.memmap(path, dtype=dtype, mode="r", offset=DIAG_HEADER_BYTES, shape=(n_records,))
    ds = xr.Dataset(
        {
            "node_dv_m3": (("timestep", "node_id"), np.asarray(records["d_v"]) * FT3_TO_M3_FACTOR),
            "node_volume_change_m3": (
                ("timestep", "node_id"),
                np.asarray(records["d_node_volume"]) * FT3_TO_M3_FACTOR,
            ),
            "link_storage_m3": (("timestep", "node_id"), np.asarray(records["link_storage"]) * FT3_TO_M3_FACTOR),
            "inflow_volume_m3": (("timestep", "node_id"), np.asarray(records["inflow_volume"]) * FT3_TO_M3_FACTOR),
            "outflow_volume_m3": (
                ("timestep", "node_id"),
                np.asarray(records["outflow_volume"]) * FT3_TO_M3_FACTOR,
            ),
            "steps_normal": (("timestep", "node_id"), np.asarray(records["steps_normal"])),
            "steps_surcharged": (("timestep", "node_id"), np.asarray(records["steps_surcharged"])),
            "steps_flooded": (("timestep", "node_id"), np.asarray(records["steps_flooded"])),
        },
        coords={
            "timestep": np.arange(n_records),
            "node_id": _fixed_width_names(names),
            "time_s": ("timestep", np.asarray(records["t_end"])),
        },
        attrs={"record_version": "DNV1"},
    )
    ds["node_dv_m3"].attrs.update(units="m3", long_name="Net volume the interval summed into the node")
    ds["node_volume_change_m3"].attrs.update(units="m3", long_name="Change of the volume the node depth implies")
    ds["link_storage_m3"].attrs.update(units="m3", long_name="Storage the solver attributes to the node links")
    ds["inflow_volume_m3"].attrs.update(units="m3", long_name="Gross volume that flowed into the node")
    ds["outflow_volume_m3"].attrs.update(units="m3", long_name="Gross volume that flowed out of the node")
    ds["steps_normal"].attrs.update(units="1", long_name="Steps the node executed on the normal branch")
    ds["steps_surcharged"].attrs.update(units="1", long_name="Steps the node executed on the surcharged branch")
    ds["steps_flooded"].attrs.update(units="1", long_name="Steps the node executed on the flooded branch")
    ds["time_s"].attrs.update(units="s", long_name="End of the print interval, seconds since the run start")
    return ds


def _read_swmm_node_volume_v2_to_v4(path: Path, nodes_file: str | Path, version: int) -> xr.Dataset:
    """Decode the DNV2, DNV3 or DNV4 record layout; called by :func:`read_swmm_node_volume`."""
    magic = {2: MAGIC_SWMM_NODE_VOLUME_V2, 3: MAGIC_SWMM_NODE_VOLUME_V3, 4: MAGIC_SWMM_NODE_VOLUME_V4}[version]
    header = read_diag_header(path, magic)
    names = read_node_names(nodes_file)
    _check_sidecar_width(path, header, names)
    n = len(names)
    extra_fields = {
        2: [],
        3: [("agreement_max", "<f8", (n,)), ("steps_over_agreement", "<i4", (n,))],
        4: [("carried_end", "<f8", (n,)), ("carried_level_max", "<f8", (n,))],
    }[version]
    dtype = np.dtype(
        [
            ("t_end", "<f8"),
            ("d_v", "<f8", (n,)),
            ("d_node_volume", "<f8", (n,)),
            ("link_storage", "<f8", (n,)),
            ("inflow_volume", "<f8", (n,)),
            ("outflow_volume", "<f8", (n,)),
            ("q_lost", "<f8", (n,)),
            ("d_drop", "<f8", (n,)),
            ("c_floor", "<f8", (n,)),
            ("gind_link", "<f8", (n,)),
            ("gind_lateral", "<f8", (n,)),
            ("gind_exchange", "<f8", (n,)),
            ("steps_normal", "<i4", (n,)),
            ("steps_surcharged", "<i4", (n,)),
            ("steps_flooded", "<i4", (n,)),
            *extra_fields,
        ]
    )
    if dtype.itemsize != node_volume_record_bytes(n, version=version):
        raise ProcessingError(
            "decode diagnostic file", path, f"DNV{version} record dtype disagrees with node_volume_record_bytes"
        )
    n_records = _check_regular_body(path, DIAG_HEADER_BYTES, dtype.itemsize)
    if n_records:
        records = np.memmap(path, dtype=dtype, mode="r", offset=DIAG_HEADER_BYTES, shape=(n_records,))
    else:
        records = np.empty(0, dtype=dtype)
    converted = {
        "node_dv_m3": ("d_v", "Net volume the interval summed into the node"),
        "node_volume_change_m3": ("d_node_volume", "Change of the volume the node depth implies"),
        "link_storage_m3": ("link_storage", "Storage the solver attributes to the node links"),
        "inflow_volume_m3": ("inflow_volume", "Gross volume that flowed into the node"),
        "outflow_volume_m3": ("outflow_volume", "Gross volume that flowed out of the node"),
        "q_lost_m3": ("q_lost", "Volume the interval booked as lost to flooding (node_getSystemOutflow)"),
        "d_drop_m3": ("d_drop", "Store the non-flooded branch dropped"),
        "c_floor_m3": ("c_floor", "Volume the MAX(..., 0) floor created"),
        "gind_link_m3": ("gind_link", "Gross inflow component from incoming link flows times dt"),
        "gind_lateral_m3": ("gind_lateral", "Gross inflow component from positive lateral inflow times dt"),
        "gind_exchange_m3": ("gind_exchange", "Gross inflow component from positive applied exchange times dt"),
    }
    if version == 3:
        converted["agreement_max_m3"] = (
            "agreement_max",
            "Largest |stored volume - A_eff x ponded depth| over the accepted steps",
        )
    data_vars: dict[str, tuple[tuple[str, str], np.ndarray]] = {}
    for name, (field_name, _) in converted.items():
        data_vars[name] = (("timestep", "node_id"), np.asarray(records[field_name]) * FT3_TO_M3_FACTOR)
    counts = ["steps_normal", "steps_surcharged", "steps_flooded"]
    if version == 3:
        counts.append("steps_over_agreement")
    for count in counts:
        data_vars[count] = (("timestep", "node_id"), np.asarray(records[count]))
    if version == 4:
        data_vars["carried_end_m3"] = (
            ("timestep", "node_id"),
            np.asarray(records["carried_end"]) * FT3_TO_M3_FACTOR,
        )
        data_vars["carried_level_max_m"] = (
            ("timestep", "node_id"),
            np.asarray(records["carried_level_max"]) * _FT_TO_M,
        )
    ds = xr.Dataset(
        data_vars,
        coords={
            "timestep": np.arange(n_records),
            "node_id": _fixed_width_names(names),
            "time_s": ("timestep", np.asarray(records["t_end"])),
        },
        attrs={"record_version": f"DNV{version}"},
    )
    for name, (_, long_name) in converted.items():
        ds[name].attrs.update(units="m3", long_name=long_name)
    ds["steps_normal"].attrs.update(units="1", long_name="Steps the node executed on the normal branch")
    ds["steps_surcharged"].attrs.update(units="1", long_name="Steps the node executed on the surcharged branch")
    ds["steps_flooded"].attrs.update(units="1", long_name="Steps the node executed on the flooded branch")
    if version == 3:
        ds["steps_over_agreement"].attrs.update(units="1", long_name="Accepted steps with agreement above 0.003 m3")
    if version == 4:
        ds["carried_end_m3"].attrs.update(units="m3", long_name="Water carried into the next step at the interval end")
        ds["carried_level_max_m"].attrs.update(
            units="m", long_name="Largest water carried by any step of the interval, as a level (volume over area)"
        )
    ds["time_s"].attrs.update(units="s", long_name="End of the print interval, seconds since the run start")
    return ds


def read_swmm_node_volume(path: str | Path, nodes_file: str | Path) -> xr.Dataset:
    """Decode ``swmm_node_volume.bin``, the per-node volume account of one print interval (DR-1).

    The magic in the header dispatches the record layout. A DNV1 file (``MAGIC_SWMM_NODE_VOLUME``) carries
    ``{f64 t_end, f64[n] d_v, f64[n] d_node_volume, f64[n] link_storage, f64[n] inflow_volume,
    f64[n] outflow_volume, i32[n] steps_normal, i32[n] steps_surcharged, i32[n] steps_flooded}`` for the ``n``
    non-outfall nodes in the order ``nodes_file`` lists them. A DNV2 file (``MAGIC_SWMM_NODE_VOLUME_V2``) carries
    the same columns followed by ``{f64[n] q_lost, f64[n] d_drop, f64[n] c_floor, f64[n] gind_link,
    f64[n] gind_lateral, f64[n] gind_exchange}`` before the step counts: 8 + 100n bytes per record against
    DNV1's 8 + 52n. A DNV2 Dataset additionally carries ``q_lost_m3``, ``d_drop_m3``, ``c_floor_m3``,
    ``gind_link_m3``, ``gind_lateral_m3`` and ``gind_exchange_m3``; a DNV1 Dataset carries none of them.
    A DNV3 file (``MAGIC_SWMM_NODE_VOLUME_V3``) is DNV2 followed, after the step counts, by
    ``{f64[n] agreement_max, i32[n] steps_over_agreement}`` (8 + 112n bytes per record): the largest
    |stored volume - A_eff x ponded depth| over the accepted steps (ft3) and the number of accepted steps
    above 0.003 m3. Its Dataset is the DNV2 Dataset plus ``agreement_max_m3`` and ``steps_over_agreement``.
    A DNV4 file (``MAGIC_SWMM_NODE_VOLUME_V4``) is DNV2 followed, after the step counts, by
    ``{f64[n] carried_end, f64[n] carried_level_max}`` (8 + 116n bytes per record): the water carried at the
    interval end (ft3) and the largest water any step carried, as a level (ft). Its Dataset is the DNV2 Dataset
    plus ``carried_end_m3`` and ``carried_level_max_m``.
    Returns a Dataset on dims ``(timestep, node_id)`` whose ``time_s`` coordinate is the interval end; volumes
    are m3 and the dataset's ``record_version`` attribute names ``"DNV1"`` to ``"DNV4"``.

    Raises
    ------
    ProcessingError
        If the magic is none of DNV1 to DNV4, the header n_items differs from the name count, or the file ends
        inside a record.
    """
    path = Path(path)
    size = path.stat().st_size
    if size < DIAG_HEADER_BYTES:
        raise ProcessingError(
            "decode diagnostic file", path, f"{size} bytes is shorter than the {DIAG_HEADER_BYTES}-byte header"
        )
    magic = int(np.fromfile(path, dtype="<i4", count=1)[0])
    if magic == MAGIC_SWMM_NODE_VOLUME:
        return _read_swmm_node_volume_v1(path, nodes_file)
    if magic == MAGIC_SWMM_NODE_VOLUME_V2:
        return _read_swmm_node_volume_v2_to_v4(path, nodes_file, 2)
    if magic == MAGIC_SWMM_NODE_VOLUME_V3:
        return _read_swmm_node_volume_v2_to_v4(path, nodes_file, 3)
    if magic == MAGIC_SWMM_NODE_VOLUME_V4:
        return _read_swmm_node_volume_v2_to_v4(path, nodes_file, 4)
    raise ProcessingError(
        "decode diagnostic file",
        path,
        f"header has magic {magic:#010x}, expected {MAGIC_SWMM_NODE_VOLUME:#010x} (DNV1), "
        f"{MAGIC_SWMM_NODE_VOLUME_V2:#010x} (DNV2), {MAGIC_SWMM_NODE_VOLUME_V3:#010x} (DNV3) or "
        f"{MAGIC_SWMM_NODE_VOLUME_V4:#010x} (DNV4)",
    )


_NODE_TRACE_FIELDS = (
    ("node_dv", "dV", "ft3", "Net volume the routing step summed into the node"),
    ("node_old_volume", "oldVolume", "ft3", "Node volume before the step"),
    ("node_new_volume", "newVolume", "ft3", "Node volume after the step"),
    ("node_depth_old", "yOld", "ft", "Node depth before the step"),
    ("node_depth_last", "yLast", "ft", "Last-trial node depth"),
    ("node_depth_new_before_clamps", "yNew_before_clamps", "ft", "New node depth before the clamps"),
    ("node_depth_new", "yNew", "ft", "New node depth after the clamps"),
    ("node_surface_area", "surfArea_S", "ft2", "Surface area the step used for the node"),
    ("node_new_surface_area", "newSurfArea", "ft2", "New surface area of the node"),
    ("node_own_area", "ownArea", "ft2", "The node's own surface area"),
    ("node_overflow", "overflow", "ft3", "Step overflow volume"),
    ("node_flow_lost", "q_lost", "ft3", "Step flooding volume booked as lost"),
    ("node_link_inflow", "q_link_in", "cfs", "Incoming link flow of the step"),
    ("node_link_outflow", "q_link_out", "cfs", "Outgoing link flow of the step"),
    ("node_lateral_inflow", "q_lateral", "cfs", "Lateral inflow of the step"),
    ("node_exchange_applied", "q_exchange_applied", "cfs", "Applied exchange flow of the step"),
    ("node_link_volume", "d_link_volume", "ft3", "Change of the storage attributed to the node's attached links"),
    ("node_head_increment", "head_increment", "ft", "Last-trial head increment |yNew - yLast|"),
)
_TRACE_VOLUME_FIELDS = (
    "node_dv",
    "node_old_volume",
    "node_new_volume",
    "node_overflow",
    "node_flow_lost",
    "node_link_volume",
)
_TRACE_FLOW_FIELDS = ("node_link_inflow", "node_link_outflow", "node_lateral_inflow", "node_exchange_applied")


def read_swmm_node_trace(path: str | Path, nodes_file: str | Path) -> xr.Dataset:
    """Decode ``swmm_node_trace.bin`` (DNT1): one record per routing step for the named node list (DR-1).

    Each record is a 24-byte step header ``{f64 t_end, f64 dt, i32 trials, i32 reserved}`` followed, per traced
    node in the sidecar's file order, by ``i32 branch`` (0 normal, 1 surcharged, 2 flooded), ``i32 flags`` (bit 0
    canPond, bit 1 isPonded, bit 2 converged, bit 3 clamp_ponded_drop, bit 4 clamp_crown, bit 5 clamp_newly_ponded,
    bit 6 clamp_zero, bit 7 floor_created) and 18 f64 in the order ``dV, oldVolume, newVolume, yOld, yLast,
    yNew_before_clamps, yNew, surfArea_S, newSurfArea, ownArea, overflow, q_lost, q_link_in, q_link_out, q_lateral,
    q_exchange_applied, d_link_volume, head_increment``: 24 + 152n bytes per record. The values are the last
    trial's. Returns a Dataset on dims ``(swmm_step, node_id)`` with ``time_s``, ``dt`` and ``trials`` on
    ``swmm_step`` and the step fields as ``node_*`` variables. Every value is in the engine's units (ft3, cfs, ft,
    ft2) and is returned as written; volume variables carry ``to_m3_factor`` and flow variables
    ``to_m3s_factor`` equal to ``FT3_TO_M3_FACTOR``.

    Raises
    ------
    ProcessingError
        If the header n_items differs from the name count, or the file ends inside a record.
    """
    path = Path(path)
    header = read_diag_header(path, MAGIC_SWMM_NODE_TRACE)
    names = read_node_names(nodes_file)
    _check_sidecar_width(path, header, names)
    n = len(names)
    node_dtype = np.dtype(
        [
            ("branch", "<i4"),
            ("flags", "<i4"),
            *((field_name, "<f8") for _, field_name, _, _ in _NODE_TRACE_FIELDS),
        ]
    )
    dtype = np.dtype(
        [
            ("t_end", "<f8"),
            ("dt", "<f8"),
            ("trials", "<i4"),
            ("reserved", "<i4"),
            ("nodes", node_dtype, (n,)),
        ]
    )
    if dtype.itemsize != node_trace_record_bytes(n):
        raise ProcessingError(
            "decode diagnostic file", path, "DNT1 record dtype disagrees with node_trace_record_bytes"
        )
    n_records = _check_regular_body(path, DIAG_HEADER_BYTES, dtype.itemsize)
    if n_records:
        records = np.memmap(path, dtype=dtype, mode="r", offset=DIAG_HEADER_BYTES, shape=(n_records,))
    else:
        records = np.empty(0, dtype=dtype)
    blocks = records["nodes"]
    data_vars: dict[str, tuple[tuple[str, str], np.ndarray]] = {
        "node_branch": (("swmm_step", "node_id"), blocks["branch"]),
        "node_flags": (("swmm_step", "node_id"), blocks["flags"]),
    }
    for variable, field_name, _, _ in _NODE_TRACE_FIELDS:
        data_vars[variable] = (("swmm_step", "node_id"), blocks[field_name])
    ds = xr.Dataset(
        data_vars,
        coords={
            "swmm_step": np.arange(n_records),
            "node_id": _fixed_width_names(names),
            "time_s": ("swmm_step", np.asarray(records["t_end"])),
            "dt": ("swmm_step", np.asarray(records["dt"])),
            "trials": ("swmm_step", np.asarray(records["trials"])),
        },
    )
    ds["node_branch"].attrs.update(
        units="1", flag_values=[0, 1, 2], flag_meanings="normal surcharged flooded", long_name="Node branch of the step"
    )
    ds["node_flags"].attrs.update(
        units="1",
        flag_masks=[1, 2, 4, 8, 16, 32, 64, 128],
        flag_meanings=(
            "canPond isPonded converged clamp_ponded_drop clamp_crown clamp_newly_ponded clamp_zero floor_created"
        ),
        long_name="Node state and clamp flag bits of the step",
    )
    for variable, _, unit, long_name in _NODE_TRACE_FIELDS:
        ds[variable].attrs.update(units=unit, long_name=long_name)
        if variable in _TRACE_VOLUME_FIELDS:
            ds[variable].attrs["to_m3_factor"] = FT3_TO_M3_FACTOR
        elif variable in _TRACE_FLOW_FIELDS:
            ds[variable].attrs["to_m3s_factor"] = FT3_TO_M3_FACTOR
    ds["time_s"].attrs.update(units="s", long_name="End of the routing step, seconds since the run start")
    ds["dt"].attrs.update(units="s", long_name="Routing step length")
    ds["trials"].attrs.update(units="1", long_name="Last trial count of the node solve")
    return ds


_CONDUIT_ATTRIBUTION_FIELDS = (
    ("conduit_volume_start_m3", "v_start", "Link.newVolume snapshot at the interval start"),
    ("conduit_volume_end_m3", "v_end", "Link.newVolume snapshot at the interval end"),
    ("half_volume_end1_start_m3", "h1_start", "Geometric half-volume of end 1 at the interval start"),
    ("half_volume_end1_end_m3", "h1_end", "Geometric half-volume of end 1 at the interval end"),
    ("half_volume_end2_start_m3", "h2_start", "Geometric half-volume of end 2 at the interval start"),
    ("half_volume_end2_end_m3", "h2_end", "Geometric half-volume of end 2 at the interval end"),
    ("attribution_end1_m3", "attrib_end1", "Volume end 1 attributed to the conduit over the interval"),
    ("attribution_end2_m3", "attrib_end2", "Volume end 2 attributed to the conduit over the interval"),
    ("abs_q_dt_m3", "abs_q_dt", "Sum of |Link.newFlow| x barrels x dt over the interval"),
)


def read_swmm_conduit_attribution(path: str | Path, links_file: str | Path) -> xr.Dataset:
    """Decode ``swmm_conduit_attribution.bin`` (DCA1): per print interval, per-conduit attribution snapshots.

    Each record is ``{f64 t_end, i32 n_steps, i32 reserved, f64[m] v_start, v_end, h1_start, h1_end, h2_start,
    h2_end, attrib_end1, attrib_end2, abs_q_dt}`` for the ``m`` conduits ``links_file`` lists
    (``swmm_conduit_attribution.links``, in list order): 16 + 72m bytes per record. ``v_*`` are snapshots of
    ``Link.newVolume``; ``h*`` are snapshots of each end's geometric half-volume; ``attrib_end*`` is the
    attribution the end node booked from the conduit, summed per routing step; ``abs_q_dt`` is the conduit's
    absolute throughput over the interval; ``n_steps`` is the interval's routing-step count. All nine columns
    are ft3 on disk and are returned in m3. Returns a Dataset on dims ``(timestep, link_id)`` with ``time_s`` and
    ``n_steps`` on ``timestep``.

    Raises
    ------
    ProcessingError
        If the header n_items differs from the link count, a record carries a negative ``n_steps``, or the file
        ends inside a record.
    """
    path = Path(path)
    header = read_diag_header(path, MAGIC_SWMM_CONDUIT_ATTRIBUTION)
    names = read_node_names(links_file)
    _check_sidecar_width(path, header, names)
    m = len(names)
    dtype = np.dtype(
        [
            ("t_end", "<f8"),
            ("n_steps", "<i4"),
            ("reserved", "<i4"),
            *((field_name, "<f8", (m,)) for _, field_name, _ in _CONDUIT_ATTRIBUTION_FIELDS),
        ]
    )
    if dtype.itemsize != conduit_attribution_record_bytes(m):
        raise ProcessingError(
            "decode diagnostic file", path, "DCA1 record dtype disagrees with conduit_attribution_record_bytes"
        )
    n_records = _check_regular_body(path, DIAG_HEADER_BYTES, dtype.itemsize)
    if n_records:
        records = np.memmap(path, dtype=dtype, mode="r", offset=DIAG_HEADER_BYTES, shape=(n_records,))
    else:
        records = np.empty(0, dtype=dtype)
    n_steps = np.asarray(records["n_steps"])
    negative = np.flatnonzero(n_steps < 0)
    if negative.size:
        raise ProcessingError(
            "decode diagnostic file",
            path,
            f"record {int(negative[0])} carries a negative n_steps {int(n_steps[negative[0]])}",
        )
    ds = xr.Dataset(
        {
            variable: (("timestep", "link_id"), np.asarray(records[field_name]) * FT3_TO_M3_FACTOR)
            for variable, field_name, _ in _CONDUIT_ATTRIBUTION_FIELDS
        },
        coords={
            "timestep": np.arange(n_records),
            "link_id": _fixed_width_names(names),
            "time_s": ("timestep", np.asarray(records["t_end"])),
            "n_steps": ("timestep", n_steps),
        },
    )
    for variable, _, long_name in _CONDUIT_ATTRIBUTION_FIELDS:
        ds[variable].attrs.update(units="m3", long_name=long_name)
    ds["time_s"].attrs.update(units="s", long_name="End of the print interval, seconds since the run start")
    ds["n_steps"].attrs.update(units="1", long_name="Routing steps executed in the print interval")
    return ds


def read_exchange_applied(path: str | Path, nodes_file: str | Path) -> xr.Dataset:
    """Decode ``swmm_exchange_applied.bin`` (DEA1): the open-loop driver's applied exchange per step and per window.

    The header is ``{int32 magic, version, value_width, n_nodes, n_steps, n_windows}`` (24 bytes), followed by
    ``n_steps`` step records ``{f64 t_end, f64[c] q_applied}`` (8 + 8c bytes) and then ``n_windows`` window
    records ``{f64 w_end, f64[c] vol_into_sewer, f64[c] vol_to_surface}`` (8 + 16c bytes) for the ``c`` coupling
    nodes ``nodes_file`` lists. The two record counts let a reader split the two sections with no ambiguity: the
    file size must equal ``24 + n_steps * (8 + 8c) + n_windows * (8 + 16c)``. ``q_applied`` is cfs and the window
    volumes are ft3 on disk and are returned in m3/s and m3. Returns a Dataset on ``(swmm_step, node_id)`` with
    ``exchange_applied_m3s`` and on ``(window, node_id)`` with ``into_sewer_m3`` and ``to_surface_m3``, with
    ``time_s`` on ``swmm_step`` and ``window_end_s`` on ``window``.

    Raises
    ------
    ProcessingError
        If the magic, version or value width differs, the header's ``n_nodes`` differs from the name count, a
        record count is negative, or the file size differs from the two sections' sizes.
    """
    path = Path(path)
    size = path.stat().st_size
    if size < _EXCHANGE_APPLIED_HEADER_BYTES:
        raise ProcessingError(
            "decode exchange applied",
            path,
            f"{size} bytes is shorter than the {_EXCHANGE_APPLIED_HEADER_BYTES}-byte header",
        )
    magic, version, value_width, n_nodes, n_steps, n_windows = (
        int(v) for v in np.fromfile(path, dtype="<i4", count=_EXCHANGE_APPLIED_HEADER_BYTES // 4)
    )
    problems = []
    if magic != MAGIC_EXCHANGE_APPLIED:
        problems.append(f"magic {magic:#010x}, expected {MAGIC_EXCHANGE_APPLIED:#010x}")
    if version != _DIAG_VERSION:
        problems.append(f"version {version}, expected {_DIAG_VERSION}")
    if value_width != _DIAG_VALUE_WIDTH:
        problems.append(f"value_width {value_width}, expected {_DIAG_VALUE_WIDTH}")
    if problems:
        raise ProcessingError("decode exchange applied", path, "header has " + "; ".join(problems))
    names = read_node_names(nodes_file)
    if n_nodes != len(names):
        raise ProcessingError(
            "decode exchange applied",
            path,
            f"header n_nodes is {n_nodes} but {nodes_file} lists {len(names)} name(s)",
        )
    if n_steps < 0 or n_windows < 0:
        raise ProcessingError(
            "decode exchange applied",
            path,
            f"header carries a negative record count n_steps={n_steps}, n_windows={n_windows}",
        )
    step_bytes = exchange_applied_step_record_bytes(n_nodes)
    window_bytes = exchange_applied_window_record_bytes(n_nodes)
    expected = _EXCHANGE_APPLIED_HEADER_BYTES + n_steps * step_bytes + n_windows * window_bytes
    if size != expected:
        raise ProcessingError(
            "decode exchange applied",
            path,
            f"{size} bytes disagrees with the {n_steps} step and {n_windows} window records over {n_nodes} "
            f"node(s): expected {expected} bytes ({size - expected:+d})",
        )
    step_dtype = np.dtype([("t_end", "<f8"), ("q_applied", "<f8", (n_nodes,))])
    window_dtype = np.dtype(
        [("w_end", "<f8"), ("vol_into_sewer", "<f8", (n_nodes,)), ("vol_to_surface", "<f8", (n_nodes,))]
    )
    step_offset = _EXCHANGE_APPLIED_HEADER_BYTES
    window_offset = step_offset + n_steps * step_bytes
    steps = (
        np.memmap(path, dtype=step_dtype, mode="r", offset=step_offset, shape=(n_steps,))
        if n_steps
        else np.empty(0, dtype=step_dtype)
    )
    windows = (
        np.memmap(path, dtype=window_dtype, mode="r", offset=window_offset, shape=(n_windows,))
        if n_windows
        else np.empty(0, dtype=window_dtype)
    )
    ds = xr.Dataset(
        {
            "exchange_applied_m3s": (
                ("swmm_step", "node_id"),
                np.asarray(steps["q_applied"]) * FT3_TO_M3_FACTOR,
            ),
            "into_sewer_m3": (
                ("window", "node_id"),
                np.asarray(windows["vol_into_sewer"]) * FT3_TO_M3_FACTOR,
            ),
            "to_surface_m3": (
                ("window", "node_id"),
                np.asarray(windows["vol_to_surface"]) * FT3_TO_M3_FACTOR,
            ),
        },
        coords={
            "swmm_step": np.arange(n_steps),
            "window": np.arange(n_windows),
            "node_id": _fixed_width_names(names),
            "time_s": ("swmm_step", np.asarray(steps["t_end"])),
            "window_end_s": ("window", np.asarray(windows["w_end"])),
        },
    )
    ds["exchange_applied_m3s"].attrs.update(units="m3 s-1", long_name="Applied exchange flow in the step")
    ds["into_sewer_m3"].attrs.update(units="m3", long_name="Volume the window moved into the sewer")
    ds["to_surface_m3"].attrs.update(units="m3", long_name="Volume the window moved to the surface")
    ds["time_s"].attrs.update(units="s", long_name="End of the SWMM step, seconds since the run start")
    ds["window_end_s"].attrs.update(units="s", long_name="End of the print window, seconds since the run start")
    return ds


def read_swmm_link_flow_diag(path: str | Path, links_file: str | Path) -> xr.Dataset:
    """Decode ``swmm_link_flow_diag.bin``: per SWMM step, ``Link[j].newFlow`` of the named links.

    Each record is ``{f64 simtime, f64[L] flow}`` for the ``L`` links ``links_file`` lists. Returns
    a Dataset on ``(swmm_step, link_id)`` with flow in m3/s.

    Raises
    ------
    ProcessingError
        If the header's ``n_items`` differs from the link count, or the file ends inside a record.
    """
    path = Path(path)
    header = read_diag_header(path, MAGIC_SWMM_LINK_FLOW_DIAG)
    names = read_node_names(links_file)
    _check_sidecar_width(path, header, names)
    n = len(names)
    dtype = np.dtype([("simtime", "<f8"), ("flow", "<f8", (n,))])
    n_records = _check_regular_body(path, DIAG_HEADER_BYTES, dtype.itemsize)
    records = np.memmap(path, dtype=dtype, mode="r", offset=DIAG_HEADER_BYTES, shape=(n_records,))
    ds = xr.Dataset(
        {"link_flow": (("swmm_step", "link_id"), np.asarray(records["flow"]) * FT3_TO_M3_FACTOR)},
        coords={
            "swmm_step": np.arange(n_records),
            "link_id": _fixed_width_names(names),
            "simtime": ("swmm_step", np.asarray(records["simtime"])),
        },
    )
    ds["link_flow"].attrs.update(units="m3 s-1", long_name="Link flow at the end of the SWMM step")
    return ds


def read_edge_flux(path: str | Path) -> xr.Dataset:
    """Decode ``edge_flux.bin``: per surface step, the interface flux through each domain edge.

    Each record is ``{f64 simtime, f64 west, f64 east, f64 south, f64 north}``. Returns a Dataset
    on ``(step, edge)``; flux is in m3 s-1 on disk, so flux times step
    length is the volume the interval balance line needs.

    Raises
    ------
    ProcessingError
        If the file ends inside a record.
    """
    path = Path(path)
    read_diag_header(path, MAGIC_EDGE_FLUX, 4)
    n_records = _check_regular_body(path, DIAG_HEADER_BYTES, _EDGE_FLUX_DTYPE.itemsize)
    records = np.memmap(path, dtype=_EDGE_FLUX_DTYPE, mode="r", offset=DIAG_HEADER_BYTES, shape=(n_records,))
    flux = np.stack([np.asarray(records[edge]) for edge in ("west", "east", "south", "north")], axis=1)
    ds = xr.Dataset(
        {"edge_flux": (("step", "edge"), flux)},
        coords={
            "step": np.arange(n_records),
            "edge": _fixed_width_names(["west", "east", "south", "north"]),
            "simtime": ("step", np.asarray(records["simtime"])),
        },
    )
    ds["edge_flux"].attrs.update(units="m3 s-1", long_name="Mass flux through the domain edge in the step")
    return ds


def read_dt_limiter(path: str | Path) -> xr.Dataset:
    """Decode ``dt_limiter.bin``: per step, the cell whose time-step bound was the smallest.

    Each 48-byte record is ``{f64 simtime, f64 dt, i32 rank, i32 grow, i32 gcol, i32 reason,
    f64 h, f64 celerity}``; ``grow`` and ``gcol`` are global grid
    indices; a cell of the ghost ring is recorded as it is, with an index of -1 or one outside the rank's rows.
    ``reason`` is ``0`` cell-limited, ``1`` clipped to the print instant, ``2`` the ``init_dt`` fallback
    (:data:`DT_LIMITER_REASONS`). Returns a Dataset on dim ``step``.

    Raises
    ------
    ProcessingError
        If the file ends inside a record or a record carries a reason code outside 0-2.
    """
    path = Path(path)
    read_diag_header(path, MAGIC_DT_LIMITER, 0)
    n_records = _check_regular_body(path, DIAG_HEADER_BYTES, _DT_LIMITER_DTYPE.itemsize)
    records = np.memmap(path, dtype=_DT_LIMITER_DTYPE, mode="r", offset=DIAG_HEADER_BYTES, shape=(n_records,))
    reason = np.asarray(records["reason"])
    unknown = np.flatnonzero(~np.isin(reason, list(DT_LIMITER_REASONS)))
    if unknown.size:
        raise ProcessingError(
            "decode dt limiter", path, f"record {int(unknown[0])} carries reason code {int(reason[unknown[0]])}"
        )
    ds = xr.Dataset(
        {
            "dt_limiter_dt": ("step", np.asarray(records["dt"])),
            "dt_limiter_rank": ("step", np.asarray(records["rank"])),
            "dt_limiter_row": ("step", np.asarray(records["grow"])),
            "dt_limiter_col": ("step", np.asarray(records["gcol"])),
            "dt_limiter_reason": ("step", reason),
            "dt_limiter_depth": ("step", np.asarray(records["h"])),
            "dt_limiter_celerity": ("step", np.asarray(records["celerity"])),
        },
        coords={"step": np.arange(n_records), "simtime": ("step", np.asarray(records["simtime"]))},
    )
    ds["dt_limiter_reason"].attrs.update(
        flag_values=np.array(sorted(DT_LIMITER_REASONS), dtype="int32"),
        flag_meanings=" ".join(DT_LIMITER_REASONS[k] for k in sorted(DT_LIMITER_REASONS)),
    )
    for name, units in (("dt", "s"), ("depth", "m"), ("celerity", "m s-1"), ("rank", "1"), ("row", "1"), ("col", "1")):
        ds[f"dt_limiter_{name}"].attrs["units"] = units
    for name in ("row", "col"):
        ds[f"dt_limiter_{name}"].attrs["long_name"] = (
            f"Global grid {name} of the step-limiting cell; a cell of the ghost ring is recorded as it is, with an "
            "index of -1 or one outside the rank's rows"
        )
    return ds


def read_outfall_stage(path: str | Path, nodes_file: str | Path) -> xr.Dataset:
    """Decode ``outfall_stage.bin``: per SWMM step, the stage TRITON set at each driven outfall and its flows.

    Each record is ``{f64 simtime, f64 dt, f64[n] stage_m, f64[n] q_out_m3s, f64[n] q_back_applied_m3s}`` for the
    ``n`` driven outfalls ``nodes_file`` lists (``outfall_stage.nodes``, in list order). ``simtime`` is the END time
    of the step (the stamp of the exchange side-file) and ``dt`` its length. ``q_out_m3s`` is the outfall conduit's
    flow toward the open water, so a negative value is backflow into the sewer; ``q_back_applied_m3s`` is the part of
    that backflow the surface actually gave up, never negative. Every value is SI on disk and is returned as written.
    Returns a Dataset on ``(swmm_step, node_id)``.

    Raises
    ------
    ProcessingError
        If the magic, version or value width differs, the header's ``n_items`` is zero or differs from the name count,
        or the file ends inside a record.
    """
    path = Path(path)
    header = read_diag_header(path, MAGIC_OUTFALL_STAGE)
    names = read_node_names(nodes_file)
    _check_sidecar_width(path, header, names)
    if not names:
        raise ProcessingError(
            "decode outfall stage", path, "the file lists no outfall; a driven run lists at least one"
        )
    n = len(names)
    dtype = np.dtype(
        [
            ("simtime", "<f8"),
            ("dt", "<f8"),
            ("stage_m", "<f8", (n,)),
            ("q_out_m3s", "<f8", (n,)),
            ("q_back_applied_m3s", "<f8", (n,)),
        ]
    )
    n_records = _check_regular_body(path, DIAG_HEADER_BYTES, dtype.itemsize)
    records = np.memmap(path, dtype=dtype, mode="r", offset=DIAG_HEADER_BYTES, shape=(n_records,))
    ds = xr.Dataset(
        {
            "outfall_stage_m": (("swmm_step", "node_id"), np.asarray(records["stage_m"])),
            "outfall_discharge_m3s": (("swmm_step", "node_id"), np.asarray(records["q_out_m3s"])),
            "outfall_backflow_applied_m3s": (("swmm_step", "node_id"), np.asarray(records["q_back_applied_m3s"])),
        },
        coords={
            "swmm_step": np.arange(n_records),
            "node_id": _fixed_width_names(names),
            "simtime": ("swmm_step", np.asarray(records["simtime"])),
            "dt": ("swmm_step", np.asarray(records["dt"])),
        },
    )
    ds["outfall_stage_m"].attrs.update(
        units="m", long_name="Water-surface elevation TRITON set as the stage of the driven outfall before the step"
    )
    ds["outfall_discharge_m3s"].attrs.update(
        units="m3 s-1",
        long_name="Flow of the driven outfall's conduit toward the open water in the step; negative is backflow",
    )
    ds["outfall_backflow_applied_m3s"].attrs.update(
        units="m3 s-1", long_name="Backflow into the sewer the surface gave up at the driven outfall in the step"
    )
    ds["simtime"].attrs.update(units="s", long_name="End time of the SWMM step, seconds since the start of the run")
    ds["dt"].attrs.update(units="s", long_name="Length of the SWMM step")
    return ds


def read_exchange_hold(path: str | Path, nodes_file: str | Path, outfalls_file: str | Path | None) -> xr.Dataset:
    """Decode ``exchange_hold.bin``: per TRITON step, the depths the exchange kernel read at each node and outfall.

    The header is ``{int32 magic, version, value_width, n_nodes, n_outfalls}`` (20 bytes), followed by the
    ``int32 cell_index[n_nodes]`` block (the global cell each coupling node drains into; two nodes may share a cell)
    and then one record per TRITON step, ``{f64 simtime_end, f64 dt, f64 hold[n_nodes], f64 new_depth[n_nodes],
    f64 scale[n_nodes], f64 outfall_hold[n_outfalls]}``. ``nodes_file`` is ``coupling_nodes.txt`` and
    ``outfalls_file`` is ``outfall_stage.nodes``, or None when there is no such list, which means no outfall names;
    the header counts must equal their name counts. ``simtime`` is the END time of the step and ``dt`` its length.
    ``hold_m`` is the cell depth before the exchange, ``new_depth_m`` the node depth the exchange read, ``scale`` the
    factor the shared-cell law applied to the node's outflow and ``outfall_hold_m`` the cell depth each driven
    outfall's stage was read from. Every value is SI
    on disk and is returned as written. Returns a Dataset on ``(step, node_id)`` and ``(step, outfall_id)``, with
    ``cell_index`` on ``node_id`` and ``simtime`` and ``dt`` on ``step``.

    Raises
    ------
    ProcessingError
        If the magic, version or value width differs, a header count differs from its name file, the cell_index block is
        cut short, or the body is not a whole number of records.
    """
    path = Path(path)
    size = path.stat().st_size
    if size < _EXCHANGE_HOLD_HEADER_BYTES:
        raise ProcessingError(
            "decode exchange hold",
            path,
            f"{size} bytes is shorter than the {_EXCHANGE_HOLD_HEADER_BYTES}-byte header",
        )
    magic, version, value_width, n_nodes, n_outfalls = (
        int(v) for v in np.fromfile(path, dtype="<i4", count=_EXCHANGE_HOLD_HEADER_BYTES // 4)
    )
    problems = []
    if magic != MAGIC_EXCHANGE_HOLD:
        problems.append(f"magic {magic:#010x}, expected {MAGIC_EXCHANGE_HOLD:#010x}")
    if version != _DIAG_VERSION:
        problems.append(f"version {version}, expected {_DIAG_VERSION}")
    if value_width != _DIAG_VALUE_WIDTH:
        problems.append(f"value_width {value_width}, expected {_DIAG_VALUE_WIDTH}")
    if problems:
        raise ProcessingError("decode exchange hold", path, "header has " + "; ".join(problems))
    node_names = read_node_names(nodes_file)
    outfall_names = [] if outfalls_file is None else read_node_names(outfalls_file)
    if n_nodes != len(node_names):
        raise ProcessingError(
            "decode exchange hold",
            path,
            f"header n_nodes is {n_nodes} but {nodes_file} lists {len(node_names)} name(s)",
        )
    if n_outfalls != len(outfall_names):
        listed = (
            "the outfall name list is absent"
            if outfalls_file is None
            else f"{outfalls_file} lists {len(outfall_names)} name(s)"
        )
        raise ProcessingError("decode exchange hold", path, f"header n_outfalls is {n_outfalls} but {listed}")
    cell_bytes = 4 * n_nodes
    if size < _EXCHANGE_HOLD_HEADER_BYTES + cell_bytes:
        raise ProcessingError(
            "decode exchange hold",
            path,
            f"the cell_index block needs {cell_bytes} bytes for {n_nodes} node(s) but the file holds "
            f"{size - _EXCHANGE_HOLD_HEADER_BYTES}",
        )
    cell_index = np.fromfile(path, dtype="<i4", count=n_nodes, offset=_EXCHANGE_HOLD_HEADER_BYTES)
    dtype = np.dtype(
        [
            ("simtime", "<f8"),
            ("dt", "<f8"),
            ("hold", "<f8", (n_nodes,)),
            ("new_depth", "<f8", (n_nodes,)),
            ("scale", "<f8", (n_nodes,)),
            ("outfall_hold", "<f8", (n_outfalls,)),
        ]
    )
    body_offset = _EXCHANGE_HOLD_HEADER_BYTES + cell_bytes
    n_records = _check_regular_body(path, body_offset, dtype.itemsize)
    if n_records:
        records = np.memmap(path, dtype=dtype, mode="r", offset=body_offset, shape=(n_records,))
    else:
        records = np.empty(0, dtype=dtype)
    ds = xr.Dataset(
        {
            "cell_index": ("node_id", cell_index),
            "hold_m": (("step", "node_id"), np.asarray(records["hold"])),
            "new_depth_m": (("step", "node_id"), np.asarray(records["new_depth"])),
            "scale": (("step", "node_id"), np.asarray(records["scale"])),
            "outfall_hold_m": (("step", "outfall_id"), np.asarray(records["outfall_hold"])),
        },
        coords={
            "step": np.arange(n_records),
            "node_id": _fixed_width_names(node_names),
            "outfall_id": _fixed_width_names(outfall_names),
            "simtime": ("step", np.asarray(records["simtime"])),
            "dt": ("step", np.asarray(records["dt"])),
        },
    )
    ds["cell_index"].attrs["long_name"] = "Global cell each coupling node drains into; nodes may share a cell"
    ds["hold_m"].attrs.update(units="m", long_name="Cell depth before the step's exchange")
    ds["new_depth_m"].attrs.update(units="m", long_name="Node depth the step's exchange read")
    ds["scale"].attrs["long_name"] = "Factor the shared-cell law applied to the node's outflow"
    ds["outfall_hold_m"].attrs.update(
        units="m", long_name="Cell depth the driven outfall's stage and backflow were evaluated from"
    )
    ds["simtime"].attrs.update(units="s", long_name="End time of the TRITON step, seconds since the start of the run")
    ds["dt"].attrs.update(units="s", long_name="Length of the TRITON step")
    return ds


# A step that does not start where the one before it ended, by more than this many seconds, is a hole or an overlap
# in the record and not rounding of the solver's running time.
_STEP_CONTIGUITY_TOLERANCE_S = 1e-6
# The record must reach the last report time to within this fraction of the interval, the tolerance the exchange
# reader (``coupling_exchange.to_reporting_intervals``) holds its own coverage to.
_INTERVAL_COVERAGE_TOLERANCE_FRACTION = 1e-3


@dataclass(frozen=True)
class OutfallIntervalMeans:
    """The driven-outfall stage and discharge averaged over the model's reporting intervals.

    Interval ``i`` is ``(report_times_s[i] - R, report_times_s[i]]`` and is labelled at its end. Each value is the time
    integral of the stepwise series over the interval divided by ``R``, so ``discharge_m3s * R`` summed over the
    intervals is exactly the volume the step series carries.

    Attributes
    ----------
    node_ids : tuple of str
        Outfall names, in column order.
    stage_m, discharge_m3s : numpy.ndarray
        Shape ``(n_intervals, n_outfalls)``. The mean stage in m and the mean signed flow toward the open water in m3/s.
    report_interval_s : float
        The interval length ``R`` in seconds.
    """

    node_ids: tuple[str, ...]
    stage_m: np.ndarray
    discharge_m3s: np.ndarray
    report_interval_s: float

    @property
    def cell_methods(self) -> str:
        """CF ``cell_methods`` text saying each value is a mean over the preceding interval."""
        interval = self.report_interval_s
        text = str(int(interval)) if float(interval).is_integer() else repr(float(interval))
        return f"time: mean (interval: {text} s)"


def outfall_stage_interval_means(ds_stage: xr.Dataset, report_times_s: np.ndarray) -> OutfallIntervalMeans:
    """Average the stepwise stage and discharge of :func:`read_outfall_stage` over each reporting interval.

    A step may be longer than an interval or straddle a reporting time; it contributes to each interval in proportion
    to the time it spends in it, the rule the exchange flow follows, so no step is sampled and none is counted twice.
    The integral is taken as a running sum over the steps that is read at each interval edge, which makes the means of
    adjacent intervals telescope onto the whole record.

    Parameters
    ----------
    ds_stage : xarray.Dataset
        The result of :func:`read_outfall_stage`.
    report_times_s : numpy.ndarray
        Reporting times in seconds since the start of the run, finite, strictly increasing and evenly spaced, at least
        two; each is the END of its interval.

    Raises
    ------
    ProcessingError
        If the record is empty, a step length is not positive and finite, the steps do not run back to back, the
        report times are not even, the first interval would begin before the run, or the record does not cover the
        first and last interval.
    """
    ends = np.asarray(ds_stage["simtime"].values, dtype="float64")
    dt = np.asarray(ds_stage["dt"].values, dtype="float64")
    node_ids = tuple(str(n) for n in ds_stage["node_id"].values)
    times = np.asarray(report_times_s, dtype="float64")
    operation = "average the driven outfall stage over reporting intervals"
    if times.ndim != 1 or times.size < 2 or not np.isfinite(times).all():
        raise ProcessingError(operation, None, "report times must be a finite 1-D sequence of at least two times")
    interval = float(times[1] - times[0])
    if not interval > 0.0 or not np.allclose(np.diff(times), interval, rtol=1e-9, atol=0.0):
        raise ProcessingError(operation, None, f"report times are not evenly spaced at a positive {interval} s")
    edges = np.concatenate(([times[0] - interval], times))
    if edges[0] < -1e-9 * interval:
        raise ProcessingError(operation, None, f"the first interval begins at {edges[0]} s, before the run starts")
    if ends.size == 0:
        raise ProcessingError(operation, None, "the record holds no step")
    if not (np.isfinite(ends).all() and np.isfinite(dt).all() and (dt > 0.0).all()):
        raise ProcessingError(operation, None, "a step end time or length is not finite, or a length is not positive")
    starts = ends - dt
    seam = starts[1:] - ends[:-1]
    if seam.size and np.abs(seam).max() > _STEP_CONTIGUITY_TOLERANCE_S:
        first = int(np.argmax(np.abs(seam)))
        raise ProcessingError(
            operation,
            None,
            f"step {first + 1} starts {seam[first]} s after step {first} ends; the steps are not back to back",
        )
    slack = _INTERVAL_COVERAGE_TOLERANCE_FRACTION * interval
    if starts[0] > edges[0] + slack or ends[-1] < edges[-1] - slack:
        raise ProcessingError(
            operation,
            None,
            f"the record spans {starts[0]} s to {ends[-1]} s and the reporting intervals span {edges[0]} s to "
            f"{edges[-1]} s",
        )
    at = np.searchsorted(ends, edges, side="left")
    inside = at < ends.size
    partial_s = np.zeros(edges.size)
    partial_s[inside] = np.clip(edges[inside] - starts[at[inside]], 0.0, dt[at[inside]])

    def mean_over_intervals(values: np.ndarray) -> np.ndarray:
        running = np.concatenate([np.zeros((1, values.shape[1])), np.cumsum(values * dt[:, None], axis=0)])
        integral = running[at].copy()
        integral[inside] += values[at[inside]] * partial_s[inside, None]
        return np.diff(integral, axis=0) / interval

    return OutfallIntervalMeans(
        node_ids=node_ids,
        stage_m=mean_over_intervals(np.asarray(ds_stage["outfall_stage_m"].values, dtype="float64")),
        discharge_m3s=mean_over_intervals(np.asarray(ds_stage["outfall_discharge_m3s"].values, dtype="float64")),
        report_interval_s=interval,
    )


def _read_percent_header_csv(path: Path, accepted: tuple[tuple[str, ...], ...]) -> pd.DataFrame:
    """Read a capture csv whose first line is ``%name, name, ...`` and require exactly one of the ``accepted`` columns.

    Raises
    ------
    ProcessingError
        If the first line does not start with ``%`` or its names are none of the ``accepted`` lists.
    """
    lines = path.read_text().splitlines()
    if not lines or not lines[0].startswith("%"):
        raise ProcessingError("decode diagnostic csv", path, "the first line is not a header row starting with '%'")
    names = tuple(n.strip() for n in lines[0][1:].split(","))
    if names not in accepted:
        expected = " or ".join(str(list(columns)) for columns in accepted)
        raise ProcessingError("decode diagnostic csv", path, f"header names {list(names)}, expected {expected}")
    return pd.read_csv(path, skiprows=1, header=None, names=list(names), skipinitialspace=True)


def read_domain_balance(path: str | Path) -> xr.Dataset:
    """Decode ``domain_balance.csv``, one closed volume-balance row per print interval.

    The header row is ``%t_end, d_storage_m3, runoff_m3, inflow_m3, extbc_m3, clamp_m3,
    swmm_exchange_m3, edge_west_m3, edge_east_m3, edge_south_m3, edge_north_m3, residual_m3``;
    every term but ``t_end`` is a volume in m3 summed over the interval, signed positive into the
    domain. Returns a Dataset on ``timestep`` with ``time_s`` the interval end.

    When the analysis lists a driven-stage open-water outfall the solver writes two more columns,
    ``outfall_backflow_m3`` (signed positive into the domain, so the negative of the backflow taken from the cells) and
    ``outfall_backflow_deficit_m3`` (the backflow volume the surface could not supply, positive, kept out of the
    residual), between ``swmm_exchange_m3`` and ``edge_west_m3``. They are read by those names and the Dataset gains the
    two variables; without them the header is the list above and the Dataset is the one it always was.

    With ``swmm_flood_head_cap`` on the solver writes ``swmm_spill_return_m3`` (the volume returned to the surface,
    signed positive into the domain and included in the residual) before ``edge_west_m3``, after the outfall columns
    when there are any.

    Raises
    ------
    ProcessingError
        If the header row is missing or its names are not one of the four headers: the list above, with or without
        both outfall columns (one of the two alone is refused), with or without ``swmm_spill_return_m3``.
    """
    path = Path(path)
    frame = _read_percent_header_csv(path, _DOMAIN_BALANCE_HEADERS)
    values = frame.drop(columns=[_DOMAIN_BALANCE_TIME_COLUMN])
    ds = xr.Dataset(
        {c: ("timestep", values[c].to_numpy(dtype="float64")) for c in values.columns},
        coords={
            "timestep": np.arange(len(frame)),
            "time_s": ("timestep", frame[_DOMAIN_BALANCE_TIME_COLUMN].to_numpy("float64")),
        },
    )
    for c in values.columns:
        ds[c].attrs.update(units="m3", cell_methods="time: sum")
    if _OUTFALL_BALANCE_COLUMNS[0] in ds.data_vars:
        ds["outfall_backflow_m3"].attrs["long_name"] = (
            "Volume the backflow into the driven open-water outfalls added to the surface domain, signed positive into "
            "the domain, so zero or negative because backflow takes water from the cells"
        )
        ds["outfall_backflow_deficit_m3"].attrs["long_name"] = (
            "Backflow volume the surface could not supply at the driven open-water outfalls, positive and not in the "
            "residual"
        )
    if _SPILL_RETURN_COLUMN in ds.data_vars:
        ds[_SPILL_RETURN_COLUMN].attrs["long_name"] = (
            "Volume the flood head limit returned from the sewer to the surface domain, signed positive into the domain"
        )
    ds["time_s"].attrs.update(units="s", long_name="End of the print interval, seconds since the start of the run")
    return ds


def read_wet_cells(path: str | Path) -> xr.Dataset:
    """Decode ``wet_cells.csv``: per rank, per print interval, interior cells with ``h > hextra``.

    The header row is ``%print_id, simtime, rank, wet_mean, wet_at_print``. Returns a Dataset on
    ``(Rank, timestep)``. The rank grid must be complete: a rank absent from an interval is
    refused rather than filled, because a missing row after a resume is the defect the capture's
    truncation rule exists to prevent and a fill would hide it.

    Raises
    ------
    ProcessingError
        If the header row is missing or wrong, or the ``(rank, print_id)`` grid has a hole or a repeat.
    """
    path = Path(path)
    frame = _read_percent_header_csv(path, (_WET_CELLS_COLUMNS,))
    ranks = np.sort(frame["rank"].unique())
    prints = np.sort(frame["print_id"].unique())
    if len(frame) != len(ranks) * len(prints) or frame.duplicated(["rank", "print_id"]).any():
        raise ProcessingError(
            "decode wet cells",
            path,
            f"{len(frame)} row(s) do not fill a grid of {len(ranks)} rank(s) by {len(prints)} interval(s) exactly once",
        )
    grid = frame.set_index(["rank", "print_id"]).sort_index()
    shape = (len(ranks), len(prints))
    simtime = grid["simtime"].to_numpy("float64").reshape(shape)
    interval_time = simtime[0] if len(ranks) else np.zeros(0)
    if not np.all(simtime == interval_time):
        raise ProcessingError("decode wet cells", path, "ranks disagree on the time of an interval")
    ds = xr.Dataset(
        {
            "wet_cells_mean": (("Rank", "timestep"), grid["wet_mean"].to_numpy("float64").reshape(shape)),
            "wet_cells_at_print": (("Rank", "timestep"), grid["wet_at_print"].to_numpy("float64").reshape(shape)),
        },
        coords={
            "Rank": ranks.astype("int64"),
            "timestep": np.arange(len(prints)),
            "print_id": ("timestep", prints.astype("int64")),
            "time_s": ("timestep", interval_time),
        },
    )
    ds["wet_cells_mean"].attrs.update(units="1", long_name="Mean over the interval's steps of interior wet cells")
    ds["wet_cells_at_print"].attrs.update(units="1", long_name="Interior wet cells at the print instant")
    return ds
