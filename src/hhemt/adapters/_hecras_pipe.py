"""The SWMM-to-HEC-RAS pipe-network translator (ADR-24, DR-3, DR-5, DR-6, DR-10, DR-12).

``hecras2dpipe`` takes the drainage network from the SWMM description (``SWMM_model``) and the values SWMM cannot
supply from supplementary CSVs, and this module turns both into the pipe-network groups of a HEC-RAS 7.0.2 geometry HDF.
HEC-RAS keeps a pipe network only in the geometry HDF (the Davis example's geometry text holds no pipe line) and has no
headless writer for it, so the groups are written through h5py (DR-12). Nothing here starts a process or reads a raster.

Four public steps, in the order the adapter runs them:

:func:`translate_pipe_network`
    Reads the SWMM file and the CSVs, and returns a :class:`PipeTranslation`: the :class:`PipeNetwork` when nothing is
    refused, and otherwise ``network=None`` and one finding per refusal, naming the object. Every refusal of ADR-24's
    preflight is here (a name over 64 characters, a node with no coordinates, an object of a section the adapter does
    not translate, a value left unsupplied, a conduit shape with no HEC equivalent, a storage area function the
    translator cannot integrate, an orifice with no equivalent conduit, an offset below the node invert) and so are
    DR-5's inlet-row refusals. Findings are
    :class:`~hhemt.supplementary_inputs.SupplementaryFinding` records, the shape preflight already prints.
:func:`write_pipe_network_hdf`
    Writes ``Geometry/Pipe Networks``, ``Geometry/Pipe Nodes`` and ``Geometry/Pipe Conduits`` into a geometry HDF.
:func:`node_hydrographs`
    One event's flow hydrograph at each runoff-receiving node.
:attr:`PipeNetwork.outfalls`
    Each outfall's boundary, with :meth:`OutfallBoundary.stage_series_m` for a stage series (ADR-24).

Units (DR-10). The SWMM file's lengths, elevations and areas are converted to SI by ``[OPTIONS] FLOW_UNITS``; the
supplementary CSVs' lengths, elevations and areas (every column that is not a coefficient, a slope or a flag) are in the
units of the SWMM file, as SWMM's own columns are, and are converted the same way. Coefficients (weir, orifice,
backflow, friction slope) are written as given. Coordinates are the SWMM file's, written unconverted: they are in the
system's CRS, as the 2D geometry's are.

HDF layout (DR-12). Group paths, field names, dtypes, the chunked gzip storage and the group and dataset attributes are
those of HEC's Davis example geometry HDF (``tests/fixtures/hecras/pipe_example_forms.json``, ``hdf_writer_probe``
``fact_c_layout``, and the shipped file's attributes, archive sha256 in that file). HEC-RAS 7.0.2 re-derives no
field of either table (probe fact b), so every attribute is written, ``Node Type`` included. ``Node Type`` is chosen
here by the rule of ADR-24 as amended: an outfall is ``External`` (it carries the boundary), a storage node is
``Junction``, a junction no conduit flows into is ``Start`` and every other junction is ``Junction``. The text of
``Node Status`` is the shipped file's for the forms it holds (``Junction``, ``US Junction`` and either with
`` -with top inlet ``); the forms for an outfall and for a side inlet are [INFERENCE: not in the Davis example].

Constructs HEC-RAS 7.0.2's pipe network does not hold natively (chunk 1e.1). Each SWMM construct below is mapped to the
nearest faithful HEC-RAS construct, and every place the HEC-RAS construct is only an approximation is stated here:

Multi-barrel conduit (``[XSECTIONS]`` barrels ``N`` above 1)
    FAITHFUL IN SWMM'S TERMS. HEC-RAS's pipe conduit table has no barrel count, so ``N`` identical conduits are written
    between the same two nodes: the first under the SWMM name and the others as ``{name}__barrel_{k}``
    (:func:`barrel_name`). ``N`` equal parallel pipes carry ``N`` times one pipe's flow at one head, which is what
    SWMM's barrels do. Each barrel counts in the node's connection counts.
    :func:`~hhemt.adapters._hecras_pipe_results.read_pipe_results` sums the barrels' flows back onto the SWMM name. A
    SWMM link name that contains ``__barrel_`` is refused, so the suffix is unambiguous. [INFERENCE: that HEC-RAS
    7.0.2's solver accepts two conduits between one node pair is unmeasured; the Davis example has no such pair.]
Orifice (``[ORIFICES]``)
    APPROXIMATE. HEC-RAS pipe networks have no orifice link, so each orifice becomes one short horizontal Box conduit
    (:func:`orifice_surrogate`) under the orifice's SWMM name, with its crest at the upstream node invert plus the
    offset at both ends, its flap gate, and ``ORIFICE_SURROGATE_LENGTH_M`` long with Manning's n
    ``ORIFICE_SURROGATE_MANNINGS_N``. [INFERENCE: that the solver honours this 1 m Conduit Length rather than the
    length of the written polyline is unmeasured.] SWMM's orifice has two regimes, and the Box is sized for both.

    Full bore (head over the opening's centre ``h - D/2``, opening area ``A``, height ``D``): ``Q = Cd*A*sqrt(2*g*h)``.
    The loss coefficients make the surrogate's full-pipe head loss ``h = v**2/(2*g*Cd**2)``: the exit loss is 1 (the
    velocity head is lost into the downstream node), and the entrance loss ``Ke`` is ``1/Cd**2 - 1 - F``, ``F`` the
    Box's friction term, floored at 0. The Box's area equals ``A``, so this regime keeps SWMM's flow.

    Partly full (``f = h/D < 1``, ``h`` the depth over the crest): SWMM runs the orifice as a weir,
    ``Q = Cd*A*sqrt(2*g)*sqrt(D/2)*(h/D)**1.5`` (link.c ``orifice_getFlow``). Norfolk orifice 756 (CIRCULAR, ``D`` =
    0.457 m, ``Cd`` = 0.65, offset 0) lives wholly in this regime: its upstream node F134155 holds at most 0.412 m
    (``ALLOW_PONDING`` NO, ``SurDepth`` 0), 0.90 ``D``, below the opening. A circular opening cannot reproduce that
    law under a steady entrance-controlled model (an opening of the same size and loss passes 0.24 to 0.58 of the
    weir flow between 0.1 and 0.9 ``D``), so the surrogate is a Box. The model: flow enters at the depth ``y`` that
    maximises ``Q = b*y*sqrt(2*g*(h - y)/(1 + Ke))`` (``b`` the span, ``Ke`` the entrance loss; ``y`` is at most the
    Box's rise ``R``), which is ``y = 2h/3`` while ``2h/3 <= R``: ``Q = (2/(3*sqrt(3)))*b*sqrt(2*g/(1 + Ke))*h**1.5``,
    the weir law's own ``h**1.5`` form. Setting that equal to SWMM's weir flow gives the span
    ``b = (3*sqrt(3)/(2*sqrt(2)))*Cd*(A/D)*sqrt(1 + Ke)``, and with the rise ``R = A/b`` (the area, so the full-bore
    regime keeps SWMM's flow) the loss budget above closes on its own: ``R`` comes out at about ``0.55 D``. For
    756 that is a 0.653 m by 0.251 m Box with ``Ke`` = 1.319 (the Box's friction ``F`` = 0.048 is solved with ``Ke`` by
    fixed-point iteration, :func:`orifice_surrogate`). ACHIEVED FLOW RATIO surrogate/SWMM under that model, by
    ``h/D`` over the crest: 1.000 from 0 up to 0.825 (``h`` = 1.5 ``R``, where the Box starts to choke); 0.990 at
    0.9 (756's maximum depth); 0.962 at 0.99; 0.959 at 1.0; 0.967 at 1.1; 0.976 at 1.25; 0.985 at 1.5; 0.993 at 2;
    1.000 at 3; 1.005 at 5; 1.008 at 10. So 756's whole operating range is within 1% of SWMM's flow, and the
    full-bore regime within 4%. [INFERENCE: that HEC-RAS 7.0.2 flows a short, partly full, level conduit as this
    model, an entrance-controlled flow through critical depth with the entrance loss, is unmeasured, so the ratios
    above are the model's and not a measured HEC-RAS result.] The friction of the 1 m length is neglected in the
    partly-full regime.

    What HEC-RAS cannot reproduce: (1) ``BOTTOM`` (horizontal) orifices, which are treated as ``SIDE`` ones;
    (2) gate operation: a rule of ``[CONTROLS]`` naming the orifice is refused and the gate time is ignored;
    (3) reverse flow, where the backflow loss coefficients are set to the mirror of the forward ones (US backflow = 1,
    DS backflow = the entrance loss) [INFERENCE: the Davis example has no reverse-flow record]; (4) a downstream
    node whose water covers the opening, where SWMM's submerged orifice head is the difference of the node heads and
    the model above (free discharge) is not. The orifice takes no row of the conduit CSV: its system is that of the
    nodes it joins, its approach is ``Hydraulic`` and its mesh cell length is its whole length.
Storage node with a depth-varying area (``[STORAGE]`` ``TABULAR`` curve, or ``FUNCTIONAL`` with ``A1`` and ``A2`` both
non-zero)
    APPROXIMATE. A HEC-RAS pipe node carries one ``Base Area`` and no stage-storage curve, so the node is written with
    the volume-equivalent constant area ``V(D)/D``, ``V(D)`` SWMM's stored volume at the full depth ``D`` (the area
    curve integrated, extrapolated past its last point with the last segment's slope, as SWMM does). The volume at the
    full depth is exact; at partial depth the constant area overstates the stored volume. Measured on the Norfolk
    curves between 75% and 10% of full depth the overstatement is 3-11% (F134155), 5-21% (S1) and 3-60% (T66), so the
    fill and drain timing below full depth is not SWMM's. HEC-RAS's separate 1D storage area (a geometry object with
    an elevation-volume curve, ``Storage Area=`` in the geometry text) is the construct that would reproduce the
    curve, but how a pipe node connects to one is not recorded in the Davis example, so it is not written
    [INFERENCE: unmeasured]. ``CONICAL``/``PYRAMIDAL`` with a side slope and ``PARABOLOID`` remain refused.
Storage node named in ``hecras_pipe_surface_storage_node_area_m2``
    The pond is on the 2D surface, so the node is written as a small junction of the given base area with the same
    invert, depth, top inlet and conduits (:data:`SURFACE_STORAGE_FIELD`).
Outfall that receives more than one conduit
    APPROXIMATE (topology). Measured on Norfolk (Rivanna, HEC-RAS 7.0.2 ``RasUnsteady``): an External outfall with two
    incident conduits crashes the solver with SIGSEGV at ``GridJunctionData1D.f90:81`` while it initialises the pipe
    network; bisect variants that give every outfall one conduit solve, and the variants that keep two crash. The
    translation therefore keeps one conduit per outfall (:func:`_split_outfall_confluences`): a junction
    ``<outfall>_confl`` takes every inflowing conduit, and a stub conduit ``<outfall>_stub`` of
    ``OUTFALL_STUB_LENGTH_M`` (1 m) with the largest inflowing section runs from it to the outfall at the outfall's
    invert, with no offsets or losses. Every original conduit is kept (its downstream node becomes the junction), so
    the whole flow still reaches the outfall; the stub's head loss is neglected.
"""

from __future__ import annotations

import csv
import math
import re
from collections import Counter, defaultdict
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import astuple, dataclass, field, replace
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from itertools import pairwise
from pathlib import Path

import h5py
import numpy as np

from hhemt.adapters.base import SupplementaryElementKind, SupplementaryInput
from hhemt.exceptions import ConfigurationError
from hhemt.supplementary_inputs import SupplementaryFinding

# ----------------------------------------------------------------------------------------------------------------
# The supplementary input (table T-ATTR, DR-5)
# ----------------------------------------------------------------------------------------------------------------

#: Name of the supplementary input hecras2dpipe declares; its element kinds are the CSV keys of
#: :func:`translate_pipe_network`'s ``csv_paths``.
SUPPLEMENTARY_INPUT_NAME = "pipe_network"

#: The system field naming the storage nodes whose pond the 2D surface holds.
SURFACE_STORAGE_FIELD = "hecras_pipe_surface_storage_node_area_m2"

JUNCTION_NODE_KIND = SupplementaryElementKind(
    name="junction_node", value_kinds=("base_area",), swmm_section="JUNCTIONS"
)
OUTFALL_NODE_KIND = SupplementaryElementKind(name="outfall_node", value_kinds=("base_area",), swmm_section="OUTFALLS")
TOP_INLET_KIND = SupplementaryElementKind(
    name="top_inlet",
    value_kinds=(
        "node",
        "name",
        "top_inlet_elevation",
        "weir_length",
        "weir_coefficient",
        "orifice_area",
        "orifice_coefficient",
        "surcharge_only",
    ),
    may_be_empty=True,
)
SIDE_INLET_KIND = SupplementaryElementKind(
    name="side_inlet",
    value_kinds=(
        "node",
        "name",
        "side_inlet_elevation",
        "shape",
        "rise",
        "span",
        "weir_coefficient",
        "orifice_coefficient",
        "surcharge_only",
    ),
    may_be_empty=True,
)
CONDUIT_KIND = SupplementaryElementKind(
    name="conduit",
    value_kinds=("system_name", "modeling_approach", "mesh_cell_length", "us_backflow_loss", "ds_backflow_loss"),
    swmm_section="CONDUITS",
)


def _is_normal_depth_outfall(row: tuple[str, ...]) -> bool:
    return len(row) > 2 and row[2].upper() in ("FREE", "NORMAL")


NORMAL_DEPTH_OUTFALL_KIND = SupplementaryElementKind(
    name="normal_depth_outfall",
    value_kinds=("friction_slope",),
    swmm_section="OUTFALLS",
    row_selector=_is_normal_depth_outfall,
)

#: Every element kind of the supplementary input, in T-ATTR's order.
ELEMENT_KINDS: tuple[SupplementaryElementKind, ...] = (
    JUNCTION_NODE_KIND,
    OUTFALL_NODE_KIND,
    TOP_INLET_KIND,
    SIDE_INLET_KIND,
    CONDUIT_KIND,
    NORMAL_DEPTH_OUTFALL_KIND,
)
PIPE_SUPPLEMENTARY_INPUT = SupplementaryInput(name=SUPPLEMENTARY_INPUT_NAME, element_kinds=ELEMENT_KINDS)

#: SWMM sections whose objects hecras2dpipe cannot translate (table T-SECTIONS); each object is refused by name.
UNTRANSLATED_SECTIONS: tuple[str, ...] = (
    "DIVIDERS",
    "PUMPS",
    "WEIRS",
    "OUTLETS",
    "TRANSECTS",
    "STREETS",
    "INLETS",
    "INLET_USAGE",
)

#: HEC-RAS 7.0.2's longest node or link name.
MAX_NAME_LENGTH = 64

#: SWMM ``[XSECTIONS]`` shape to (HEC shape, Geom for rise, Geom for span), table T-SHAPES. Every other shape is
#: refused. The elliptical, arch and semicircular rows are [INFERENCE] until A2 compares their full areas (OI-4).
CONDUIT_SHAPES: dict[str, tuple[str, int, int]] = {
    "CIRCULAR": ("Circular", 1, 1),
    "RECT_CLOSED": ("Box", 1, 2),
    "HORIZ_ELLIPSE": ("Ellipse", 1, 2),
    "VERT_ELLIPSE": ("Ellipse", 1, 2),
    "ARCH": (
        "Arch",
        1,
        2,
    ),  # HEC-RAS 7.0.2 CompleteGeometry accepts "Arch", not "Arc"; rise/span order [INFERENCE] unvalidated
    "SEMICIRCULAR": ("Semi-Circle", 1, 2),
}

MODELING_APPROACHES: frozenset[str] = frozenset({"Hydraulic", "Instantaneous"})
SIDE_INLET_SHAPES: frozenset[str] = frozenset({"Box", "Circular"})

_US_FLOW_UNITS = frozenset({"CFS", "GPM", "MGD"})
_SI_FLOW_UNITS = frozenset({"CMS", "LPS", "MLD"})
_FOOT_M = 0.3048

_SWMM_FIELD = "SWMM_model"
_CURVE_TYPES = frozenset({"STORAGE", "SHAPE", "DIVERSION", "TIDAL", "PUMP1", "PUMP2", "PUMP3", "PUMP4", "RATING"})

#: Multi-barrel conduits are written as parallel conduits; barrel ``k`` above 1 is named ``{name}__barrel_{k}``.
BARREL_SEPARATOR = "__barrel_"

#: The conduit an orifice becomes (module docstring): length, Manning's n, and the opening shapes it may have.
ORIFICE_SURROGATE_LENGTH_M = 1.0
ORIFICE_SURROGATE_MANNINGS_N = 0.01
ORIFICE_SHAPES = frozenset({"Circular", "Box"})
_GRAVITY = 9.80665
#: Ratio of a weir's ``Cd*A*sqrt(g)/D * h**1.5`` to the entrance-controlled free-discharge flow of a Box of span 1 at
#: ``Ke = 0``: ``max_y y*sqrt(2*g*(h - y)) = (2/(3*sqrt(3)))*sqrt(2*g)*h**1.5`` (module docstring, Orifice).
_WEIR_SPAN_FACTOR = 3.0 * math.sqrt(3.0) / (2.0 * math.sqrt(2.0))

_BARREL_NAME = re.compile(rf"^(?P<parent>.+){re.escape(BARREL_SEPARATOR)}(?P<k>[0-9]+)$")


def barrel_name(name: str, barrel: int) -> str:
    """The HEC-RAS conduit name of barrel ``barrel`` (1-based) of the SWMM conduit ``name``."""
    return name if barrel == 1 else f"{name}{BARREL_SEPARATOR}{barrel}"


def swmm_link_name(hec_name: str, known: Iterable[str] = ()) -> str:
    """The SWMM link a HEC-RAS conduit stands for: ``name`` for ``name__barrel_k`` when ``name`` is in ``known``."""
    match = _BARREL_NAME.match(hec_name)
    if match is not None and match.group("parent") in set(known):
        return match.group("parent")
    return hec_name


#: Version attributes the shipped Davis geometry HDF carries on the pipe groups.
_NODES_VERSION = np.bytes_(b"1.0.1")
_CONDUITS_VERSION = np.bytes_(b"1.0.1")
_NETWORK_VERSION = np.bytes_(b"1.0.17")


# ----------------------------------------------------------------------------------------------------------------
# The network
# ----------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class TopInlet:
    """A top inlet attached to ``node``; lengths and areas in SI."""

    node: str
    name: str
    elevation_m: float
    weir_length_m: float
    weir_coefficient: float
    orifice_area_m2: float
    orifice_coefficient: float
    surcharge_only: bool


@dataclass(frozen=True, slots=True)
class SideInlet:
    """A side inlet attached to ``node``; lengths in SI. ``shape`` is ``Box`` or ``Circular``."""

    node: str
    name: str
    elevation_m: float
    shape: str
    rise_m: float
    span_m: float
    weir_coefficient: float
    orifice_coefficient: float
    surcharge_only: bool


@dataclass(frozen=True, slots=True)
class PipeNode:
    """One node of the network, in SI.

    ``swmm_kind`` is the SWMM section the node came from: ``junction``, ``outfall`` or ``storage``. ``conduits_in`` and
    ``conduits_out`` count the conduits whose downstream and upstream end it is.
    """

    name: str
    system_name: str
    swmm_kind: str
    node_type: str
    node_status: str
    conduits_in: int
    conduits_out: int
    invert_m: float
    base_area_m2: float
    x: float
    y: float
    top_inlet: TopInlet | None = None
    side_inlet: SideInlet | None = None


@dataclass(frozen=True, slots=True)
class PipeConduit:
    """One conduit, in SI. The end elevations are the node invert plus the offset (DR-10)."""

    name: str
    system_name: str
    us_node: str
    ds_node: str
    modeling_approach: str
    length_m: float
    max_cell_length_m: float
    shape: str
    rise_m: float
    span_m: float
    mannings_n: float
    us_offset_m: float
    ds_offset_m: float
    us_elevation_m: float
    ds_elevation_m: float
    us_entrance_loss: float
    ds_exit_loss: float
    us_backflow_loss: float
    ds_backflow_loss: float
    flap_gate: bool
    vertices: tuple[tuple[float, float], ...] = ()
    #: The SWMM link the conduit stands for (the conduit's name, or the orifice's), the SWMM section it came from
    #: (``conduit`` or ``orifice``) and the barrel number (1 unless the SWMM conduit has several barrels).
    swmm_link: str = ""
    swmm_kind: str = "conduit"
    barrel: int = 1


@dataclass(frozen=True, slots=True)
class OutfallBoundary:
    """The boundary an outfall carries (ADR-24).

    ``kind`` is ``normal_depth`` (SWMM ``FREE`` or ``NORMAL``, with ``friction_slope``), ``fixed`` (``stage_m``),
    ``tidal`` (``points``: hour of day and stage in meters) or ``timeseries`` (``points``: time and stage in meters, the
    time in hours from the simulation start when ``dates`` is empty and otherwise ``dates[i]`` plus that many hours).
    """

    node: str
    kind: str
    friction_slope: float | None = None
    stage_m: float | None = None
    points: tuple[tuple[float, float], ...] = ()
    dates: tuple[datetime | None, ...] = ()

    def stage_series_m(self, start: datetime, steps: int, interval_s: int) -> list[float]:
        """The stage in meters at ``steps`` times ``interval_s`` apart from ``start``; normal depth has no stage."""
        if self.kind == "normal_depth":
            raise ValueError(f"outfall {self.node!r} is a normal-depth boundary and has no stage series")
        seconds = np.arange(steps, dtype="float64") * interval_s
        if self.kind == "fixed":
            assert self.stage_m is not None
            return [self.stage_m] * steps
        xs = np.array([p[0] for p in self.points], dtype="float64")
        ys = np.array([p[1] for p in self.points], dtype="float64")
        if self.kind == "tidal":
            clock = start.hour + start.minute / 60.0 + start.second / 3600.0
            return np.interp((clock + seconds / 3600.0) % 24.0, xs, ys, period=24.0).tolist()
        if self.dates:
            stamps = np.array(
                [
                    ((d if d is not None else start) - start).total_seconds() + h * 3600.0
                    for d, (h, _) in zip(self.dates, self.points, strict=True)
                ]
            )
        else:
            stamps = xs * 3600.0
        order = np.argsort(stamps, kind="stable")
        return np.interp(seconds, stamps[order], ys[order]).tolist()


@dataclass(frozen=True, slots=True)
class SurfaceStorageNode:
    """A storage node whose pond the 2D surface holds, as SWMM describes the pond."""

    name: str
    #: The invert plus the full depth of the ``[STORAGE]`` row.
    full_level_m: float
    #: SWMM's stored volume at the full depth.
    swmm_volume_m3: float


@dataclass(frozen=True, slots=True)
class PipeNetwork:
    """The translated network: nodes, conduits, outfall boundaries and the runoff-receiving nodes (all SI)."""

    nodes: tuple[PipeNode, ...]
    conduits: tuple[PipeConduit, ...]
    outfalls: tuple[OutfallBoundary, ...] = ()
    runoff_nodes: tuple[str, ...] = ()
    #: The nodes written small because the 2D surface holds their storage.
    surface_storage: tuple[SurfaceStorageNode, ...] = ()

    @property
    def system_names(self) -> tuple[str, ...]:
        """The distinct system names, in order of first appearance among the nodes."""
        return tuple(dict.fromkeys(n.system_name for n in self.nodes))

    def node(self, name: str) -> PipeNode:
        for candidate in self.nodes:
            if candidate.name == name:
                return candidate
        raise KeyError(name)


@dataclass(frozen=True, slots=True)
class PipeTranslation:
    """The result of :func:`translate_pipe_network`: the network, or ``None`` and the findings that refused it."""

    network: PipeNetwork | None
    findings: tuple[SupplementaryFinding, ...] = field(default=())


# ----------------------------------------------------------------------------------------------------------------
# Reading the SWMM file and the CSVs
# ----------------------------------------------------------------------------------------------------------------


def _read_sections(path: Path) -> dict[str, list[tuple[str, ...]]]:
    """Section name (upper case) to its rows, comments and blank lines dropped; a repeated section adds its rows."""
    sections: dict[str, list[tuple[str, ...]]] = defaultdict(list)
    current: str | None = None
    for line in Path(path).read_text(errors="replace").splitlines():
        tokens = line.split(";", 1)[0].split()
        if not tokens:
            continue
        if tokens[0].startswith("["):
            current = tokens[0].strip("[]").upper()
            sections.setdefault(current, [])
            continue
        if current is not None:
            sections[current].append(tuple(tokens))
    return dict(sections)


def _read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with Path(path).open(newline="") as handle:
        reader = csv.reader(handle)
        header = [cell.strip() for cell in next(reader, [])]
        rows = [
            {header[i]: (row[i].strip() if i < len(row) else "") for i in range(len(header))}
            for row in reader
            if any(cell.strip() for cell in row)
        ]
    return header, rows


class _Findings:
    def __init__(self) -> None:
        self.items: list[SupplementaryFinding] = []

    def add(self, field_: str, message: str, fix_hint: str) -> None:
        self.items.append(SupplementaryFinding(field=field_, message=message, fix_hint=fix_hint))


def _decimal(token: str) -> Decimal | None:
    try:
        value = Decimal(token)
    except InvalidOperation:
        return None
    return value if value.is_finite() else None


def _float(token: str) -> float | None:
    value = _decimal(token)
    return None if value is None else float(value)


class _CsvKind:
    """One element kind's rows; every cell is read through :meth:`number` or :meth:`text` so a refusal names its row."""

    def __init__(self, kind: SupplementaryElementKind, path: Path | None, findings: _Findings) -> None:
        self.kind = kind
        self.path = path
        self.findings = findings
        self.field = f"supplementary_inputs.{SUPPLEMENTARY_INPUT_NAME}.{kind.name}"
        self.rows: list[dict[str, str]] = []
        self.keyed = kind.swmm_section is not None
        #: True once the file was read with every column the kind requires, so a missing row is a real omission.
        self.loaded = False
        if path is None:
            if not kind.may_be_empty:
                findings.add(
                    self.field,
                    f"no CSV is supplied for element kind {kind.name!r}",
                    f"Supply a CSV with columns {list(kind.value_kinds)}",
                )
            return
        if not Path(path).is_file():
            findings.add(self.field, f"the supplementary-input file does not exist: {path}", "Point the entry at a CSV")
            return
        header, rows = _read_csv(Path(path))
        if kind.may_be_empty and not rows:
            return
        columns = header[1:] if self.keyed else header
        missing = [v for v in kind.value_kinds if v not in columns]
        for value_kind in missing:
            findings.add(
                self.field,
                f"{path} has no column {value_kind!r}, which element kind {kind.name!r} requires",
                f"Add a {value_kind!r} column",
            )
        if missing:
            return
        self.rows = rows
        self.key = header[0] if self.keyed else ""
        self.loaded = True

    def label(self, index: int, row: dict[str, str]) -> str:
        return repr(row[self.key]) if self.keyed else f"{index + 1}"

    def text(self, index: int, row: dict[str, str], column: str) -> str | None:
        value = row.get(column, "")
        if not value:
            self.findings.add(
                self.field,
                f"{self.path} row {self.label(index, row)} has a blank {column!r} cell",
                f"Fill the {column!r} value of row {self.label(index, row)}",
            )
            return None
        return value

    def number(
        self, index: int, row: dict[str, str], column: str, *, bound: str = "any", scale: float = 1.0
    ) -> float | None:
        """A cell as a finite number times ``scale``; ``bound`` is ``any``, ``nonneg`` or ``positive``."""
        value = self.text(index, row, column)
        if value is None:
            return None
        number = _float(value)
        if number is None or (bound == "positive" and number <= 0) or (bound == "nonneg" and number < 0):
            wanted = {"any": "a finite number", "nonneg": "zero or above", "positive": "above zero"}[bound]
            self.findings.add(
                self.field,
                f"{self.path} row {self.label(index, row)} holds {value!r} in {column!r}, not {wanted}",
                f"Correct the {column!r} value of row {self.label(index, row)}",
            )
            return None
        return number * scale

    def flag(self, index: int, row: dict[str, str], column: str) -> bool | None:
        value = self.text(index, row, column)
        if value is None:
            return None
        if value.lower() not in ("true", "false", "1", "0", "yes", "no"):
            self.findings.add(
                self.field,
                f"{self.path} row {self.label(index, row)} holds {value!r} in {column!r}, not True or False",
                f"Write True or False in the {column!r} column",
            )
            return None
        return value.lower() in ("true", "1", "yes")

    def keyed_values(self) -> dict[str, tuple[int, dict[str, str]]]:
        """Row by element name for a keyed kind; a name appearing twice is refused."""
        found: dict[str, tuple[int, dict[str, str]]] = {}
        for index, row in enumerate(self.rows):
            name = row[self.key]
            if name in found:
                self.findings.add(
                    self.field,
                    f"{self.path} names {name!r} in more than one row",
                    f"Keep one row for {name!r}",
                )
                continue
            found[name] = (index, row)
        return found


# ----------------------------------------------------------------------------------------------------------------
# Storage nodes (DR-6)
# ----------------------------------------------------------------------------------------------------------------


def _curves(sections: Mapping[str, list[tuple[str, ...]]]) -> dict[str, list[tuple[Decimal, Decimal]]]:
    """Name to the (x, y) points of each ``[CURVES]`` curve of the file, in file order."""
    curves: dict[str, list[tuple[Decimal, Decimal]]] = {}
    for row in sections.get("CURVES", []):
        values = list(row[1:])
        if values and values[0].upper() in _CURVE_TYPES:
            values = values[1:]
        points = curves.setdefault(row[0], [])
        for x, y in zip(values[0::2], values[1::2], strict=False):
            dx, dy = _decimal(x), _decimal(y)
            if dx is not None and dy is not None:
                points.append((dx, dy))
    return curves


def storage_base_area(
    row: tuple[str, ...], curves: Mapping[str, Sequence[tuple[Decimal, Decimal]]]
) -> tuple[float | None, str]:
    """The plan area ``A`` of one ``[STORAGE]`` row in the file's area units, or ``None`` and the failed rule.

    The area is the constant area of SWMM's volume function ``V(d) = A*d`` when the row has one. A row whose area grows
    or shrinks with depth is accepted too, with the volume-equivalent constant area ``V(D)/D`` over the full depth
    ``D``, because a HEC-RAS pipe node carries one base area (module docstring). SWMM 5.2's area function per shape:
    FUNCTIONAL ``A0 + A1*d**A2`` (volume ``A0*D + A1*D**(A2+1)/(A2+1)``); TABULAR (a curve of at least two points
    starting at depth 0 with increasing depths and no negative area, linearly interpolated, extrapolated past its last
    point with the last segment's slope); CYLINDRICAL (constant); CONICAL and PYRAMIDAL (accepted when the side slope
    ``Z`` is 0, with the base area, ``pi/4*L*W`` for the elliptical shapes and ``L*W`` for the pyramid [INFERENCE: from
    the 5.2 manual's table of the shapes]); PARABOLOID and a sloped CONICAL or PYRAMIDAL (refused: their area formulas
    are not verified here).
    """
    name = row[0]
    if len(row) < 5:
        return None, f"storage node {name!r} has no shape in its [STORAGE] row"
    depth = _decimal(row[2])
    shape = row[4].upper()
    if depth is None or depth <= 0:
        return None, f"storage node {name!r} has a full depth of {row[2]!r}, not above zero"
    params = [_decimal(token) for token in row[5:8]]

    def accept(area: Decimal | float) -> tuple[float | None, str]:
        return (float(area), "") if area > 0 else (None, f"storage node {name!r} has a constant area of {float(area)}")

    if shape == "FUNCTIONAL":
        if len(params) < 3 or any(p is None for p in params):
            return None, f"storage node {name!r} has a FUNCTIONAL row without its three coefficients"
        a1, a2, a0 = params
        assert a1 is not None and a2 is not None and a0 is not None
        if a1 == 0:
            return accept(a0)
        if a2 == 0:
            return accept(a0 + a1)
        if a2 <= -1:
            return None, f"storage node {name!r} has a FUNCTIONAL exponent A2 of {a2}, at or below -1"
        full = float(depth)
        if a0 < 0 or float(a0) + float(a1) * full ** float(a2) < 0:
            return None, f"storage node {name!r} has a FUNCTIONAL area that is negative within its full depth"
        return accept(float(a0) + float(a1) * full ** float(a2) / (float(a2) + 1.0))
    if shape == "TABULAR":
        points = curves.get(row[5]) if len(row) > 5 else None
        if not points:
            return (
                None,
                f"storage node {name!r} names the storage curve {row[5] if len(row) > 5 else None!r}, "
                "which has no points",
            )
        if len(points) < 2:
            return None, f"storage node {name!r} has a one-point curve, whose SWMM volume is 0"
        if points[0][0] != 0:
            return None, f"storage node {name!r} has a curve that does not start at depth 0"
        considered: list[tuple[Decimal, Decimal]] = []
        reached = False
        for point in points:
            considered.append(point)
            if point[0] >= depth:
                reached = True
                break
        areas = {area for _, area in considered}
        if not reached and points[-1][0] - points[-2][0] <= Decimal("1e-6"):
            return (
                None,
                f"storage node {name!r} has a curve ending below full depth, too short at its end to extrapolate",
            )
        if len(areas) == 1:
            return accept(areas.pop())
        return _tabular_equivalent_area(name, points, depth)
    if shape in ("CYLINDRICAL", "CONICAL", "PYRAMIDAL", "PARABOLOID"):
        if len(params) < 3 or any(p is None for p in params):
            return None, f"storage node {name!r} has a {shape} row without L, W and Z"
        length, width, slope = params
        assert length is not None and width is not None and slope is not None
        if shape == "PARABOLOID":
            return None, f"storage node {name!r} is PARABOLOID, whose area grows with depth"
        if shape in ("CONICAL", "PYRAMIDAL") and slope != 0:
            return None, f"storage node {name!r} is {shape} with side slope Z {slope}, so its area grows with depth"
        if shape == "PYRAMIDAL":
            return accept(length * width)
        return accept(math.pi / 4.0 * float(length) * float(width))
    return None, f"storage node {name!r} has the unknown shape {row[4]!r}"


def _tabular_equivalent_area(
    name: str, points: Sequence[tuple[Decimal, Decimal]], depth: Decimal
) -> tuple[float | None, str]:
    """``V(D)/D`` of a depth-varying TABULAR curve: the area interpolated linearly and integrated to the depth ``D``."""
    xs = [float(x) for x, _ in points]
    ys = [float(y) for _, y in points]
    if any(b <= a for a, b in zip(xs, xs[1:], strict=False)):
        return None, f"storage node {name!r} has a curve whose depths do not increase"
    if any(y < 0 for y in ys):
        return None, f"storage node {name!r} has a curve with a negative area"
    full = float(depth)
    volume = 0.0
    for (x0, y0), (x1, y1) in zip(zip(xs, ys, strict=True), zip(xs[1:], ys[1:], strict=True), strict=False):
        if x0 >= full:
            break
        top = min(x1, full)
        y_top = y0 + (y1 - y0) * (top - x0) / (x1 - x0)
        volume += 0.5 * (y0 + y_top) * (top - x0)
    if xs[-1] < full:
        slope = (ys[-1] - ys[-2]) / (xs[-1] - xs[-2])
        reach = full - xs[-1]
        end_area = ys[-1] + slope * reach
        if end_area < 0:
            return None, f"storage node {name!r} has a curve whose extrapolated area is negative at full depth"
        volume += 0.5 * (ys[-1] + end_area) * reach
    if volume <= 0:
        return None, f"storage node {name!r} stores no volume within its full depth"
    return volume / full, ""


# ----------------------------------------------------------------------------------------------------------------
# Translation
# ----------------------------------------------------------------------------------------------------------------


def translate_pipe_network(
    swmm_model: Path,
    csv_paths: Mapping[str, Path | None],
    min_node_area_m2: Mapping[str, float] | None = None,
    surface_storage_node_area_m2: Mapping[str, float] | None = None,
) -> PipeTranslation:
    """Translate ``swmm_model`` and the supplementary CSVs into a :class:`PipeNetwork`, or return every refusal.

    ``csv_paths`` maps each element kind name of :data:`ELEMENT_KINDS` to its CSV path. A may-be-empty kind
    (``top_inlet``, ``side_inlet``) may be absent or ``None``; every other kind needs a CSV. ``min_node_area_m2``
    maps a SWMM node name to a minimum base area: after :func:`_cap_base_area_ratio`, each named node is raised to
    the larger of its area and the minimum, and a name that is no node of the translated network is a finding.
    ``surface_storage_node_area_m2`` maps a storage node whose pond the 2D surface holds to the base area it is written
    with, as a junction; a name that is no storage node, or a named node with no top inlet row, is a finding.
    """
    findings = _Findings()
    sections = _read_sections(Path(swmm_model))
    kinds = {kind.name: _CsvKind(kind, csv_paths.get(kind.name), findings) for kind in ELEMENT_KINDS}

    options = {row[0].upper(): row[1] for row in sections.get("OPTIONS", []) if len(row) > 1}
    flow_units = options.get("FLOW_UNITS", "CFS").upper()
    offsets_mode = options.get("LINK_OFFSETS", "DEPTH").upper()
    if flow_units in _US_FLOW_UNITS:
        length_factor = _FOOT_M
    elif flow_units in _SI_FLOW_UNITS:
        length_factor = 1.0
    else:
        findings.add(
            _SWMM_FIELD,
            f"[OPTIONS] FLOW_UNITS {flow_units!r} is not a SWMM flow unit",
            "Use CFS, GPM, MGD, CMS, LPS or MLD",
        )
        return PipeTranslation(None, tuple(findings.items))
    if offsets_mode not in ("DEPTH", "ELEVATION"):
        findings.add(
            _SWMM_FIELD,
            f"[OPTIONS] LINK_OFFSETS {offsets_mode!r} is neither DEPTH nor ELEVATION",
            "Use DEPTH or ELEVATION",
        )
        return PipeTranslation(None, tuple(findings.items))
    area_factor = length_factor**2

    for section in UNTRANSLATED_SECTIONS:
        for row in sections.get(section, []):
            findings.add(
                _SWMM_FIELD,
                f"[{section}] object {row[0]!r} cannot be translated to a HEC-RAS pipe network",
                f"Remove {row[0]!r} from [{section}]",
            )

    # Nodes.
    coordinates: dict[str, tuple[float, float]] = {}
    for row in sections.get("COORDINATES", []):
        x, y = (_float(t) for t in row[1:3]) if len(row) >= 3 else (None, None)
        if x is not None and y is not None:
            coordinates[row[0]] = (x, y)

    swmm_nodes: list[tuple[str, str, float, tuple[str, ...]]] = []  # name, kind, invert (file units), row
    seen_nodes: set[str] = set()
    for section, kind in (("JUNCTIONS", "junction"), ("OUTFALLS", "outfall"), ("STORAGE", "storage")):
        for row in sections.get(section, []):
            invert = _float(row[1]) if len(row) > 1 else None
            if invert is None:
                findings.add(
                    _SWMM_FIELD,
                    f"[{section}] node {row[0]!r} has no numeric elevation",
                    f"Give {row[0]!r} an elevation",
                )
                continue
            if row[0] in seen_nodes:
                findings.add(
                    _SWMM_FIELD, f"node {row[0]!r} appears in more than one node row", f"Keep one row for {row[0]!r}"
                )
                continue
            seen_nodes.add(row[0])
            swmm_nodes.append((row[0], kind, invert, row))
    inverts = {name: invert for name, _, invert, _ in swmm_nodes}
    kind_of = {name: kind for name, kind, _, _ in swmm_nodes}
    for name, _, _, _ in swmm_nodes:
        if len(name) > MAX_NAME_LENGTH:
            findings.add(
                _SWMM_FIELD,
                f"node name {name!r} is {len(name)} characters; HEC-RAS 7.0.2 allows {MAX_NAME_LENGTH}",
                f"Rename {name!r}",
            )
        if name not in coordinates:
            findings.add(_SWMM_FIELD, f"node {name!r} has no [COORDINATES] row", f"Add coordinates for {name!r}")

    # Conduits.
    xsections = {row[0]: row for row in sections.get("XSECTIONS", [])}
    losses = {row[0]: row for row in sections.get("LOSSES", [])}
    vertices: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for row in sections.get("VERTICES", []):
        x, y = (_float(t) for t in row[1:3]) if len(row) >= 3 else (None, None)
        if x is not None and y is not None:
            vertices[row[0]].append((x, y))
    conduit_rows = [row for row in sections.get("CONDUITS", []) if len(row) >= 5]
    for row in sections.get("CONDUITS", []):
        if len(row) < 5:
            findings.add(
                _SWMM_FIELD, f"[CONDUITS] row {row[0]!r} has fewer than five fields", f"Complete the row of {row[0]!r}"
            )
    conduit_csv = kinds["conduit"]
    conduit_values = conduit_csv.keyed_values()
    conduits_in: Counter[str] = Counter()
    conduits_out: Counter[str] = Counter()
    for row in conduit_rows:
        barrels = _barrel_count(xsections.get(row[0])) or 1
        conduits_out[row[1]] += barrels
        conduits_in[row[2]] += barrels
    orifice_rows = [row for row in sections.get("ORIFICES", []) if len(row) >= 6]
    for row in orifice_rows:
        conduits_out[row[1]] += 1
        conduits_in[row[2]] += 1

    built_conduits: list[PipeConduit] = []
    conduit_system: dict[str, str] = {}
    for row in conduit_rows:
        name, us, ds = row[0], row[1], row[2]
        if len(name) > MAX_NAME_LENGTH:
            findings.add(
                _SWMM_FIELD,
                f"conduit name {name!r} is {len(name)} characters; HEC-RAS 7.0.2 allows {MAX_NAME_LENGTH}",
                f"Rename {name!r}",
            )
        if BARREL_SEPARATOR in name:
            findings.add(
                _SWMM_FIELD,
                f"conduit name {name!r} contains {BARREL_SEPARATOR!r}, which names the barrels of a conduit",
                f"Rename {name!r}",
            )
        ok = True
        for end, node in (("upstream", us), ("downstream", ds)):
            if node not in inverts:
                findings.add(
                    _SWMM_FIELD,
                    f"conduit {name!r} has the {end} node {node!r}, which is no junction, outfall or storage node",
                    f"Correct the {end} node of {name!r}",
                )
                ok = False
        length, roughness = _float(row[3]), _float(row[4])
        if length is None or length <= 0 or roughness is None or roughness <= 0:
            findings.add(
                _SWMM_FIELD,
                f"conduit {name!r} needs a length and a roughness above zero",
                f"Correct the length and roughness of {name!r}",
            )
            ok = False
        offsets: list[float | None] = []
        for end, token, node in (
            ("upstream", row[5] if len(row) > 5 else "0", us),
            ("downstream", row[6] if len(row) > 6 else "0", ds),
        ):
            offsets.append(_offset_m(name, end, token, node, inverts.get(node), offsets_mode, length_factor, findings))
        us_offset, ds_offset = offsets
        for label, token in (
            ("initial flow", row[7] if len(row) > 7 else "0"),
            ("maximum flow", row[8] if len(row) > 8 else "0"),
        ):
            if _float(token) not in (0.0,):
                findings.add(
                    _SWMM_FIELD,
                    f"conduit {name!r} has a non-zero {label} ({token}), which HEC-RAS conduits cannot take",
                    f"Set the {label} of {name!r} to 0",
                )
        shape = _conduit_shape(name, xsections.get(name), length_factor, findings)
        barrels = _barrel_count(xsections.get(name)) if xsections.get(name) is not None else None
        if xsections.get(name) is not None and barrels is None:
            findings.add(
                _SWMM_FIELD,
                f"conduit {name!r} has the barrel count {xsections[name][6] if len(xsections[name]) > 6 else None!r}, "
                "not a whole number of at least 1",
                f"Set the barrels of {name!r} to a whole number of at least 1",
            )
            ok = False
        elif barrels is not None and barrels > 1 and len(barrel_name(name, barrels)) > MAX_NAME_LENGTH:
            findings.add(
                _SWMM_FIELD,
                f"the barrels of conduit {name!r} would be named {barrel_name(name, barrels)!r}, over "
                f"{MAX_NAME_LENGTH} characters; HEC-RAS 7.0.2 allows {MAX_NAME_LENGTH}",
                f"Rename {name!r}",
            )
            ok = False
        loss = losses.get(name)
        entry = _float(loss[1]) if loss is not None and len(loss) > 1 else 0.0
        exit_ = _float(loss[2]) if loss is not None and len(loss) > 2 else 0.0
        average = _float(loss[3]) if loss is not None and len(loss) > 3 else 0.0
        seepage = _float(loss[5]) if loss is not None and len(loss) > 5 else 0.0
        flap = loss is not None and len(loss) > 4 and loss[4].upper() in ("YES", "TRUE")
        if entry is None or exit_ is None or entry < 0 or exit_ < 0:
            findings.add(
                _SWMM_FIELD,
                f"conduit {name!r} has a [LOSSES] row with a non-numeric or negative coefficient",
                f"Correct the losses of {name!r}",
            )
            ok = False
        if average not in (0.0, None) or seepage not in (0.0, None):
            findings.add(
                _SWMM_FIELD,
                f"conduit {name!r} has an average loss or a seepage rate, which HEC-RAS has no field for",
                f"Set the average loss and seepage of {name!r} to 0",
            )

        supplied = conduit_values.get(name)
        if supplied is None:
            if conduit_csv.loaded:
                findings.add(
                    conduit_csv.field,
                    f"{conduit_csv.path} has no row for CONDUITS element {name!r}",
                    f"Add a row for {name!r}",
                )
            ok = False
            continue
        index, csv_row = supplied
        system_name = conduit_csv.text(index, csv_row, "system_name")
        approach = conduit_csv.text(index, csv_row, "modeling_approach")
        cell = conduit_csv.number(index, csv_row, "mesh_cell_length", bound="positive", scale=length_factor)
        us_back = conduit_csv.number(index, csv_row, "us_backflow_loss", bound="nonneg")
        ds_back = conduit_csv.number(index, csv_row, "ds_backflow_loss", bound="nonneg")
        if approach is not None and approach not in MODELING_APPROACHES:
            findings.add(
                conduit_csv.field,
                f"{conduit_csv.path} row {name!r} has modeling_approach {approach!r}, "
                f"not one of {sorted(MODELING_APPROACHES)}",
                f"Use Hydraulic or Instantaneous for {name!r}",
            )
            approach = None
        if (
            not ok
            or shape is None
            or us_offset is None
            or ds_offset is None
            or None in (system_name, approach, cell, us_back, ds_back)
            or entry is None
            or exit_ is None
        ):
            continue
        assert length is not None and roughness is not None and system_name is not None and approach is not None
        assert cell is not None and us_back is not None and ds_back is not None and barrels is not None
        conduit_system[name] = system_name
        for barrel in range(1, barrels + 1):
            built_conduits.append(
                PipeConduit(
                    name=barrel_name(name, barrel),
                    system_name=system_name,
                    us_node=us,
                    ds_node=ds,
                    modeling_approach=approach,
                    length_m=length * length_factor,
                    max_cell_length_m=cell,
                    shape=shape[0],
                    rise_m=shape[1],
                    span_m=shape[2],
                    mannings_n=roughness,
                    us_offset_m=us_offset,
                    ds_offset_m=ds_offset,
                    us_elevation_m=inverts[us] * length_factor + us_offset,
                    ds_elevation_m=inverts[ds] * length_factor + ds_offset,
                    us_entrance_loss=entry,
                    ds_exit_loss=exit_,
                    us_backflow_loss=us_back,
                    ds_backflow_loss=ds_back,
                    flap_gate=flap,
                    vertices=tuple(vertices.get(name, ())),
                    swmm_link=name,
                    swmm_kind="conduit",
                    barrel=barrel,
                )
            )
    for name in conduit_values:
        if name not in {row[0] for row in conduit_rows}:
            findings.add(
                conduit_csv.field,
                f"{conduit_csv.path} has a row for {name!r}, which names no conduit of [CONDUITS]",
                f"Remove the row for {name!r}",
            )
    built_conduits.extend(
        _orifice_conduits(sections, inverts, xsections, offsets_mode, length_factor, built_conduits, findings)
    )

    # Supplied node values.
    junction_csv, outfall_csv, normal_csv = kinds["junction_node"], kinds["outfall_node"], kinds["normal_depth_outfall"]
    junction_values, outfall_values, normal_values = (
        junction_csv.keyed_values(),
        outfall_csv.keyed_values(),
        normal_csv.keyed_values(),
    )
    for csv_kind, values, section_kind in (
        (junction_csv, junction_values, "junction"),
        (outfall_csv, outfall_values, "outfall"),
    ):
        for name in values:
            if kind_of.get(name) != section_kind:
                findings.add(
                    csv_kind.field,
                    f"{csv_kind.path} has a row for {name!r}, which names no {section_kind} node of the SWMM file",
                    f"Remove the row for {name!r}",
                )
    top_inlets, side_inlets = _inlets(kinds, kind_of, length_factor, area_factor, findings)

    curves = _curves(sections)
    runoff_nodes: list[str] = []
    for row in sections.get("SUBCATCHMENTS", []):
        outlet = row[2] if len(row) > 2 else None
        if outlet in kind_of and outlet not in runoff_nodes:
            runoff_nodes.append(outlet)

    nodes: list[PipeNode] = []
    outfalls: list[OutfallBoundary] = []
    node_systems = _node_systems(built_conduits)
    systems = set(node_systems.values())
    sole_system = next(iter(systems)) if len(systems) == 1 else None
    if not conduit_rows:
        findings.add(
            _SWMM_FIELD, "the SWMM file has no [CONDUITS] row, so there is no pipe network", "Add the conduits"
        )
    surface_areas = surface_storage_node_area_m2 or {}
    for name in surface_areas:
        if kind_of.get(name) != "storage":
            findings.add(
                SURFACE_STORAGE_FIELD,
                f"{SURFACE_STORAGE_FIELD} names {name!r}, which is no [STORAGE] node of the SWMM file",
                f"Correct or remove {name!r}",
            )
        elif name not in top_inlets:
            findings.add(
                SURFACE_STORAGE_FIELD,
                f"{SURFACE_STORAGE_FIELD} names {name!r}, which has no top inlet row, so its pond cannot reach the "
                "pipes",
                f"Add a top_inlet row for {name!r}",
            )
    surface_storage: list[SurfaceStorageNode] = []
    for name, kind, invert, row in swmm_nodes:
        if name not in coordinates:
            continue
        base_area: float | None
        if kind == "storage":
            area, reason = storage_base_area(row, curves)
            if area is None:
                findings.add(_SWMM_FIELD, reason, f"Give {name!r} a constant plan area or replace it with a junction")
                continue
            base_area = area * area_factor
            if name in surface_areas:
                depth = float(row[2]) * length_factor
                surface_storage.append(SurfaceStorageNode(name, invert * length_factor + depth, base_area * depth))
                base_area = surface_areas[name]
        elif kind == "junction":
            supplied = junction_values.get(name)
            if supplied is None:
                if junction_csv.loaded:
                    findings.add(
                        junction_csv.field,
                        f"{junction_csv.path} has no row for JUNCTIONS element {name!r}",
                        f"Add a row for {name!r}",
                    )
                continue
            base_area = junction_csv.number(supplied[0], supplied[1], "base_area", bound="nonneg", scale=area_factor)
        else:
            supplied = outfall_values.get(name)
            if supplied is None:
                if outfall_csv.loaded:
                    findings.add(
                        outfall_csv.field,
                        f"{outfall_csv.path} has no row for OUTFALLS element {name!r}",
                        f"Add a row for {name!r}",
                    )
                continue
            base_area = outfall_csv.number(supplied[0], supplied[1], "base_area", bound="nonneg", scale=area_factor)
            boundary = _outfall_boundary(row, sections, normal_csv, normal_values, length_factor, findings)
            if boundary is not None:
                outfalls.append(boundary)
        if base_area is None:
            continue
        n_in, n_out = conduits_in[name], conduits_out[name]
        top, side = top_inlets.get(name), side_inlets.get(name)
        if kind == "outfall":
            node_type = "External"
        elif kind == "storage" or n_in > 0:
            node_type = "Junction"
        else:
            node_type = "Start"
        if kind == "outfall" and name in runoff_nodes:
            findings.add(
                _SWMM_FIELD,
                f"runoff-receiving node {name!r} is an outfall, which takes no flow hydrograph",
                f"Route the subcatchment to a junction instead of {name!r}",
            )
        system = node_systems.get(name, sole_system)
        if system is None:
            if len(systems) > 1:
                findings.add(
                    _SWMM_FIELD,
                    f"node {name!r} joins no conduit and the model has several pipe systems, so its system is unknown",
                    f"Connect {name!r} to a conduit or remove it",
                )
            continue
        x, y = coordinates[name]
        nodes.append(
            PipeNode(
                name=name,
                system_name=system,
                swmm_kind="junction" if name in surface_areas else kind,
                node_type=node_type,
                node_status=_node_status(node_type, top is not None, side is not None),
                conduits_in=n_in,
                conduits_out=n_out,
                invert_m=invert * length_factor,
                base_area_m2=base_area,
                x=x,
                y=y,
                top_inlet=top,
                side_inlet=side,
            )
        )

    for name, systems in _conflicting_systems(built_conduits).items():
        findings.add(
            conduit_csv.field,
            f"node {name!r} joins conduits of the systems {sorted(systems)}",
            f"Give the conduits at {name!r} one system_name",
        )
    if findings.items:
        return PipeTranslation(None, tuple(findings.items))
    network = _cap_base_area_ratio(
        PipeNetwork(
            nodes=tuple(nodes),
            conduits=tuple(built_conduits),
            outfalls=tuple(outfalls),
            runoff_nodes=tuple(runoff_nodes),
            surface_storage=tuple(surface_storage),
        )
    )
    network = _apply_min_node_areas(network, min_node_area_m2 or {}, findings)
    if findings.items:
        return PipeTranslation(None, tuple(findings.items))
    return PipeTranslation(_split_outfall_confluences(network))


def _apply_min_node_areas(network: PipeNetwork, minimums: Mapping[str, float], findings: _Findings) -> PipeNetwork:
    """Raise each node ``minimums`` names to the larger of its base area and the minimum; a name that is no node of
    ``network`` is a finding, so a misspelled node is refused and never silently ignored."""
    known = {n.name for n in network.nodes}
    for name in minimums:
        if name not in known:
            findings.add(
                "hecras_pipe_node_min_area_m2",
                f"hecras_pipe_node_min_area_m2 names {name!r}, which is not a node of the translated pipe network",
                f"Correct or remove {name!r}",
            )
    if any(n.name in minimums and n.base_area_m2 < minimums[n.name] for n in network.nodes):
        return replace(
            network,
            nodes=tuple(
                replace(n, base_area_m2=minimums[n.name])
                if n.name in minimums and n.base_area_m2 < minimums[n.name]
                else n
                for n in network.nodes
            ),
        )
    return network


#: Base-area ratio across one conduit above which the larger end is lowered, and the ratio it is lowered to.
#: Measured on Rivanna (HEC-RAS 7.0.2 ``RasUnsteady``, Norfolk): the storage node S1 (10143.68 m^2) joined by a
#: 5.579 m conduit to the junction F143594 (3.344509 m^2, ratio 3033) makes the Diffusion Wave pipe solver report
#: "Pipe Flow Solution went unstable in system: Norfolk". With S1 lowered to 300 m^2 (ratio 90) every tested event
#: ran past its old stop without instability (water level 2.6 h -> 11.8 h; rain 6.7 h -> 7.5 h; rain 2.6 h -> 7.7 h),
#: while raising the small end instead (a ratio cap of 100 or 1000) still stopped at 3.8 h and 2.4 h, so the pond area
#: is what to lower. Pairs under ``PIPE_BASE_AREA_RATIO_LIMIT`` (every other Norfolk pair, at most 311) are left as
#: translated.
PIPE_BASE_AREA_RATIO_LIMIT = 1000.0
PIPE_BASE_AREA_RATIO_TARGET = 90.0


def _cap_base_area_ratio(network: PipeNetwork) -> PipeNetwork:
    """Lower the larger end of every conduit whose end nodes' base areas differ by more than the limit.

    The larger node falls to ``smaller * PIPE_BASE_AREA_RATIO_TARGET``; a conduit at an outfall is skipped (an External
    node's area is not a storage and the pair is not a junction pair). For Norfolk S1 falls from 10143.68 to
    301.0 m^2 (ratio 90 exactly; the three Rivanna measurements used 300 m^2, ratio 89.7, and 301.0 differs from that
    by 0.3 %). Its 1.524 m of full depth then holds about 460 m^3 instead of about 15 460 m^3, so the pond is made
    much smaller: the volume it no longer buffers shows as a higher, earlier peak depth at S1 and its neighbours,
    which matters for the water balance and for peak depths. Areas only fall, so the pass repeats until no conduit is
    over the limit and then ends.
    """
    areas = {n.name: n.base_area_m2 for n in network.nodes}
    kinds = {n.name: n.swmm_kind for n in network.nodes}
    changed = True
    while changed:
        changed = False
        for conduit in network.conduits:
            if conduit.us_node not in areas or conduit.ds_node not in areas:
                continue
            us, ds = conduit.us_node, conduit.ds_node
            if "outfall" in (kinds[us], kinds[ds]):
                continue
            small, large = (us, ds) if areas[us] <= areas[ds] else (ds, us)
            if areas[large] > areas[small] * PIPE_BASE_AREA_RATIO_LIMIT:
                areas[large] = areas[small] * PIPE_BASE_AREA_RATIO_TARGET
                changed = True
    if all(areas[n.name] == n.base_area_m2 for n in network.nodes):
        return network
    return replace(
        network,
        nodes=tuple(
            replace(n, base_area_m2=areas[n.name]) if areas[n.name] != n.base_area_m2 else n for n in network.nodes
        ),
    )


#: Length of the stub conduit that joins the junction replacing a many-conduit outfall confluence to the outfall.
OUTFALL_STUB_LENGTH_M = 1.0

#: Base area of an outfall's confluence junction: a 4 ft manhole, pi * (2 ft)^2 = 1.167 m^2. Measured on Rivanna
#: (HEC-RAS 7.0.2): 1.167 solves; 2.0, the stub's cross-section (2.0-2.2), 2.7 and 3.344509 all stop at SIMTIME 0.0003
#: with "Pipe Flow Solution went unstable". The value is empirical, not derived.
OUTFALL_CONFLUENCE_BASE_AREA_M2 = 1.167


def _split_outfall_confluences(network: PipeNetwork) -> PipeNetwork:
    """Give every outfall that receives more than one conduit a single stub conduit.

    Measured on Norfolk (Rivanna, HEC-RAS 7.0.2 ``RasUnsteady``): a pipe network whose External outfall has two
    inflowing conduits segfaults while the solver initialises the pipe network (``GridJunctionData1D.f90:81``), and the
    same network with one conduit into each outfall solves. HEC-RAS's own example has one conduit into its outfall. The
    outfall therefore keeps one conduit: a junction ``<outfall>_confl`` takes the inflowing conduits, and a short stub
    conduit of the largest inflowing conduit's section runs from it to the outfall at the outfall's invert, so the whole
    flow still reaches the outfall. The junction's base area is :data:`OUTFALL_CONFLUENCE_BASE_AREA_M2` whatever the
    other nodes' areas are: a larger area (the network minimum was 3.344509 m^2) makes the solver report an unstable
    pipe flow solution at the first time step.
    """
    by_name = {n.name: n for n in network.nodes}
    nodes, conduits = list(network.nodes), list(network.conduits)
    for outfall in [n for n in network.nodes if n.swmm_kind == "outfall"]:
        incoming = [c for c in conduits if c.ds_node == outfall.name]
        if len(incoming) < 2:
            continue
        first = incoming[0]
        px, py = (
            first.vertices[-2] if len(first.vertices) >= 2 else (by_name[first.us_node].x, by_name[first.us_node].y)
        )
        norm = math.hypot(px - outfall.x, py - outfall.y) or 1.0
        jx = outfall.x + OUTFALL_STUB_LENGTH_M * (px - outfall.x) / norm
        jy = outfall.y + OUTFALL_STUB_LENGTH_M * (py - outfall.y) / norm
        junction_name = f"{outfall.name}_confl"
        for conduit in incoming:
            vertices = (*conduit.vertices[:-1], (jx, jy)) if conduit.vertices else ()
            conduits[conduits.index(conduit)] = replace(conduit, ds_node=junction_name, vertices=vertices)
        largest = max(incoming, key=lambda c: c.rise_m * c.span_m)
        conduits.append(
            replace(
                largest,
                name=f"{outfall.name}_stub",
                us_node=junction_name,
                ds_node=outfall.name,
                length_m=OUTFALL_STUB_LENGTH_M,
                us_offset_m=0.0,
                ds_offset_m=0.0,
                us_elevation_m=outfall.invert_m,
                ds_elevation_m=outfall.invert_m,
                us_entrance_loss=0.0,
                ds_exit_loss=0.0,
                us_backflow_loss=0.0,
                ds_backflow_loss=0.0,
                flap_gate=False,
                swmm_link="",
                swmm_kind="conduit",
                barrel=1,
                vertices=((jx, jy), (outfall.x, outfall.y)),
            )
        )
        nodes[nodes.index(outfall)] = replace(outfall, conduits_in=1)
        nodes.append(
            replace(
                outfall,
                name=junction_name,
                swmm_kind="junction",
                node_type="Junction",
                node_status=_node_status("Junction", False, False),
                conduits_in=len(incoming),
                conduits_out=1,
                base_area_m2=OUTFALL_CONFLUENCE_BASE_AREA_M2,
                x=jx,
                y=jy,
            )
        )
    return replace(network, nodes=tuple(nodes), conduits=tuple(conduits))


def _polyline(conduit: PipeConduit, nodes: Mapping[str, PipeNode]) -> list[tuple[float, float]]:
    """The path the writer draws for ``conduit``: its upstream node, its vertices, its downstream node."""
    us, ds = nodes[conduit.us_node], nodes[conduit.ds_node]
    return [(us.x, us.y), *conduit.vertices, (ds.x, ds.y)]


def relocated_conduit_lengths(network: PipeNetwork, relocated: Collection[str]) -> PipeNetwork:
    """Give every SWMM conduit joined to a node of ``relocated`` the length of its polyline in ``network``.

    ``network`` already holds the relocated node coordinates. HEC-RAS computes a pipe from its declared Conduit Length,
    not from the drawn path, so a moved node would otherwise leave the two inconsistent (measured on Norfolk: a conduit
    drawn at 9.022 m and declared at its SWMM length of 1.395 m makes the pipe solver go unstable). Orifice surrogates
    and outfall stubs keep their set lengths. A conduit whose polyline has length 0 is refused.
    """
    nodes = {n.name: n for n in network.nodes}
    conduits = []
    for conduit in network.conduits:
        is_swmm_conduit = conduit.swmm_kind == "conduit" and conduit.swmm_link
        if is_swmm_conduit and (conduit.us_node in relocated or conduit.ds_node in relocated):
            length = sum(math.dist(a, b) for a, b in pairwise(_polyline(conduit, nodes)))
            if length == 0.0:
                raise ConfigurationError(
                    field="hecras_pipe_node_location_override_m",
                    message=(
                        f"conduit {conduit.name!r} has a path of length 0 between its nodes {conduit.us_node!r} and "
                        f"{conduit.ds_node!r} once the location override is applied"
                    ),
                    fix_hint=f"Move {conduit.us_node!r} or {conduit.ds_node!r} apart",
                )
            conduit = replace(conduit, length_m=length)
        conduits.append(conduit)
    return replace(network, conduits=tuple(conduits))


def _node_systems(conduits: Iterable[PipeConduit]) -> dict[str, str]:
    systems: dict[str, str] = {}
    for conduit in conduits:
        systems.setdefault(conduit.us_node, conduit.system_name)
        systems.setdefault(conduit.ds_node, conduit.system_name)
    return systems


def _conflicting_systems(conduits: Iterable[PipeConduit]) -> dict[str, set[str]]:
    seen: dict[str, set[str]] = defaultdict(set)
    for conduit in conduits:
        seen[conduit.us_node].add(conduit.system_name)
        seen[conduit.ds_node].add(conduit.system_name)
    return {name: systems for name, systems in seen.items() if len(systems) > 1}


def _node_status(node_type: str, top: bool, side: bool) -> str:
    base = {"Start": "US Junction", "Junction": "Junction", "External": "External"}[node_type]
    if top and side:
        return f"{base} -with top and side inlet "
    if top:
        return f"{base} -with top inlet "
    if side:
        return f"{base} -with side inlet "
    return base


def _offset_m(
    conduit: str,
    end: str,
    token: str,
    node: str,
    invert: float | None,
    mode: str,
    length_factor: float,
    findings: _Findings,
    label: str = "conduit",
) -> float | None:
    """A conduit end's height above its node's invert in meters (DR-10); ``None`` after a refusal."""
    if token == "*":
        return 0.0
    value = _float(token)
    if value is None:
        findings.add(
            _SWMM_FIELD,
            f"{label} {conduit!r} has the {end} offset {token!r}, which is not a number",
            f"Correct the {end} offset of {conduit!r}",
        )
        return None
    height = value if mode == "DEPTH" else (value - invert if invert is not None else None)
    if height is None:
        return None
    if height < 0:
        findings.add(
            _SWMM_FIELD,
            f"{label} {conduit!r} has its {end} end {-height:g} below the invert of node {node!r}",
            f"Raise the {end} offset of {conduit!r} to at least the invert of {node!r}",
        )
        return None
    return height * length_factor


def _barrel_count(row: tuple[str, ...] | None) -> int | None:
    """The barrel count of an ``[XSECTIONS]`` row (1 when the row names none), or ``None`` when it is not a whole number
    of at least 1."""
    if row is None or len(row) <= 6:
        return 1
    barrels = _float(row[6])
    if barrels is None or barrels < 1 or barrels != int(barrels):
        return None
    return int(barrels)


def _conduit_shape(
    name: str, row: tuple[str, ...] | None, length_factor: float, findings: _Findings, label: str = "conduit"
) -> tuple[str, float, float] | None:
    if row is None or len(row) < 3:
        findings.add(_SWMM_FIELD, f"{label} {name!r} has no [XSECTIONS] row", f"Add a cross section for {name!r}")
        return None
    swmm_shape = row[1].upper()
    mapped = CONDUIT_SHAPES.get(swmm_shape)
    if mapped is None:
        findings.add(
            _SWMM_FIELD,
            f"{label} {name!r} has the shape {row[1]!r}, which has no equivalent among HEC-RAS's conduit shapes",
            f"Use one of {sorted(CONDUIT_SHAPES)} for {name!r}",
        )
        return None
    hec_shape, rise_geom, span_geom = mapped
    geoms = [_float(token) for token in row[2:6]]
    rise = geoms[rise_geom - 1] if rise_geom <= len(geoms) else None
    span = geoms[span_geom - 1] if span_geom <= len(geoms) else None
    if rise is None or span is None or rise <= 0 or span <= 0:
        findings.add(
            _SWMM_FIELD,
            f"{label} {name!r} needs a rise and a span above zero in its [XSECTIONS] row",
            f"Correct the cross section of {name!r}",
        )
        return None
    return hec_shape, rise * length_factor, span * length_factor


def _controlled_orifices(sections: Mapping[str, list[tuple[str, ...]]]) -> set[str]:
    """The orifices a ``[CONTROLS]`` rule sets (``... ORIFICE name SETTING = ...``)."""
    named: set[str] = set()
    for row in sections.get("CONTROLS", []):
        for index, token in enumerate(row[:-1]):
            if token.upper() == "ORIFICE":
                named.add(row[index + 1])
    return named


def orifice_surrogate(area: float, opening: float, discharge: float) -> tuple[float, float, float]:
    """The Box surrogate ``(span, rise, entrance_loss)`` of an orifice of opening area ``area`` and height ``opening``.

    ``rise * span == area``, and the entrance loss is ``min(1, max(0, 1/Cd**2 - 1 - F))`` with ``F`` the friction term
    of the Box itself, so the full-bore head loss is that of SWMM's orifice equation wherever the bound does not bind.
    The span is the one for which the
    entrance-controlled free-discharge flow of a Box (module docstring) equals SWMM's weir-regime flow:
    ``span = (3*sqrt(3)/(2*sqrt(2))) * Cd * (area/opening) * sqrt(1 + Ke)``. ``F`` depends on the span and the span on
    the entrance loss, so the pair is solved by fixed-point iteration (the friction term is small, so it contracts
    fast).

    HEC-RAS bounds a loss coefficient to (0, 1], so the entrance loss is capped at 1. Where the cap binds
    (``1/Cd**2 - 1 - F > 1``, e.g. Cd = 0.65 of Norfolk's orifice 756) the surrogate's full-bore head loss is smaller
    than SWMM's and its full-bore capacity larger: for orifice 756, about 8 percent above SWMM's. The Arch rise/span
    convention of ``CONDUIT_SHAPES`` is [INFERENCE], not validated against HEC-RAS.
    """
    friction = 0.0
    for _ in range(200):
        entrance = min(1.0, max(0.0, 1.0 / discharge**2 - 1.0 - friction))
        span = _WEIR_SPAN_FACTOR * discharge * (area / opening) * math.sqrt(1.0 + entrance)
        rise = area / span
        updated = (
            2.0
            * _GRAVITY
            * ORIFICE_SURROGATE_MANNINGS_N**2
            * ORIFICE_SURROGATE_LENGTH_M
            / (area / (2.0 * (span + rise))) ** (4.0 / 3.0)
        )
        converged = abs(updated - friction) < 1e-14
        friction = updated
        if converged:
            break
    entrance = min(1.0, max(0.0, 1.0 / discharge**2 - 1.0 - friction))
    span = _WEIR_SPAN_FACTOR * discharge * (area / opening) * math.sqrt(1.0 + entrance)
    return span, area / span, entrance


def _orifice_conduits(
    sections: Mapping[str, list[tuple[str, ...]]],
    inverts: Mapping[str, float],
    xsections: Mapping[str, tuple[str, ...]],
    offsets_mode: str,
    length_factor: float,
    built_conduits: Sequence[PipeConduit],
    findings: _Findings,
) -> list[PipeConduit]:
    """One short equivalent conduit per ``[ORIFICES]`` row (module docstring), or a finding naming the orifice."""
    controlled = _controlled_orifices(sections)
    label = "[ORIFICES] object"
    pending: list[PipeConduit] = []
    for row in sections.get("ORIFICES", []):
        name = row[0]
        if len(row) < 6:
            findings.add(
                _SWMM_FIELD, f"{label} {name!r} has fewer than six fields", f"Complete the [ORIFICES] row of {name!r}"
            )
            continue
        us, ds = row[1], row[2]
        ok = True
        if len(name) > MAX_NAME_LENGTH or BARREL_SEPARATOR in name:
            findings.add(
                _SWMM_FIELD,
                f"{label} {name!r} is over {MAX_NAME_LENGTH} characters or contains {BARREL_SEPARATOR!r}",
                f"Rename {name!r}",
            )
            ok = False
        for end, node in (("upstream", us), ("downstream", ds)):
            if node not in inverts:
                findings.add(
                    _SWMM_FIELD,
                    f"{label} {name!r} has the {end} node {node!r}, which is no junction, outfall or storage node",
                    f"Correct the {end} node of {name!r}",
                )
                ok = False
        if row[3].upper() not in ("SIDE", "BOTTOM"):
            findings.add(
                _SWMM_FIELD,
                f"{label} {name!r} has the type {row[3]!r}, neither SIDE nor BOTTOM",
                f"Use SIDE or BOTTOM for {name!r}",
            )
            ok = False
        discharge = _float(row[5])
        if discharge is None or not 0 < discharge <= 1:
            findings.add(
                _SWMM_FIELD,
                f"{label} {name!r} has the discharge coefficient {row[5]!r}, not in (0, 1]",
                f"Correct the discharge coefficient of {name!r}",
            )
            ok = False
        if name in controlled:
            findings.add(
                _SWMM_FIELD,
                f"{label} {name!r} is set by a [CONTROLS] rule, which HEC-RAS cannot apply to a pipe",
                f"Remove the [CONTROLS] rule that sets {name!r}",
            )
            ok = False
        shape = _conduit_shape(name, xsections.get(name), length_factor, findings, label)
        if shape is not None and shape[0] not in ORIFICE_SHAPES:
            findings.add(
                _SWMM_FIELD,
                f"{label} {name!r} has the shape {xsections[name][1]!r}; an orifice opening is CIRCULAR or RECT_CLOSED",
                f"Use CIRCULAR or RECT_CLOSED for {name!r}",
            )
            shape = None
        offset = _offset_m(name, "upstream", row[4], us, inverts.get(us), offsets_mode, length_factor, findings, label)
        if not ok or shape is None or offset is None or discharge is None:
            continue
        crest = inverts[us] * length_factor + offset
        ds_offset = crest - inverts[ds] * length_factor
        if ds_offset < 0:
            findings.add(
                _SWMM_FIELD,
                f"{label} {name!r} has its crest {-ds_offset:g} m below the invert of the downstream node {ds!r}",
                f"Raise the offset of {name!r} to at least the invert of {ds!r}",
            )
            continue
        if shape[0] == "Circular":
            area, opening = math.pi / 4.0 * shape[1] ** 2, shape[1]
        else:
            area, opening = shape[1] * shape[2], shape[1]
        surrogate_span, surrogate_rise, entrance = orifice_surrogate(area, opening, discharge)
        flap = len(row) > 6 and row[6].upper() in ("YES", "TRUE")
        # The system is unknown until the end nodes' systems are read below.
        pending.append(
            PipeConduit(
                name=name,
                system_name="",
                us_node=us,
                ds_node=ds,
                modeling_approach="Hydraulic",
                length_m=ORIFICE_SURROGATE_LENGTH_M,
                max_cell_length_m=ORIFICE_SURROGATE_LENGTH_M,
                shape="Box",
                rise_m=surrogate_rise,
                span_m=surrogate_span,
                mannings_n=ORIFICE_SURROGATE_MANNINGS_N,
                us_offset_m=offset,
                ds_offset_m=ds_offset,
                us_elevation_m=crest,
                ds_elevation_m=crest,
                us_entrance_loss=entrance,
                ds_exit_loss=1.0,
                us_backflow_loss=1.0,
                ds_backflow_loss=entrance,
                flap_gate=flap,
                swmm_link=name,
                swmm_kind="orifice",
            )
        )

    # An orifice has no CSV row: its system is the one its end nodes already belong to.
    systems = _node_systems(built_conduits)
    built: list[PipeConduit] = []
    progress = True
    while pending and progress:
        progress = False
        for item in list(pending):
            name, us, ds = item.name, item.us_node, item.ds_node
            ends = {systems[node] for node in (us, ds) if node in systems}
            if len(ends) > 1:
                findings.add(
                    _SWMM_FIELD,
                    f"{label} {name!r} joins nodes of the systems {sorted(ends)}",
                    f"Give the conduits at {name!r}'s nodes one system_name",
                )
                pending.remove(item)
                progress = True
            elif ends:
                (system,) = ends
                systems.setdefault(us, system)
                systems.setdefault(ds, system)
                built.append(replace(item, system_name=system))
                pending.remove(item)
                progress = True
    for item in pending:
        name = item.name
        findings.add(
            _SWMM_FIELD,
            f"{label} {name!r} joins no node of a pipe system, so its system is unknown",
            f"Connect {name!r} to a conduit",
        )
    return built


def _inlets(
    kinds: Mapping[str, _CsvKind],
    kind_of: Mapping[str, str],
    length_factor: float,
    area_factor: float,
    findings: _Findings,
) -> tuple[dict[str, TopInlet], dict[str, SideInlet]]:
    """The top and side inlet of each node (DR-5): a row's node is a SWMM junction or storage node, once per kind."""
    top: dict[str, TopInlet] = {}
    side: dict[str, SideInlet] = {}
    for csv_kind, store in ((kinds["top_inlet"], top), (kinds["side_inlet"], side)):
        for index, row in enumerate(csv_kind.rows):
            node = csv_kind.text(index, row, "node")
            if node is None:
                continue
            if kind_of.get(node) not in ("junction", "storage"):
                findings.add(
                    csv_kind.field,
                    f"{csv_kind.path} row {index + 1} names {node!r}, which is not a SWMM junction or storage node",
                    f"Attach the inlet to a junction or storage node, not {node!r}",
                )
                continue
            if node in store:
                findings.add(
                    csv_kind.field,
                    f"{csv_kind.path} names node {node!r} in more than one row",
                    f"Keep one {csv_kind.kind.name} row for {node!r}",
                )
                continue
            name = csv_kind.text(index, row, "name")
            surcharge = csv_kind.flag(index, row, "surcharge_only")
            weir_c = csv_kind.number(index, row, "weir_coefficient", bound="positive")
            orifice_c = csv_kind.number(index, row, "orifice_coefficient", bound="positive")
            if csv_kind.kind is TOP_INLET_KIND:
                elevation = csv_kind.number(index, row, "top_inlet_elevation", scale=length_factor)
                weir_length = csv_kind.number(index, row, "weir_length", bound="positive", scale=length_factor)
                orifice_area = csv_kind.number(index, row, "orifice_area", bound="positive", scale=area_factor)
                if None in (name, surcharge, weir_c, orifice_c, elevation, weir_length, orifice_area):
                    continue
                assert name is not None and surcharge is not None and weir_c is not None and orifice_c is not None
                assert elevation is not None and weir_length is not None and orifice_area is not None
                top[node] = TopInlet(node, name, elevation, weir_length, weir_c, orifice_area, orifice_c, surcharge)
            else:
                elevation = csv_kind.number(index, row, "side_inlet_elevation", scale=length_factor)
                shape = csv_kind.text(index, row, "shape")
                rise = csv_kind.number(index, row, "rise", bound="positive", scale=length_factor)
                span = csv_kind.number(index, row, "span", bound="positive", scale=length_factor)
                if shape is not None and shape not in SIDE_INLET_SHAPES:
                    findings.add(
                        csv_kind.field,
                        f"{csv_kind.path} row {index + 1} has shape {shape!r}, not Box or Circular",
                        f"Use Box or Circular for the inlet at {node!r}",
                    )
                    shape = None
                if None in (name, surcharge, weir_c, orifice_c, elevation, shape, rise, span):
                    continue
                assert name is not None and surcharge is not None and weir_c is not None and orifice_c is not None
                assert elevation is not None and shape is not None and rise is not None and span is not None
                side[node] = SideInlet(node, name, elevation, shape, rise, span, weir_c, orifice_c, surcharge)
    for csv_kind, inlets in ((kinds["top_inlet"], top), (kinds["side_inlet"], side)):
        first: dict[str, object] = {}
        for node, inlet in inlets.items():
            values = astuple(inlet)[3:]  # past node, name and the per-node elevation
            if first.setdefault(inlet.name, values) != values:
                findings.add(
                    csv_kind.field,
                    f"{csv_kind.path} gives the inlet name {inlet.name!r} two different sets of values (at {node!r})",
                    "Give one inlet name one set of values, or rename one of the inlets",
                )
    return top, side


def _outfall_boundary(
    row: tuple[str, ...],
    sections: Mapping[str, list[tuple[str, ...]]],
    normal_csv: _CsvKind,
    normal_values: Mapping[str, tuple[int, dict[str, str]]],
    length_factor: float,
    findings: _Findings,
) -> OutfallBoundary | None:
    name = row[0]
    kind = row[2].upper() if len(row) > 2 else ""
    data = row[3] if len(row) > 3 else ""
    if kind in ("FREE", "NORMAL"):
        supplied = normal_values.get(name)
        if supplied is None:
            if normal_csv.loaded:
                findings.add(
                    normal_csv.field,
                    f"{normal_csv.path} has no row for OUTFALLS element {name!r}",
                    f"Add the friction slope of {name!r}",
                )
            return None
        slope = normal_csv.number(supplied[0], supplied[1], "friction_slope", bound="positive")
        return None if slope is None else OutfallBoundary(name, "normal_depth", friction_slope=slope)
    if kind == "FIXED":
        stage = _float(data)
        if stage is None:
            findings.add(
                _SWMM_FIELD, f"FIXED outfall {name!r} has the stage {data!r}, not a number", f"Give {name!r} a stage"
            )
            return None
        return OutfallBoundary(name, "fixed", stage_m=stage * length_factor)
    if kind == "TIDAL":
        points = _curves(sections).get(data)
        if not points:
            findings.add(
                _SWMM_FIELD,
                f"TIDAL outfall {name!r} names the curve {data!r}, which has no points",
                f"Add the tidal curve {data!r}",
            )
            return None
        return OutfallBoundary(name, "tidal", points=tuple((float(x), float(y) * length_factor) for x, y in points))
    if kind == "TIMESERIES":
        parsed = _time_series(data, sections)
        if parsed is None:
            findings.add(
                _SWMM_FIELD,
                f"TIMESERIES outfall {name!r} names the series {data!r}, which is missing, empty, or read from a file",
                f"Give {name!r} an in-file series",
            )
            return None
        points, dates = parsed
        return OutfallBoundary(name, "timeseries", points=tuple((h, v * length_factor) for h, v in points), dates=dates)
    findings.add(
        _SWMM_FIELD,
        f"outfall {name!r} has the type {row[2] if len(row) > 2 else None!r}, which has no HEC-RAS boundary",
        f"Use FREE, NORMAL, FIXED, TIDAL or TIMESERIES for {name!r}",
    )
    return None


def _clock_hours(token: str) -> float | None:
    if ":" in token:
        parts = token.split(":")
        try:
            numbers = [float(p) for p in parts]
        except ValueError:
            return None
        return (
            numbers[0]
            + (numbers[1] / 60.0 if len(numbers) > 1 else 0.0)
            + (numbers[2] / 3600.0 if len(numbers) > 2 else 0.0)
        )
    return _float(token)


def _time_series(
    name: str, sections: Mapping[str, list[tuple[str, ...]]]
) -> tuple[list[tuple[float, float]], tuple[datetime | None, ...]] | None:
    """A ``[TIMESERIES]`` series as (hours, value) points and one date per point (``None`` when the series has none)."""
    points: list[tuple[float, float]] = []
    dates: list[datetime | None] = []
    date: datetime | None = None
    for row in sections.get("TIMESERIES", []):
        if row[0] != name:
            continue
        tokens = list(row[1:])
        if tokens and tokens[0].upper() == "FILE":
            return None
        i = 0
        while i < len(tokens):
            if "/" in tokens[i]:
                try:
                    date = datetime.strptime(tokens[i], "%m/%d/%Y")
                except ValueError:
                    return None
                i += 1
                continue
            if i + 1 >= len(tokens):
                return None
            hours, value = _clock_hours(tokens[i]), _float(tokens[i + 1])
            if hours is None or value is None:
                return None
            points.append((hours, value))
            dates.append(date)
            i += 2
    if not points:
        return None
    return points, tuple(dates) if any(d is not None for d in dates) else ()


# ----------------------------------------------------------------------------------------------------------------
# Per-event hydrographs
# ----------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class NodeHydrographs:
    """One event's flow in m3/s at each runoff-receiving node on one uniform ``interval_s``; zero where dry."""

    interval_s: int
    series: Mapping[str, list[float]]


def node_hydrographs(
    network: PipeNetwork,
    hyg_timeseries: Path,
    hyg_locs: Path,
    *,
    cell_centre_of: Callable[[float, float], tuple[float, float]],
) -> NodeHydrographs:
    """Read an event's ``tseries.hyg`` / ``loc.txt`` pair into one series per runoff-receiving node.

    The time column is in hours; each further column is the discharge (m3/s) of one DEM cell, summed over the cell's
    nodes and keyed at the cell's centre (``return_df_of_nodes_grouped_by_DEM_gridcell``). ``cell_centre_of(x, y)``
    gives the centre of the DEM cell holding a point, so each runoff-receiving node is placed in the cell the runoff
    stage placed it in, and the cell's column enters at that node. A column in a cell holding no runoff-receiving node
    is refused.

    PROVISIONAL: runoff-receiving nodes that share one DEM cell split the cell's summed column equally between them,
    so the cell's volume is conserved but each node's share is not its own subcatchment's runoff (real Norfolk events
    put two nodes in one cell). The alternative is to split by each node's own SWMM runoff, which needs the per-node
    runoff carried in the hydrograph pair; the pair holds only the per-cell sum today.

    A dry event (a header-only locations file) gives zeros at every node.
    """
    import pandas as pd

    frame = pd.read_csv(hyg_timeseries, comment="%", header=None)
    locs = pd.read_csv(hyg_locs, comment="%", header=None, names=["x", "y"])
    steps = np.unique(np.round(np.diff(frame.iloc[:, 0].to_numpy(dtype=float)) * 3600.0, 3))
    if steps.size != 1 or steps[0] < 1:
        raise ConfigurationError(
            field="hyg_timeseries",
            message=f"HEC-RAS reads one hydrograph interval; {hyg_timeseries} has {steps.tolist()} s",
        )
    by_cell: dict[tuple[float, float], list[str]] = defaultdict(list)
    for name in network.runoff_nodes:
        node = network.node(name)
        by_cell[cell_centre_of(node.x, node.y)].append(name)
    series = {name: np.zeros(len(frame)) for name in network.runoff_nodes}
    for column, (x, y) in enumerate(locs.itertuples(index=False, name=None), start=1):
        target = next(
            (
                names
                for (cx, cy), names in by_cell.items()
                if math.isclose(cx, float(x), abs_tol=1e-3) and math.isclose(cy, float(y), abs_tol=1e-3)
            ),
            None,
        )
        if target is None:
            raise ConfigurationError(
                field="hyg_locs",
                message=f"the hydrograph at ({x}, {y}) lies in a DEM cell holding no runoff-receiving node",
            )
        share = frame.iloc[:, column].to_numpy(dtype=float) / len(target)
        for name in target:
            series[name] += share
    return NodeHydrographs(int(round(float(steps[0]))), {name: values.tolist() for name, values in series.items()})


# ----------------------------------------------------------------------------------------------------------------
# The geometry HDF writer (DR-12)
# ----------------------------------------------------------------------------------------------------------------

_POINT_COLUMNS = np.array([b"X", b"Y"], dtype="S1")
_START_COUNT_COLUMNS = np.array([b"Point Starting Index", b"Point Count"], dtype="S20")
_POLYLINE_COLUMNS = np.array(
    [b"Point Starting Index", b"Point Count", b"Part Starting Index", b"Part Count"], dtype="S20"
)

_PIPE_GROUPS = ("Geometry/Pipe Networks", "Geometry/Pipe Nodes", "Geometry/Pipe Conduits")


def _text(value: object) -> bytes:
    """``value`` encoded for an ``"S"`` field; a non-string (``None`` included) is refused, never written as text."""
    if not isinstance(value, str):
        raise TypeError(f"a string column of a geometry table holds {value!r}, which is not a string")
    return value.encode()


def _structured(fields: Sequence[tuple[str, str]], rows: Sequence[Sequence[object]]) -> np.ndarray:
    """A structured array; a ``"S"`` field takes the width of its longest value (at least 1), as HEC-RAS's tables do."""
    dtype = []
    for index, (name, code) in enumerate(fields):
        if code == "S":
            width = max([1, *(len(_text(r[index])) for r in rows)])
            dtype.append((name, f"S{width}"))
        else:
            dtype.append((name, code))
    data = np.zeros(len(rows), dtype=dtype)
    for index, (name, code) in enumerate(fields):
        values = [r[index] for r in rows]
        data[name] = [_text(v) if code == "S" else v for v in values] if rows else []
    return data


def _put(
    group: h5py.Group,
    name: str,
    data: np.ndarray,
    chunks: tuple[int, ...] | None = None,
    attrs: Mapping[str, object] | None = None,
) -> None:
    """A chunked, gzip-compressed, extendible dataset: every dataset HEC-RAS compiles a geometry HDF from is chunked."""
    shape = data.shape
    chunk = chunks or tuple(max(1, s) for s in shape)
    dataset = group.create_dataset(
        name,
        data=data,
        chunks=chunk,
        maxshape=(None,) * data.ndim,
        compression="gzip",
        compression_opts=1,
    )
    for key, value in (attrs or {}).items():
        dataset.attrs[key] = np.bytes_(value) if isinstance(value, bytes) else value


def _points(group: h5py.Group, name: str, rows: Sequence[tuple[float, float]], *, chunk_rows: int = 4096) -> None:
    data = np.array(rows, dtype="float64").reshape(len(rows), 2)
    _put(group, name, data, (chunk_rows, 2), {"Column": _POINT_COLUMNS, "Row": b"Points"})


def write_pipe_network_hdf(
    network: PipeNetwork,
    geometry_hdf: Path,
    *,
    terrain_elevation_m: Mapping[str, float],
    written_at: datetime | None = None,
) -> None:
    """Write ``network`` into ``geometry_hdf``, replacing any pipe group it already holds (DR-3, DR-12).

    ``terrain_elevation_m`` gives the ground elevation in meters at every node (the adapter samples the prepared
    terrain at the node's position); HEC-RAS does not derive it, so a node without one is refused. ``Depth`` is the
    terrain minus the invert. ``written_at`` stamps the network group's ``Data Date`` and ``Property Tables Last
    Computed`` attributes and is the current time when omitted.
    """
    missing = [n.name for n in network.nodes if n.name not in terrain_elevation_m]
    if missing:
        raise ConfigurationError(
            field="terrain_elevation_m",
            message=f"no terrain elevation for pipe node(s) {missing[:5]}{' ...' if len(missing) > 5 else ''}",
            fix_hint="sample the prepared terrain at every pipe node",
        )
    stamp = np.bytes_((written_at or datetime.now(UTC)).strftime("%d%b%Y %H:%M:%S").upper().encode())
    conduits_by_system: dict[str, list[PipeConduit]] = defaultdict(list)
    for conduit in network.conduits:
        conduits_by_system[conduit.system_name].append(conduit)

    with h5py.File(geometry_hdf, "a") as hdf:
        for path in _PIPE_GROUPS:
            if path in hdf:
                del hdf[path]
        networks = hdf.create_group("Geometry/Pipe Networks")
        nodes = hdf.create_group("Geometry/Pipe Nodes")
        conduits = hdf.create_group("Geometry/Pipe Conduits")
        nodes.attrs["Version"] = _NODES_VERSION
        conduits.attrs["Version"] = _CONDUITS_VERSION

        # Pipe Networks: one empty group per system with its attributes (probe fact c), and the Attributes table.
        _put(networks, "Attributes", _structured([("Name", "S")], [(s,) for s in network.system_names]))
        for system in network.system_names:
            member = networks.create_group(system)
            xs = [n.x for n in network.nodes if n.system_name == system]
            ys = [n.y for n in network.nodes if n.system_name == system]
            for conduit in conduits_by_system[system]:
                xs += [v[0] for v in conduit.vertices]
                ys += [v[1] for v in conduit.vertices]
            member.attrs["Data Date"] = stamp
            member.attrs["Extents"] = np.array([min(xs), max(xs), min(ys), max(ys)], dtype="float64")
            member.attrs["Property Tables Last Computed"] = stamp
            member.attrs["Version"] = _NETWORK_VERSION

        # Pipe Nodes.
        node_rows = []
        for n in network.nodes:
            terrain = float(terrain_elevation_m[n.name])
            node_rows.append(
                (
                    n.name,
                    n.system_name,
                    n.node_type,
                    n.node_status,
                    f"{n.conduits_in}:{n.conduits_out}",
                    n.invert_m,
                    n.base_area_m2,
                    terrain,
                    float("nan"),
                    terrain - n.invert_m,
                    n.top_inlet.name if n.top_inlet else "",
                    n.top_inlet.elevation_m if n.top_inlet else float("nan"),
                    n.side_inlet.name if n.side_inlet else "",
                    n.side_inlet.elevation_m if n.side_inlet else float("nan"),
                    n.conduits_in + n.conduits_out,
                )
            )
        _put(
            nodes,
            "Attributes",
            _structured(
                [
                    ("Name", "S"),
                    ("System Name", "S"),
                    ("Node Type", "S"),
                    ("Node Status", "S"),
                    ("Condtui Connections (US:DS)", "S"),
                    ("Invert Elevation", "float32"),
                    ("Base Area", "float32"),
                    ("Terrain Elevation", "float32"),
                    ("Terrain Elevation Override", "float32"),
                    ("Depth", "float32"),
                    ("Top Inlet Type", "S"),
                    ("Top Inlet Elevation", "float32"),
                    ("Side Inlet Type", "S"),
                    ("Side Inlet Elevation", "float32"),
                    ("Total Connection Count", "int32"),
                ],
                node_rows,
            ),
        )
        _put(
            nodes,
            "Points",
            np.array([(n.x, n.y) for n in network.nodes], dtype="float64").reshape(len(network.nodes), 2),
            (max(1, len(network.nodes)), 2),
            {"Column": _POINT_COLUMNS, "Feature Type": b"Point", "Row": b"Points"},
        )

        # Top and side inlets: one library row per distinct inlet type, and the positions of the nodes that carry it.
        _write_inlets(nodes, "Top Inlets", network)
        _write_inlets(nodes, "Side Inlets", network)

        # Pipe Conduits.
        conduit_rows = [
            (
                c.name,
                c.system_name,
                c.us_node,
                c.ds_node,
                c.modeling_approach,
                c.length_m,
                c.max_cell_length_m,
                c.shape,
                c.rise_m,
                c.span_m,
                c.mannings_n,
                c.us_offset_m,
                c.ds_offset_m,
                c.us_elevation_m,
                c.ds_elevation_m,
                (c.us_elevation_m - c.ds_elevation_m) / c.length_m,
                c.us_entrance_loss,
                c.ds_exit_loss,
                c.us_backflow_loss,
                c.ds_backflow_loss,
                "Flap" if c.flap_gate else "None",
                "",
                "",
                1 if c.flap_gate else 0,
            )
            for c in network.conduits
        ]
        _put(
            conduits,
            "Attributes",
            _structured(
                [
                    ("Name", "S"),
                    ("System Name", "S"),
                    ("US Node", "S"),
                    ("DS Node", "S"),
                    ("Modeling Approach", "S"),
                    ("Conduit Length", "float64"),
                    ("Max Cell Length", "float32"),
                    ("Shape", "S"),
                    ("Rise", "float32"),
                    ("Span", "float32"),
                    ("Manning's n", "float32"),
                    ("US Offset", "float32"),
                    ("DS Offset", "float32"),
                    ("US Elevation", "float32"),
                    ("DS Elevation", "float32"),
                    ("Slope", "float32"),
                    ("US Entrance Loss Coefficient", "float32"),
                    ("DS Exit Loss Coefficient", "float32"),
                    ("US Backflow Loss Coefficient", "float32"),
                    ("DS Backflow Loss Coefficient", "float32"),
                    ("DS Gate Type", "S"),
                    ("Major Group", "S"),
                    ("Minor Group", "S"),
                    ("DS Flap Gate", "uint8"),
                ],
                conduit_rows,
            ),
        )
        info, parts, polyline_points = [], [], []
        nodes_by_name = {n.name: n for n in network.nodes}
        for c in network.conduits:
            line = _polyline(c, nodes_by_name)
            info.append((len(polyline_points), len(line), len(parts), 1))
            parts.append((0, len(line)))
            polyline_points.extend(line)
        _put(
            conduits,
            "Polyline Info",
            np.array(info, dtype="int32").reshape(len(info), 4),
            attrs={"Column": _POLYLINE_COLUMNS, "Feature Type": b"Polyline", "Row": b"Feature"},
        )
        _put(
            conduits,
            "Polyline Parts",
            np.array(parts, dtype="int32").reshape(len(parts), 2),
            (8192, 2),
            {"Column": _START_COUNT_COLUMNS, "Row": b"Part"},
        )
        _points(conduits, "Polyline Points", polyline_points)


def _write_inlets(nodes: h5py.Group, label: str, network: PipeNetwork) -> None:
    top = label == "Top Inlets"
    library: dict[str, tuple[object, ...]] = {}
    carriers: dict[str, list[PipeNode]] = defaultdict(list)
    for node in network.nodes:
        inlet = node.top_inlet if top else node.side_inlet
        if inlet is None:
            continue
        if top:
            assert isinstance(inlet, TopInlet)
            row: tuple[object, ...] = (
                inlet.name,
                inlet.orifice_area_m2,
                inlet.orifice_coefficient,
                inlet.weir_length_m,
                inlet.weir_coefficient,
                "True" if inlet.surcharge_only else "False",
            )
        else:
            assert isinstance(inlet, SideInlet)
            row = (
                inlet.name,
                inlet.shape,
                inlet.rise_m,
                inlet.span_m,
                inlet.orifice_coefficient,
                inlet.weir_coefficient,
                "True" if inlet.surcharge_only else "False",
            )
        library.setdefault(inlet.name, row)
        carriers[inlet.name].append(node)
    group = nodes.create_group(label)
    fields = (
        [
            ("Name", "S"),
            ("Orifice Area", "float32"),
            ("Orifice Coef", "float32"),
            ("Weir Length", "float32"),
            ("Weir Coef", "float32"),
            ("Surcharge Only", "S"),
        ]
        if top
        else [
            ("Name", "S"),
            ("Inlet Shape", "S"),
            ("Rise", "float32"),
            ("Span", "float32"),
            ("Orifice Coef", "float32"),
            ("Weir Coef", "float32"),
            ("Surcharge Only", "S"),
        ]
    )
    _put(group, "Attributes", _structured(fields, list(library.values())))
    info, points = [], []
    for name in library:
        info.append((len(points), len(carriers[name])))
        points.extend((n.x, n.y) for n in carriers[name])
    _put(
        group,
        "Points Info",
        np.array(info, dtype="int32").reshape(len(info), 2),
        attrs={"Column": _START_COUNT_COLUMNS, "Feature Type": b"MultiPoint", "Row": b"Feature"},
    )
    _points(group, "Points Points", points)
