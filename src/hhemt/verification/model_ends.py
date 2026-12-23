"""The conduit ends attached to each node, in the order the SWMM engine solves them (DR-7).

The engine reverses a conduit laid against its slope before it solves (``link.c``, ``conduit_getSlope`` and
``conduit_reverse``): end 1 and end 2 of the capture files are the ends after that reversal, not the from-node and
to-node of the ``[CONDUITS]`` row. Every consumer of the per-end capture columns reads the order from here.
"""

from __future__ import annotations

from ..swmm_runnable import _fold, _node_rows, _number, _parse
from ..swmm_runoff_modeling import _US_FLOW_UNITS, flow_units_from_inp_text
from .rows import VerificationInputError

__all__ = ["conduit_ends"]

_NODE_SECTIONS = ("JUNCTIONS", "OUTFALLS", "STORAGE", "DIVIDERS")
_FEET_TO_METERS = 0.3048


def conduit_ends(inp_text: str) -> dict[str, list[tuple[str, int]]]:
    """Return ``{node: [(conduit, end)]}`` for the SWMM model text, with the ends as the engine orders them.

    End 1 is the from-node of a ``[CONDUITS]`` row and end 2 its to-node, except that a conduit whose invert plus
    inlet offset at the from-node is below the invert plus outlet offset at the to-node is reversed, so its two ends
    swap. A ``DUMMY`` section is never reversed. A negative offset counts as 0, as the engine clamps it. A node keys
    the spelling of its own section row; a node with no conduit has no key.

    Raises
    ------
    VerificationInputError
        If ``[OPTIONS]`` sets ``LINK_OFFSETS ELEVATION`` (an offset is then an elevation that the engine converts
        before it compares, which this function does not do), a conduit row is short, names a node that no node
        section defines, or a node invert or offset is not a number.
    """
    sections = _parse(inp_text)
    if any(
        len(row) > 1 and _fold(row[0]) == "LINK_OFFSETS" and _fold(row[1]).startswith("ELEV")
        for row in _node_rows(sections, "OPTIONS")
    ):
        raise VerificationInputError(
            "the model sets LINK_OFFSETS ELEVATION: its conduit offsets are elevations, so the end order cannot "
            "be read from them; only LINK_OFFSETS DEPTH is supported"
        )
    # The engine compares elevations in feet (value / UCF(LENGTH)), so compare in feet too: a flat conduit whose two
    # sums are equal in meters can differ by one ulp in feet.
    ucf = 1.0 if flow_units_from_inp_text(inp_text) in _US_FLOW_UNITS else _FEET_TO_METERS

    def length(token: str, what: str) -> float:
        value = _number(token)
        if value is None:
            raise VerificationInputError(f"{what} {token!r} is not a number")
        return value / ucf

    nodes: dict[str, tuple[str, str]] = {}
    for section in _NODE_SECTIONS:
        for row in _node_rows(sections, section):
            if len(row) < 2:
                raise VerificationInputError(f"[{section}] row {row} has no invert")
            nodes[_fold(row[0])] = (row[0], row[1])
    dummies = {_fold(row[0]) for row in _node_rows(sections, "XSECTIONS") if len(row) > 1 and _fold(row[1]) == "DUMMY"}

    ends: dict[str, list[tuple[str, int]]] = {}
    for row in _node_rows(sections, "CONDUITS"):
        if len(row) < 7:
            raise VerificationInputError(f"[CONDUITS] row {row} has no offsets")
        name = row[0]
        elevations = []
        spellings = []
        for node, offset in ((row[1], row[5]), (row[2], row[6])):
            found = nodes.get(_fold(node))
            if found is None:
                raise VerificationInputError(f"conduit {name} names the node {node}, which no node section defines")
            spelling, invert = found
            spellings.append(spelling)
            height = 0.0 if offset == "*" else max(length(offset, f"the offset of conduit {name}"), 0.0)
            elevations.append(length(invert, f"the invert of node {spelling}") + height)
        reversed_ = elevations[0] < elevations[1] and _fold(name) not in dummies
        from_end, to_end = (2, 1) if reversed_ else (1, 2)
        ends.setdefault(spellings[0], []).append((name, from_end))
        ends.setdefault(spellings[1], []).append((name, to_end))
    return ends
