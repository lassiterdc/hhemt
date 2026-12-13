"""The supplementary-input gate (DR-11): the CSV reader and the refusals preflight raises over it.

An adapter's descriptor declares ``supplementary_inputs``: named sets of per-element values the SWMM description does
not carry. The user supplies, in ``system_config.supplementary_inputs[adapter_key][input_name][element_kind]``, one CSV
per element kind.

A CSV's layout follows the element kind:

* A kind keyed to a SWMM section (``swmm_section`` set) is keyed by element name: the first column holds the name, and
  every value kind the descriptor declares is a further column named for it. The elements are the rows of that section
  of ``SWMM_model``, narrowed by the kind's ``row_selector`` when it has one.
* A kind with no SWMM counterpart carries no element names: every column is a value kind, and the CSV needs at least one
  row.
* A kind that sets ``may_be_empty`` is optional: its entry may be absent and its CSV may have no data row.

Every requirement is unconditional, so a value that HEC lists as conditional on an attached element sits on that
element's own kind. :func:`supplementary_input_findings` names each refusal and stops at none, so one preflight reports
them all.
"""

from __future__ import annotations

import csv
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from hhemt.adapters.base import Descriptor, SupplementaryElementKind


@dataclass(frozen=True, slots=True)
class SupplementaryFinding:
    """One refusal: the config ``field`` it concerns, what is wrong, and how to fix it."""

    field: str
    message: str
    fix_hint: str


def swmm_section_rows(inp_path: Path, section: str) -> list[tuple[str, ...]]:
    """The whitespace-split rows of ``[section]`` in ``inp_path``, comments and blank lines dropped.

    Text from the first ``;`` of a line is a comment. A section appearing twice contributes both of its runs.
    """
    wanted = f"[{section}]".upper()
    rows: list[tuple[str, ...]] = []
    in_section = False
    for line in Path(inp_path).read_text(errors="replace").splitlines():
        tokens = line.split(";", 1)[0].split()
        if not tokens:
            continue
        if tokens[0].startswith("["):
            in_section = tokens[0].upper() == wanted
            continue
        if in_section:
            rows.append(tuple(tokens))
    return rows


def section_element_names(inp_path: Path, kind: SupplementaryElementKind) -> list[str]:
    """The element names of a keyed ``kind``: the first token of each row of its section the selector keeps."""
    assert kind.swmm_section is not None
    return [
        row[0]
        for row in swmm_section_rows(inp_path, kind.swmm_section)
        if kind.row_selector is None or kind.row_selector(row)
    ]


def _read_csv(path: Path) -> tuple[list[str], list[list[str]]]:
    with Path(path).open(newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader, [])
        return [cell.strip() for cell in header], [row for row in reader if any(cell.strip() for cell in row)]


def _kind_findings(
    field: str, kind: SupplementaryElementKind, path: Path, swmm_model: Path | None
) -> list[SupplementaryFinding]:
    """The refusals of one element kind's CSV at ``path``."""
    if not Path(path).is_file():
        return [
            SupplementaryFinding(
                field=field,
                message=f"the supplementary-input file does not exist: {path}",
                fix_hint="Point the entry at an existing CSV",
            )
        ]
    header, rows = _read_csv(Path(path))
    if kind.may_be_empty and not rows:
        return []
    keyed = kind.swmm_section is not None
    value_columns = header[1:] if keyed else header
    findings: list[SupplementaryFinding] = []
    missing = [value_kind for value_kind in kind.value_kinds if value_kind not in value_columns]
    for value_kind in missing:
        findings.append(
            SupplementaryFinding(
                field=field,
                message=f"{path} has no column {value_kind!r}, which element kind {kind.name!r} requires",
                fix_hint=f"Add a {value_kind!r} column" + (" after the element-name column" if keyed else ""),
            )
        )
    present = [value_kind for value_kind in kind.value_kinds if value_kind not in missing]

    if keyed:
        if swmm_model is None or not Path(swmm_model).is_file():
            findings.append(
                SupplementaryFinding(
                    field=field,
                    message=(
                        f"element kind {kind.name!r} is keyed to the SWMM section [{kind.swmm_section}], "
                        f"but SWMM_model ({swmm_model}) is not a readable file"
                    ),
                    fix_hint="Set SWMM_model to an existing .inp",
                )
            )
            return findings
        elements = section_element_names(Path(swmm_model), kind)
        named = [row[0].strip() if row else "" for row in rows]
        for element in elements:
            if element not in named:
                findings.append(
                    SupplementaryFinding(
                        field=field,
                        message=f"{path} has no row for {kind.swmm_section} element {element!r}",
                        fix_hint=f"Add a row for {element!r}",
                    )
                )
        for name in dict.fromkeys(named):
            if name not in elements:
                findings.append(
                    SupplementaryFinding(
                        field=field,
                        message=(
                            f"{path} has a row for {name!r}, which names no {kind.name!r} element of "
                            f"[{kind.swmm_section}] in {swmm_model}"
                        ),
                        fix_hint=f"Remove the row for {name!r}, or correct its name",
                    )
                )
        labels = named
    else:
        if not rows:
            findings.append(
                SupplementaryFinding(
                    field=field,
                    message=f"{path} has no data row for element kind {kind.name!r}",
                    fix_hint="Add a row carrying every value kind",
                )
            )
        labels = [str(position) for position in range(1, len(rows) + 1)]

    for label, row in zip(labels, rows, strict=True):
        for value_kind in present:
            index = header.index(value_kind)
            if index >= len(row) or not row[index].strip():
                findings.append(
                    SupplementaryFinding(
                        field=field,
                        message=f"{path} row {label!r} has a blank {value_kind!r} cell",
                        fix_hint=f"Fill the {value_kind!r} value of row {label!r}",
                    )
                )
    return findings


def supplementary_input_findings(
    descriptors: Iterable[tuple[str, Descriptor]], cfg_system: Any
) -> list[SupplementaryFinding]:
    """Every refusal of the supplementary inputs the listed adapters declare, in declaration order (DR-11).

    For each declared input and each of its element kinds: a missing ``supplementary_inputs`` entry, a missing file,
    a missing column, a keyed element with no row, a row naming no element of its section, and any blank cell. A kind
    with ``may_be_empty`` set accepts an absent entry and a CSV with no data row, and keeps every other refusal.
    """
    configured = getattr(cfg_system, "supplementary_inputs", None) or {}
    swmm_model = getattr(cfg_system, "SWMM_model", None)
    findings: list[SupplementaryFinding] = []
    for key, descriptor in descriptors:
        for supplementary in descriptor.supplementary_inputs:
            for kind in supplementary.element_kinds:
                field = f"system.supplementary_inputs[{key}][{supplementary.name}][{kind.name}]"
                path = ((configured.get(key) or {}).get(supplementary.name) or {}).get(kind.name)
                if path is None and kind.may_be_empty:
                    continue
                if path is None:
                    findings.append(
                        SupplementaryFinding(
                            field=field,
                            message=(
                                f"adapter {key!r} declares supplementary input {supplementary.name!r} with element "
                                f"kind {kind.name!r}, and system_config.supplementary_inputs has no entry for it"
                            ),
                            fix_hint=(
                                f"Add supplementary_inputs.{key}.{supplementary.name}.{kind.name}: a CSV with "
                                f"columns {list(kind.value_kinds)}"
                            ),
                        )
                    )
                    continue
                findings.extend(_kind_findings(field, kind, Path(path), swmm_model))
    return findings
