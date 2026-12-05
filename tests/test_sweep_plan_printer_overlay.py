"""The sweep-plan printer accepts every column a sensitivity sheet accepts (change 1205-0042, item 1).

``validation._print_sensitivity_plan`` used to hand the WHOLE sheet row to ``_member_analysis_overlay_cells``, whose
defensive raise rejects a ``system.*`` or ``system_config_yaml`` cell, so the dry-run table (and ``rerun.sh --dry-run``)
raised on any sheet that swept a system field.

SOLVER-FREE. Real ``system_config`` / ``analysis_config`` models over a temporary tree; no solver, no compilation.

POPULATION, DERIVED. Every sheet column the toolkit accepts: ``system.{f}`` for ``f`` in ``system_config.model_fields``,
``analysis.{f}`` for ``f`` in ``analysis_config.model_fields``, the ``hpc.*`` aliases and ``system_config_yaml``. A
one-member sheet per column holds a NON-NULL scalar cell (the base configuration's own value, or, where the base value is
``None``, a valid value of the declared type the test derives): an empty cell is skipped before the unknown-column check,
so a null member could not exercise the defect. A field whose type admits no scalar cell is excluded, and the test pins
the excluded set so the population cannot shrink silently.
"""

from __future__ import annotations

import types
import typing
from pathlib import Path

import pandas as pd
import pytest
import yaml

from hhemt.config.analysis import analysis_config
from hhemt.config.system import system_config
from hhemt.exceptions import ConfigurationError
from hhemt.sensitivity_analysis import (
    _HPC_ALIAS_TO_ANALYSIS_FIELD,
    _is_analysis_overlay_column,
    _is_hpc_overlay_column,
    _is_system_overlay_column,
    _member_analysis_overlay_cells,
)
from hhemt.validation import _print_sensitivity_plan
from tests.test_config_validation import _minimal_analysis_config_dict, _minimal_system_config_dict

_SCALARS = (str, int, float, bool, Path)


def _is_scalar_annotation(annotation) -> bool:
    """True when the declared type admits a scalar sheet cell: ``str | int | float | bool | Path`` or a Literal of them."""
    origin = typing.get_origin(annotation)
    if origin is typing.Literal:
        return all(isinstance(a, _SCALARS) for a in typing.get_args(annotation))
    if origin in (typing.Union, types.UnionType):
        members = [a for a in typing.get_args(annotation) if a is not type(None)]
        return bool(members) and all(_is_scalar_annotation(a) for a in members)
    return isinstance(annotation, type) and issubclass(annotation, _SCALARS)


def _first_scalar_member(annotation):
    origin = typing.get_origin(annotation)
    if origin in (typing.Union, types.UnionType):
        return _first_scalar_member([a for a in typing.get_args(annotation) if a is not type(None)][0])
    return annotation


def _non_null_value(annotation, existing_file: Path):
    """A valid non-null value of a scalar-typed field, derived from the declared type."""
    member = _first_scalar_member(annotation)
    if typing.get_origin(member) is typing.Literal:
        return typing.get_args(member)[0]
    if member is Path:
        return str(existing_file)
    if member is bool:
        return True
    if member is int:
        return 2
    if member is float:
        return 2.5
    return "v"


#: Columns whose derived non-null cell is refused by the config model itself, independent of the printer (measured).
_UNFORMABLE_NON_NULL_CELLS = frozenset(
    {
        "system.swmm_coupling_nodes_file",
        "system.processed_xllcorner",
        "system.processed_yllcorner",
        "system.ncols",
        "system.nrows",
        "analysis.hpc_no_progress_timeout_min",
        "analysis.hpc_max_queue_wait_min",
        "analysis.swmm_diagnostic_links",
        "analysis.TRITON_domain_decomposition_check_factor",
        "analysis.TRITON_initial_depth_raster",
        "analysis.TRITON_initial_depth_raster_kind",
        "analysis.TRITON_initial_depth_raster_units",
        "analysis.TRITON_initial_depth_raster_datum_offset",
        "analysis.TRITON_initial_depth_nodata_fill",
    }
)


class _World(typing.NamedTuple):
    cfg_system: system_config
    cfg_analysis: analysis_config
    sheet: Path
    existing_file: Path
    system_yaml: Path


@pytest.fixture
def world(tmp_path: Path) -> _World:
    sdict = _minimal_system_config_dict(tmp_path)
    adict = _minimal_analysis_config_dict(tmp_path)
    adict["adapter_keys"] = ["triton"]
    adict["toggle_sensitivity_analysis"] = True
    existing = tmp_path / "inputs" / "model.inp"
    Path(adict["weather_events_to_simulate"]).write_text("event_id\n0\n")
    sheet = tmp_path / "sweep.csv"
    sheet.write_text("member_id\n0\n")
    adict["sensitivity_analysis"] = str(sheet)
    cfg_system = system_config.model_validate(sdict)
    cfg_analysis = analysis_config.model_validate(adict)
    system_yaml = tmp_path / "member_system.yaml"
    system_yaml.write_text(yaml.safe_dump(cfg_system.model_dump(mode="json"), sort_keys=False))
    return _World(cfg_system, cfg_analysis, sheet, existing, system_yaml)


def _candidate_columns() -> dict[str, tuple[str, str | None]]:
    """Every sheet column the toolkit accepts -> (root, field), derived from the models and the alias table."""
    columns: dict[str, tuple[str, str | None]] = {}
    for f in system_config.model_fields:
        columns[f"system.{f}"] = ("system", f)
    for f in analysis_config.model_fields:
        columns[f"analysis.{f}"] = ("analysis", f)
    for alias in _HPC_ALIAS_TO_ANALYSIS_FIELD:
        columns[f"hpc.{alias}"] = ("hpc", alias)
    columns["system_config_yaml"] = ("system_config_yaml", None)
    return columns


def _cell_for(root: str, field: str | None, w: _World):
    """The non-null scalar cell of one column, or ``None`` when the column admits none."""
    if root == "system_config_yaml":
        return str(w.system_yaml)
    if root == "hpc":
        target = _HPC_ALIAS_TO_ANALYSIS_FIELD[field]
        base = getattr(w.cfg_analysis, target)
        return "part_a" if base is None else str(base)
    model = system_config if root == "system" else analysis_config
    cfg = w.cfg_system if root == "system" else w.cfg_analysis
    annotation = model.model_fields[field].annotation
    if not _is_scalar_annotation(annotation):
        return None
    base = getattr(cfg, field)
    if base is not None and base != "":  # an empty string is an empty sheet cell: skipped, so not a member
        if isinstance(base, Path):
            return str(base)
        # A digits-only string would be read back from the sheet as a number, which is the sheet's typing, not the defect.
        return f"a{base[1:]}" if isinstance(base, str) and base.isdigit() else base
    return _non_null_value(annotation, w.existing_file)


def _population(w: _World) -> tuple[dict[str, object], set[str]]:
    """Return (column -> non-null scalar cell, the columns excluded because their type admits no scalar cell)."""
    members: dict[str, object] = {}
    excluded: set[str] = set()
    for column, (root, field) in _candidate_columns().items():
        if root == "system":
            assert _is_system_overlay_column(column)
        elif root == "analysis":
            assert _is_analysis_overlay_column(column)
        elif root == "hpc":
            assert _is_hpc_overlay_column(column)
        cell = _cell_for(root, field, w)
        if cell is None:
            excluded.add(column)
        else:
            members[column] = cell
    return members, excluded


def _member_forms_a_config(column: str, cell, w: _World) -> bool:
    """Whether the cell, merged the way a member is built, forms a valid config (independent of the printer)."""
    if column == "system_config_yaml":
        return True
    root, field = column.split(".", 1)
    try:
        if root == "system":
            system_config.model_validate({**w.cfg_system.model_dump(), field: cell})
        else:
            target = _HPC_ALIAS_TO_ANALYSIS_FIELD[field] if root == "hpc" else field
            analysis_config.model_validate({**w.cfg_analysis.model_dump(), target: cell})
    except Exception:
        return False
    return True


def _write_one_member_sheet(sheet: Path, column: str, cell) -> None:
    pd.DataFrame({"member_id": [0], column: [cell]}).to_csv(sheet, index=False)


def test_population_is_derived_from_the_models(world: _World) -> None:
    members, excluded = _population(world)
    # Excluded = exactly the columns whose declared type is not a scalar (list, dict, nested model, list-or-literal union).
    for column in excluded:
        root, field = column.split(".", 1)
        annotation = (system_config if root == "system" else analysis_config).model_fields[field].annotation
        assert not _is_scalar_annotation(annotation), column
    for column in members:
        if column.startswith(("system.", "analysis.")):
            root, field = column.split(".", 1)
            annotation = (system_config if root == "system" else analysis_config).model_fields[field].annotation
            assert _is_scalar_annotation(annotation), column
    accepted = {c for c in _candidate_columns()}
    assert set(members) | excluded == accepted
    assert {"system.target_dem_resolution", "system.TRITONSWMM_extra_c_flags", "system_config_yaml"} <= set(members)
    assert {"hpc.partition", "hpc.setup_partition", "analysis.run_mode"} <= set(members)
    assert {"system.crs", "system.surface_preparation", "analysis.adapter_keys"} <= excluded


def test_printer_prints_a_line_for_every_member_the_toolkit_accepts(
    world: _World, capsys: pytest.CaptureFixture[str]
) -> None:
    """Defect predicate, applied to EVERY member: the printer raises, or prints no line for the member."""
    members, _ = _population(world)
    defective: list[str] = []
    unformable: list[str] = []
    for column, cell in members.items():
        if not _member_forms_a_config(column, cell, world):
            unformable.append(column)
            continue
        _write_one_member_sheet(world.sheet, column, cell)
        capsys.readouterr()
        try:
            _print_sensitivity_plan(world.cfg_system, world.cfg_analysis)
        except Exception as exc:
            defective.append(f"{column}: {type(exc).__name__}: {exc}")
            continue
        if "member 0:" not in capsys.readouterr().out:
            defective.append(f"{column}: no plan line printed")
    assert not defective, "the printer failed on accepted sheet columns:\n" + "\n".join(defective)
    # A member whose own cell does not form a config is outside the claim (a cross-field validator refuses the derived
    # non-null value: an all-or-nothing group, a kind/units pair, a file the cell must name). The set is pinned so it
    # cannot grow silently.
    assert set(unformable) == _UNFORMABLE_NON_NULL_CELLS, sorted(set(unformable) ^ _UNFORMABLE_NON_NULL_CELLS)


def test_control_unfiltered_overlay_raises_for_every_system_member_and_for_no_analysis_member(world: _World) -> None:
    """Control that must be flagged: the unfiltered ``_member_analysis_overlay_cells(full_row)`` is the old printer call."""
    members, _ = _population(world)
    flagged: set[str] = set()
    for column, cell in members.items():
        _write_one_member_sheet(world.sheet, column, cell)
        full_row = pd.read_csv(world.sheet).set_index("member_id").iloc[0]
        try:
            _member_analysis_overlay_cells(full_row)
        except ConfigurationError:
            flagged.add(column)
    system_members = {c for c in members if c.startswith("system.") or c == "system_config_yaml"}
    assert flagged == system_members
