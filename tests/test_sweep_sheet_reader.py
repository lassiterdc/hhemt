"""Every reader of a sweep sheet resolves a relative Path cell by ONE rule (change 1205-0042, item 3, reader side).

A relative cell is relative to the BASE DIRECTORY of its sheet: the bundle root when the sheet is in a bundle, the
analysis directory otherwise, and never the process working directory (the Snakemake rules run with
``cwd=analysis_dir`` and the planning process, the CLI, has an arbitrary one). A bundle's carried sheet holds
``sheet_inputs/...`` names, so an unpacked bundle reads the same from any directory.

SOLVER-FREE: the REAL emit over the sweep of ``tests/test_sweep_sheet_carriage.py``, the bundle unpacked, the readers
called from an unrelated working directory.
"""

from __future__ import annotations

import os
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
import yaml

from hhemt.bundle._emit import reconstitute_runnable_analysis_config, reconstitute_runnable_config
from hhemt.bundle._sheet import find_bundle_root, iter_path_cells, read_sensitivity_sheet, sheet_path_columns
from hhemt.config.analysis import analysis_config
from hhemt.config.system import system_config
from hhemt.exceptions import ProcessingError
from hhemt.experiments import TRITON_SWMM_experiment
from hhemt.sensitivity_analysis import TRITONSWMM_sensitivity_analysis
from hhemt.validation import _print_sensitivity_plan, _read_sensitivity_file
from tests.test_config_validation import _minimal_analysis_config_dict, _minimal_system_config_dict
from tests.test_sweep_sheet_carriage import FORMS, Sweep, write_sheet


def _unpack(sweep: Sweep, archive: Path, into: Path) -> Path:
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(into)
    return into


@pytest.fixture
def unrelated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    elsewhere = tmp_path / "somewhere_else"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    return elsewhere


def _frame_defects(frame: pd.DataFrame, bundle_root: Path) -> list[str]:
    """The defect predicate over every path cell: relative, nonexistent, or outside the bundle root."""
    defects = []
    for member, column, text in iter_path_cells(frame):
        path = Path(text)
        if not path.is_absolute():
            defects.append(f"{member}/{column}: relative {text}")
        elif not path.exists():
            defects.append(f"{member}/{column}: {text} does not exist")
        elif bundle_root.resolve() not in path.resolve().parents:
            defects.append(f"{member}/{column}: {text} lies outside the bundle")
    return defects


@pytest.mark.parametrize("form", FORMS)
def test_an_unpacked_bundle_reads_identically_from_any_working_directory(
    tmp_path: Path, form: str, monkeypatch: pytest.MonkeyPatch, unrelated: Path
) -> None:
    sweep = Sweep(tmp_path, form)
    root = _unpack(sweep, sweep.emit(), tmp_path / "unpacked")
    sheet = root / sweep.sheet_name
    assert find_bundle_root(sheet) == root.resolve()
    from_elsewhere = read_sensitivity_sheet(sheet)
    monkeypatch.chdir(root)
    from_the_root = read_sensitivity_sheet(sheet)
    pd.testing.assert_frame_equal(from_elsewhere, from_the_root)
    assert _frame_defects(from_elsewhere, root) == []
    # Every derived column was read (the population is the whole of sheet_path_columns()).
    assert {c for _m, c, _t in iter_path_cells(from_elsewhere)} == set(sheet_path_columns())


def test_a_producer_sheet_resolves_a_relative_cell_against_the_analysis_directory_from_any_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, unrelated: Path
) -> None:
    sweep = Sweep(tmp_path, "csv")
    ad = sweep.world.ad
    from_elsewhere = read_sensitivity_sheet(sweep.sheet, analysis_dir=ad)
    monkeypatch.chdir(ad)
    from_the_analysis_dir = read_sensitivity_sheet(sweep.sheet, analysis_dir=ad)
    pd.testing.assert_frame_equal(from_elsewhere, from_the_analysis_dir)
    rel_cells = {c: t for m, c, t in iter_path_cells(from_elsewhere) if m == "rel"}
    assert rel_cells and all(Path(t).is_absolute() and Path(t).is_file() for t in rel_cells.values())
    assert all(Path(t).resolve().is_relative_to(ad.resolve()) for t in rel_cells.values())


def test_control_resolving_the_relative_cell_against_the_working_directory_is_flagged(
    tmp_path: Path, unrelated: Path
) -> None:
    """Control that must be flagged: ``Path(cell).resolve()`` under an unrelated working directory dangles."""
    sweep = Sweep(tmp_path, "csv")
    raw = pd.read_csv(sweep.sheet)
    resolved = {(m, c): Path(t).resolve() for m, c, t in iter_path_cells(raw) if m == "rel"}
    assert resolved and not any(p.exists() for p in resolved.values())


# --- the entry points -------------------------------------------------------------------------------------------


def test_read_sensitivity_file_and_retrieve_df_setup_read_the_unpacked_bundle_from_anywhere(
    tmp_path: Path, unrelated: Path
) -> None:
    sweep = Sweep(tmp_path, "csv")
    root = _unpack(sweep, sweep.emit(), tmp_path / "unpacked")
    sheet = root / sweep.sheet_name
    assert _frame_defects(_read_sensitivity_file(sheet), root) == []
    stand_in = SimpleNamespace(
        experiment=SimpleNamespace(
            cfg_analysis=SimpleNamespace(sensitivity_analysis=sheet),
            analysis_paths=SimpleNamespace(analysis_dir=root),
        )
    )
    # The column allowlist of _retrieve_df_setup needs the real field names, which the sweep carries.
    df_setup = TRITONSWMM_sensitivity_analysis._retrieve_df_setup(stand_in)
    assert df_setup.index.tolist() == ["inside", "outside", "shared", "twin", "rel", "blank"]
    long_form = df_setup.reset_index()
    assert _frame_defects(long_form, root) == []


def _consumer_configs(tmp_path: Path, root: Path, sheet: Path):
    sdict = _minimal_system_config_dict(tmp_path / "consumer_inputs")
    adict = _minimal_analysis_config_dict(tmp_path / "consumer_inputs")
    adict.update(
        adapter_keys=["triton"],
        toggle_sensitivity_analysis=True,
        sensitivity_analysis=str(sheet),
        analysis_dir=str(root),
    )
    Path(adict["weather_events_to_simulate"]).write_text("event_id\n0\n")
    return system_config.model_validate(sdict), analysis_config.model_validate(adict)


def test_the_plan_printer_prints_every_member_of_an_unpacked_bundle_from_anywhere(
    tmp_path: Path, unrelated: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    sweep = Sweep(tmp_path, "csv")
    write_sheet(
        sweep.sheet,
        "csv",
        ["member_id", "system.SWMM_model"],
        [[m, sweep.cells[(m, "system.SWMM_model")]] for m in ("inside", "outside", "rel")],
    )
    root = _unpack(sweep, sweep.emit(), tmp_path / "unpacked")
    cfg_system, cfg_analysis = _consumer_configs(tmp_path, root, root / sweep.sheet_name)
    _print_sensitivity_plan(cfg_system, cfg_analysis)  # raised FileNotFoundError on the relative cell before
    printed = capsys.readouterr().out
    assert all(f"member {m}:" in printed for m in ("inside", "outside", "rel"))


def _reconstitute(root: Path) -> tuple[Path, Path]:
    return (
        reconstitute_runnable_config(root, software_dir=root / "software"),
        reconstitute_runnable_analysis_config(root),
    )


def test_the_ingest_gate_accepts_a_complete_bundle_and_names_member_and_column_for_a_deleted_input(
    tmp_path: Path, unrelated: Path
) -> None:
    sweep = Sweep(tmp_path, "csv")
    root = _unpack(sweep, sweep.emit(), tmp_path / "unpacked")
    system_yaml, analysis_yaml = _reconstitute(root)
    TRITON_SWMM_experiment._assert_declared_inputs_exist(system_yaml, analysis_yaml)  # the control: it passes
    victim = next(
        p for p in (root / "sheet_inputs" / "SWMM_model").rglob("*.bin") if p.read_bytes().startswith(b"twin")
    )
    victim.unlink()
    with pytest.raises(ProcessingError) as raised:
        TRITON_SWMM_experiment._assert_declared_inputs_exist(system_yaml, analysis_yaml)
    message = str(raised.value)
    assert "system.SWMM_model (member twin)" in message and victim.name in message


def test_the_reconstituted_analysis_config_names_the_carried_sheet_absolutely(tmp_path: Path) -> None:
    sweep = Sweep(tmp_path, "csv")
    root = _unpack(sweep, sweep.emit(), tmp_path / "unpacked")
    _system_yaml, analysis_yaml = _reconstitute(root)
    assert (
        Path(yaml.safe_load(analysis_yaml.read_text())["sensitivity_analysis"]) == (root / sweep.sheet_name).resolve()
    )


def test_a_sheet_outside_a_bundle_with_no_analysis_directory_is_left_unresolved_never_cwd_resolved(
    tmp_path: Path, unrelated: Path
) -> None:
    sheet = tmp_path / "loose.csv"
    sheet.write_text("member_id,system.SWMM_model\nm,model.inp\n")
    assert read_sensitivity_sheet(sheet).loc[0, "system.SWMM_model"] == "model.inp"
    assert os.getcwd() == str(unrelated.resolve())
