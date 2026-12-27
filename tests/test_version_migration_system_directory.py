"""Migrating an analysis brings its system directory to the same layout, and no other analysis below it."""

from __future__ import annotations

import json
import shlex
from pathlib import Path

import pytest
import yaml
import zarr
from typer.testing import CliRunner

from hhemt.version_migration import LAYOUT_VERSION, state
from hhemt.version_migration.__main__ import app
from hhemt.version_migration.context import MigrationContext

pytestmark = pytest.mark.contract("system-directory-migration")

OLD = LAYOUT_VERSION - 1


def _stamped(root: Path, version: int = OLD) -> Path:
    state.write_version_file(root, state.VersionState.fresh(version, "0.1.0"))
    return root


def _system(root: Path, version: int = OLD) -> Path:
    _stamped(root, version)
    (root / "system_log.json").write_text("{}")
    return root


def _analysis(root: Path, system_dir: Path | None) -> Path:
    """An analysis at the old layout; with ``system_dir`` it records its system config as a run does."""
    _stamped(root)
    (root / "log.json").write_text("{}")
    if system_dir is not None:
        config = root.parent / f"{root.name}_system.yaml"
        config.write_text(yaml.safe_dump({"system_directory": str(system_dir)}))
        (root / "Snakefile").write_text(f'shell: "run --system-config {config} \\\n    --analysis-config a.yaml"\n')
    return root


def _layout(root: Path) -> int:
    return state.read_version_file(root).layout_version


def _files(root: Path) -> dict[str, bytes]:
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def _migrate(target: Path, *args: str):
    result = CliRunner().invoke(app, ["migrate", str(target), *args])
    assert result.exit_code == 0, result.output
    return result.output


@pytest.mark.parametrize("recorded", [True, False], ids=["recorded-config", "parent-folder-only"])
def test_the_default_layout_migrates_the_system_directory_and_a_dry_run_writes_nothing(tmp_path, recorded):
    system = _system(tmp_path / "system")
    analysis = _analysis(system / "analysis", system if recorded else None)
    before = _files(tmp_path)

    listed = _migrate(analysis)

    assert f"system directory {system}:" in listed
    assert _files(tmp_path) == before

    _migrate(analysis, "--apply")

    assert _layout(analysis) == _layout(system) == LAYOUT_VERSION
    history = state.read_version_file(system).migration_history
    assert [(h.version_from, h.version_to) for h in history] == [(OLD, LAYOUT_VERSION)]


def test_an_analysis_outside_its_system_directory_migrates_that_one_and_not_its_parent(tmp_path):
    system = _system(tmp_path / "system")
    other = _system(tmp_path / "other_system")
    analysis = _analysis(other / "analysis", system)

    _migrate(analysis, "--apply")

    assert _layout(system) == LAYOUT_VERSION
    assert _layout(other) == OLD


@pytest.mark.parametrize("stated", [None, "stated"], ids=["parent-is-no-system", "config-states-analysis-dir"])
def test_an_untold_system_directory_is_named_by_a_printed_command_that_works(tmp_path, stated):
    system = _system(tmp_path / "system")
    if stated is None:
        analysis = _analysis(tmp_path / "elsewhere" / "analysis", None)
    else:
        analysis = _analysis(system / "analysis", None)
        (analysis / "cfg_analysis.yaml").write_text(yaml.safe_dump({"analysis_dir": str(analysis)}))

    output = _migrate(analysis, "--apply")

    assert _layout(system) == OLD
    command = output.split("`python -m hhemt.version_migration ")[1].split("`")[0]
    config = tmp_path / "system.yaml"
    config.write_text(yaml.safe_dump({"system_directory": str(system)}))
    arguments = command.replace("SYSTEM_CONFIG.yaml", str(config)).split()
    result = CliRunner().invoke(app, arguments)
    assert result.exit_code == 0, result.output
    assert _layout(system) == LAYOUT_VERSION


def test_a_second_analysis_leaves_the_migrated_system_directory_unchanged(tmp_path):
    system = _system(tmp_path / "system")
    first = _analysis(system / "first", system)
    second = _analysis(system / "second", system)

    _migrate(first, "--apply")
    assert _layout(system) == LAYOUT_VERSION
    assert _layout(second) == OLD
    record = (system / "_version.json").read_bytes()

    _migrate(second, "--apply")

    assert _layout(second) == LAYOUT_VERSION
    assert (system / "_version.json").read_bytes() == record


@pytest.mark.parametrize("version", [None, LAYOUT_VERSION], ids=["no-record", "current"])
def test_a_system_directory_that_needs_nothing_is_left_as_it_is(tmp_path, version):
    system = tmp_path / "system"
    system.mkdir()
    if version is not None:
        _system(system, version)
    analysis = _analysis(tmp_path / "analysis", system)
    before = _files(system)

    _migrate(analysis, "--apply")

    assert _files(system) == before


@pytest.mark.parametrize("through", ["analysis", "system"])
def test_a_tree_walking_migration_of_the_system_directory_touches_no_analysis_below_it(tmp_path, through):
    system = _system(tmp_path / "system", 26)
    stores = [system / "system_datatree.zarr", system / "other" / "analysis_datatree.zarr"]
    for store in stores:
        zarr.open_group(str(store), mode="w").create_array("a", shape=(1,), dtype="i4")
    (system / "other" / "log.json").write_text("{}")
    other_before = _files(system / "other")
    if through == "analysis":
        target = _analysis(tmp_path / "analysis", system)
        _stamped(target, 26)
    else:
        target = system

    _migrate(target, "--target", "27", "--apply")

    assert _layout(system) == 27
    assert "consolidated_metadata" in json.loads((stores[0] / "zarr.json").read_text())
    assert _files(system / "other") == other_before


@pytest.mark.parametrize("operation", ["rename_dir", "prune_orphans"])
def test_an_operation_on_a_folder_that_is_not_there_changes_nothing(tmp_path, operation):
    ctx = MigrationContext(target_dir=tmp_path, dry_run=False, migration_id="probe")
    if operation == "rename_dir":
        ctx.rename_dir(parent=tmp_path / "members", match_regex="^sa_(?P<mid>.+)$", dest_template="member_{mid}")
    else:
        ctx.prune_orphans(tmp_path / "members", {"member_0"})

    ctx.execute()

    assert list(tmp_path.iterdir()) == []


def test_a_regular_analysis_without_a_members_folder_migrates_from_layout_18(tmp_path):
    analysis = _stamped(tmp_path / "analysis", 18)
    (analysis / "log.json").write_text("{}")

    _migrate(analysis, "--apply")

    assert _layout(analysis) == LAYOUT_VERSION


def test_the_construction_warning_names_the_command_that_repairs_it(tmp_path):
    system = _system(tmp_path / "my system")

    with pytest.warns(UserWarning) as caught:
        state.stamp_new_target(system, LAYOUT_VERSION, mode="construction")

    command = str(caught[0].message).split("`python -m hhemt.version_migration ")[1].split("`")[0]
    result = CliRunner().invoke(app, shlex.split(command))
    assert result.exit_code == 0, result.output
    assert _layout(system) == LAYOUT_VERSION
