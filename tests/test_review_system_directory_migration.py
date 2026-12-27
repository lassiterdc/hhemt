"""Review probes of change 1227-1307: the system directory migration, the V0039 refusal and the recorded key list."""

from __future__ import annotations

import importlib
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
import zarr
from typer.testing import CliRunner

from hhemt.version_migration import LAYOUT_VERSION, runner, state
from hhemt.version_migration.__main__ import app
from hhemt.version_migration.context import MigrationContext
from hhemt.version_migration.exceptions import MigrationConflictError
from hhemt.workflow import SnakemakeWorkflowBuilder
from tests import test_solver_option_keys as keys_test

pytestmark = pytest.mark.contract("system-directory-migration")

OLD = LAYOUT_VERSION - 1


def _stamped(root: Path, version: int = OLD) -> Path:
    state.write_version_file(root, state.VersionState.fresh(version, "0.1.0"))
    return root


def _system(root: Path, version: int = OLD) -> Path:
    _stamped(root, version)
    (root / "system_log.json").write_text("{}")
    return root


def _config(path: Path, system_dir) -> Path:
    path.write_text(yaml.safe_dump({"system_directory": None if system_dir is None else str(system_dir)}))
    return path


def _analysis(root: Path, system_dir: Path | None, version: int = OLD) -> Path:
    _stamped(root, version)
    (root / "log.json").write_text("{}")
    if system_dir is not None:
        _config(root / "cfg_system.yaml", system_dir)
    return root


def _layout(root: Path) -> int:
    return state.read_version_file(root).layout_version


def _files(root: Path) -> dict[str, bytes]:
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def _invoke(*args: str):
    return CliRunner().invoke(app, list(args))


@pytest.mark.parametrize("start", [1, 8, 15, 18, 21, 26, 27, 30, 34, 36, 37, 38])
def test_the_chain_runs_over_a_system_directory_from_any_older_record(tmp_path, start):
    system = _system(tmp_path / "system", start)
    analysis = _analysis(tmp_path / "analysis", system)

    result = _invoke("migrate", str(analysis), "--apply")

    assert result.exit_code == 0, result.output
    assert _layout(system) == LAYOUT_VERSION


def test_another_analysis_below_the_system_directory_refuses_without_a_write(tmp_path):
    """V0028 refuses while planning: it names the other analysis's store and changes neither tree."""
    system = _system(tmp_path / "system", 27)
    other = _stamped(system / "other", 27)
    (other / "log.json").write_text("{}")
    store = other / "mystery.zarr"
    v0028 = importlib.import_module("hhemt.version_migration.versions.V0028__flood_depth_and_unit_discharge_names")
    stored_name = next(old for old, new in v0028._TRITON.items() if new == "max_flood_depth")
    zarr.open_group(str(store), mode="w").create_array(stored_name, shape=(1,), dtype="f4")
    analysis = _analysis(tmp_path / "analysis", system, 27)
    before = _files(system)

    result = _invoke("migrate", str(analysis), "--apply")

    assert result.exit_code == 2, result.output
    assert str(store) in result.output and "V0028" in result.output and repr(stored_name) in result.output
    assert _files(system) == before
    assert _layout(analysis) == LAYOUT_VERSION


def test_a_system_failure_after_the_analysis_is_completed_by_a_second_run(tmp_path, monkeypatch):
    system = _system(tmp_path / "system")
    analysis = _analysis(tmp_path / "analysis", system)
    real = runner.run_migration

    def failing(target_dir, **kwargs):
        if target_dir == system:
            raise MigrationConflictError(version=LAYOUT_VERSION, op_index=0, reason=f"cannot touch {system}")
        return real(target_dir, **kwargs)

    monkeypatch.setattr(runner, "run_migration", failing)
    first = _invoke("migrate", str(analysis), "--apply")

    assert first.exit_code == 4, first.output
    assert str(system) in first.output
    assert (_layout(analysis), _layout(system)) == (LAYOUT_VERSION, OLD)

    monkeypatch.setattr(runner, "run_migration", real)
    second = _invoke("migrate", str(analysis), "--apply")

    assert second.exit_code == 0, second.output
    assert _layout(system) == LAYOUT_VERSION


def test_the_config_arguments_a_snakefile_states_are_read_back(tmp_path):
    system = _system(tmp_path / "system")
    config = _config(tmp_path / "sys.yaml", system)
    analysis = _analysis(tmp_path / "analysis", None)
    builder = SimpleNamespace(
        analysis=SimpleNamespace(analysis_config_yaml=tmp_path / "a.yaml", hpc_system_config_yaml=None),
        system=SimpleNamespace(system_config_yaml=config),
    )
    arguments = SnakemakeWorkflowBuilder._get_config_args(builder)
    (analysis / "Snakefile").write_text(f'rule a:\n    shell:\n        """\n        run {arguments}\n        """\n')

    assert runner.find_system_directories(analysis) == ([system], [])


def test_a_scrubbed_bundle_config_and_a_symlinked_directory(tmp_path):
    system = _system(tmp_path / "system")
    link = tmp_path / "link"
    link.symlink_to(system, target_is_directory=True)

    linked, unused = runner.find_system_directories(_analysis(tmp_path / "a", link))
    assert (linked, unused) == ([system], [])

    found, unused = runner.find_system_directories(_analysis(system / "scrubbed", None))
    assert found == [system]
    _config(system / "scrubbed" / "cfg_system.yaml", None)
    found, unused = runner.find_system_directories(system / "scrubbed")
    assert found == [] and len(unused) == 1


def test_the_printed_command_survives_an_analysis_path_holding_a_space(tmp_path):
    import shlex

    system = _system(tmp_path / "system")
    analysis = _analysis(tmp_path / "my analysis", None)
    output = _invoke("migrate", str(analysis), "--apply").output
    command = output.split("`python -m hhemt.version_migration ")[1].split("`")[0]
    config = _config(tmp_path / "system.yaml", system)

    result = _invoke(*shlex.split(command.replace("SYSTEM_CONFIG.yaml", str(config))))

    assert result.exit_code == 0, result.output


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores directory permissions")
@pytest.mark.parametrize("apply", [False, True])
def test_an_unsearchable_event_folder_refuses_without_recording(tmp_path, apply):
    analysis = _stamped(tmp_path / "analysis", 38)
    folder = analysis / "members" / "member_0" / "sims" / "event_id.0" / "out_hecras2d"
    folder.mkdir(parents=True)
    (folder / "proj.p01.tmp.hdf").write_bytes(b"x")
    folder.chmod(0o000)
    try:
        with pytest.raises(MigrationConflictError, match="Permission denied"):
            runner.run_migration(analysis, target=39, apply=apply)
    finally:
        folder.chmod(0o755)
    assert _layout(analysis) == 38


@pytest.mark.parametrize("fault", ["misspelled-key", "moved-pin"])
def test_the_recorded_key_list_test_fails_for_a_fault(monkeypatch, fault):
    option = next(
        o for o in keys_test.SOLVER_OPTIONS if keys_test.SHA_TRITON_CUSTOM_OPTION_KEYS_PIN in o.container_shas
    )
    if fault == "misspelled-key":
        wrong = SimpleNamespace(key=option.key + "x", container_shas=option.container_shas)
        with pytest.raises(AssertionError):
            keys_test.test_a_key_is_listed_for_the_pin_exactly_when_the_pinned_header_reads_it(wrong)
    else:
        monkeypatch.setattr(keys_test, "SHA_TRITON_CUSTOM_OPTION_KEYS_PIN", "0" * 40)
        with pytest.raises(AssertionError):
            keys_test.test_the_recorded_key_list_is_the_pinned_commits()


def _listing_context(target: Path, operation: str, parent: Path) -> MigrationContext:
    ctx = MigrationContext(target_dir=target, dry_run=False, migration_id="probe")
    if operation == "rename_dir":
        ctx.rename_dir(parent=parent, match_regex="^sa_(?P<mid>.+)$", dest_template="member_{mid}")
    else:
        ctx.prune_orphans(parent, set())
    return ctx


@pytest.mark.parametrize("operation", ["rename_dir", "prune_orphans"])
@pytest.mark.parametrize("sealed", ["parent", "grandparent"])
def test_a_folder_that_cannot_be_read_still_fails_the_operation(tmp_path, operation, sealed):
    """The early return for a missing folder does not swallow a permission fault (fails when run as root)."""
    parent = tmp_path / "tree" / "members"
    (parent / "sa_0").mkdir(parents=True)
    locked = parent if sealed == "parent" else parent.parent
    locked.chmod(0o000)
    try:
        with pytest.raises(PermissionError):
            _listing_context(tmp_path, operation, parent).execute()
    finally:
        locked.chmod(0o755)
    assert (parent / "sa_0").is_dir()


@pytest.mark.parametrize("operation", ["rename_dir", "prune_orphans"])
def test_a_parent_that_is_a_file_is_left_as_it_is(tmp_path, operation):
    parent = tmp_path / "members"
    parent.write_bytes(b"not a folder")

    _listing_context(tmp_path, operation, parent).execute()

    assert parent.read_bytes() == b"not a folder"
