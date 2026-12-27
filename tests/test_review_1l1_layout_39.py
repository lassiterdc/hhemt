"""Reviewer probes of the layout-39 rename: what it must never overwrite, lose or strand."""

from __future__ import annotations

from pathlib import Path

import h5py
import pytest

from hhemt.adapters import _hecras_names as names
from hhemt.version_migration import runner, state
from hhemt.version_migration.context import MigrationContext
from hhemt.version_migration.exceptions import MigrationConflictError

pytestmark = pytest.mark.contract("hecras-layout-39")


def _plan_hdf(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as hdf:
        summary = hdf.create_group("Results/Unsteady/Summary")
        summary.attrs["Solution"] = b"Unsteady Finished Successfully"


def _stamped_38(root: Path) -> Path:
    state.write_version_file(root, state.VersionState.fresh(38, "0.1.0"))
    return root


def _layout(root: Path) -> int:
    return state.read_version_file(root).layout_version


def test_a_folder_holding_both_names_is_a_conflict_that_changes_neither_file(tmp_path):
    root = _stamped_38(tmp_path)
    folder = root / "sims" / "event_id.0" / "out_hecras2d"
    _plan_hdf(names.tmp_hdf(folder))
    names.solved_hdf(folder).write_bytes(b"a published result")
    plan_bytes = names.tmp_hdf(folder).read_bytes()

    with pytest.raises(MigrationConflictError, match="both"):
        runner.run_migration(root, target=39, apply=True)

    assert names.tmp_hdf(folder).read_bytes() == plan_bytes
    assert names.solved_hdf(folder).read_bytes() == b"a published result"
    assert _layout(root) == 38


def test_an_unreadable_result_refuses_and_is_renamed_by_migrating_again_once_readable(tmp_path):
    root = _stamped_38(tmp_path)
    plan = names.tmp_hdf(root / "sims" / "event_id.0" / "out_hecras2d")
    plan.parent.mkdir(parents=True)
    plan.write_bytes(b"not readable yet")

    with pytest.raises(MigrationConflictError, match="could not be read"):
        runner.run_migration(root, target=39, apply=True)

    assert plan.read_bytes() == b"not readable yet" and not names.solved_hdf(plan.parent).exists()
    assert _layout(root) == 38

    _plan_hdf(plan)
    runner.run_migration(root, target=39, apply=True)

    assert names.solved_hdf(plan.parent).is_file() and not plan.exists()


def test_rename_file_keeps_bytes_and_mtime_and_does_nothing_when_only_the_target_exists(tmp_path):
    src, dst = tmp_path / "a", tmp_path / "b"
    src.write_bytes(b"result")
    mtime = src.stat().st_mtime_ns
    for _ in range(2):
        ctx = MigrationContext(target_dir=tmp_path, dry_run=False, migration_id="probe")
        ctx.rename_file(src, dst)
        ctx.execute()
        assert not src.exists()
        assert dst.read_bytes() == b"result" and dst.stat().st_mtime_ns == mtime
