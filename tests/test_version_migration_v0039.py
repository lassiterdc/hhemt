"""V0039: finished HEC-RAS results take the published name, and what the toolkit then does with them.

No solver is compiled or started; the plan HDFs are written with the one attribute the migration reads.
"""

from __future__ import annotations

import importlib
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import h5py
import pytest

from hhemt import analysis as analysis_module
from hhemt import run_simulation
from hhemt.adapters import _hecras_names as names
from hhemt.adapters import launch_inputs, registry
from hhemt.adapters.base import CompletionVerdict
from hhemt.analysis import TRITONSWMM_analysis
from hhemt.run_simulation import run_launch_stages
from hhemt.scenario import TRITONSWMM_scenario
from hhemt.version_migration import runner, state
from hhemt.version_migration.exceptions import LayoutVersionError, MigrationConflictError
from tests.test_hecras2d_adapter import _resume_scenario
from tests.test_hecras_launch_phases import _hecras_launch_run, _StubPrepareAnalysis

pytestmark = pytest.mark.contract("hecras-layout-39")

v0039 = importlib.import_module("hhemt.version_migration.versions.V0039__hecras_published_results")

KEYS = ("hecras2d", "hecras2dloose", "hecras2dpipe")
FINISHED = "Unsteady Finished Successfully"


def _plan_hdf(path: Path, solution: str | None = FINISHED) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as hdf:
        summary = hdf.create_group("Results/Unsteady/Summary")
        if solution is not None:
            summary.attrs["Solution"] = solution.encode()


def _folder(root: Path, key: str) -> Path:
    return root / "sims" / "event_id.0" / registry.get(key).declare().output_dir


def _stamped(root: Path, version: int) -> Path:
    state.write_version_file(root, state.VersionState.fresh(version, "0.1.0"))
    return root


def _files(root: Path) -> dict[str, bytes]:
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def _judge_run(folder: Path):
    return SimpleNamespace(_scenario=SimpleNamespace(scen_paths=SimpleNamespace(sim_folder=folder.parent)))


def test_each_folder_and_a_member_is_listed_dry_renamed_on_apply_and_complete(tmp_path, capsys):
    root = _stamped(tmp_path / "analysis", 38)
    folders = [(key, _folder(root, key)) for key in KEYS]
    folders.append(("hecras2d", _folder(root / "members" / "member_0", "hecras2d")))
    for _key, folder in folders:
        _plan_hdf(names.tmp_hdf(folder))
    before = _files(root)

    runner.run_migration(root, target=39, apply=False)

    listed = capsys.readouterr().out
    assert _files(root) == before
    for _key, folder in folders:
        assert f"rename_file(src={str(names.tmp_hdf(folder))!r}" in listed

    runner.run_migration(root, target=39, apply=True)

    for key, folder in folders:
        assert names.solved_hdf(folder).is_file() and not names.tmp_hdf(folder).exists()
        adapter = registry.get(key)
        assert [adapter.judge_completion(_judge_run(folder), s) for s in (0, 1)] == [CompletionVerdict.COMPLETE] * 2
    migrated = _files(root)
    again = runner.run_migration(root, target=39, apply=True)
    assert again.migrations_applied == []
    assert _files(root) == migrated


def test_a_plan_that_is_not_a_finished_unrecorded_result_stays_and_is_reported(tmp_path, capsys):
    root = _stamped(tmp_path, 38)
    sims = root / "sims"
    unstable = names.tmp_hdf(sims / "a" / "out_hecras2d")
    _plan_hdf(unstable, "Unsteady Solver Failed")
    bare = names.tmp_hdf(sims / "b" / "out_hecras2d")
    _plan_hdf(bare, None)
    recorded = names.tmp_hdf(sims / "d" / "out_hecras2d")
    _plan_hdf(recorded)
    (recorded.parent / launch_inputs.RECORD_NAME).write_text("")

    runner.run_migration(root, target=39, apply=True)

    lines = capsys.readouterr().out.splitlines()
    for plan, reason in (
        (unstable, "Solution is 'Unsteady Solver Failed'"),
        (bare, "holds no Results/Unsteady/Summary Solution attribute"),
    ):
        assert plan.is_file() and not names.solved_hdf(plan.parent).exists()
        (line,) = [x for x in lines if str(plan) in x]
        assert reason in line
    assert recorded.is_file() and not names.solved_hdf(recorded.parent).exists()
    assert not [x for x in lines if str(recorded) in x]


@pytest.mark.parametrize("apply", [False, True], ids=["dry-run", "apply"])
def test_an_unreadable_plan_in_any_folder_refuses_before_any_rename_or_record(tmp_path, apply):
    root = _stamped(tmp_path / "analysis", 38)
    member = root / "members" / "member_0"
    finished, damaged = [], []
    for index, (tree, key) in enumerate((tree, key) for tree in (root, member) for key in KEYS):
        folder = _folder(tree, key)
        good = names.tmp_hdf(folder.parent.parent / "event_id.1" / folder.name)
        _plan_hdf(good)
        finished.append(good)
        bad = names.tmp_hdf(folder)
        bad.parent.mkdir(parents=True)
        bad.write_bytes(f"not an HDF file {index}".encode())
        damaged.append(bad)
    before = _files(root)

    with pytest.raises(MigrationConflictError) as caught:
        runner.run_migration(root, target=39, apply=apply)

    message = str(caught.value)
    assert all(f"{plan}: OSError" in message for plan in damaged)
    assert not any(str(plan) in message for plan in finished)
    assert "move it aside" in message and "migrate again" in message
    assert _files(root) == before

    for plan in damaged:
        _plan_hdf(plan)
    runner.run_migration(root, target=39, apply=True)

    assert all(names.solved_hdf(plan.parent).is_file() and not plan.exists() for plan in finished + damaged)


def test_every_unsearchable_folder_is_named_with_the_way_on(tmp_path):
    root = _stamped(tmp_path / "analysis", 38)
    output_folder = _folder(root, "hecras2d")
    event = _folder(root / "members" / "member_0", "hecras2d").parent
    finished = names.tmp_hdf(root / "sims" / "event_id.1" / output_folder.name)
    _plan_hdf(finished)
    for folder in (output_folder, event):
        folder.mkdir(parents=True)
        folder.chmod(0o000)
    try:
        with pytest.raises(MigrationConflictError) as caught:
            runner.run_migration(root, target=39, apply=True)
    finally:
        for folder in (output_folder, event):
            folder.chmod(0o755)

    message = str(caught.value)
    assert f"{output_folder}: PermissionError" in message and f"{event}: PermissionError" in message
    assert "migrate again" in message
    assert finished.is_file() and state.read_version_file(root).layout_version == 38


def test_a_chain_that_refuses_at_39_records_38_and_continues_from_there(tmp_path):
    root = _stamped(tmp_path, 37)
    plan = names.tmp_hdf(_folder(root, "hecras2d"))
    plan.parent.mkdir(parents=True)
    plan.write_bytes(b"not an HDF file")

    with pytest.raises(MigrationConflictError):
        runner.run_migration(root, target=39, apply=True)

    assert state.read_version_file(root).layout_version == 38
    plan.rename(plan.with_name("moved_aside"))
    again = runner.run_migration(root, target=39, apply=True)
    assert again.current_version == 38 and len(again.migrations_applied) == 1
    assert state.read_version_file(root).layout_version == 39


def test_prepare_launch_inputs_starts_no_stage_on_a_migrated_folder(tmp_path, monkeypatch):
    run, folder, _ = _hecras_launch_run(tmp_path, monkeypatch, flag=False, prepared=False)
    _plan_hdf(names.solved_hdf(folder))
    analysis_dir = tmp_path / "analysis"
    scenario = SimpleNamespace(event_id="evt-0", run=run, scen_paths=run._scenario.scen_paths)
    analysis = _StubPrepareAnalysis(analysis_dir, {0: scenario})
    monkeypatch.setattr(analysis_module, "TRITONSWMM_scenario", lambda event_iloc, a: a._scenarios[event_iloc])
    monkeypatch.setattr(run_simulation, "_spawn_stage_process", lambda *a: pytest.fail("a stage was started"))

    assert TRITONSWMM_analysis.prepare_launch_inputs(analysis, "hecras2d") is True

    record = json.loads((analysis_dir / "launch_inputs_prepared.json").read_text())
    assert record["scenarios"]["evt-0"] == {"scenario": "evt-0", "verdict": "COMPLETE", "files": {}}
    assert names.solved_hdf(folder).is_file()


@pytest.mark.parametrize("stamped", [True, False], ids=["stamped-38", "unstamped"])
def test_prepare_launch_inputs_refuses_an_unmigrated_tree_with_no_file_changed(tmp_path, stamped):
    root = tmp_path / "analysis"
    _plan_hdf(names.tmp_hdf(_folder(root, "hecras2d")))
    if stamped:
        _stamped(root, 38)
    before = _files(root)
    analysis = _StubPrepareAnalysis(root, {})

    with pytest.raises(LayoutVersionError):
        TRITONSWMM_analysis.prepare_launch_inputs(analysis, "hecras2d")

    assert _files(root) == before
    assert analysis.system_processed == 0 and analysis.scenarios_prepared == 0


def test_an_unstamped_member_tree_with_an_unrecorded_plan_is_not_stamped(tmp_path):
    _plan_hdf(names.tmp_hdf(_folder(tmp_path / "members" / "member_0", "hecras2dpipe")))

    with pytest.raises(LayoutVersionError):
        state.stamp_new_target(tmp_path, 39)

    assert not (tmp_path / "_version.json").exists()


def _forced(tmp_path, monkeypatch, *, flag):
    run, folder, _ = _hecras_launch_run(tmp_path, monkeypatch, flag=flag, prepared=False)
    run._scenario.get_log.return_value.force_rerun_pending.get.return_value = True
    _plan_hdf(names.solved_hdf(folder))
    return run, folder


def test_a_forced_launch_of_a_migrated_folder_prepares_again_without_the_manifest_requirement(tmp_path, monkeypatch):
    run, folder = _forced(tmp_path, monkeypatch, flag=False)

    prepare, _solve = registry.get("hecras2d").compose_launch(run, pickup_where_leftoff=False)

    assert "hecras_prepare.json" in prepare.arguments[1]
    assert not names.solved_hdf(folder).exists()


def test_a_forced_launch_of_a_migrated_folder_under_the_manifest_requirement_starts_no_solver(tmp_path, monkeypatch):
    monkeypatch.setattr(run_simulation, "image_stage_executable", lambda run, stage, model_type: stage.executable)
    run, folder = _forced(tmp_path, monkeypatch, flag=True)

    result = run_launch_stages(run, "hecras2d", wait=lambda proc, logfile, index: (proc.wait(), False), verbose=False)

    assert [stage.name for stage in result.stages] == ["prepare"]
    assert result.stages[0].returncode != 0
    assert not names.solved_hdf(folder).exists()


def test_a_changed_stamp_with_no_shared_build_raises_and_keeps_the_migrated_result(tmp_path):
    scenario, logs = _resume_scenario(tmp_path)
    TRITONSWMM_scenario._write_adapter_inputs(scenario, after_runoff=True)
    folder = tmp_path / "sim" / "out_hecras2d"
    _plan_hdf(names.solved_hdf(folder))
    logs["hecras2d"].inputs_stamp.set("the stamp of an earlier translator")
    shutil.rmtree(Path(scenario._system.cfg_system.system_directory) / "hecras")

    with pytest.raises(ValueError, match="shared build"):
        TRITONSWMM_scenario._reprepare_adapters_with_changed_inputs(scenario)

    assert names.solved_hdf(folder).is_file()


def test_the_migrations_and_the_state_checks_literals_are_the_names_their_owners_write():
    here = Path()
    output_dirs = {registry.get(key).declare().output_dir for key in KEYS}
    assert set(v0039._OUTPUT_DIRS) == set(state._HECRAS_OUTPUT_DIRS) == output_dirs
    assert v0039._PLAN_NAME == state._HECRAS_PLAN_NAME == names.tmp_hdf(here).name
    assert v0039._PUBLISHED_NAME == names.solved_hdf(here).name
    assert v0039._RECORD_NAME == state._HECRAS_RECORD_NAME == launch_inputs.RECORD_NAME
