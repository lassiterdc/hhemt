"""HEC-RAS launch phases: the prepare-only stage-0 operation and the launch-manifest guard.

No solver is compiled or started: the preparation and solve stages are exercised through stub preparation and
solver executables, through the adapter test double, and through injected spawn fakes.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from hhemt import analysis as analysis_module
from hhemt import run_simulation
from hhemt.adapters import _hecras_solve as solve
from hhemt.adapters import registry
from hhemt.adapters.base import CompletionVerdict
from hhemt.analysis import TRITONSWMM_analysis
from hhemt.exceptions import ConfigurationError, ProcessingError
from hhemt.run_plan import run_plan
from hhemt.run_simulation import run_launch_stages
from tests.adapter_double import double_adapter
from tests.adapter_double.double_launch import PREPARED_FILENAME
from tests.test_srun_command_construction import _make_run

pytestmark = [pytest.mark.contract("hecras-launch-phases"), pytest.mark.usefixtures("registered_double")]

COMPLETE = CompletionVerdict.COMPLETE
PREPARE_SHA, SOLVE_SHA = "a" * 64, "b" * 64
DOUBLE = double_adapter.DOUBLE_KEY
DOUBLE_LAUNCH = Path(__file__).with_name("adapter_double") / "double_launch.py"


def _entry(sha, engine_dir=None):
    return SimpleNamespace(sha256=sha, engine_dir=engine_dir, executable=None if engine_dir is None else "RasUnsteady")


def _images(engine_dir=None):
    return {"hecras2d": {"prepare": _entry(PREPARE_SHA), "solve": _entry(SOLVE_SHA, engine_dir=engine_dir)}}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_prepared(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "prepare_result.json").write_text(json.dumps({"steps": [{"ok": True}]}))
    for name in ("proj.p01.tmp.hdf", "proj.b01", "proj.x01", "proj.u01", "proj.g01.hdf"):
        (folder / name).write_bytes(b"x")
    _record(folder, registry.get("hecras2d").launch_input_names())


def _record(folder: Path, names) -> None:
    (folder / "launch_inputs.sha256").write_text("".join(f"{_sha256(folder / name)}  {name}\n" for name in names))


# --- compose_launch: flag false is today's chain; flag true refuses an unprepared storm -----------------------


def _hecras_compose_run(tmp_path, *, flag=None, prepared=False):
    folder = tmp_path / "sim" / "out_hecras2d"
    folder.mkdir(parents=True, exist_ok=True)
    if prepared:
        _write_prepared(folder)
    cfg = SimpleNamespace(n_omp_threads=2, hecras_threads=None)
    if flag is not None:
        cfg.hecras_solve_requires_launch_manifest = flag
    run = SimpleNamespace(
        _scenario=SimpleNamespace(scen_paths=SimpleNamespace(sim_folder=tmp_path / "sim")),
        _analysis=SimpleNamespace(
            cfg_analysis=cfg,
            _system=SimpleNamespace(cfg_system=SimpleNamespace(solver_images=_images())),
        ),
        _analysis_level_model_logfile=lambda key: tmp_path / "model.log",
    )
    return run, folder


def test_flag_false_composes_todays_hecras_stages_byte_for_byte(tmp_path):
    absent, _ = _hecras_compose_run(tmp_path, flag=None)
    explicit_false, _ = _hecras_compose_run(tmp_path, flag=False)
    adapter = registry.get("hecras2d")

    without_flag = adapter.compose_launch(absent, pickup_where_leftoff=False)
    with_false = adapter.compose_launch(explicit_false, pickup_where_leftoff=False)

    assert with_false == without_flag
    assert [stage.name for stage in with_false] == ["prepare", "solve"]
    assert "hecras_prepare.json" in with_false[0].arguments[1]
    assert "RasUnsteady" in with_false[1].arguments[1]
    assert "launch_manifest" not in with_false[0].arguments[1]
    assert "launch_manifest" not in with_false[1].arguments[1]


def test_flag_true_unprepared_storm_gets_a_refusal_stage_and_the_manifest_solve_check(tmp_path):
    run, _ = _hecras_compose_run(tmp_path, flag=True, prepared=False)
    stages = registry.get("hecras2d").compose_launch(run, pickup_where_leftoff=False)

    assert [stage.name for stage in stages] == ["prepare", "solve"]
    assert "REFUSED: launch stage 0 (prepare) is not COMPLETE" in stages[0].arguments[1]
    assert "hecras_prepare.json" not in stages[0].arguments[1]
    assert "sha256sum -c launch_manifest.sha256" in stages[1].arguments[1]
    assert "RasUnsteady" in stages[1].arguments[1]


def test_unprepared_storm_refuses_at_stage_0_through_the_stage_loop(tmp_path, monkeypatch):
    monkeypatch.setattr(run_simulation, "image_stage_executable", lambda run, stage, model_type: stage.executable)
    run, _, _ = _hecras_launch_run(tmp_path, monkeypatch, flag=True, prepared=False)
    spawned: list[list[str]] = []

    class Proc:
        def wait(self):
            return 1

    def spawn(cmd, env, lf):
        spawned.append(cmd)
        return Proc()

    result = run_launch_stages(
        run, "hecras2d", wait=lambda proc, logfile, index: (proc.wait(), False), spawn=spawn, verbose=False
    )

    assert len(spawned) == 1
    assert "REFUSED: launch stage 0 (prepare) is not COMPLETE" in spawned[0][2]
    assert "RasUnsteady" not in spawned[0][2]
    assert result is not None and [stage.name for stage in result.stages] == ["prepare"]
    assert result.last.verdict is not COMPLETE


# --- solve_stage_script: manifest check before the solver, absent/changed/superseded refused ------------------


def _stub_solver(tmp_path: Path) -> tuple[Path, Path]:
    engine = tmp_path / "engine"
    engine.mkdir()
    marker = tmp_path / "solver_ran"
    exe = engine / "RasUnsteady"
    exe.write_text(f"#!/bin/sh\ntouch {marker}\nexit 0\n")
    exe.chmod(0o755)
    return engine, marker


def _manifest(folder: Path, names: list[str]) -> Path:
    path = folder / "launch_manifest.sha256"
    path.write_text("".join(f"{_sha256(folder / name)}  {name}\n" for name in names))
    return path


def _run_solve_script(folder: Path, engine: Path) -> subprocess.CompletedProcess:
    script = solve.solve_stage_script(folder, str(engine), 1, require_launch_manifest=True)
    return subprocess.run(["bash", "-c", script], capture_output=True, text=True)


def test_solve_stage_script_without_the_flag_is_todays_script_and_needs_no_manifest(tmp_path):
    folder = tmp_path / "event"
    folder.mkdir()
    (folder / "proj.p01.tmp.hdf").write_bytes(b"plan")
    engine, marker = _stub_solver(tmp_path)

    default_script = solve.solve_stage_script(folder, str(engine), 1)
    assert default_script == solve.solve_stage_script(folder, str(engine), 1, require_launch_manifest=False)
    assert "launch_manifest" not in default_script

    done = subprocess.run(["bash", "-c", default_script], capture_output=True, text=True)
    assert done.returncode == 0
    assert marker.exists()


def test_solve_stage_manifest_check_refuses_absent_changed_and_superseded_inputs(tmp_path):
    folder = tmp_path / "event"
    folder.mkdir()
    (folder / "proj.p01.tmp.hdf").write_bytes(b"plan")
    (folder / "proj.u01").write_bytes(b"unsteady")
    (folder / "launch_release.json").write_text(json.dumps({"release_id": "r1"}))
    engine, marker = _stub_solver(tmp_path)

    # Absent manifest refuses before the solver starts.
    refused = _run_solve_script(folder, engine)
    assert refused.returncode != 0
    assert "REFUSED: launch_manifest.sha256" in refused.stderr + refused.stdout
    assert not marker.exists()

    # Matching manifest lets the stub solver run.
    _manifest(folder, ["proj.u01", "launch_release.json"])
    allowed = _run_solve_script(folder, engine)
    assert allowed.returncode == 0
    assert marker.exists()
    marker.unlink()

    # A changed proj.u01 is refused before the solver.
    (folder / "proj.u01").write_bytes(b"changed after the launch gate")
    changed = _run_solve_script(folder, engine)
    assert changed.returncode != 0
    assert not marker.exists()

    # A manifest naming a superseded launch_release.json is refused before the solver.
    _manifest(folder, ["proj.u01", "launch_release.json"])
    (folder / "launch_release.json").write_text(json.dumps({"release_id": "r2"}))
    superseded = _run_solve_script(folder, engine)
    assert superseded.returncode != 0
    assert not marker.exists()


# --- run_launch_stages: a prepared storm solves once without preparation, files byte-identical ---------------


def _hecras_launch_run(tmp_path, monkeypatch, *, flag, prepared, engine_dir=None):
    run = _make_run("serial", n_mpi_procs=1, n_omp_threads=1)
    cfg = run._analysis.cfg_analysis
    cfg.multi_sim_run_method = "local"
    cfg.execution_environment = "native"
    cfg.hecras_solve_requires_launch_manifest = flag
    cfg.hecras_threads = None
    run._analysis.cfg_hpc_system.container = None
    run._analysis._system.cfg_system.solver_images = _images(engine_dir=engine_dir)
    run._scenario.scen_paths.sim_folder = tmp_path / "sim"
    run._scenario.model_run_completed.side_effect = run.model_run_completed
    logfile = tmp_path / "model.log"
    monkeypatch.setattr(run, "_analysis_level_model_logfile", lambda key: logfile)
    folder = tmp_path / "sim" / "out_hecras2d"
    folder.mkdir(parents=True, exist_ok=True)
    if prepared:
        _write_prepared(folder)
    return run, folder, logfile


def test_prepared_storm_starts_solver_once_without_preparation_and_keeps_files_identical(tmp_path, monkeypatch):
    monkeypatch.setattr(run_simulation, "image_stage_executable", lambda run, stage, model_type: stage.executable)
    run, folder, _ = _hecras_launch_run(tmp_path, monkeypatch, flag=True, prepared=True)
    _manifest(folder, ["proj.u01", "prepare_result.json", "proj.p01.tmp.hdf"])
    before = {path.name: _sha256(path) for path in folder.iterdir() if path.name != "launch_manifest.sha256"}
    spawned: list[list[str]] = []

    class Proc:
        def wait(self):
            return 0

    def spawn(cmd, env, lf):
        spawned.append(cmd)
        return Proc()

    result = run_launch_stages(
        run, "hecras2d", wait=lambda proc, logfile, index: (proc.wait(), False), spawn=spawn, verbose=False
    )

    assert len(spawned) == 1
    assert "sha256sum -c launch_manifest.sha256" in spawned[0][2]
    assert "RasUnsteady" in spawned[0][2]
    assert "hecras_prepare.json" not in spawned[0][2]
    assert result is not None and [stage.index for stage in result.stages] == [1]
    assert {path.name: _sha256(path) for path in folder.iterdir() if path.name != "launch_manifest.sha256"} == before


# --- run_launch_stages: stop_after_stage default and stage-0-only --------------------------------------------


@pytest.fixture
def double_chain_run(tmp_path, monkeypatch):
    monkeypatch.setattr(double_adapter.DoubleAdapter, "stage_count", lambda self, run: 2, raising=False)
    monkeypatch.setattr(run_simulation, "image_stage_executable", lambda run, stage, model_type: stage.executable)
    run = _make_run("serial", n_mpi_procs=1, n_omp_threads=1)
    run._analysis.cfg_hpc_system.container = None
    run.scenario = double_adapter.DoubleScenario(root=tmp_path / "scenario")
    run.scenario.root.mkdir()
    double_adapter.DoubleAdapter().build_inputs(run.scenario)
    run._scenario.model_run_completed.side_effect = run.model_run_completed
    logfile = tmp_path / "model.log"
    monkeypatch.setattr(run, "_analysis_level_model_logfile", lambda key: logfile)
    return run


def test_stop_after_stage_none_runs_todays_chain_on_a_two_stage_stub(double_chain_run):
    result = run_launch_stages(
        double_chain_run,
        DOUBLE,
        wait=lambda proc, logfile, index: (proc.wait(), False),
        verbose=False,
    )
    assert result is not None and result.completed
    assert [stage.name for stage in result.stages] == ["prepare", "solve"]
    assert double_chain_run.scenario.done_marker.exists()


def test_stop_after_stage_none_runs_a_one_stage_stub_chain(tmp_path, monkeypatch):
    logfile = tmp_path / "model.log"

    class Run:
        launch_stage_index = 0
        launch_stage_names = ("only",)
        _scenario = SimpleNamespace(
            event_iloc=0,
            get_log=lambda key: SimpleNamespace(force_rerun_pending=SimpleNamespace(get=lambda: False)),
        )

        def __init__(self):
            self.prepared = False

        def prepare_simulation_command(self, **kwargs):
            if self.prepared:
                return None
            self.prepared = True
            return ["x"], {}, logfile, 0

    adapter = SimpleNamespace(judge_completion=lambda run, stage: COMPLETE)
    monkeypatch.setattr(run_simulation.registry, "get", lambda key: adapter)
    spawned = []

    class Proc:
        def wait(self):
            return 0

    def spawn(cmd, env, lf):
        spawned.append(cmd)
        return Proc()

    result = run_launch_stages(
        Run(), "stub", wait=lambda proc, logfile, index: (proc.wait(), False), spawn=spawn, verbose=False
    )
    assert result is not None and result.completed
    assert len(spawned) == 1


def test_stop_after_stage_zero_runs_only_stage_zero_and_skips_an_already_prepared_storm(double_chain_run):
    run = double_chain_run
    result = run_launch_stages(
        run,
        DOUBLE,
        wait=lambda proc, logfile, index: (proc.wait(), False),
        stop_after_stage=0,
        verbose=False,
    )
    assert result is not None
    assert [stage.name for stage in result.stages] == ["prepare"]
    assert not result.completed
    assert run.scenario.prepared_marker.exists()
    assert not run.scenario.done_marker.exists()
    prepared_before = run.scenario.prepared_marker.stat().st_mtime_ns

    again = run_launch_stages(
        run,
        DOUBLE,
        wait=lambda proc, logfile, index: (proc.wait(), False),
        stop_after_stage=0,
        verbose=False,
    )
    assert again is None
    assert run.scenario.prepared_marker.stat().st_mtime_ns == prepared_before
    assert not run.scenario.done_marker.exists()


# --- prepare_launch_inputs -----------------------------------------------------------------------------------


class _WriteField:
    def __init__(self, value):
        self.value = value
        self.writes = []

    def get(self):
        return self.value

    def set(self, value):
        self.writes.append(value)
        self.value = value


class _ScenarioLog:
    def __init__(self):
        self.force_rerun_pending = _WriteField(False)
        self.simulation_completed = _WriteField(False)
        self.consecutive_terminal_failures = _WriteField(0)


class _StubPrepareRun:
    def __init__(self, scenario, logfile):
        self.scenario = scenario
        self.logfile = logfile
        self.log = _ScenarioLog()
        self.launch_stage_index = 0
        self.launch_stage_names = ("prepare", "solve")
        self._scenario = SimpleNamespace(event_iloc=0, get_log=lambda key: self.log)

    def prepare_simulation_command(self, *, stage=None, **kwargs):
        if stage is None and self.scenario.prepared_marker.exists():
            return None
        self.launch_stage_index = 0 if stage is None else stage
        cmd = [sys.executable, str(DOUBLE_LAUNCH), str(self.scenario.root), "prepare"]
        return cmd, {}, self.logfile, 0

    def model_run_completed(self, model_type):
        adapter = registry.get(model_type)
        return all(adapter.judge_completion(self, stage) is COMPLETE for stage in range(2))


class _StubPrepareAnalysis:
    def __init__(self, analysis_dir, scenarios):
        self.analysis_paths = SimpleNamespace(analysis_dir=analysis_dir)
        self.df_sims = pd.DataFrame(index=list(scenarios))
        self._scenarios = scenarios
        self.system_processed = 0
        self.scenarios_prepared = 0
        self._system = SimpleNamespace(process_system_level_inputs=self._process)

    def _process(self, **kwargs):
        self.system_processed += 1

    def run_prepare_scenarios_serially(self, **kwargs):
        self.scenarios_prepared += 1

    def _event_is_removed(self, event_iloc):
        return False

    def _retrieve_weather_indexer_using_integer_index(self, index):
        return {"event_id": str(index)}


def _prepare_harness(tmp_path, monkeypatch, *, fail_event_iloc=None):
    monkeypatch.setattr(double_adapter.DoubleAdapter, "stage_count", lambda self, run: 2, raising=False)
    analysis_dir = tmp_path / "analysis"
    analysis_dir.mkdir()
    scenarios = {}
    for event_iloc in (0, 1):
        root = tmp_path / f"scenario_{event_iloc}"
        root.mkdir()
        double_scenario = double_adapter.DoubleScenario(root=root)
        double_adapter.DoubleAdapter().build_inputs(double_scenario)
        logfile = tmp_path / f"model_{event_iloc}.log"
        run = _StubPrepareRun(double_scenario, logfile)
        scenarios[event_iloc] = SimpleNamespace(
            event_id=f"evt-{event_iloc}",
            run=run,
            scen_paths=SimpleNamespace(sim_folder=root),
            log=run.log,
        )
    analysis = _StubPrepareAnalysis(analysis_dir, scenarios)
    monkeypatch.setattr(analysis_module, "TRITONSWMM_scenario", lambda event_iloc, a: a._scenarios[event_iloc])
    spawned: list[list[str]] = []

    class Proc:
        def __init__(self, rc):
            self.rc = rc

        def wait(self):
            return self.rc

    def fake_spawn(cmd, env, lf):
        spawned.append(cmd)
        root = Path(cmd[-2])
        rc = 0
        if fail_event_iloc is not None and root == scenarios[fail_event_iloc].run.scenario.root:
            rc = 1
        else:
            (root / PREPARED_FILENAME).write_text("prepared\n")
            _record(root, registry.get(DOUBLE).launch_input_names())
        return Proc(rc)

    monkeypatch.setattr(run_simulation, "_spawn_stage_process", fake_spawn)
    return analysis, scenarios, spawned


def test_prepare_launch_inputs_prepares_every_scenario_without_marking_simulation_complete(tmp_path, monkeypatch):
    analysis, scenarios, spawned = _prepare_harness(tmp_path, monkeypatch)

    assert TRITONSWMM_analysis.prepare_launch_inputs(analysis, DOUBLE) is True

    assert analysis.system_processed == 1
    assert analysis.scenarios_prepared == 1
    assert len(spawned) == 2
    assert all(cmd[-1] == "prepare" for cmd in spawned)
    record = json.loads((analysis.analysis_paths.analysis_dir / "launch_inputs_prepared.json").read_text())
    assert record["model_type"] == DOUBLE
    assert set(record["scenarios"]) == {"evt-0", "evt-1"}
    for scenario_id, entry in record["scenarios"].items():
        assert entry["scenario"] == scenario_id
        assert entry["verdict"] == "COMPLETE"
        root = scenarios[int(scenario_id[-1])].run.scenario.root
        assert entry["files"] == {name: _sha256(root / name) for name in ("double_inputs.json", "prepared.txt")}
    for scenario in scenarios.values():
        log = scenario.log
        assert log.simulation_completed.get() is False and log.simulation_completed.writes == []
        assert log.consecutive_terminal_failures.get() == 0 and log.consecutive_terminal_failures.writes == []
        assert scenario.run.model_run_completed(DOUBLE) is False
    assert not list(analysis.analysis_paths.analysis_dir.rglob("*.flag"))


def test_prepare_launch_inputs_runs_with_the_flag_on_before_any_release_record(tmp_path, monkeypatch):
    analysis, _, _ = _prepare_harness(tmp_path, monkeypatch)
    analysis.cfg_analysis = SimpleNamespace(adapter_keys=[DOUBLE], hecras_solve_requires_launch_manifest=True)
    assert not (analysis.analysis_paths.analysis_dir / "launch_release.json").exists()

    assert TRITONSWMM_analysis.prepare_launch_inputs(analysis, DOUBLE) is True

    record = json.loads((analysis.analysis_paths.analysis_dir / "launch_inputs_prepared.json").read_text())
    assert set(record["scenarios"]) == {"evt-0", "evt-1"}
    assert not (analysis.analysis_paths.analysis_dir / "launch_release.json").exists()


def test_prepare_launch_inputs_raises_naming_the_failed_scenario(tmp_path, monkeypatch):
    analysis, _, _ = _prepare_harness(tmp_path, monkeypatch, fail_event_iloc=1)

    with pytest.raises(ProcessingError, match="evt-1"):
        TRITONSWMM_analysis.prepare_launch_inputs(analysis, DOUBLE)

    record = json.loads((analysis.analysis_paths.analysis_dir / "launch_inputs_prepared.json").read_text())
    assert record["scenarios"]["evt-0"]["verdict"] == "COMPLETE"
    assert record["scenarios"]["evt-1"]["verdict"] != "COMPLETE"


# --- run_plan: the release gate ------------------------------------------------------------------------------


class _PlanAnalysis:
    def __init__(self, analysis_dir: Path, *, flag: bool, n: int = 6):
        self.analysis_paths = SimpleNamespace(analysis_dir=analysis_dir)
        self.cfg_analysis = SimpleNamespace(adapter_keys=[DOUBLE], hecras_solve_requires_launch_manifest=flag)
        self.df_sims = pd.DataFrame(index=list(range(n)))

    def _retrieve_weather_indexer_using_integer_index(self, index: int) -> dict:
        return {"event_id": str(index)}


def test_run_plan_without_the_flag_matches_todays_plan(tmp_path):
    plan = run_plan(_PlanAnalysis(tmp_path, flag=False))
    assert plan.scenario_ids == ("event_id.0", "event_id.1", "event_id.2", "event_id.3", "event_id.4", "event_id.5")
    assert plan.held_scenario_ids == ()
    assert len(plan) == 6


def test_run_plan_with_the_flag_plans_only_released_scenarios_and_reports_held(tmp_path):
    (tmp_path / "launch_release.json").write_text(
        json.dumps(
            {
                "release_id": "release-1",
                "release_record_sha256": "0" * 64,
                "released_scenario_ids": ["event_id.0"],
            }
        )
    )
    plan = run_plan(_PlanAnalysis(tmp_path, flag=True))

    assert plan.scenario_ids == ("event_id.0",)
    assert plan.held_scenario_ids == ("event_id.1", "event_id.2", "event_id.3", "event_id.4", "event_id.5")
    assert plan.all_scenario_ids == (
        "event_id.0",
        "event_id.1",
        "event_id.2",
        "event_id.3",
        "event_id.4",
        "event_id.5",
    )
    assert [(entry.scenario_id, entry.adapter_key) for entry in plan] == [("event_id.0", DOUBLE)]


def test_run_plan_with_the_flag_refuses_an_absent_release_record(tmp_path):
    with pytest.raises(ConfigurationError, match="launch release"):
        run_plan(_PlanAnalysis(tmp_path, flag=True))


# --- hecras2dpipe route wine refuses to launch and refuses the prepare operation -----------------------------


@pytest.mark.parametrize("flag", [False, True])
def test_wine_route_refuses_to_launch_and_changes_no_file(tmp_path, flag):
    from hhemt.adapters.hecras2dpipe import Hecras2dPipeAdapter

    _write_prepared(tmp_path / "sim" / "out_hecras2dpipe")
    run = SimpleNamespace(
        _analysis=SimpleNamespace(
            cfg_analysis=SimpleNamespace(
                n_omp_threads=2, hecras_threads=None, hecras_solve_requires_launch_manifest=flag
            ),
            _system=SimpleNamespace(cfg_system=SimpleNamespace(solver_images={"hecras2dpipe": _images()["hecras2d"]})),
        ),
        _scenario=SimpleNamespace(scen_paths=SimpleNamespace(sim_folder=tmp_path / "sim")),
        _analysis_level_model_logfile=lambda key: tmp_path / "model.log",
    )
    before = {path: path.read_bytes() if path.is_file() else None for path in tmp_path.rglob("*")}
    with pytest.raises(ConfigurationError, match="completion contract"):
        Hecras2dPipeAdapter("wine").compose_launch(run, pickup_where_leftoff=False)
    assert {path: path.read_bytes() if path.is_file() else None for path in tmp_path.rglob("*")} == before


def test_wine_route_refuses_prepare_launch_inputs(monkeypatch):
    from hhemt.adapters.hecras2dpipe import Hecras2dPipeAdapter

    monkeypatch.setattr(registry, "get", lambda key: Hecras2dPipeAdapter("wine"))
    with pytest.raises(ConfigurationError, match="wine"):
        TRITONSWMM_analysis.prepare_launch_inputs(object(), "hecras2dpipe")
