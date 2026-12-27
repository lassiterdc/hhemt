"""Independent review of the prepare operation and the launch-manifest guard.

No solver is compiled or started: stage processes are injected spawn fakes and the adapter test double.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from hhemt import experiment_definition
from hhemt.config import reprex_taxonomy
from hhemt.exceptions import ConfigurationError
from hhemt.run_plan import run_plan
from hhemt.run_simulation import run_launch_stages
from hhemt.sensitivity_classes import FIELD_PRODUCTS
from tests.test_hecras_launch_phases import DOUBLE, _hecras_launch_run

pytestmark = pytest.mark.contract("hecras-launch-phases")

FLAG = "hecras_solve_requires_launch_manifest"


class _Proc:
    def __init__(self, rc=0):
        self.rc = rc

    def wait(self):
        return self.rc


def _stage0_only(run, spawned, rc=0):
    def spawn(cmd, env, lf):
        spawned.append(cmd)
        return _Proc(rc)

    return run_launch_stages(
        run,
        "hecras2d",
        wait=lambda proc, logfile, index: (proc.wait(), False),
        spawn=spawn,
        stop_after_stage=0,
        verbose=False,
    )


# --- registration of the new analysis field (a previous chunk missed this) ------------------------------------


def test_new_analysis_field_is_bucketed_and_classified():
    assert reprex_taxonomy._FIELD_BUCKET[FLAG] == "experiment"
    assert f"analysis.{FLAG}" in FIELD_PRODUCTS


# --- stop_after_stage: the stage-0-only run starts the preparation stage and nothing after it ---------------


def test_stage_zero_only_run_with_the_flag_off_spawns_only_the_preparation_script(tmp_path, monkeypatch):
    run, _, _ = _hecras_launch_run(tmp_path, monkeypatch, flag=False, prepared=False)
    spawned: list[list[str]] = []

    result = _stage0_only(run, spawned)

    assert len(spawned) == 1
    assert "hecras_prepare.json" in spawned[0][2]
    assert "RasUnsteady" not in spawned[0][2]
    assert result is not None and [stage.name for stage in result.stages] == ["prepare"]


def test_stage_zero_only_run_on_a_prepared_storm_starts_nothing(tmp_path, monkeypatch):
    run, _, _ = _hecras_launch_run(tmp_path, monkeypatch, flag=False, prepared=True)
    spawned: list[list[str]] = []

    assert _stage0_only(run, spawned) is None
    assert spawned == []


# --- DR-1: the prepare operation must actually prepare under the production config (flag true) -----------------


def test_prepare_stage_under_the_manifest_flag_runs_the_real_preparation_not_the_refusal(tmp_path, monkeypatch):
    """Norfolk's config sets the flag true; --prepare-launch-inputs runs on that same config and must prepare.

    compose_launch swaps stage 0 for a refusal script whenever the flag is true and stage 0 is not COMPLETE; the
    prepare operation reaches stage 0 of exactly such a storm, so unless the operation is distinguished from a
    solve it can never prepare anything under the production config.
    """
    run, _, _ = _hecras_launch_run(tmp_path, monkeypatch, flag=True, prepared=False)
    spawned: list[list[str]] = []

    _stage0_only(run, spawned)

    assert len(spawned) == 1
    assert "REFUSED" not in spawned[0][2]
    assert "hecras_prepare.json" in spawned[0][2]


# --- run_plan: the release gate ------------------------------------------------------------------------------


class _PlanAnalysis:
    def __init__(self, analysis_dir: Path, *, flag: bool, n: int = 3):
        self.analysis_paths = SimpleNamespace(analysis_dir=analysis_dir)
        self.cfg_analysis = SimpleNamespace(adapter_keys=[DOUBLE], **{FLAG: flag})
        self.df_sims = pd.DataFrame(index=list(range(n)))

    def _retrieve_weather_indexer_using_integer_index(self, index: int) -> dict:
        return {"event_id": str(index)}


def _release(tmp_path, payload):
    (tmp_path / "launch_release.json").write_text(json.dumps(payload))


@pytest.mark.usefixtures("registered_double")
def test_release_naming_an_unknown_scenario_holds_everything_and_all_ids_stay_whole(tmp_path):
    _release(tmp_path, {"released_scenario_ids": ["event_id.99"]})

    plan = run_plan(_PlanAnalysis(tmp_path, flag=True))

    assert plan.scenario_ids == ()
    assert plan.held_scenario_ids == ("event_id.0", "event_id.1", "event_id.2")
    assert plan.all_scenario_ids == ("event_id.0", "event_id.1", "event_id.2")
    assert list(plan) == []


@pytest.mark.usefixtures("registered_double")
def test_release_of_every_scenario_holds_none(tmp_path):
    _release(tmp_path, {"released_scenario_ids": ["event_id.2", "event_id.0", "event_id.1"]})

    plan = run_plan(_PlanAnalysis(tmp_path, flag=True))

    assert plan.scenario_ids == ("event_id.0", "event_id.1", "event_id.2")
    assert plan.held_scenario_ids == ()


@pytest.mark.parametrize(
    "payload",
    [["event_id.0"], {"released_scenario_ids": "event_id.0"}, {"released_scenario_ids": [0]}, {}],
)
@pytest.mark.usefixtures("registered_double")
def test_a_malformed_release_record_is_refused_not_read_as_all_held(tmp_path, payload):
    _release(tmp_path, payload)

    with pytest.raises(ConfigurationError, match="released_scenario_ids"):
        run_plan(_PlanAnalysis(tmp_path, flag=True))


@pytest.mark.usefixtures("registered_double")
def test_flag_off_ignores_an_absent_or_present_release_record(tmp_path):
    absent = run_plan(_PlanAnalysis(tmp_path, flag=False))
    _release(tmp_path, {"released_scenario_ids": []})
    present = run_plan(_PlanAnalysis(tmp_path, flag=False))

    assert absent.scenario_ids == present.scenario_ids == ("event_id.0", "event_id.1", "event_id.2")
    assert absent.held_scenario_ids == present.held_scenario_ids == ()


# --- the CLI path: a dry run writes nothing -------------------------------------------------------------------


def test_dry_run_with_prepare_launch_inputs_prepares_nothing(tmp_path, monkeypatch):
    """`run-experiment --dry-run` is documented as "Plan only; write nothing"; prepare writes inputs and a record."""
    prepared: list[str] = []
    analysis = SimpleNamespace(
        cfg_analysis=SimpleNamespace(adapter_keys=["hecras2d"]),
        df_sims=pd.DataFrame(index=[0]),
        prepare_launch_inputs=lambda model_type, verbose=False: prepared.append(model_type) or True,
    )
    monkeypatch.setattr(
        experiment_definition, "load_experiment_definition", lambda d: SimpleNamespace(toolkit_pin=None)
    )
    monkeypatch.setattr(experiment_definition, "_verify_toolkit_pin_sdist", lambda *a, **k: None)
    monkeypatch.setattr(experiment_definition, "resolve_overrides", lambda *a, **k: [])
    monkeypatch.setattr(
        experiment_definition, "build_case_from_definition", lambda *a, **k: SimpleNamespace(analysis=analysis)
    )

    experiment_definition.run_experiment(tmp_path, "local", dry_run=True, prepare_launch_inputs=True)

    assert prepared == []


# --- --prepare-launch-inputs-model: one adapter of a multi-adapter analysis (G35 Q1) ---------------------------

COMBINED = ["hecras2dpipe", "tritonswmm"]


def _prepare_seams(monkeypatch, adapter_keys: list[str]) -> dict[str, list]:
    """Stub the definition load, the pin check, the override gate and the build; record what each saw."""
    seen: dict[str, list] = {"prepared": [], "pin_checked": [], "gated": []}
    analysis = SimpleNamespace(
        cfg_analysis=SimpleNamespace(adapter_keys=list(adapter_keys)),
        df_sims=pd.DataFrame(index=[0]),
        prepare_launch_inputs=lambda model_type, verbose=False: seen["prepared"].append(model_type) or True,
    )
    monkeypatch.setattr(
        experiment_definition, "load_experiment_definition", lambda d: SimpleNamespace(toolkit_pin="pin")
    )
    monkeypatch.setattr(
        experiment_definition, "_verify_toolkit_pin_sdist", lambda pin, **k: seen["pin_checked"].append(pin)
    )
    monkeypatch.setattr(experiment_definition, "resolve_overrides", lambda *a, **k: seen["gated"].append(True) or [])
    monkeypatch.setattr(
        experiment_definition, "build_case_from_definition", lambda *a, **k: SimpleNamespace(analysis=analysis)
    )
    return seen


def test_a_named_model_of_a_combined_analysis_is_the_only_one_prepared_after_the_pin_and_override_checks(
    tmp_path, monkeypatch
):
    seen = _prepare_seams(monkeypatch, COMBINED)
    result = experiment_definition.run_experiment(
        tmp_path, "local", prepare_launch_inputs=True, prepare_launch_inputs_model="hecras2dpipe"
    )
    assert seen == {"prepared": ["hecras2dpipe"], "pin_checked": ["pin"], "gated": [True]}
    assert result.success and "hecras2dpipe" in result.message


def test_a_combined_analysis_without_a_named_model_is_refused_naming_the_option_and_the_listed_keys(
    tmp_path, monkeypatch
):
    seen = _prepare_seams(monkeypatch, COMBINED)
    with pytest.raises(ConfigurationError, match="--prepare-launch-inputs-model must name") as refused:
        experiment_definition.run_experiment(tmp_path, "local", prepare_launch_inputs=True)
    assert all(key in str(refused.value) for key in COMBINED)
    assert seen["prepared"] == []


def test_an_unknown_model_key_is_refused_as_unregistered(tmp_path, monkeypatch):
    seen = _prepare_seams(monkeypatch, COMBINED)
    with pytest.raises(ConfigurationError, match="'hecras2dpip' is not an adapter key the toolkit registers"):
        experiment_definition.run_experiment(
            tmp_path, "local", prepare_launch_inputs=True, prepare_launch_inputs_model="hecras2dpip"
        )
    assert seen["prepared"] == []


def test_a_registered_model_key_the_analysis_does_not_list_is_refused_as_unlisted(tmp_path, monkeypatch):
    from hhemt.adapters import registry

    unlisted = next(key for key in registry.keys() if key not in COMBINED)
    seen = _prepare_seams(monkeypatch, COMBINED)
    with pytest.raises(ConfigurationError, match=f"'{unlisted}' is not listed by this analysis"):
        experiment_definition.run_experiment(
            tmp_path, "local", prepare_launch_inputs=True, prepare_launch_inputs_model=unlisted
        )
    assert seen["prepared"] == []


@pytest.mark.parametrize("named", [None, "hecras2dpipe"], ids=["omitted", "naming-the-one-listed"])
def test_a_single_adapter_analysis_prepares_its_adapter_with_or_without_the_option(tmp_path, monkeypatch, named):
    seen = _prepare_seams(monkeypatch, ["hecras2dpipe"])
    experiment_definition.run_experiment(
        tmp_path, "local", prepare_launch_inputs=True, prepare_launch_inputs_model=named
    )
    assert seen["prepared"] == ["hecras2dpipe"]


def test_a_single_adapter_analysis_refuses_an_option_naming_another_key(tmp_path, monkeypatch):
    seen = _prepare_seams(monkeypatch, ["hecras2dpipe"])
    with pytest.raises(ConfigurationError, match="'tritonswmm' is not listed by this analysis"):
        experiment_definition.run_experiment(
            tmp_path, "local", prepare_launch_inputs=True, prepare_launch_inputs_model="tritonswmm"
        )
    assert seen["prepared"] == []


def test_the_model_option_without_prepare_launch_inputs_is_refused_before_anything_is_loaded(tmp_path, monkeypatch):
    seen = _prepare_seams(monkeypatch, COMBINED)

    def _load(_dir):
        raise AssertionError("the definition must not be loaded")

    monkeypatch.setattr(experiment_definition, "load_experiment_definition", _load)
    with pytest.raises(ConfigurationError, match="--prepare-launch-inputs was not given"):
        experiment_definition.run_experiment(tmp_path, "local", prepare_launch_inputs_model="hecras2dpipe")
    assert seen == {"prepared": [], "pin_checked": [], "gated": []}


@pytest.fixture(autouse=True)
def _stub_stage_image(monkeypatch):
    """The stub solver images name no file; a stage runs as its own executable."""
    from hhemt import run_simulation

    monkeypatch.setattr(run_simulation, "image_stage_executable", lambda run, stage, model_type: stage.executable)


def test_a_solve_launch_on_a_run_object_that_was_just_prepared_still_refuses_the_unprepared_storm(
    tmp_path, monkeypatch
):
    """The prepare-only marker must not leak from a stage-0 call into the next solve launch on the same run."""
    run, folder, _ = _hecras_launch_run(tmp_path, monkeypatch, flag=True, prepared=False)
    spawned: list[list[str]] = []

    _stage0_only(run, spawned)

    def spawn(cmd, env, lf):
        spawned.append(cmd)
        return _Proc(1)

    run_launch_stages(
        run, "hecras2d", wait=lambda proc, logfile, index: (proc.wait(), False), spawn=spawn, verbose=False
    )

    assert "hecras_prepare.json" in spawned[0][2]
    assert "REFUSED" in spawned[1][2]
    assert "RasUnsteady" not in spawned[1][2]
