"""Reviewer instruments for chunk 3b.2 (the run plan and the capability preflight, DR-12, AC-4.2).

Local-workstation-safe: stand-in analyses and source walks only; no solver, no compile, no simulation. They ask what the
coder's tests could still miss: a plan ordered by the user's list rather than by registration, a removed
scenario in the ``pending`` state, an unregistered key reaching a family lookup with a keep list stated, the
``--model`` check reading a registry other than the live one, and a DR-12 reader that still enumerates adapters.
"""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from hhemt.adapters import registry
from hhemt.exceptions import CLIValidationError
from hhemt.run_plan import run_plan
from hhemt.scenario_records import write_scenario_record
from hhemt.validation import ValidationResult, _validate_model_selection, _validate_timeseries_keep

SRC = Path(__file__).resolve().parents[1] / "src" / "hhemt"
_EVENTS = [{"event_id": "1"}, {"event_id": "2"}, {"event_id": "3"}]


class _Analysis:
    """The attributes ``run_plan`` reads."""

    def __init__(self, analysis_dir: Path, keys: list[str]) -> None:
        self.analysis_paths = SimpleNamespace(analysis_dir=Path(analysis_dir))
        self.cfg_analysis = SimpleNamespace(adapter_keys=list(keys))
        self.df_sims = pd.DataFrame(index=list(range(len(_EVENTS))))

    def _retrieve_weather_indexer_using_integer_index(self, index: int) -> dict:
        return _EVENTS[index]


def _methods(path: Path, class_name: str | None = None) -> dict[str, ast.AST]:
    tree = ast.parse(path.read_text())
    scope = tree
    if class_name is not None:
        scope = next(n for n in ast.walk(tree) if isinstance(n, ast.ClassDef) and n.name == class_name)
    return {n.name: n for n in ast.walk(scope) if isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef)}


def _names_called(node: ast.AST) -> set[str]:
    out: set[str] = set()
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call):
            out.add(getattr(sub.func, "attr", getattr(sub.func, "id", "")))
    return out


def test_the_plan_is_in_registration_order_whatever_order_the_list_states(tmp_path):
    """A list is a SET: reversed input must plan the registry's order, adapter-major, never list order."""
    reversed_keys = list(reversed(registry.keys()))
    plan = run_plan(_Analysis(tmp_path, reversed_keys))
    assert plan.adapter_keys == tuple(registry.keys())
    adapters_in_plan_order = [entry.adapter_key for entry in plan]
    # adapter-major: each adapter's block is contiguous, blocks follow registration order
    assert adapters_in_plan_order == [key for key in registry.keys() for _ in plan.scenario_ids]
    assert len(plan) == len(registry.keys()) * len(_EVENTS)


@pytest.mark.parametrize("state", ["pending", "done"])
def test_a_removed_scenario_is_not_planned_but_stays_in_the_report_set(tmp_path, state):
    """Both removed states drop out of every planned pair and the token set, and stay in ``all_scenario_ids``."""
    write_scenario_record(tmp_path, "event_id.2", {"state": state})
    plan = run_plan(_Analysis(tmp_path, ["tritonswmm", "swmm"]))
    assert plan.all_scenario_ids == ("event_id.1", "event_id.2", "event_id.3")
    assert plan.scenario_ids == ("event_id.1", "event_id.3")
    assert all(entry.scenario_id != "event_id.2" for entry in plan)
    assert not any("event_id.2" in token for token in plan.tokens)
    assert plan.keys_for("event_id.2") == ()


def test_an_unregistered_key_is_refused_before_a_family_lookup_even_with_a_keep_list_stated():
    """The family lookup the base raised in only runs for a registered key, so the user meets the list refusal."""
    cfg = SimpleNamespace(
        adapter_keys=["nosuchadapter", "tritonswmm"],
        timeseries_keep_swmm_node=["flow"],
        timeseries_keep_swmm_link=["flow"],
        timeseries_keep_triton_gridded=["flood_depth"],
    )
    result = ValidationResult(context="test")
    _validate_model_selection(cfg, result)
    assert any("nosuchadapter" in issue.message for issue in result.errors)
    _validate_timeseries_keep(None, cfg, result)  # must not raise AdapterKeyError


def test_every_registry_lookup_over_the_listed_keys_in_validation_is_guarded_by_is_registered():
    """Source walk: a validator that resolves a LISTED key through the registry must test ``is_registered``."""
    lookups = {"descriptor", "family_for", "get", "scenario_paths", "model_switched_on"}
    offenders = []
    for name, fn in _methods(SRC / "validation.py").items():
        text = ast.unparse(fn)
        if "enabled_keys(" not in text:
            continue
        called = {
            sub.func.attr
            for sub in ast.walk(fn)
            if isinstance(sub, ast.Call)
            and isinstance(sub.func, ast.Attribute)
            and getattr(sub.func.value, "id", None) == "registry"
        }
        if called & lookups and "is_registered" not in text:
            offenders.append(name)
    assert not offenders, offenders


def test_cli_model_reads_the_live_registry(monkeypatch):
    """``--model`` must accept a key only the registry knows and refuse a hand-typed one the registry dropped."""
    from hhemt.cli import _validate_cli_arguments

    base = dict(
        verbose=False,
        quiet=False,
        overwrite=False,
        override_force_rerun=None,
        which="both",
        redownload="none",
        log_level="INFO",
        walltime=None,
    )
    monkeypatch.setattr(registry, "keys", lambda: ("onlyregistered",))
    monkeypatch.setattr(registry, "descriptor", lambda key: SimpleNamespace(software_source=None))
    _validate_cli_arguments(model="onlyregistered", **base)
    _validate_cli_arguments(model="auto", **base)
    with pytest.raises(CLIValidationError):
        _validate_cli_arguments(model="triton", **base)


def test_the_readers_dr_12_names_read_the_plan_and_enumerate_no_adapter():
    """Source walk over the five readers: each completion check and each generator reads ``run_plan``."""
    completion = (
        "_scens_not_run_from_logs",
        "_all_sims_run",
    )
    analysis = _methods(SRC / "analysis.py", "TRITONSWMM_analysis")
    checked = [n for n in analysis if n.startswith(("_scens_not_run", "_all_sims_run", "_all_raw_"))]
    assert checked, "no completion check found"
    for name in checked:
        text = ast.unparse(analysis[name])
        if "toggle_sensitivity_analysis" in text and "run_plan" not in text and "sensitivity" in text:
            continue  # delegates to the sensitivity object
        assert "run_plan" in text or "model_types_enabled" not in text, name
    assert completion  # names kept for the reader of a failure

    for filename in ("consolidate_workflow.py", "reprocess_snakefile_generator.py"):
        text = (SRC / filename).read_text()
        assert "enabled_keys(" not in text and "system_adapter_keys(" not in text, filename

    workflow = SRC / "workflow.py"
    tree = ast.parse(workflow.read_text())
    classes = {n.name: n for n in tree.body if isinstance(n, ast.ClassDef)}
    generator = ast.unparse(classes["SnakemakeWorkflowBuilder"])
    assert "system_adapter_keys(" not in generator
    assert "run_plan(" in generator


def test_the_resume_flag_check_reads_the_plan_and_not_its_own_cross_product():
    """``_all_sim_flags_present`` is the reprocess resume guard: DR-12 names the resume check among the readers.

    It must derive its (scenario, adapter) pairs from the plan rather than looping the enabled set itself and
    hand-spelling the ``c_run_{model}_evt-{event}_complete.flag`` name the plan entry already carries.
    """
    text = ast.unparse(_methods(SRC / "analysis.py", "TRITONSWMM_analysis")["_all_sim_flags_present"])
    assert "run_plan" in text, "the resume guard still enumerates adapters itself"
    assert "c_run_" not in text, "the resume guard still hand-spells the run flag name"
    # Round 12 reading, per the coordinator's ruling to keep the base's every-event requirement: the guard calls
    # the plan's flag method (which spells the name once through ``RunPlanEntry.sim_flag``), never ``plan.entries``
    # (which omits removed events).
    assert "all_sim_flags" in text
    assert "entries" not in text


@pytest.mark.parametrize("state", ["pending", "done"])
def test_the_resume_flag_guard_still_requires_a_flag_for_a_removed_event(tmp_path, state):
    """Base behaviour: every adapter's flag for EVERY event, removed ones included, or the guard refuses."""
    from hhemt.analysis import TRITONSWMM_analysis

    write_scenario_record(tmp_path, "event_id.2", {"state": state})
    analysis = _Analysis(tmp_path, ["tritonswmm", "swmm"])
    analysis.cfg_analysis.toggle_sensitivity_analysis = False
    (tmp_path / "_status").mkdir(exist_ok=True)
    plan = run_plan(analysis)
    assert plan.scenario_ids == ("event_id.1", "event_id.3")  # control: the removed event is not planned
    flags = list(plan.all_sim_flags())
    assert len(flags) == len(_EVENTS) * 2
    removed = [flag for flag in flags if "event_id.2" in flag]
    assert len(removed) == 2
    for flag in flags:
        if flag not in removed:
            (tmp_path / flag).write_text("")
    assert TRITONSWMM_analysis._all_sim_flags_present(analysis) is False
    for flag in removed:
        (tmp_path / flag).write_text("")
    assert TRITONSWMM_analysis._all_sim_flags_present(analysis) is True
