"""AC-4.2: ONE run-plan function, the capability refusals, and the printed list change.

Four obligations, one group of tests each:

* :func:`hhemt.run_plan.run_plan` returns the ordered (scenario identifier, adapter key)
  pairs in the toolkit's ONE order -- adapters in registration order, adapter-major -- and a
  removed scenario is planned for nothing while ``all_scenario_ids`` keeps it for the report;
* preflight refuses an unregistered key first, before a check that resolves a key into a
  family can raise; refuses a scenario a listed adapter's descriptor does not accept; and
  refuses a sensitivity row that changes the list;
* a change of the list between two runs is printed before launch, and an unchanged list
  prints nothing and rewrites nothing;
* the queued-token writer and ``cli.py``'s ``--model`` read the plan / the registry rather
  than a hand-typed list.

No solver, no compilation and no simulation: a fake analysis carries the three attributes
``run_plan`` reads, and every other fixture is a few files in ``tmp_path``.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from hhemt.adapters import registry
from hhemt.config.analysis import analysis_config
from hhemt.exceptions import CLIValidationError, ConfigurationError
from hhemt.run_plan import (
    ADAPTER_LIST_RECORD_NAME,
    RunPlan,
    RunPlanEntry,
    adapter_list_record_path,
    run_plan,
)
from hhemt.scenario_records import write_scenario_record
from hhemt.validation import (
    ValidationResult,
    _stated_adapter_keys,
    _validate_model_selection,
    _validate_run_capability,
    _validate_sensitivity_rows_keep_the_list,
    _validate_timeseries_keep,
    report_adapter_list_change,
)
from tests.fixtures.surface_stanza import stand_in_surface

_EVENTS = [{"event_id": "1"}, {"event_id": "2"}]


class _FakeAnalysis:
    """The three attributes ``run_plan`` reads, over a real scenario-record directory."""

    def __init__(self, analysis_dir: Path, adapter_keys: list[str], events: list[dict]) -> None:
        self.analysis_paths = SimpleNamespace(analysis_dir=Path(analysis_dir))
        self.cfg_analysis = SimpleNamespace(adapter_keys=list(adapter_keys))
        self.df_sims = pd.DataFrame(index=list(range(len(events))))
        self._events = list(events)

    def _retrieve_weather_indexer_using_integer_index(self, index: int) -> dict:
        return self._events[index]


def _minimal_analysis_config_dict(tmp_path: Path, adapter_keys: list[str]) -> dict:
    """A schema-valid analysis config dict; only the fields the config model requires."""
    weather = tmp_path / "inputs" / "weather.nc"
    weather.parent.mkdir(parents=True, exist_ok=True)
    weather.write_text("test")
    events = tmp_path / "inputs" / "events.csv"
    events.write_text("test")
    return {
        "analysis_id": "run_plan_test",
        "adapter_keys": adapter_keys,
        "hhemt_sha": "0" * 40,
        "weather_event_indices": ["event_id"],
        "weather_timeseries": str(weather),
        "weather_time_series_timestep_dimension_name": "timestep",
        "weather_time_series_spatial_mean_rainfall_datavar": "RG_synth",
        "rainfall_units": "mm/hr",
        "run_mode": "serial",
        "multi_sim_run_method": "local",
        "toggle_sensitivity_analysis": False,
        "toggle_external_boundaries": False,
        "weather_events_to_simulate": str(events),
        "manhole_diameter": 1.0,
        "manhole_loss_coefficient": 0.1,
        "hydraulic_timestep_s": 1.0,
        "TRITON_courant_number": 0.5,
        "TRITON_hextra_m": 0.001,
        "TRITON_reporting_timestep_s": 60,
        "open_boundaries": 1,
        "report": {},
        "clear_raw": "none",
        "toggle_consolidate_timeseries": True,
        "timeseries_keep_triton_gridded": None,
        "force_rerun": "none",
    }


def _present_scenario_inputs(tmp_path: Path) -> SimpleNamespace:
    """A system stand-in whose three scenario-input files exist."""
    inputs = tmp_path / "system_inputs"
    inputs.mkdir()
    for name in ("model.inp", "dem.tif", "watershed.shp"):
        (inputs / name).write_text("test")
    return SimpleNamespace(
        SWMM_model=inputs / "model.inp",
        surface_preparation=stand_in_surface(inputs / "dem.tif"),
        watershed_gis_polygon=inputs / "watershed.shp",
    )


# ---------------------------------------------------------------------------------------
# The run plan itself
# ---------------------------------------------------------------------------------------
def test_run_plan_is_the_adapter_major_cross_product_in_registration_order(tmp_path: Path) -> None:
    """One function returns the pairs: registration order, adapter-major, scenario order inside."""
    analysis = _FakeAnalysis(tmp_path, ["swmm", "tritonswmm"], _EVENTS)

    plan = run_plan(analysis)

    # The list is a SET, so the plan orders it by registration (tritonswmm before swmm) and
    # never by the order the user typed it.
    assert plan.adapter_keys == ("tritonswmm", "swmm")
    assert plan.scenario_ids == ("event_id.1", "event_id.2")
    assert [(entry.adapter_key, entry.scenario_id) for entry in plan] == [
        ("tritonswmm", "event_id.1"),
        ("tritonswmm", "event_id.2"),
        ("swmm", "event_id.1"),
        ("swmm", "event_id.2"),
    ]
    # The persisted names derive from the registry's templates, so no reader respells them.
    assert plan.tokens == (
        "run_tritonswmm_evt-event_id.1",
        "run_tritonswmm_evt-event_id.2",
        "run_swmm_evt-event_id.1",
        "run_swmm_evt-event_id.2",
    )
    assert plan.keys_for("event_id.1") == ("tritonswmm", "swmm")
    assert [entry.token for entry in plan.entries_for("event_id.2")] == [
        "run_tritonswmm_evt-event_id.2",
        "run_swmm_evt-event_id.2",
    ]
    assert plan.entries[0].sim_flag == "_status/c_run_tritonswmm_evt-event_id.1_complete.flag"
    assert plan.entries[0].process_flag == "_status/d_process_tritonswmm_evt-event_id.1_complete.flag"
    assert plan.entries[0].rule == "run_tritonswmm"


def test_run_plan_does_not_plan_a_removed_scenario_but_keeps_it_for_the_report(tmp_path: Path) -> None:
    """A removed event has no per-event chain; the report pages still read its record."""
    write_scenario_record(tmp_path, "event_id.1", {"state": "done"})
    analysis = _FakeAnalysis(tmp_path, ["tritonswmm"], _EVENTS)

    plan = run_plan(analysis)

    assert plan.scenario_ids == ("event_id.2",)
    assert plan.all_scenario_ids == ("event_id.1", "event_id.2")
    assert [entry.scenario_id for entry in plan] == ["event_id.2"]
    assert plan.keys_for("event_id.1") == ()


@pytest.mark.parametrize("state", ["pending", "done"])
def test_resume_flags_include_removed_events_and_use_the_entry_name(tmp_path, monkeypatch, state):
    """The plan's resume attestation preserves removed-event flags without naming them twice."""
    from hhemt.analysis import TRITONSWMM_analysis

    write_scenario_record(tmp_path, "event_id.1", {"state": state})
    analysis = _FakeAnalysis(tmp_path, ["swmm", "tritonswmm"], _EVENTS)
    monkeypatch.setattr(RunPlanEntry, "sim_flag", property(lambda entry: f"{entry.adapter_key}-{entry.scenario_id}"))
    plan = run_plan(analysis)
    flags = tuple(plan.all_sim_flags())
    assert flags == (
        "tritonswmm-event_id.1",
        "swmm-event_id.1",
        "tritonswmm-event_id.2",
        "swmm-event_id.2",
    )
    assert len(plan.entries) == 2
    for flag in flags[1:]:
        (tmp_path / flag).touch()
    assert not TRITONSWMM_analysis._all_sim_flags_present(analysis)
    (tmp_path / flags[0]).touch()
    assert TRITONSWMM_analysis._all_sim_flags_present(analysis)


@pytest.mark.parametrize(
    ("coupled", "surface", "scope", "drainage"),
    [(True, True, "both", False), (False, True, "TRITON", False), (False, False, "SWMM", True)],
)
def test_workflow_scopes_read_descriptor_inputs_not_adapter_spelling(monkeypatch, coupled, surface, scope, drainage):
    """A key known only to the descriptor lookup gets the existing runner scope and resource policy."""
    from hhemt.workflow import _is_drainage_only, _process_which_for

    def descriptor(key):
        assert key == "anotheradapter"
        return SimpleNamespace(is_coupled=coupled, accepts_input=lambda scenario_input: surface)

    monkeypatch.setattr(registry, "descriptor", descriptor)
    assert _process_which_for("anotheradapter") == scope
    assert _is_drainage_only("anotheradapter") is drainage


def test_run_plan_refuses_an_unregistered_key(tmp_path: Path) -> None:
    """A non-preflight caller gets a clean ConfigurationError, not an AdapterKeyError at a lookup."""
    analysis = _FakeAnalysis(tmp_path, ["nosuch"], _EVENTS)

    with pytest.raises(ConfigurationError) as excinfo:
        run_plan(analysis)

    assert "nosuch" in str(excinfo.value)
    assert "registered" in str(excinfo.value)


# ---------------------------------------------------------------------------------------
# The preflight refusals
# ---------------------------------------------------------------------------------------
def test_preflight_names_an_unregistered_key_before_a_family_lookup_can_raise(tmp_path: Path) -> None:
    """The list refusal comes first; the family lookup that raised on the base reports instead."""
    cfg = analysis_config.model_validate(_minimal_analysis_config_dict(tmp_path, ["nosuch"]))
    result = ValidationResult(context="test")

    _validate_model_selection(cfg, result)

    messages = [issue.message for issue in result.errors]
    assert any("nosuch" in message and "registered" in message for message in messages), messages
    # The carried defect: this call used to raise AdapterKeyError from registry.family_for.
    _validate_timeseries_keep(None, cfg, result)


def test_preflight_refuses_a_scenario_a_listed_descriptor_does_not_accept(tmp_path: Path) -> None:
    """An adapter that reads the SWMM network cannot run where the scenario set carries none."""
    cfg_system = _present_scenario_inputs(tmp_path)
    cfg_analysis = SimpleNamespace(adapter_keys=["swmm"])
    result = ValidationResult(context="test")
    _validate_run_capability(cfg_system, cfg_analysis, result)
    assert result.errors == [], "control: every input present is accepted"

    cfg_system.SWMM_model.unlink()
    result = ValidationResult(context="test")
    _validate_run_capability(cfg_system, cfg_analysis, result)

    assert len(result.errors) == 1
    message = result.errors[0].message
    assert "swmm" in message
    assert "swmm_network" in message
    assert "SWMM_model" in message
    assert result.errors[0].field == "analysis.adapter_keys[swmm]"

    # A surface-only adapter reads no SWMM network, so the same scenario set is accepted for it.
    surface_only = ValidationResult(context="test")
    _validate_run_capability(cfg_system, SimpleNamespace(adapter_keys=["triton"]), surface_only)
    assert surface_only.errors == []


def test_preflight_refuses_a_sensitivity_row_that_changes_the_list(tmp_path: Path) -> None:
    """The list is one property of the analysis; a row may not overlay a different one."""
    sensitivity_csv = tmp_path / "sensitivity.csv"
    pd.DataFrame({"member_id": ["m0"], "analysis.adapter_keys": ["['swmm']"]}).to_csv(sensitivity_csv, index=False)
    cfg = SimpleNamespace(
        adapter_keys=["tritonswmm"],
        toggle_sensitivity_analysis=True,
        sensitivity_analysis=sensitivity_csv,
    )

    result = ValidationResult(context="test")
    _validate_sensitivity_rows_keep_the_list(cfg, result)

    assert len(result.errors) == 1
    assert result.errors[0].field == "sensitivity_analysis.row[m0]"
    assert "one list for every member" in result.errors[0].message

    # A row repeating the list verbatim is not a change.
    pd.DataFrame({"member_id": ["m0"], "analysis.adapter_keys": ["swmm"]}).to_csv(sensitivity_csv, index=False)
    unchanged = ValidationResult(context="test")
    _validate_sensitivity_rows_keep_the_list(SimpleNamespace(**{**cfg.__dict__, "adapter_keys": ["swmm"]}), unchanged)
    assert unchanged.errors == []

    # A non-sensitivity analysis states no rows, so the check is a no-op.
    not_sensitivity = ValidationResult(context="test")
    _validate_sensitivity_rows_keep_the_list(
        SimpleNamespace(adapter_keys=["swmm"], toggle_sensitivity_analysis=False, sensitivity_analysis=None),
        not_sensitivity,
    )
    assert not_sensitivity.errors == []


def test_a_stated_adapter_cell_reads_a_list_and_its_text_form() -> None:
    """An xlsx row yields a list; a CSV row yields the list's text."""
    assert _stated_adapter_keys(["triton", "swmm"]) == ["triton", "swmm"]
    assert _stated_adapter_keys("['triton', 'swmm']") == ["triton", "swmm"]
    assert _stated_adapter_keys("triton; swmm") == ["triton", "swmm"]
    assert _stated_adapter_keys("") is None
    assert _stated_adapter_keys(None) is None


# ---------------------------------------------------------------------------------------
# The printed list change
# ---------------------------------------------------------------------------------------
def test_a_changed_list_is_printed_before_launch_and_an_unchanged_one_prints_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The first run records the list silently; a later, different list is printed once."""
    assert report_adapter_list_change(tmp_path, ["tritonswmm"]) is None
    assert capsys.readouterr().out == ""
    assert adapter_list_record_path(tmp_path).name == ADAPTER_LIST_RECORD_NAME
    assert adapter_list_record_path(tmp_path).is_file()

    message = report_adapter_list_change(tmp_path, ["triton", "swmm"])

    assert message is not None
    assert "previous ['tritonswmm']" in message
    assert "now ['triton', 'swmm']" in message
    assert message in capsys.readouterr().out

    # The changed list is now the record, so a third launch is silent again.
    assert report_adapter_list_change(tmp_path, ["triton", "swmm"]) is None
    assert capsys.readouterr().out == ""


# ---------------------------------------------------------------------------------------
# The readers
# ---------------------------------------------------------------------------------------
def test_the_queued_token_writer_reads_the_plan(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The writer consumes the plan's tokens; it recomputes no cross product of its own."""
    from hhemt import run_plan as run_plan_module
    from hhemt.workflow import SnakemakeWorkflowBuilder

    plan = RunPlan(
        adapter_keys=("swmm",),
        scenario_ids=("a",),
        all_scenario_ids=("a",),
        entries=(RunPlanEntry(scenario_id="a", adapter_key="swmm"),),
    )
    monkeypatch.setattr(run_plan_module, "run_plan", lambda analysis: plan)
    builder = object.__new__(SnakemakeWorkflowBuilder)
    builder.analysis = object()

    assert builder._planned_sim_tokens() == ["run_swmm_evt-a"]


def test_cli_model_validates_against_the_registry() -> None:
    """``--model`` accepts every registered key and refuses a key that names no adapter."""
    from hhemt.cli import _validate_cli_arguments

    base = {
        "verbose": False,
        "quiet": False,
        "overwrite": False,
        "override_force_rerun": None,
        "which": "both",
        "redownload": "none",
        "log_level": "INFO",
        "walltime": None,
    }
    for key in registry.keys():
        _validate_cli_arguments(model=key, **base)
    _validate_cli_arguments(model="auto", **base)
    with pytest.raises(CLIValidationError) as excinfo:
        _validate_cli_arguments(model="nosuch", **base)
    assert "nosuch" in str(excinfo.value)


def test_the_resume_flag_guard_asks_for_every_scenario_including_a_removed_one(tmp_path: Path) -> None:
    """R1: the reprocess resume guard reads the plan, and keeps the base reading for a removed event.

    A removed scenario's flag stays on disk until consolidation finishes the removal, so the guard
    requires it exactly as the base loop did over every event -- while the flag NAME comes from the
    plan's accessor and never from a spelled `c_run_*` template in `analysis.py`.
    """
    from hhemt.analysis import TRITONSWMM_analysis

    write_scenario_record(tmp_path, "event_id.1", {"state": "done"})
    analysis = _FakeAnalysis(tmp_path, ["swmm"], _EVENTS)
    analysis.cfg_analysis.toggle_sensitivity_analysis = False

    def _must_not_read_the_enabled_set():
        raise AssertionError("the guard enumerated the enabled set instead of reading the plan")

    analysis._get_enabled_model_types = _must_not_read_the_enabled_set

    status = tmp_path / "_status"
    status.mkdir(exist_ok=True)

    assert TRITONSWMM_analysis._all_sim_flags_present(analysis) is False, "no flags at all"

    # The PLANNED scenario's flag alone is not enough: the removed scenario's flag is required.
    (status / "c_run_swmm_evt-event_id.2_complete.flag").write_text("")
    assert TRITONSWMM_analysis._all_sim_flags_present(analysis) is False, "the removed scenario's flag is missing"

    (status / "c_run_swmm_evt-event_id.1_complete.flag").write_text("")
    assert TRITONSWMM_analysis._all_sim_flags_present(analysis) is True

    # A sensitivity primary refuses without enumerating member flags.
    analysis.cfg_analysis.toggle_sensitivity_analysis = True
    assert TRITONSWMM_analysis._all_sim_flags_present(analysis) is False


# ---------------------------------------------------------------------------------------
# A member plans from the persisted class table; a directory that is not a member does not
# ---------------------------------------------------------------------------------------
def _experiment_with_table(tmp_path: Path) -> Path:
    """An experiment root whose persisted class table gives member ``a`` the ``swmm`` head only."""
    from hhemt.sensitivity_classes import ClassPair, ClassTable

    root = tmp_path / "experiment"
    ClassTable(
        ("tritonswmm", "swmm"),
        (ClassPair("a", "tritonswmm", "shared", "b"), ClassPair("a", "swmm", "head", "a")),
    ).write(root)
    return root


def test_a_member_directory_plans_only_its_class_heads(tmp_path: Path) -> None:
    root = _experiment_with_table(tmp_path)
    analysis = _FakeAnalysis(root / "members" / "member_a", ["tritonswmm", "swmm"], _EVENTS)
    analysis.cfg_analysis.is_experiment_member = True

    assert run_plan(analysis).adapter_keys == ("swmm",)


def test_an_experiment_flagged_analysis_outside_a_member_directory_plans_as_an_ordinary_analysis(
    tmp_path: Path,
) -> None:
    """The persisted table sits two levels up, but only a ``member_*`` directory has a row in it."""
    root = _experiment_with_table(tmp_path)
    analysis = _FakeAnalysis(root / "members" / "standalone", ["tritonswmm", "swmm"], _EVENTS)
    analysis.cfg_analysis.is_experiment_member = True

    assert run_plan(analysis).adapter_keys == ("tritonswmm", "swmm")
