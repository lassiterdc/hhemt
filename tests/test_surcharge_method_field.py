"""The analysis field ``swmm_surcharge_method``: what the coupled SWMM model states, its refusal and its preflight."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from hhemt.exceptions import ConfigurationError
from hhemt.swmm_utils import write_swmm_role_model
from tests.fixtures.swmm_runnable_inputs import runnable_source_text
from tests.test_coupling_diagnostics_config import _analysis, _real_defaults
from tests.test_swmm_runnable_prepare import _stub

pytestmark = pytest.mark.contract("swmm-surcharge-method-refusal")

FIELD = "swmm_surcharge_method"


def _method_rows(path: Path) -> list[str]:
    return [ln.split()[1] for ln in path.read_text().splitlines() if ln.startswith("SURCHARGE_METHOD")]


def _write(tmp_path: Path, *, stated=None, method="auto", interval=1, coupled=True, role="hydraulics", substep=False):
    source = runnable_source_text()
    assert "SURCHARGE_METHOD" not in source
    if stated is not None:
        source = source.replace("[OPTIONS]", f"[OPTIONS]\nSURCHARGE_METHOD     {stated}", 1)
    tmp_path.mkdir(parents=True, exist_ok=True)
    model = tmp_path / "model.inp"
    model.write_text(source)
    scenario = _stub(tmp_path, model)
    cfg = scenario._analysis.cfg_analysis
    cfg.adapter_keys = ["tritonswmm"] if coupled else ["swmm"]
    cfg.swmm_surcharge_method = method
    cfg.swmm_coupling_interval = interval
    cfg.swmm_substep = substep
    scen = scenario.scen_paths
    destination = Path(scen.swmm_hydraulics_inp if role == "hydraulics" else scen.swmm_full_inp)
    write_swmm_role_model(scenario, role, destination)
    return destination


def _written(tmp_path: Path, **kwargs) -> list[str]:
    return _method_rows(_write(tmp_path, **kwargs))


@pytest.mark.parametrize(("interval", "expected"), [(1, "SLOT"), (2, "EXTRAN"), (4, "EXTRAN")])
def test_auto_picks_by_the_coupling_interval(tmp_path, interval, expected) -> None:
    assert _written(tmp_path, interval=interval) == [expected]


@pytest.mark.parametrize("interval", [1, 2, 4])
def test_auto_keeps_extran_the_model_states(tmp_path, interval) -> None:
    assert _written(tmp_path, stated="EXTRAN", interval=interval) == ["EXTRAN"]


@pytest.mark.parametrize("interval", [2, 4])
def test_auto_refuses_slot_the_model_states_above_interval_1(tmp_path, interval) -> None:
    with pytest.raises(ConfigurationError) as caught:
        _write(tmp_path, stated="SLOT", interval=interval)
    message = str(caught.value)
    assert f"swmm_coupling_interval={interval}" in message
    assert "all three storms blew up at interval 4" in message
    assert "coupling interval 1" in message and "EXTRAN" in message


def test_the_refusal_message_names_the_interval_the_result_and_the_two_ways_out(tmp_path) -> None:
    with pytest.raises(ConfigurationError) as caught:
        _write(tmp_path, method="SLOT", interval=4)
    message = str(caught.value)
    assert "swmm_coupling_interval=4" in message
    assert "all three storms blew up at interval 4" in message
    assert "coupling interval 1" in message and "EXTRAN" in message


def test_sub_steps_do_not_lift_the_refusal(tmp_path) -> None:
    with pytest.raises(ConfigurationError, match="all three storms blew up at interval 4"):
        _write(tmp_path, method="SLOT", interval=4, substep=True)
    with pytest.raises(ConfigurationError, match="all three storms blew up at interval 4"):
        _write(tmp_path, stated="SLOT", interval=4, substep=True)


@pytest.mark.parametrize(("method", "stated"), [("EXTRAN", "SLOT"), ("SLOT", "EXTRAN")])
def test_an_explicit_value_overrides_the_model(tmp_path, method, stated) -> None:
    assert _written(tmp_path, method=method, stated=stated) == [method]


def test_extran_above_interval_1_stays_allowed(tmp_path) -> None:
    assert _written(tmp_path, method="EXTRAN", interval=4) == ["EXTRAN"]
    assert _written(tmp_path, stated="SLOT", method="EXTRAN", interval=4) == ["EXTRAN"]


@pytest.mark.parametrize(("coupled", "role"), [(False, "hydraulics"), (True, "full")])
def test_nothing_is_written_outside_the_coupled_model(tmp_path, coupled, role) -> None:
    assert _written(tmp_path, coupled=coupled, role=role) == []


def test_the_field_defaults_to_auto_and_refuses_other_values(tmp_path) -> None:
    from hhemt.config.analysis import analysis_config

    assert analysis_config.model_fields[FIELD].default == "auto"
    for value in ("auto", "EXTRAN", "SLOT"):
        assert getattr(_analysis(tmp_path, **{FIELD: value}), FIELD) == value
    with pytest.raises(ValidationError):
        _analysis(tmp_path, **{FIELD: "PREISSMANN"})


def _preflight(method="auto", interval=1, coupled=True, stated=None, tmp_path=None, substep=False):
    from hhemt import validation

    system = SimpleNamespace()
    if stated is not None:
        model = Path(tmp_path) / "model.inp"
        model.write_text(f"[OPTIONS]\nSURCHARGE_METHOD {stated}\n")
        system = SimpleNamespace(SWMM_model=model)
    result = validation.ValidationResult(context="test")
    cfg = SimpleNamespace(
        **{
            **_real_defaults(),
            FIELD: method,
            "swmm_coupling_interval": interval,
            "swmm_substep": substep,
            "adapter_keys": ["tritonswmm"] if coupled else ["swmm"],
        }
    )
    validation._validate_coupling_diagnostics(system, cfg, result)
    return result


def _errors(result):
    return [e for e in result.errors if e.field == f"analysis.{FIELD}"]


def test_preflight_refuses_slot_above_interval_1_as_an_error_and_never_warns(tmp_path) -> None:
    for result in (
        _preflight("SLOT", 4),
        _preflight("auto", 4, stated="SLOT", tmp_path=tmp_path),
        _preflight("auto", 2, stated="SLOT", tmp_path=tmp_path),
    ):
        assert not result.warnings
        errors = _errors(result)
        assert len(errors) == 1
        assert "all three storms blew up at interval 4" in errors[0].message
        assert "coupling interval 1" in errors[0].message and "EXTRAN" in errors[0].message
    assert not _errors(_preflight("SLOT", 1))
    assert not _errors(_preflight("auto", 4))
    assert not _errors(_preflight("auto", 4, stated="EXTRAN", tmp_path=tmp_path))
    assert not _errors(_preflight("EXTRAN", 4, stated="SLOT", tmp_path=tmp_path))


def test_preflight_refuses_slot_above_interval_1_with_sub_steps_on() -> None:
    errors = _errors(_preflight("SLOT", 4, substep=True))
    assert len(errors) == 1 and "all three storms blew up at interval 4" in errors[0].message


def test_preflight_refuses_an_explicit_value_without_the_coupled_model() -> None:
    assert f"analysis.{FIELD}" in [e.field for e in _preflight("SLOT", coupled=False).errors]
    assert not _preflight("auto", coupled=False).errors


def test_the_field_is_carried_beside_the_coupling_interval() -> None:
    from hhemt.config.reprex_taxonomy import _FIELD_BUCKET
    from hhemt.sensitivity_classes import FIELD_PRODUCTS

    assert _FIELD_BUCKET[FIELD] == "experiment"
    assert FIELD_PRODUCTS[f"analysis.{FIELD}"] == "coupling"


def test_a_sensitivity_row_that_raises_the_interval_over_slot_is_refused(tmp_path) -> None:
    import pandas as pd

    from hhemt import validation

    model = tmp_path / "model.inp"
    model.write_text("[OPTIONS]\nFLOW_UNITS CMS\n")
    system = SimpleNamespace(SWMM_model=model)
    cfg = _analysis(tmp_path, **{FIELD: "SLOT"})
    result = validation.ValidationResult(context="test")
    df = pd.DataFrame([{"analysis.swmm_coupling_interval": 4}], index=["row1"])
    validation._validate_members_coupling_diagnostics(df, system, cfg, {"row1": system}, result)
    errors = [e for e in result.errors if e.field == "sensitivity_analysis.row[row1]"]
    assert len(errors) == 1 and "all three storms blew up at interval 4" in errors[0].message

    ok = validation.ValidationResult(context="test")
    df_ok = pd.DataFrame([{"analysis.swmm_coupling_interval": 1}], index=["row1"])
    validation._validate_members_coupling_diagnostics(df_ok, system, cfg, {"row1": system}, ok)
    assert not ok.errors


def test_the_ungraded_switch_lets_slot_run_above_interval_1_and_marks_the_results(tmp_path) -> None:
    from hhemt import validation
    from hhemt.processing_analysis import TRITONSWMM_analysis_post_processing as post_cls
    from hhemt.swmm_utils import resolved_coupled_surcharge_method

    switch = "swmm_allow_ungraded_coupling_interval"
    cfg = SimpleNamespace(**{FIELD: "SLOT", "swmm_coupling_interval": 4, switch: True})
    assert resolved_coupled_surcharge_method(cfg, "[OPTIONS]\n") == "SLOT"

    result = validation.ValidationResult(context="test")
    preflight_cfg = SimpleNamespace(**{**_real_defaults(), **vars(cfg), "adapter_keys": ["tritonswmm"]})
    validation._validate_coupling_diagnostics(SimpleNamespace(), preflight_cfg, result)
    assert not result.errors
    assert any("ungraded coupling interval" in warning.message for warning in result.warnings)

    model = tmp_path / "model.inp"
    model.write_text("[OPTIONS]\nFLOW_UNITS CMS\n")

    def status(**over):
        analysis = SimpleNamespace(
            cfg_analysis=SimpleNamespace(**{**vars(cfg), **over}),
            _system=SimpleNamespace(cfg_system=SimpleNamespace(SWMM_model=model)),
        )
        stub = SimpleNamespace(_analysis=analysis, _coupling_captures=lambda: ())
        return post_cls._coupling_diagnostics_fingerprint(stub).get("coupling_interval_status")

    assert status() == "ungraded coupling interval"
    assert status(swmm_coupling_interval=1) is None
    assert status(**{FIELD: "EXTRAN"}) is None
    assert status(**{FIELD: "auto"}) is None  # no stated method resolves to EXTRAN above interval 1
