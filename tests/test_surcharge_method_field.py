"""The analysis field ``swmm_surcharge_method``: what the coupled SWMM model states, its refusal and its warning."""

from __future__ import annotations

import warnings
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from hhemt.swmm_utils import write_swmm_role_model
from tests.fixtures.swmm_runnable_inputs import runnable_source_text
from tests.test_coupling_diagnostics_config import _analysis, _real_defaults
from tests.test_swmm_runnable_prepare import _stub

FIELD = "swmm_surcharge_method"


def _method_rows(path: Path) -> list[str]:
    return [ln.split()[1] for ln in path.read_text().splitlines() if ln.startswith("SURCHARGE_METHOD")]


def _written(tmp_path: Path, *, stated=None, method="auto", interval=1, coupled=True, role="hydraulics") -> list[str]:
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
    scen = scenario.scen_paths
    destination = Path(scen.swmm_hydraulics_inp if role == "hydraulics" else scen.swmm_full_inp)
    write_swmm_role_model(scenario, role, destination)
    return _method_rows(destination)


@pytest.mark.parametrize(("interval", "expected"), [(1, "SLOT"), (2, "EXTRAN"), (4, "EXTRAN")])
def test_auto_picks_by_the_coupling_interval(tmp_path, interval, expected) -> None:
    assert _written(tmp_path, interval=interval) == [expected]


@pytest.mark.parametrize(("stated", "interval"), [("EXTRAN", 1), ("SLOT", 4)])
def test_auto_keeps_the_method_the_model_states(tmp_path, stated, interval) -> None:
    assert _written(tmp_path, stated=stated, interval=interval) == [stated]


@pytest.mark.parametrize(("method", "stated"), [("EXTRAN", "SLOT"), ("SLOT", "EXTRAN")])
def test_an_explicit_value_overrides_the_model(tmp_path, method, stated) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        assert _written(tmp_path, method=method, stated=stated) == [method]


def test_explicit_slot_above_interval_1_is_written_and_warns(tmp_path) -> None:
    with pytest.warns(UserWarning, match="blew up"):
        assert _written(tmp_path, method="SLOT", interval=4) == ["SLOT"]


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


def _preflight(method="auto", interval=1, coupled=True):
    from hhemt import validation

    result = validation.ValidationResult(context="test")
    cfg = SimpleNamespace(
        **{
            **_real_defaults(),
            FIELD: method,
            "swmm_coupling_interval": interval,
            "adapter_keys": ["tritonswmm"] if coupled else ["swmm"],
        }
    )
    validation._validate_coupling_diagnostics(SimpleNamespace(), cfg, result)
    return result


def test_preflight_warns_only_on_explicit_slot_above_interval_1() -> None:
    result = _preflight("SLOT", 4)
    assert not result.errors
    assert [w.field for w in result.warnings] == [f"analysis.{FIELD}"]
    assert not _preflight("SLOT", 1).warnings
    assert not _preflight("auto", 4).warnings


def test_preflight_refuses_an_explicit_value_without_the_coupled_model() -> None:
    assert f"analysis.{FIELD}" in [e.field for e in _preflight("SLOT", coupled=False).errors]
    assert not _preflight("auto", coupled=False).errors


def test_the_field_is_carried_beside_the_coupling_interval() -> None:
    from hhemt.config.reprex_taxonomy import _FIELD_BUCKET
    from hhemt.sensitivity_classes import FIELD_PRODUCTS

    assert _FIELD_BUCKET[FIELD] == "experiment"
    assert FIELD_PRODUCTS[f"analysis.{FIELD}"] == "coupling"
