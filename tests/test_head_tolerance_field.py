"""The analysis field ``swmm_head_tolerance_m``: its domain, its HEAD_TOLERANCE line and its refusals."""

from __future__ import annotations

import math
import re
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from hhemt.swmm_utils import write_swmm_role_model
from tests.fixtures.swmm_runnable_inputs import runnable_source_text
from tests.test_coupling_diagnostics_config import _analysis, _real_defaults, _refused_for_its_value, _result
from tests.test_swmm_runnable_prepare import _stub

pytestmark = pytest.mark.contract("swmm-head-tolerance-field")

FIELD = "swmm_head_tolerance_m"


def _head_tolerance_text(text: str) -> str | None:
    value = None
    for line in text.splitlines():
        tokens = line.split(";")[0].split()
        if tokens and tokens[0].upper() == "HEAD_TOLERANCE" and len(tokens) > 1:
            value = tokens[1]
    return value


def _source(units: str = "CMS", existing: str | None = None) -> str:
    text = runnable_source_text()
    if re.search(r"(?im)^FLOW_UNITS\b", text):
        text = re.sub(r"(?im)^FLOW_UNITS.*$", f"FLOW_UNITS           {units}", text, count=1)
    else:
        text = text.replace("[OPTIONS]", f"[OPTIONS]\nFLOW_UNITS           {units}", 1)
    if existing is not None:
        text = text.replace("[OPTIONS]", f"[OPTIONS]\nHEAD_TOLERANCE       {existing}", 1)
    return text


def _written(tmp_path: Path, *, tolerance=None, units="CMS", existing=None, coupled=True, role="hydraulics") -> str:
    source = _source(units, existing)
    tmp_path.mkdir(parents=True, exist_ok=True)
    model = tmp_path / "model.inp"
    model.write_text(source)
    scenario = _stub(tmp_path, model)
    cfg = scenario._analysis.cfg_analysis
    cfg.adapter_keys = ["tritonswmm"] if coupled else ["swmm"]
    cfg.swmm_head_tolerance_m = tolerance
    scen = scenario.scen_paths
    destination = Path(scen.swmm_hydraulics_inp if role == "hydraulics" else scen.swmm_full_inp)
    write_swmm_role_model(scenario, role, destination)
    return destination.read_text()


def test_the_field_defaults_to_unset_and_refuses_values_outside_its_domain(tmp_path) -> None:
    from hhemt.config.analysis import analysis_config

    assert analysis_config.model_fields[FIELD].default is None
    for value in (0.00001, 0.001, 1.0):
        assert getattr(_analysis(tmp_path, **{FIELD: value}), FIELD) == value
    for value in (0, 0.0, -0.001, math.nan, math.inf, -math.inf):
        with pytest.raises(ValidationError, match=FIELD) as raised:
            _analysis(tmp_path, **{FIELD: value})
        assert _refused_for_its_value(raised.value, FIELD), value


def test_unset_leaves_the_option_lines_of_the_coupled_model_as_the_model_states(tmp_path) -> None:
    assert _head_tolerance_text(_written(tmp_path / "absent")) is None
    assert _head_tolerance_text(_written(tmp_path / "existing", existing="0.005")) == "0.005"


@pytest.mark.parametrize("units", ["CMS", "LPS", "MLD"])
def test_a_metric_model_receives_the_tolerance_in_meters(tmp_path, units) -> None:
    written = _written(tmp_path / units, tolerance=0.00001, units=units)
    assert float(_head_tolerance_text(written)) == pytest.approx(0.00001)


@pytest.mark.parametrize("units", ["CFS", "GPM", "MGD"])
def test_a_us_model_receives_the_tolerance_converted_to_feet(tmp_path, units) -> None:
    written = _written(tmp_path / units, tolerance=0.00001, units=units)
    assert float(_head_tolerance_text(written)) == pytest.approx(0.00001 / 0.3048)


def test_a_set_tolerance_replaces_a_stated_head_tolerance_line(tmp_path) -> None:
    written = _written(tmp_path, tolerance=0.00002, existing="0.005")
    assert float(_head_tolerance_text(written)) == pytest.approx(0.00002)


@pytest.mark.parametrize(("coupled", "role"), [(False, "hydraulics"), (True, "full"), (False, "full")])
def test_the_tolerance_is_written_into_the_coupled_model_only(tmp_path, coupled, role) -> None:
    assert _head_tolerance_text(_written(tmp_path, tolerance=0.00001, coupled=coupled, role=role)) is None


def test_preflight_refuses_a_set_tolerance_without_the_coupled_model(tmp_path) -> None:
    from hhemt import validation

    def field_is(error, name: str) -> bool:
        return error.field == f"analysis.{name}"

    def errors(listed: bool) -> list:
        result = _result()
        cfg = SimpleNamespace(
            **{**_real_defaults(), FIELD: 0.00001, "adapter_keys": ["tritonswmm"] if listed else ["swmm"]}
        )
        validation._validate_coupling_diagnostics(SimpleNamespace(), cfg, result)
        return [e for e in result.errors if field_is(e, FIELD)]

    assert errors(False)
    assert not errors(True)
    result = _result()
    validation._validate_coupling_diagnostics(
        SimpleNamespace(), SimpleNamespace(**{**_real_defaults(), "adapter_keys": ["swmm"]}), result
    )
    assert not [e for e in result.errors if field_is(e, FIELD)]


def test_the_field_is_bucketed_classed_and_fingerprinted(tmp_path) -> None:
    from hhemt.config.reprex_taxonomy import all_field_bucket
    from hhemt.processing_analysis import TRITONSWMM_analysis_post_processing as post_cls
    from hhemt.sensitivity_classes import _PRODUCT_FIELDS

    assert all_field_bucket(FIELD) == "experiment"
    assert [name for name, fields in _PRODUCT_FIELDS.items() if f"analysis.{FIELD}" in fields.split()] == ["coupling"]

    def fingerprint(**over) -> dict:
        cfg = SimpleNamespace(**over)
        stub = SimpleNamespace(_analysis=SimpleNamespace(cfg_analysis=cfg), _coupling_captures=lambda: ())
        return post_cls._coupling_diagnostics_fingerprint(stub)

    assert fingerprint() == {}
    assert fingerprint(**{FIELD: 0.00001}) == {FIELD: 0.00001}
