"""The analysis field ``swmm_flood_head_cap``: its values, its cfg line, its refusals and where it is carried."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from tests.test_coupling_diagnostics_config import (
    _analysis,
    _real_defaults,
    _refused_for_its_value,
    _render,
    _result,
    _stand_in,
)

FIELD = "swmm_flood_head_cap"


def _cfg(**over) -> SimpleNamespace:
    return _stand_in(**{**_real_defaults(), FIELD: 0, **over})


def test_the_field_accepts_0_and_1_and_defaults_off(tmp_path) -> None:
    from hhemt.config.analysis import analysis_config

    assert analysis_config.model_fields[FIELD].default == 0
    for value in (0, 1):
        assert getattr(_analysis(tmp_path, **{FIELD: value}), FIELD) == value
    for value in (-1, 2, 0.5):
        with pytest.raises(ValidationError) as exc:
            _analysis(tmp_path, **{FIELD: value})
        assert _refused_for_its_value(exc.value, FIELD), value


def test_no_cfg_line_at_0_and_one_line_in_the_coupled_cfg_only_at_1() -> None:
    without = _stand_in(**_real_defaults())
    assert _render(True, _cfg()) == _render(True, without)
    on = _render(True, _cfg(**{FIELD: 1}))
    assert on == _render(True, _cfg()).rstrip("\n") + "\nswmm_flood_head_cap=1\n"
    assert _render(False, _cfg(**{FIELD: 1})) == _render(False, _cfg())


def _errors(listed: bool = True, **over) -> list[str]:
    from hhemt import validation

    result = _result()
    cfg = SimpleNamespace(**{**_real_defaults(), FIELD: 0, "adapter_keys": ["tritonswmm"] if listed else [], **over})
    validation._validate_coupling_diagnostics(SimpleNamespace(), cfg, result)
    return [str(e) for e in result.errors]


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("swmm_stock_ponding", True),
        ("swmm_test_ponded_state_consistent", True),
        ("swmm_test_store_drop_booked", True),
        ("swmm_book_surface_flood", True),
        ("swmm_coupling_lag", 1),
    ],
)
def test_preflight_refuses_each_combination_the_solver_refuses(name, value) -> None:
    assert _errors(**{name: value}) == []
    assert _errors(**{FIELD: 1}) == []
    refused = _errors(**{FIELD: 1, name: value})
    assert len(refused) == 1
    assert FIELD in refused[0] and name in refused[0]


def test_preflight_refuses_the_field_without_the_coupled_model() -> None:
    assert _errors(listed=False) == []
    refused = _errors(listed=False, **{FIELD: 1})
    assert len(refused) == 1 and FIELD in refused[0]


def test_the_field_is_bucketed_classed_and_fingerprinted() -> None:
    from hhemt.config.reprex_taxonomy import all_field_bucket
    from hhemt.processing_analysis import TRITONSWMM_analysis_post_processing as post_cls
    from hhemt.sensitivity_classes import _PRODUCT_FIELDS

    assert all_field_bucket(FIELD) == "experiment"
    assert [name for name, fields in _PRODUCT_FIELDS.items() if f"analysis.{FIELD}" in fields.split()] == ["coupling"]

    def fingerprint(**over) -> dict:
        stub = SimpleNamespace(_analysis=SimpleNamespace(cfg_analysis=_cfg(**over)), _coupling_captures=lambda: ())
        return post_cls._coupling_diagnostics_fingerprint(stub)

    assert fingerprint() == {}
    assert fingerprint(**{FIELD: 1}) == {FIELD: 1}


def test_preflight_warns_that_the_released_solver_lacks_the_switch() -> None:
    from hhemt import validation

    def warned(value: int) -> list[str]:
        result = _result()
        cfg = SimpleNamespace(**{**_real_defaults(), "adapter_keys": ["tritonswmm"], FIELD: value})
        validation._validate_coupling_diagnostics(SimpleNamespace(), cfg, result)
        return [str(w) for w in result.warnings if FIELD in str(w)]

    assert warned(0) == []
    assert len(warned(1)) == 1
