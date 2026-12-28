"""The analysis field ``swmm_exchange_end_of_step``: its values, its cfg line, its refusals and where it is carried."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from hhemt.exceptions import ConfigurationError
from tests.test_coupling_diagnostics_config import (
    _analysis,
    _real_defaults,
    _refused_for_its_value,
    _render,
    _result,
    _stand_in,
)

pytestmark = pytest.mark.contract("swmm-exchange-end-of-step-field")

FIELD = "swmm_exchange_end_of_step"

#: The conflicts of DR-7, each at a value the solver refuses together with the key.
_CONFLICTS = (
    ("swmm_coupling_interval", 2),
    ("swmm_coupling_interval", 4),
    ("swmm_coupling_lag", 1),
    ("swmm_substep", True),
    ("swmm_flood_head_cap", 1),
    ("hpc_restart_times_simulate", 1),
    ("hpc_restart_times_simulate", 2),
)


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
    assert on == _render(True, _cfg()).rstrip("\n") + "\nswmm_exchange_end_of_step=1\n"
    assert _render(False, _cfg(**{FIELD: 1})) == _render(False, _cfg())


def _errors(listed: bool = True, **over) -> list[str]:
    from hhemt import validation

    result = _result()
    base = {
        **_real_defaults(),
        FIELD: 0,
        "swmm_coupling_interval": 1,
        "swmm_coupling_lag": 0,
        "swmm_substep": False,
        "swmm_flood_head_cap": 0,
        "hpc_restart_times_simulate": 0,
        "adapter_keys": ["tritonswmm"] if listed else [],
    }
    validation._validate_coupling_diagnostics(SimpleNamespace(), SimpleNamespace(**{**base, **over}), result)
    return [str(e) for e in result.errors]


def test_preflight_refuses_the_field_without_the_coupled_model() -> None:
    assert _errors(listed=False) == []
    refused = _errors(listed=False, **{FIELD: 1})
    assert len(refused) == 1 and FIELD in refused[0]
    assert _errors(listed=True, **{FIELD: 1}) == []


@pytest.mark.parametrize(("conflict", "value"), _CONFLICTS)
def test_preflight_refuses_the_field_with_each_conflicting_setting(conflict, value) -> None:
    from hhemt import validation

    result = _result()
    cfg = SimpleNamespace(
        **{
            **_real_defaults(),
            FIELD: 1,
            "swmm_coupling_interval": 1,
            "swmm_coupling_lag": 0,
            "swmm_substep": False,
            "swmm_flood_head_cap": 0,
            "hpc_restart_times_simulate": 0,
            "adapter_keys": ["tritonswmm"],
            conflict: value,
        }
    )
    validation._validate_coupling_diagnostics(SimpleNamespace(), cfg, result)
    refusals = [e for e in result.errors if e.field == f"analysis.{FIELD}"]
    assert len(refusals) == 1 and conflict in str(refusals[0]), conflict


def test_preflight_admits_the_field_at_1_with_every_conflict_at_its_doc_default() -> None:
    assert _errors(listed=True, **{FIELD: 1}) == []


def test_the_field_is_bucketed_classed_and_fingerprinted() -> None:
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
    assert fingerprint(**{FIELD: 0}) == {}
    assert fingerprint(**{FIELD: 1}) == {FIELD: 1}


def test_the_solver_option_lists_no_container_commit_for_the_key() -> None:
    from hhemt.triton_cfg import SOLVER_OPTIONS

    option = next(o for o in SOLVER_OPTIONS if o.field == FIELD)
    assert option.key == "swmm_exchange_end_of_step"
    assert option.default == 0 and option.coupled_only is True
    assert option.container_shas == frozenset()


def test_a_container_run_that_sets_the_field_is_refused(tmp_path, monkeypatch) -> None:
    from hhemt.model_defects import SHA_TRITON_CUSTOM_OPTION_KEYS_PIN
    from tests.test_scenario_boundary_guards import _scenario_for_coupled_cfg

    scen, cfg = _scenario_for_coupled_cfg(
        tmp_path,
        monkeypatch,
        rim_from_dem=False,
        environment="container",
        branch_key=SHA_TRITON_CUSTOM_OPTION_KEYS_PIN,
        recorded_sha=SHA_TRITON_CUSTOM_OPTION_KEYS_PIN,
    )
    scen._analysis.cfg_analysis.swmm_exchange_end_of_step = 1
    with pytest.raises(ConfigurationError) as caught:
        scen._generate_TRITON_SWMM_cfg()
    assert caught.value.field == FIELD
    assert not cfg.exists()
