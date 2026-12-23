"""The crown-area and shared-print-step test switches, driven from a LOADED config, not a stand-in.

A refusal test that hands the validator a namespace passes whatever the schema names the fields. Here the config is
loaded, so a field name or a ``TRITON_fixed_timestep`` read that does not match the model turns these red.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from tests.test_coupling_diagnostics_config import _analysis, _result

FIELDS = ("swmm_test_crown_area_off", "test_print_step_shared")


@pytest.mark.parametrize("field", FIELDS)
def test_a_loaded_switch_reaches_the_coupled_cfg_and_not_the_triton_only_cfg(tmp_path, field) -> None:
    from hhemt.triton_cfg import render_triton_cfg, triton_cfg_settings
    from tests.test_triton_cfg_render import MAPPING, ONLY

    loaded = _analysis(tmp_path, **{field: True})
    settings = triton_cfg_settings(loaded, None)
    coupled = render_triton_cfg({**MAPPING, **settings}, coupled=True).splitlines()
    assert coupled.count(f"{field}=1") == 1
    assert not [line for line in coupled if line.startswith(tuple(f for f in FIELDS if f != field))]
    only = render_triton_cfg({**ONLY, **settings}, coupled=False).splitlines()
    assert not [line for line in only if line.startswith(FIELDS)]


@pytest.mark.parametrize("fixed", [True, False])
def test_a_loaded_config_is_refused_only_for_the_shared_step_under_a_fixed_step(tmp_path, fixed) -> None:
    from hhemt import validation

    loaded = _analysis(tmp_path, TRITON_fixed_timestep=fixed, **{name: True for name in FIELDS})
    result = _result()
    validation._validate_coupling_diagnostics(SimpleNamespace(), loaded, result)
    refused = {e.field for e in result.errors} & {f"analysis.{name}" for name in FIELDS}
    assert refused == ({"analysis.test_print_step_shared"} if fixed else set())
