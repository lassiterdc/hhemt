"""The fields of the exact node update and the full-area flow, the momentum capture, and the DNV4 record reader."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import xarray as xr
from pydantic import ValidationError

from hhemt.coupling_diagnostics import MAGIC_SWMM_NODE_VOLUME_V4, read_swmm_node_volume
from hhemt.exceptions import ConfigurationError
from tests.test_coupling_diagnostics_config import (
    _analysis,
    _real_defaults,
    _refused_for_its_value,
    _render,
    _result,
    _stand_in,
)

pytestmark = pytest.mark.contract("swmm-node-volume-exact-field")

LINES = {
    "swmm_node_volume_exact": "swmm_node_volume_exact=1",
    "swmm_slot_full_area_flow": "swmm_slot_full_area_flow=1",
    "swmm_diagnostic_conduit_momentum": "swmm_diag_conduit_momentum=1",
}
SLOT_ONLY = ("swmm_node_volume_exact", "swmm_slot_full_area_flow")


@pytest.mark.parametrize("field", SLOT_ONLY)
def test_the_field_accepts_0_and_1_and_defaults_off(tmp_path, field) -> None:
    from hhemt.config.analysis import analysis_config

    assert analysis_config.model_fields[field].default == 0
    for value in (0, 1):
        assert getattr(_analysis(tmp_path, **{field: value}), field) == value
    for value in (-1, 2, 0.5):
        with pytest.raises(ValidationError) as exc:
            _analysis(tmp_path, **{field: value})
        assert _refused_for_its_value(exc.value, field), value


@pytest.mark.parametrize(("field", "line"), LINES.items())
def test_the_line_is_written_only_when_set_and_only_into_the_coupled_cfg(field, line) -> None:
    default = _stand_in(**_real_defaults())
    on = _stand_in(**{**_real_defaults(), field: 1})
    assert _render(True, _stand_in(**{**_real_defaults(), field: 0})) == _render(True, default)
    assert _render(True, on) == _render(True, default).rstrip("\n") + f"\n{line}\n"
    assert _render(False, on) == _render(False, default)


def _preflight(*, coupled: bool = True, **over):
    from hhemt import validation

    result = _result()
    cfg = SimpleNamespace(**{**_real_defaults(), "adapter_keys": ["tritonswmm"] if coupled else ["swmm"], **over})
    validation._validate_coupling_diagnostics(SimpleNamespace(), cfg, result)
    return result


def _error_fields(result) -> list[str]:
    return [error.field for error in result.errors]


@pytest.mark.parametrize("field", [*LINES, "swmm_allow_ungraded_coupling_interval"])
def test_preflight_refuses_the_field_without_the_coupled_model(field) -> None:
    assert _error_fields(_preflight(coupled=False, **{field: 1})) == [f"analysis.{field}"]
    assert not _preflight(**{field: 1}).errors


@pytest.mark.parametrize("field", SLOT_ONLY)
def test_preflight_refuses_the_field_with_extran(field) -> None:
    assert _error_fields(_preflight(swmm_surcharge_method="EXTRAN", **{field: 1})) == [f"analysis.{field}"]
    assert not _preflight(swmm_surcharge_method="SLOT", **{field: 1}).errors
    # "auto" above interval 1 resolves to EXTRAN
    assert f"analysis.{field}" in _error_fields(_preflight(swmm_coupling_interval=4, **{field: 1}))


@pytest.mark.parametrize(
    "other", ["swmm_stock_ponding", "swmm_test_ponded_state_consistent", "swmm_test_store_drop_booked"]
)
def test_preflight_refuses_the_node_update_with_a_ponding_setting(other) -> None:
    refused = _preflight(swmm_node_volume_exact=1, **{other: True})
    assert _error_fields(refused) == ["analysis.swmm_node_volume_exact"]
    assert other in refused.errors[0].message
    assert not _preflight(swmm_slot_full_area_flow=1, **{other: True}).errors


def test_extran_above_interval_1_warns_and_extran_at_1_does_not() -> None:
    warned = _preflight(swmm_surcharge_method="EXTRAN", swmm_coupling_interval=4)
    assert not warned.errors
    assert any("3.4 to 5.9 percent" in warning.message for warning in warned.warnings)
    assert not _preflight(swmm_surcharge_method="EXTRAN").warnings


@pytest.mark.parametrize("field", SLOT_ONLY)
def test_the_writer_refuses_the_field_with_extran(tmp_path, field) -> None:
    from hhemt.swmm_utils import resolved_coupled_surcharge_method

    cfg = SimpleNamespace(swmm_surcharge_method="auto", swmm_coupling_interval=1, **{field: 1})
    assert resolved_coupled_surcharge_method(cfg, "[OPTIONS]\n") == "SLOT"
    with pytest.raises(ConfigurationError) as caught:
        resolved_coupled_surcharge_method(cfg, "[OPTIONS]\nSURCHARGE_METHOD EXTRAN\n")
    assert caught.value.field == field


@pytest.mark.parametrize("field", [*LINES, "swmm_allow_ungraded_coupling_interval"])
def test_the_field_is_bucketed_and_classed(field) -> None:
    from hhemt.config.reprex_taxonomy import all_field_bucket
    from hhemt.sensitivity_classes import _PRODUCT_FIELDS

    assert all_field_bucket(field) == "experiment"
    assert [name for name, fields in _PRODUCT_FIELDS.items() if f"analysis.{field}" in fields.split()] == ["coupling"]


@pytest.mark.parametrize("field", SLOT_ONLY)
def test_the_field_joins_the_fingerprint(field) -> None:
    from hhemt.processing_analysis import TRITONSWMM_analysis_post_processing as post_cls

    def fingerprint(**over) -> dict:
        stub = SimpleNamespace(
            _analysis=SimpleNamespace(cfg_analysis=SimpleNamespace(**over)), _coupling_captures=lambda: ()
        )
        return post_cls._coupling_diagnostics_fingerprint(stub)

    assert fingerprint(**{field: 0}) == {}
    assert fingerprint(**{field: 1}) == {field: 1}


@pytest.mark.parametrize("field", LINES)
def test_a_container_run_that_sets_the_field_is_refused(tmp_path, monkeypatch, field) -> None:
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
    setattr(scen._analysis.cfg_analysis, field, 1)
    with pytest.raises(ConfigurationError) as caught:
        scen._generate_TRITON_SWMM_cfg()
    assert caught.value.field == field
    assert not cfg.exists()


def test_a_dnv4_record_reads_the_carried_water_after_the_step_counts(tmp_path: Path) -> None:
    nodes = tmp_path / "swmm_node_volume.nodes"
    nodes.write_text("a\nb\n")
    header = np.array([MAGIC_SWMM_NODE_VOLUME_V4, 1, 8, 2], dtype="<i4")
    volumes = np.arange(11 * 2, dtype="<f8")
    counts = np.arange(3 * 2, dtype="<i4")
    carried = np.array([1.0, -2.0, 0.5, 0.25], dtype="<f8")  # carried_end[2] (ft3), carried_level_max[2] (ft)
    record = np.array([120.0], dtype="<f8").tobytes() + volumes.tobytes() + counts.tobytes() + carried.tobytes()
    path = tmp_path / "swmm_node_volume.bin"
    path.write_bytes(header.tobytes() + record)
    ds = read_swmm_node_volume(path, nodes)
    assert ds.attrs["record_version"] == "DNV4"
    np.testing.assert_allclose(ds["carried_end_m3"].values, [[0.028316847, -0.056633694]])
    np.testing.assert_allclose(ds["carried_level_max_m"].values, [[0.1524, 0.0762]])
    np.testing.assert_array_equal(ds["steps_flooded"].values, [[4, 5]])


@pytest.mark.parametrize(
    ("source", "on_master", "from_inputs"),
    [("master", True, False), ("rebuilt", True, False), ("rebuilt", False, True)],
)
def test_a_moved_member_keeps_the_ungraded_status_in_the_sensitivity_master(
    tmp_path, source, on_master, from_inputs
) -> None:
    from hhemt import sensitivity_analysis as sa
    from hhemt.swmm_utils import COUPLING_INTERVAL_STATUS_ATTR as KEY
    from hhemt.swmm_utils import UNGRADED_COUPLING_INTERVAL_STATUS as STATUS

    store = tmp_path / "experiment_datatree.zarr"
    xr.DataTree.from_dict({"/member_0": xr.Dataset(attrs={KEY: STATUS} if on_master else {})}).to_zarr(store)
    master = SimpleNamespace(member_prefix="member_", analysis_paths=SimpleNamespace(experiment_datatree_zarr=store))
    fingerprint = {KEY: STATUS} if from_inputs else {}
    member = SimpleNamespace(process=SimpleNamespace(_coupling_diagnostics_fingerprint=lambda: fingerprint))
    assert sa._member_coupling_interval_status(master, "0", member, source) == STATUS


@pytest.mark.parametrize("status", [None, "ungraded coupling interval"])
def test_an_in_place_rewrite_of_the_analysis_store_keeps_the_status_of_the_new_run_only(tmp_path, status) -> None:
    from hhemt.processing_analysis import TRITONSWMM_analysis_post_processing as post_cls
    from hhemt.swmm_utils import COUPLING_INTERVAL_STATUS_ATTR as KEY
    from hhemt.utils import zarr_root_attrs

    store = tmp_path / "analysis_datatree.zarr"
    xr.DataTree(xr.Dataset(attrs={KEY: "ungraded coupling interval"})).to_zarr(store)
    stub = SimpleNamespace(
        _analysis=SimpleNamespace(cfg_analysis=SimpleNamespace()),
        _MODE_TO_TREE_PATH={},
        _groups_holding_layout_30_arrays=lambda store: [],
        _assert_no_cleared_event_dropped=lambda store, tree: None,
        _observation_points_set=lambda: False,
        _consolidate_coupling_diagnostics=lambda *args, **kwargs: None,
        _consolidate_performance_by_rank=lambda *args, **kwargs: None,
    )
    tree = xr.DataTree(xr.Dataset(attrs={} if status is None else {KEY: status}))
    post_cls._write_summary_branches(stub, tree, store)
    assert zarr_root_attrs(store).get(KEY) == status
