"""the eight node-failure analysis fields (two captures, six test switches) and their wiring.

Pure text and schema: no compile, no solver run. Each field writes its cfg line into the coupled cfg only, is refused
by preflight when the coupled model is off, is a coupling-class sensitivity field and an experiment field of the
reproducer taxonomy; the two captures are checked for presence after a run.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from tests.test_coupling_diagnostics_config import _analysis, _real_defaults, _render, _result, _stand_in

SWITCHES = (
    "swmm_test_ponded_state_consistent",
    "swmm_test_store_drop_booked",
    "swmm_test_min_surfarea_off",
    "swmm_test_relaxation_converged",
    "swmm_test_crown_area_off",
    "test_print_step_shared",
)
NEW_BOOLS = ("swmm_diagnostic_conduit_attribution", *SWITCHES)
NEW_FIELDS = (*NEW_BOOLS, "swmm_diagnostic_node_trace")


def _off() -> dict:
    return {**_real_defaults(), **{name: False for name in NEW_BOOLS}, "swmm_diagnostic_node_trace": None}


def _cfg(**over) -> SimpleNamespace:
    return _stand_in(**{**_off(), **over})


def test_every_field_is_declared_off_bucketed_experiment_and_a_coupling_class_field() -> None:
    from hhemt.config.analysis import analysis_config
    from hhemt.config.reprex_taxonomy import all_field_bucket
    from hhemt.sensitivity_classes import _PRODUCT_FIELDS

    coupling = set(_PRODUCT_FIELDS["coupling"].split())
    for name in NEW_FIELDS:
        info = analysis_config.model_fields[name]
        assert info.default is (None if name == "swmm_diagnostic_node_trace" else False), name
        assert all_field_bucket(name) == "experiment", name
        assert f"analysis.{name}" in coupling, name
        for other, members in _PRODUCT_FIELDS.items():
            if other != "coupling":
                assert f"analysis.{name}" not in members.split(), (name, other)


@pytest.mark.parametrize("coupled", [True, False])
def test_the_defaults_render_the_cfg_a_config_without_the_fields_renders(coupled) -> None:
    text = _render(coupled, _cfg())
    assert text == _render(coupled, _stand_in(**_real_defaults()))
    for token in ("conduit_attribution", "node_trace", "swmm_test_", "test_print_step_shared"):
        assert token not in text


@pytest.mark.parametrize(
    ("over", "lines"),
    [
        ({"swmm_diagnostic_conduit_attribution": True}, ["swmm_diag_conduit_attribution=1"]),
        ({"swmm_diagnostic_node_trace": "/data/trace_nodes.txt"}, ['swmm_diag_node_trace="/data/trace_nodes.txt"']),
        ({"swmm_test_ponded_state_consistent": True}, ["swmm_test_ponded_state_consistent=1"]),
        ({"swmm_test_store_drop_booked": True}, ["swmm_test_store_drop_booked=1"]),
        ({"swmm_test_min_surfarea_off": True}, ["swmm_test_min_surfarea_off=1"]),
        ({"swmm_test_relaxation_converged": True}, ["swmm_test_relaxation_converged=1"]),
        ({"swmm_test_crown_area_off": True}, ["swmm_test_crown_area_off=1"]),
        ({"test_print_step_shared": True}, ["test_print_step_shared=1"]),
        ({name: True for name in SWITCHES}, [f"{name}=1" for name in SWITCHES]),
    ],
)
def test_each_field_writes_exactly_its_line_into_the_coupled_cfg_only(over, lines) -> None:
    base = _render(True, _cfg())
    on = _render(True, _cfg(**over))
    assert on.startswith(base.rstrip("\n"))
    tail = [line for line in on[len(base.rstrip("\n")) :].split("\n") if line]
    assert sorted(tail) == sorted(lines)
    for line in lines:
        assert on.splitlines().count(line) == 1
    assert _render(False, _cfg(**over)) == _render(False, _cfg())


@pytest.mark.parametrize("field", NEW_FIELDS)
@pytest.mark.parametrize(("listed", "refused"), [(False, True), (True, False)])
def test_preflight_refuses_each_field_only_when_the_coupled_adapter_is_not_listed(
    field, listed, refused, tmp_path
) -> None:
    from hhemt import validation

    trace_file = tmp_path / "nodes.txt"
    trace_file.write_text("n1\n")
    value = str(trace_file) if field == "swmm_diagnostic_node_trace" else True
    result = _result()
    cfg = SimpleNamespace(**{**_real_defaults(), "adapter_keys": ["tritonswmm"] if listed else [], field: value})
    validation._validate_coupling_diagnostics(SimpleNamespace(), cfg, result)
    assert bool([e for e in result.errors if field in str(e)]) is refused


@pytest.mark.parametrize(
    ("field", "fixed", "refused"),
    [
        ("test_print_step_shared", True, True),
        ("test_print_step_shared", False, False),
        ("swmm_test_crown_area_off", True, False),
    ],
)
def test_preflight_refuses_only_the_shared_print_step_with_a_fixed_step(field, fixed, refused) -> None:
    from hhemt import validation

    result = _result()
    cfg = SimpleNamespace(
        **{**_real_defaults(), "adapter_keys": ["tritonswmm"], "TRITON_fixed_timestep": fixed, field: True}
    )
    validation._validate_coupling_diagnostics(SimpleNamespace(), cfg, result)
    assert bool([e for e in result.errors if "TRITON_fixed_timestep" in str(e)]) is refused


def test_preflight_refuses_a_node_trace_file_that_does_not_exist_and_accepts_one_that_does(tmp_path) -> None:
    from hhemt import validation

    def run(path):
        result = _result()
        cfg = SimpleNamespace(
            **{**_real_defaults(), "adapter_keys": ["tritonswmm"], "swmm_diagnostic_node_trace": str(path)}
        )
        validation._validate_coupling_diagnostics(SimpleNamespace(), cfg, result)
        return [e for e in result.errors if "swmm_diagnostic_node_trace" in str(e)]

    assert run(tmp_path / "absent.txt")
    present = tmp_path / "present.txt"
    present.write_text("n1\n")
    assert not run(present)


@pytest.mark.parametrize("value", ["", "   ", "relative/nodes.txt", "nodes.txt"])
def test_a_blank_or_relative_node_trace_path_is_refused_at_load(tmp_path, value) -> None:
    with pytest.raises(ValidationError, match="swmm_diagnostic_node_trace") as raised:
        _analysis(tmp_path, swmm_diagnostic_node_trace=value)
    assert any(
        e["loc"][-1:] == ("swmm_diagnostic_node_trace",) and e["type"] != "extra_forbidden"
        for e in raised.value.errors()
    )


def test_a_loaded_config_drives_the_settings_to_the_cfg_lines(tmp_path) -> None:
    from hhemt.triton_cfg import render_triton_cfg, triton_cfg_settings
    from tests.test_triton_cfg_render import MAPPING

    absolute = str(tmp_path / "nodes.txt")
    loaded = _analysis(
        tmp_path,
        swmm_diagnostic_node_trace=absolute,
        swmm_diagnostic_conduit_attribution=True,
        swmm_test_min_surfarea_off=True,
    )
    assert loaded.swmm_diagnostic_node_trace == absolute
    lines = render_triton_cfg({**MAPPING, **triton_cfg_settings(loaded, None)}, coupled=True).splitlines()
    assert f'swmm_diag_node_trace="{absolute}"' in lines
    assert "swmm_diag_conduit_attribution=1" in lines
    assert "swmm_test_min_surfarea_off=1" in lines
    assert not [line for line in lines if line.startswith("swmm_test_ponded")]


def test_the_two_captures_are_selected_by_their_own_fields_and_name_their_files_and_readers() -> None:
    from hhemt.process_simulation import COUPLING_RAW_ONLY_CAPTURES, expected_coupling_raw_captures

    by_field = {c.field: c for c in COUPLING_RAW_ONLY_CAPTURES}
    attribution = by_field["swmm_diagnostic_conduit_attribution"]
    trace = by_field["swmm_diagnostic_node_trace"]
    assert (attribution.raw_file, attribution.sidecar, attribution.reader) == (
        "swmm_conduit_attribution.bin",
        "swmm_conduit_attribution.links",
        "read_swmm_conduit_attribution",
    )
    assert (trace.raw_file, trace.sidecar, trace.reader) == (
        "swmm_node_trace.bin",
        "swmm_node_trace.nodes",
        "read_swmm_node_trace",
    )
    assert expected_coupling_raw_captures(_cfg()) == ()
    assert expected_coupling_raw_captures(_cfg(swmm_diagnostic_conduit_attribution=True)) == (attribution,)
    assert expected_coupling_raw_captures(_cfg(swmm_diagnostic_node_trace="/x/n.txt")) == (trace,)
    for name in SWITCHES:
        assert expected_coupling_raw_captures(_cfg(**{name: True})) == ()


@pytest.mark.parametrize(
    ("over", "raw", "sidecar"),
    [
        (
            {"swmm_diagnostic_conduit_attribution": True},
            "swmm_conduit_attribution.bin",
            "swmm_conduit_attribution.links",
        ),
        ({"swmm_diagnostic_node_trace": "/x/n.txt"}, "swmm_node_trace.bin", "swmm_node_trace.nodes"),
    ],
)
def test_the_export_check_refuses_a_missing_file_or_name_list_and_accepts_a_run_that_asked_for_none(
    tmp_path: Path, over, raw, sidecar
) -> None:
    from hhemt.exceptions import ProcessingError
    from tests.test_coupling_diagnostics_ingest import _proc

    base = {**_off(), "target_processed_output_type": "zarr"}
    field = next(iter(over))

    absent = _proc(tmp_path / "absent", _stand_in(**{**base, **over}))
    with pytest.raises(ProcessingError, match=raw.replace(".", r"\.")) as exc:
        absent._export_coupling_diagnostics()
    assert field in str(exc.value)

    nolist = _proc(tmp_path / "nolist", _stand_in(**{**base, **over}))
    raw_dir = tmp_path / "nolist" / "out_tritonswmm" / "x"
    raw_dir.mkdir(parents=True)
    (raw_dir / raw).write_bytes(b"\0" * 16)
    with pytest.raises(ProcessingError, match=sidecar.replace(".", r"\.")):
        nolist._export_coupling_diagnostics()

    _proc(tmp_path / "off", _stand_in(**base))._export_coupling_diagnostics()
