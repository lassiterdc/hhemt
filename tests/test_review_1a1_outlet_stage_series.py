"""Reviewer stress of the outlet stage series built from the water-level record, and the read-back gate.

Complements ``tests/test_hecras2dpipe_adapter.py`` without repeating it: a normal-depth template overridden by a
record, interpolation on an unaligned clock, case-folded mapping, a record naming an outlet the variable map omits,
and read-back/gate behaviour on malformed or look-alike blocks.
"""

from __future__ import annotations

import pytest

from hhemt.adapters import _hecras_project as hp
from hhemt.adapters import registry
from hhemt.adapters.hecras2dpipe import check_outlet_blocks, read_back_outlet_stage
from hhemt.exceptions import ConfigurationError
from tests.test_hecras2dpipe_adapter import KEY, _outlet_scenario

pytestmark = pytest.mark.contract("hecras-outlet-stage")

LOCATION = "Boundary Location={a:16},{a:16},{b:8},{b:8},{a:16},{a:16},{a:16},{a:32},{node:32}"


def _block(node: str, values, *, interval: str = "15MIN", declared: int | None = None) -> list[str]:
    count = len(values) if declared is None else declared
    return [
        LOCATION.format(a="", b="", node=f"Sys [{node}]"),
        f"Interval={interval}",
        f"Stage Hydrograph= {count} ",
        *hp._rows(values, 8, 10),
        "DSS Path=",
        "Use DSS=False",
        "Use Fixed Start Time=False",
    ]


def _file(tmp_path, *blocks: list[str]):
    path = tmp_path / "proj.u01"
    path.write_text("\n".join(["Flow Title=x", *[line for b in blocks for line in b]]) + "\n", encoding="utf-8")
    return path


# --- preparation ------------------------------------------------------------------------------------------------


def test_a_record_replaces_a_normal_depth_template_and_no_friction_slope_remains(tmp_path, monkeypatch):
    scenario = _outlet_scenario(
        tmp_path,
        monkeypatch,
        outfall="E143250 5 FREE NO",
        mapping={"E143250": "waterlevel_m"},
        record_outfalls=("E143250",),
    )
    text = registry.get(KEY).event_inputs(scenario).unsteady_text
    assert read_back_outlet_stage(text, "E143250") == pytest.approx([0.2, 0.5, 1.0])
    assert "Friction Slope=0.001" not in text.split("[E143250]", 1)[1]


def test_outlet_names_in_the_map_and_the_record_match_the_network_node_regardless_of_case(tmp_path, monkeypatch):
    scenario = _outlet_scenario(
        tmp_path,
        monkeypatch,
        outfall="E143250 -1.079 TIMESERIES water_level NO",
        stale_template=True,
        mapping={"e143250": "waterlevel_m"},
        record_outfalls=("e143250",),
    )
    text = registry.get(KEY).event_inputs(scenario).unsteady_text
    assert read_back_outlet_stage(text, "E143250") == pytest.approx([0.2, 0.5, 1.0])


def test_the_record_is_sampled_linearly_on_the_hydrograph_clock_not_copied_per_row(tmp_path, monkeypatch):
    scenario = _outlet_scenario(
        tmp_path,
        monkeypatch,
        outfall="E143250 -1.079 TIMESERIES water_level NO",
        stale_template=True,
        mapping={"E143250": "waterlevel_m"},
        record_outfalls=("E143250",),
        times=("2020-01-01 00:00", "2020-01-01 00:30"),
        levels=(0.0, 3.0),
    )
    text = registry.get(KEY).event_inputs(scenario).unsteady_text
    assert read_back_outlet_stage(text, "E143250") == pytest.approx([0.0, 1.5, 3.0])


def test_a_coarse_record_on_an_unaligned_window_is_interpolated_at_the_solver_clock(tmp_path, monkeypatch):
    scenario = _outlet_scenario(
        tmp_path,
        monkeypatch,
        outfall="E143250 -1.079 TIMESERIES water_level NO",
        stale_template=True,
        mapping={"E143250": "waterlevel_m"},
        record_outfalls=("E143250",),
        times=("2020-01-01 00:00", "2020-01-01 01:00", "2020-01-01 02:00"),
        levels=(0.0, 1.0, 2.0),
    )
    # The event now starts at 00:10 (hydrograph steps 00:10, 00:25, 00:40), between the record's hourly samples.
    (tmp_path / "event.inp").write_text(
        "[OPTIONS]\nSTART_DATE 01/01/2020\nSTART_TIME 00:10:00\nEND_DATE 01/01/2020\nEND_TIME 00:40:00\n"
    )
    text = registry.get(KEY).event_inputs(scenario).unsteady_text
    assert read_back_outlet_stage(text, "E143250") == pytest.approx([10 / 60, 25 / 60, 40 / 60], abs=1e-4)


def test_a_record_that_starts_after_the_first_step_is_refused_not_clamped(tmp_path, monkeypatch):
    scenario = _outlet_scenario(
        tmp_path,
        monkeypatch,
        outfall="E143250 -1.079 TIMESERIES water_level NO",
        stale_template=True,
        mapping={"E143250": "waterlevel_m"},
        record_outfalls=("E143250",),
        times=("2020-01-01 00:15", "2020-01-01 00:30", "2020-01-01 00:45"),
    )
    with pytest.raises(ConfigurationError, match="E143250"):
        registry.get(KEY).event_inputs(scenario)


def test_a_record_naming_an_outlet_the_variable_map_omits_is_a_named_refusal_not_a_keyerror(tmp_path, monkeypatch):
    scenario = _outlet_scenario(
        tmp_path,
        monkeypatch,
        outfall="E143250 -1.079 TIMESERIES water_level NO",
        stale_template=True,
        mapping={},
        record_outfalls=("E143250",),
    )
    with pytest.raises(ConfigurationError, match="E143250"):
        registry.get(KEY).event_inputs(scenario)


def test_a_changed_record_changes_the_event_input_stamp(tmp_path, monkeypatch):
    adapter = registry.get(KEY)
    scenario = _outlet_scenario(
        tmp_path,
        monkeypatch,
        outfall="E143250 -1.079 TIMESERIES water_level NO",
        stale_template=True,
        mapping={"E143250": "waterlevel_m"},
        record_outfalls=("E143250",),
    )
    before = adapter.input_stamp(scenario)
    assert before == adapter.input_stamp(scenario)
    scenario.ds_event_ts["waterlevel_m"].values[:] = [0.2, 0.5, 1.2]
    assert adapter.input_stamp(scenario) != before


# --- read-back and gate -----------------------------------------------------------------------------------------


def test_read_back_matches_the_exact_node_name_not_a_prefix_or_suffix(tmp_path):
    text = _file(tmp_path, _block("E1", [1.0, 1.0, 1.0]), _block("E10", [2.0, 2.0, 2.0])).read_text()
    assert read_back_outlet_stage(text, "E1") == pytest.approx([1.0, 1.0, 1.0])
    assert read_back_outlet_stage(text, "E10") == pytest.approx([2.0, 2.0, 2.0])
    assert read_back_outlet_stage(text, "E") is None


def test_a_zeroed_block_fails_only_its_own_outlet(tmp_path):
    path = _file(tmp_path, _block("A", [0.2, 0.5, 1.0]), _block("B", [0.0, 0.0, 0.0]))
    out = check_outlet_blocks(path, {"A": [0.2, 0.5, 1.0], "B": [0.2, 0.5, 1.0]})
    assert {k: v["verdict"] for k, v in out.items()} == {"A": "pass", "B": "fail"}


def test_the_tolerance_is_inclusive_at_a_millimeter_and_exclusive_beyond_it(tmp_path):
    path = _file(tmp_path, _block("A", [1.0005, 1.0, 1.0]))
    assert check_outlet_blocks(path, {"A": [1.0, 1.0, 1.0]})["A"]["verdict"] == "pass"
    path = _file(tmp_path, _block("A", [1.002, 1.0, 1.0]))
    assert check_outlet_blocks(path, {"A": [1.0, 1.0, 1.0]})["A"]["verdict"] == "fail"


@pytest.mark.parametrize("bad", ["     nan", "     inf", "    -inf"])
def test_a_non_finite_written_value_fails_the_gate(tmp_path, bad):
    path = _file(tmp_path, _block("A", [0.2, 0.5, 1.0]))
    lines = path.read_text().splitlines()
    row = next(i for i, line in enumerate(lines) if line.startswith("Stage Hydrograph=")) + 1
    lines[row] = lines[row][:8] + bad + lines[row][16:]
    path.write_text("\n".join(lines) + "\n")
    assert check_outlet_blocks(path, {"A": [0.2, 0.5, 1.0]})["A"]["verdict"] == "fail"


def test_a_block_declaring_more_values_than_it_holds_fails_instead_of_raising(tmp_path):
    path = _file(tmp_path, _block("A", [0.2, 0.5, 1.0], declared=5))
    assert check_outlet_blocks(path, {"A": [0.2, 0.5, 1.0]})["A"]["verdict"] == "fail"


def test_a_block_with_a_different_step_count_fails_even_when_the_shared_steps_agree(tmp_path):
    path = _file(tmp_path, _block("A", [0.2, 0.5]))
    assert check_outlet_blocks(path, {"A": [0.2, 0.5, 1.0]})["A"]["verdict"] == "fail"


def test_an_outlet_absent_from_the_file_or_turned_into_a_friction_slope_fails(tmp_path):
    slope = [
        LOCATION.format(a="", b="", node="Sys [B]"),
        "Friction Slope=0.001,0",
        "DSS Path=",
        "Use DSS=False",
        "Use Fixed Start Time=False",
    ]
    path = _file(tmp_path, _block("A", [0.2, 0.5, 1.0]), slope)
    out = check_outlet_blocks(path, {"B": [0.2, 0.5, 1.0], "C": [0.2, 0.5, 1.0]})
    assert {k: v["verdict"] for k, v in out.items()} == {"B": "fail", "C": "fail"}


def test_a_long_series_spanning_several_rows_reads_back_in_order(tmp_path):
    values = [round(-1.5 + 0.0137 * k, 4) for k in range(37)]
    path = _file(tmp_path, _block("A", values))
    assert read_back_outlet_stage(path.read_text(), "A") == pytest.approx(values, abs=1e-6)
    assert check_outlet_blocks(path, {"A": values})["A"]["verdict"] == "pass"
    shifted = values[1:] + values[:1]
    assert check_outlet_blocks(path, {"A": shifted})["A"]["verdict"] == "fail"


def test_an_empty_expected_series_never_passes(tmp_path):
    path = _file(tmp_path, _block("A", [0.2, 0.5, 1.0]))
    assert check_outlet_blocks(path, {"A": []})["A"]["verdict"] == "fail"
