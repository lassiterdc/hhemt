"""Reviewer probes for chunk 1.3 (DR-3, DR-4, AC-B-1).

Edges of the ponding override, the window rule and the closure check.

No SWMM is executed and no solver runs; every check is on text, tables or stand-in scenarios.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from hhemt import runoff
from hhemt.exceptions import ProcessingError

DRIVER = """[TITLE]
loose

[OPTIONS]
FLOW_UNITS           CMS
ALLOW_PONDING        YES   ; keep this comment
START_DATE           01/01/2020
START_TIME           00:00:00
REPORT_START_DATE    01/01/2020
REPORT_START_TIME    00:00:00

[JUNCTIONS]
J1 0 1 0 0 0
"""


def _ponding_rows(text: str) -> list[str]:
    return [line for line in text.splitlines() if line.split(";")[0].split()[:1] == ["ALLOW_PONDING"]]


def test_a_yes_row_is_replaced_in_place_keeping_its_comment() -> None:
    out = runoff.set_allow_ponding_no(DRIVER)
    rows = _ponding_rows(out)
    assert len(rows) == 1 and rows[0].split(";")[0].split()[1] == "NO"
    assert "; keep this comment" in rows[0]
    assert out.splitlines().index(rows[0]) == DRIVER.splitlines().index(_ponding_rows(DRIVER)[0])


def test_setting_ponding_is_idempotent_and_leaves_other_options_alone() -> None:
    once = runoff.set_allow_ponding_no(DRIVER)
    assert runoff.set_allow_ponding_no(once) == once
    for key in ("FLOW_UNITS", "START_DATE", "REPORT_START_TIME"):
        assert runoff._option_value(once, key) == runoff._option_value(DRIVER, key)


def test_a_lowercase_key_is_found_and_not_duplicated() -> None:
    text = DRIVER.replace("ALLOW_PONDING        YES", "allow_ponding        YES")
    out = runoff.set_allow_ponding_no(text)
    assert len(_ponding_rows(out.replace("allow_ponding", "ALLOW_PONDING"))) == 1
    assert "YES" not in out.split("[JUNCTIONS]")[0]


def test_a_missing_row_is_inserted_inside_the_first_options_section_only() -> None:
    text = "\n".join(line for line in DRIVER.splitlines() if "ALLOW_PONDING" not in line) + "\n"
    out = runoff.set_allow_ponding_no(text)
    head, tail = out.split("[JUNCTIONS]")
    assert len(_ponding_rows(head)) == 1 and not _ponding_rows(tail)
    assert out.count("ALLOW_PONDING") == 1


def test_a_text_with_no_options_section_gains_one() -> None:
    out = runoff.set_allow_ponding_no("[JUNCTIONS]\nJ1 0 1 0 0 0\n")
    assert "[OPTIONS]" in out and len(_ponding_rows(out)) == 1


@pytest.mark.parametrize(
    "old,new",
    [
        ("REPORT_START_DATE    01/01/2020", "REPORT_START_DATE    01/02/2020"),
        ("REPORT_START_TIME    00:00:00", "REPORT_START_TIME    00:00:10"),
    ],
)
def test_a_report_start_that_differs_from_start_is_refused(old: str, new: str) -> None:
    with pytest.raises(ProcessingError):
        runoff.refuse_report_start_after_start(DRIVER.replace(old, new), Path("loose.inp"))


def test_matching_start_and_report_start_pass() -> None:
    runoff.refuse_report_start_after_start(DRIVER, Path("loose.inp"))


def _frame(volume_m3: float, columns: int = 1, steps: int = 7, hours: float = 1.0) -> pd.DataFrame:
    t = np.linspace(0.0, hours, steps)
    q = np.full(steps, volume_m3 / columns / (hours * 3600.0))
    data = {"timestep": t}
    data.update({(float(i), 0.0): q for i in range(columns)})
    return pd.DataFrame(data)


def _closure(monkeypatch: pytest.MonkeyPatch, v_rpt: float, frame: pd.DataFrame, **kw) -> bool:
    monkeypatch.setattr(runoff, "rpt_flooding_volume_m3", lambda path: v_rpt)
    return runoff.check_flooding_closure(frame, Path("x.rpt"), **kw)


def test_the_volume_is_summed_over_cells_and_scales_with_hours() -> None:
    assert runoff.hydrograph_volume_m3(_frame(3600.0, columns=3)) == pytest.approx(3600.0)
    assert runoff.hydrograph_volume_m3(_frame(100.0, hours=2.0)) == pytest.approx(100.0)


def test_an_under_volume_hydrograph_fails_as_well_as_an_over_volume_one(monkeypatch) -> None:
    assert _closure(monkeypatch, 1000.0, _frame(1000.0)) is False
    with pytest.raises(ProcessingError):
        _closure(monkeypatch, 1000.0, _frame(1000.0 * (1 - 3 * runoff.FLOODING_CLOSURE_RTOL)))
    with pytest.raises(ProcessingError):
        _closure(monkeypatch, 1000.0, _frame(1000.0 * (1 + 3 * runoff.FLOODING_CLOSURE_RTOL)))


def test_the_relative_tolerance_is_the_rtol_argument(monkeypatch) -> None:
    assert _closure(monkeypatch, 1000.0, _frame(1100.0), rtol=0.2) is False
    with pytest.raises(ProcessingError):
        _closure(monkeypatch, 1000.0, _frame(1100.0), rtol=0.05)


def test_a_volume_at_the_floor_is_dry_and_just_above_it_is_not(monkeypatch) -> None:
    assert _closure(monkeypatch, 1.0, _frame(0.0)) is True
    assert _closure(monkeypatch, 1.0, _frame(1.0)) is True
    with pytest.raises(ProcessingError):
        _closure(monkeypatch, 1.0, _frame(1.5))
    assert _closure(monkeypatch, 1.001, _frame(1.001)) is False


def test_a_dry_event_with_no_source_columns_is_recorded_dry(monkeypatch) -> None:
    assert _closure(monkeypatch, 0.0, pd.DataFrame({"timestep": [0.0, 1.0]})) is True


def test_the_refusal_names_both_volumes_and_the_tolerance(monkeypatch) -> None:
    with pytest.raises(ProcessingError) as refused:
        _closure(monkeypatch, 500.0, _frame(900.0))
    for token in ("V_hyg", "V_rpt", "tolerance"):
        assert token in str(refused.value)


def test_the_closure_check_neither_prints_nor_exits(monkeypatch, capsys) -> None:
    with pytest.raises(ProcessingError):
        _closure(monkeypatch, 500.0, _frame(900.0))
    assert capsys.readouterr().out == ""


def _scenario(enabled, hydrology=True, runoff_source="swmm_hydrographs"):
    return SimpleNamespace(
        _system=SimpleNamespace(
            cfg_system=SimpleNamespace(toggle_use_swmm_for_hydrology=hydrology), enabled_adapter_keys=enabled
        ),
        _analysis=SimpleNamespace(cfg_analysis=SimpleNamespace(runoff_source=runoff_source)),
    )


def test_runoff_source_for_is_gone_everywhere() -> None:
    assert not hasattr(runoff, "runoff_source_for")
    root = Path(__file__).resolve().parent.parent
    offenders = [
        str(p.relative_to(root))
        for folder in ("src", "tests")
        for p in (root / folder).rglob("*.py")
        if p.name != Path(__file__).name
        and "runoff_source_for(" in p.read_text(encoding="utf-8", errors="ignore")
        or (p.name != Path(__file__).name and 'runoff_source_for"' in p.read_text(encoding="utf-8", errors="ignore"))
    ]
    assert offenders == []


def test_an_unknown_source_name_is_refused(monkeypatch) -> None:
    import dataclasses

    from hhemt.adapters import registry

    real = registry.descriptor
    monkeypatch.setattr(
        registry,
        "descriptor",
        lambda key: dataclasses.replace(real(key), runoff_sources={"swmm_hydrographs": "nonexistent"}),
    )
    with pytest.raises(ProcessingError):
        runoff.runoff_sources_for(_scenario(("tritonloose",)))


def test_the_flooding_source_is_not_gated_by_the_hydrology_switch_and_hydrology_is() -> None:
    kinds = [type(s) for s in runoff.runoff_sources_for(_scenario(("triton", "tritonloose"), hydrology=False))]
    assert kinds == [runoff.SWMMFloodingRunoff]
    kinds = [type(s) for s in runoff.runoff_sources_for(_scenario(("triton", "tritonloose"), hydrology=True))]
    assert kinds == [runoff.SWMMHydrologyRunoff, runoff.SWMMFloodingRunoff]


def test_the_sources_tuple_is_the_same_for_the_same_scenario_and_sources_are_distinct_objects() -> None:
    scenario = _scenario(("triton", "tritonloose"))
    first, second = runoff.runoff_sources_for(scenario), runoff.runoff_sources_for(scenario)
    assert [type(s) for s in first] == [type(s) for s in second]
    assert len({id(s) for s in first}) == len(first)


# --- repair probes (98ecf045): the node-results refusal in read_flooding_by_node; no SWMM, no solver ---


def _fake_output(monkeypatch, nodes: dict) -> None:
    class _Out:
        units = {"flow": "CMS"}

        def __init__(self, path):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    _Out.nodes = nodes
    import pyswmm

    from hhemt import swmm_output_parser

    monkeypatch.setattr(pyswmm, "Output", _Out)
    monkeypatch.setattr(
        swmm_output_parser, "_out_time_axis", lambda out, path: pd.to_datetime(["2020-01-01 00:00", "2020-01-01 01:00"])
    )
    monkeypatch.setattr(swmm_output_parser, "_out_series_values", lambda *a, **k: [1.0, 2.0])


def _locs(*keys: str) -> pd.DataFrame:
    return pd.DataFrame({"node_key": list(keys), "dem_x_coord": [5.0] * len(keys), "dem_y_coord": [5.0] * len(keys)})


def test_an_absent_outfall_alone_is_not_refused(tmp_path, monkeypatch) -> None:
    _fake_output(monkeypatch, {"J1": 0})
    series, times = runoff.read_flooding_by_node(tmp_path / "loose.out", _locs("J1", "O1"), ["O1"])
    assert list(series) == ["J1"] and list(times) == [0.0, 1.0]


def test_refusal_lists_only_absent_non_outfall_nodes_once_and_names_the_file(tmp_path, monkeypatch) -> None:
    _fake_output(monkeypatch, {"J1": 0})
    out = tmp_path / "loose.out"
    with pytest.raises(ProcessingError) as excinfo:
        runoff.read_flooding_by_node(out, _locs("J1", "J2", "J2", "J3", "O1"), ["O1"])
    err = excinfo.value
    assert err.filepath == out and err.operation == "read_flooding_by_node"
    assert "['J2', 'J3']" in err.reason and "NODES ALL" in err.reason


def test_a_dry_network_with_no_nodes_is_not_refused(tmp_path, monkeypatch) -> None:
    _fake_output(monkeypatch, {})
    series, times = runoff.read_flooding_by_node(tmp_path / "loose.out", _locs(), [])
    assert series == {} and list(times) == [0.0, 1.0]
