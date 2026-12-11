"""AC-C3-1 (DR-8, DR-9): the TRITON cfg writes its three runoff keys as one unit, and preflight refuses an
unconfirmed or non-SHA ``TRITONSWMM_branch_key`` for ``rain_on_grid``.

No solver runs: the cfg text is rendered from a mapping, and the refusal is read from ``ValidationResult``.
"""

from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from hhemt import runoff
from hhemt.adapters import _triton_family
from hhemt.exceptions import ProcessingError
from hhemt.triton_cfg import render_triton_cfg
from hhemt.validation import ValidationResult, _validate_runoff_source

CONFIRMED = "c" * 40
RATE_FILE = Path("/sim/rain_on_grid/rain_rates.txt")
ZONE_MAP = Path("/sim/rain_on_grid/zones.asc")

_BASE = {
    "CASE_DESC": "case",
    "DEM": "dem.asc",
    "SWMM": "#DISABLED_FOR_TRITON_ONLY",
    "MH_DIAM": 1,
    "MH_LOSS": 1,
    "NUM_SOURCES": 0,
    "OUT_FORMAT": "ASC",
    "HYDROGRAPH": "h.txt",
    "HYDO_SRC_LOC": "l.txt",
    "MANNINGS": "n.asc",
    "MAN_FILE_TOGGLE": "",
    "CONST_MAN_TOGGLE": "#",
    "CONST_MAN": 0.03,
    "NUM_EXT_BC": 0,
    "EXTBC_DIR": "bc",
    "EXTBC_FILE": "bc.txt",
    "SIM_DUR_S": 3600,
    "TSTEP_S": 1,
    "REPORTING_TSTEP_S": 60,
    "OPEN_BOUNDARIES": 0,
    "COURANT": 0.5,
    "HEXTRA": 0.001,
}
_UNIT = {"RUNOFF_ZONES": 3, "RUNOFF_RATE_FILE": RATE_FILE, "RUNOFF_ZONE_MAP": ZONE_MAP}


def _active_keys(text: str) -> dict[str, str]:
    """The uncommented ``key=value`` lines of a cfg."""
    return {m.group(1): m.group(2) for m in re.finditer(r"^([A-Za-z_]+)=(.*)$", text, flags=re.MULTILINE)}


@pytest.mark.parametrize("coupled", [True, False])
def test_rain_on_grid_cfg_carries_the_three_runoff_keys_together_and_input_option_seq(coupled) -> None:
    keys = _active_keys(render_triton_cfg({**_BASE, **_UNIT}, coupled=coupled))
    assert keys["num_runoffs"] == "3"
    assert keys["runoff_filename"] == f'"{RATE_FILE}"'
    assert keys["runoff_map"] == f'"{ZONE_MAP}"'
    assert keys["input_option"] == "SEQ"


def test_swmm_hydrographs_cfg_carries_num_runoffs_zero_and_neither_file_key() -> None:
    keys = _active_keys(render_triton_cfg(_BASE, coupled=True))
    assert keys["num_runoffs"] == "0"
    assert "runoff_filename" not in keys and "runoff_map" not in keys
    assert keys["input_option"] == "SEQ"


@pytest.mark.parametrize("missing", sorted(_UNIT))
def test_a_mapping_with_only_some_of_the_runoff_unit_is_refused(missing) -> None:
    partial = {k: v for k, v in _UNIT.items() if k != missing}
    with pytest.raises(ProcessingError, match="together or not at all"):
        render_triton_cfg({**_BASE, **partial}, coupled=True)


def _scenario(selection: str, gauges: list[str], sim_folder: Path):
    return SimpleNamespace(
        _analysis=SimpleNamespace(cfg_analysis=SimpleNamespace(runoff_source=selection)),
        _system=SimpleNamespace(cfg_system=SimpleNamespace()),
        scen_paths=SimpleNamespace(sim_folder=sim_folder),
    )


def test_the_family_settings_count_every_gauge_plus_the_outside_zone(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(runoff, "rain_zone_gauges", lambda cfg_system: ["G1", "G2"])
    settings = _triton_family.rain_on_grid_cfg_settings(_scenario("rain_on_grid", ["G1", "G2"], tmp_path))
    assert settings["RUNOFF_ZONES"] == 3
    assert settings["RUNOFF_RATE_FILE"] == tmp_path / "rain_on_grid" / "rain_rates.txt"
    assert settings["RUNOFF_ZONE_MAP"] == tmp_path / "rain_on_grid" / "zones.asc"
    assert render_triton_cfg({**_BASE, **settings}, coupled=False).count("runoff_map=") == 1


def test_the_family_settings_are_empty_under_swmm_hydrographs(tmp_path) -> None:
    assert _triton_family.rain_on_grid_cfg_settings(_scenario("swmm_hydrographs", [], tmp_path)) == {}


def _preflight(branch_key, keys=("triton",)):
    cfg_system = SimpleNamespace(
        subcatchment_raingage_mapping=Path("mapping.csv"),
        rain_on_grid_outside_rate_mm_per_hr=0.0,
        TRITONSWMM_branch_key=branch_key,
    )
    cfg_analysis = SimpleNamespace(runoff_source="rain_on_grid", adapter_keys=list(keys))
    result = ValidationResult(context="test")
    _validate_runoff_source(cfg_system, cfg_analysis, result)
    return result


@pytest.fixture
def confirmed(monkeypatch) -> None:
    monkeypatch.setattr(_triton_family, "CONFIRMED_RAIN_ON_GRID_COMMITS", frozenset({CONFIRMED}))


@pytest.mark.parametrize("branch_key", ["develop", "c" * 7, "d" * 40, None])
@pytest.mark.parametrize("keys", [("triton",), ("tritonswmm",), ("triton", "tritonswmm")])
def test_an_unconfirmed_or_non_sha_branch_key_is_refused_naming_each_adapter(confirmed, branch_key, keys) -> None:
    errors = _preflight(branch_key, keys).errors
    assert [e.field for e in errors] == ["system.TRITONSWMM_branch_key"]
    assert all(repr(k) in errors[0].message for k in keys)


def test_a_confirmed_full_sha_passes(confirmed) -> None:
    assert _preflight(CONFIRMED, ("triton", "tritonswmm")).is_valid


def test_the_confirmed_set_holds_only_full_lowercase_shas() -> None:
    assert all(re.fullmatch(r"[0-9a-f]{40}", sha) for sha in _triton_family.CONFIRMED_RAIN_ON_GRID_COMMITS)


def _write_scenario_cfg(monkeypatch, tmp_path: Path, selection: str) -> dict[str, str]:
    """The active keys of the cfg ``TRITONSWMM_scenario._write_surface_triton_cfg`` writes for a stand-in scenario."""
    import pandas as pd

    from hhemt import scenario as scenario_module

    monkeypatch.setattr(runoff, "rain_zone_gauges", lambda cfg_system: ["G1", "G2"])
    monkeypatch.setattr(scenario_module, "triton_dem_path", lambda *a, **k: tmp_path / "dem.asc")
    monkeypatch.setattr(
        scenario_module,
        "triton_input_settings",
        lambda *a, **k: {
            "TIME_SERIES_FLAG": 0,
            "OBSERVATION_LOC_FILE": "",
            "PRINT_OBSERVATION": None,
            "H_INFILE": None,
            "QX_INFILE": None,
            "QY_INFILE": None,
        },
    )
    options = SimpleNamespace(
        Value=SimpleNamespace(
            START_DATE="01/01/2020", START_TIME="00:00:00", END_DATE="01/01/2020", END_TIME="01:00:00"
        )
    )
    monkeypatch.setattr(
        scenario_module.swmmio, "Model", lambda path: SimpleNamespace(inp=SimpleNamespace(options=options))
    )
    extbc = tmp_path / "extbc.csv"
    pd.DataFrame({"a": []}).to_csv(extbc, index=False)
    cfg_path = tmp_path / "TRITON.cfg"
    cfg_analysis = SimpleNamespace(
        runoff_source=selection,
        TRITON_raw_output_type="asc",
        hydraulic_timestep_s=1,
        TRITON_reporting_timestep_s=60,
        open_boundaries=0,
        TRITON_courant_number=0.5,
        TRITON_hextra_m=0.001,
        TRITON_fixed_timestep=False,
        TRITON_domain_decomposition="static",
        TRITON_domain_decomposition_check_factor=None,
        TRITON_progress_print_iterations=10000,
    )
    stub = SimpleNamespace(
        scen_paths=SimpleNamespace(
            triton_cfg=cfg_path, hyg_timeseries="h.txt", hyg_locs="l.txt", extbc_loc=extbc, sim_folder=tmp_path
        ),
        _system=SimpleNamespace(
            cfg_system=SimpleNamespace(toggle_use_constant_mannings=True, constant_mannings=0.03),
            sys_paths=SimpleNamespace(mannings_processed="n.asc"),
        ),
        _analysis=SimpleNamespace(cfg_analysis=cfg_analysis, cfg_hpc_system=None),
        _swmm_inp_for_sim_duration=lambda: "x.inp",
        _write_initial_water_surface=lambda: None,
        sim_id_str="0",
    )
    scenario_module.TRITONSWMM_scenario._write_surface_triton_cfg(
        stub,
        "triton",
        cfg_attr="triton_cfg",
        hyg_timeseries_attr="hyg_timeseries",
        hyg_locs_attr="hyg_locs",
        case_suffix="_triton_only",
        n_sources=0,
    )
    return _active_keys(cfg_path.read_text())


def test_a_scenario_written_cfg_carries_the_runoff_unit_under_rain_on_grid(monkeypatch, tmp_path) -> None:
    keys = _write_scenario_cfg(monkeypatch, tmp_path, "rain_on_grid")
    assert keys["num_runoffs"] == "3"
    assert keys["runoff_filename"] == f'"{tmp_path / "rain_on_grid" / "rain_rates.txt"}"'
    assert keys["runoff_map"] == f'"{tmp_path / "rain_on_grid" / "zones.asc"}"'


def test_a_scenario_written_cfg_keeps_num_runoffs_zero_under_swmm_hydrographs(monkeypatch, tmp_path) -> None:
    keys = _write_scenario_cfg(monkeypatch, tmp_path, "swmm_hydrographs")
    assert keys["num_runoffs"] == "0"
    assert "runoff_filename" not in keys and "runoff_map" not in keys
