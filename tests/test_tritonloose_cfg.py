"""AC-B-2 (chunk B2): the TRITON-only cfg writer is parametrized by adapter key, not copied (DR-6).

No solver is compiled or run: the scenario is the stand-in the cfg tests already use, the cfg is rendered text.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from hhemt import scenario as scenario_module
from hhemt.adapters import tritonloose as tritonloose_module
from hhemt.triton_cfg import render_triton_cfg
from tests.test_footprint_apply import adapter_dem, treatment
from tests.test_scenario_boundary_guards import _scenario_for_coupled_cfg

SHA = "a146fb6ed7c22790fb9a15ff854c446db4519ad2"


def _scenario(tmp_path, monkeypatch, *, loose_rows: int = 3, hydrology: bool = True):
    """A scenario that carries both cfg fields and both hydrograph pairs, and a spy on the rendered mapping."""
    scen, _ = _scenario_for_coupled_cfg(
        tmp_path, monkeypatch, rim_from_dem=False, environment="container", branch_key=SHA, recorded_sha=SHA
    )
    scen._system.cfg_system.toggle_use_swmm_for_hydrology = hydrology
    scen._analysis.cfg_analysis.footprint_treatment = None
    scen._analysis.analysis_paths = SimpleNamespace(analysis_dir=tmp_path / "analysis")
    scen._system.enabled_adapter_keys = ("triton", "tritonloose")
    loose_locs = tmp_path / "strmflow_loose" / "loc.txt"
    loose_locs.parent.mkdir()
    loose_locs.write_text("%X-Location,Y-Location\n" + "".join(f"{i},{i}\n" for i in range(loose_rows)))
    scen.scen_paths.tritonloose_cfg = tmp_path / "sim" / "TRITON_loose.cfg"
    scen.scen_paths.hyg_loose_timeseries = tmp_path / "strmflow_loose" / "tseries.hyg"
    scen.scen_paths.hyg_loose_locs = loose_locs
    seen: dict = {}
    real = scenario_module.render_triton_cfg

    def spy(mapping, *, coupled):
        seen.update(mapping)
        return real(mapping, coupled=coupled)

    monkeypatch.setattr(scenario_module, "render_triton_cfg", spy)
    return scen, seen


def _write_loose(scen):
    tritonloose_module.TritonLooseAdapter().build_inputs(scen)
    return scen.scen_paths.tritonloose_cfg.read_text()


def test_the_triton_cfg_is_the_text_the_unparametrized_writer_rendered(tmp_path, monkeypatch):
    """TRITON.cfg is byte-identical: the cfg equals the render of the mapping the base built, with ``out_triton``."""
    scen, seen = _scenario(tmp_path, monkeypatch)
    scen._n_hydrograph_sources = lambda: 4

    scen._generate_TRITON_cfg()

    written = scen.scen_paths.triton_cfg.read_text()
    assert seen["CASE_DESC"] == "evt_triton_only"
    assert seen["NUM_SOURCES"] == 4
    assert seen["HYDROGRAPH"] == scen.scen_paths.hyg_timeseries
    assert seen["HYDO_SRC_LOC"] == scen.scen_paths.hyg_locs
    assert seen["DEM"] == scen._system.sys_paths.dem_processed
    expected, _ = scenario_module.set_hhemt_output_folder(render_triton_cfg(seen, coupled=False), "out_triton")
    assert written == expected
    assert "out_tritonloose" not in written


def test_the_triton_cfg_log_field_is_set_only_when_a_cfg_was_written(tmp_path, monkeypatch):
    scen, _ = _scenario(tmp_path, monkeypatch)
    sets: list[bool] = []
    scen.log = SimpleNamespace(triton_cfg_created=SimpleNamespace(set=sets.append))

    scen._generate_TRITON_cfg()
    assert sets == [True]

    scen.scen_paths.triton_cfg = None
    scen._generate_TRITON_cfg()
    assert sets == [True]


def test_the_loose_cfg_names_the_loose_hydrograph_pair_and_the_loose_output_folder(tmp_path, monkeypatch):
    scen, seen = _scenario(tmp_path, monkeypatch)

    written = _write_loose(scen)

    assert seen["HYDROGRAPH"] == scen.scen_paths.hyg_loose_timeseries
    assert seen["HYDO_SRC_LOC"] == scen.scen_paths.hyg_loose_locs
    assert seen["CASE_DESC"] == "evt_triton_loose"
    assert str(scen.scen_paths.hyg_loose_timeseries) in written
    assert str(scen.scen_paths.hyg_loose_locs) in written
    assert "out_tritonloose" in written
    expected, _ = scenario_module.set_hhemt_output_folder(render_triton_cfg(seen, coupled=False), "out_tritonloose")
    assert written == expected
    assert not scen.scen_paths.triton_cfg.exists(), "the loose writer wrote the triton cfg"


@pytest.mark.parametrize("rows", [0, 1, 5])
def test_num_sources_is_the_row_count_of_the_loose_locations_file_with_the_hydrology_toggle_off(
    tmp_path, monkeypatch, rows
):
    """The loose count carries no hydrology gate; a dry event's header-only file reads 0."""
    scen, seen = _scenario(tmp_path, monkeypatch, loose_rows=rows, hydrology=False)
    scen._n_hydrograph_sources = lambda: pytest.fail("the loose writer used the hydrology count")

    _write_loose(scen)

    assert seen["NUM_SOURCES"] == rows


def test_a_footprint_treatment_reaches_each_cfg_through_its_own_adapter_dem(tmp_path, monkeypatch):
    scen, seen = _scenario(tmp_path, monkeypatch)
    scen._analysis.cfg_analysis.footprint_treatment = treatment()

    _write_loose(scen)
    loose_dem = seen["DEM"]
    scen._generate_TRITON_cfg()
    triton_dem = seen["DEM"]

    assert loose_dem == adapter_dem(scen, "tritonloose")
    assert Path(loose_dem).parent.name == "tritonloose"
    assert triton_dem == adapter_dem(scen, "triton")
    assert Path(triton_dem).parent.name == "triton"


def test_the_loose_writer_reads_no_triton_cfg_attribute_when_triton_is_not_listed(tmp_path, monkeypatch):
    scen, _ = _scenario(tmp_path, monkeypatch)
    del scen.scen_paths.triton_cfg  # a read of it now raises AttributeError

    written = _write_loose(scen)

    assert "out_tritonloose" in written


def test_a_writer_whose_cfg_path_is_none_writes_nothing_and_says_so(tmp_path, monkeypatch):
    scen, _ = _scenario(tmp_path, monkeypatch)
    scen.scen_paths.tritonloose_cfg = None

    written = scen._write_surface_triton_cfg(
        "tritonloose",
        cfg_attr="tritonloose_cfg",
        hyg_timeseries_attr="hyg_loose_timeseries",
        hyg_locs_attr="hyg_loose_locs",
        case_suffix="_triton_loose",
        n_sources=1,
    )

    assert written is False
    assert not scen.scen_paths.triton_cfg.exists()


def test_the_loose_observation_file_sits_beside_the_loose_cfg(tmp_path, monkeypatch):
    scen, _ = _scenario(tmp_path, monkeypatch)
    scen.scen_paths.tritonloose_cfg = tmp_path / "elsewhere" / "TRITON_loose.cfg"
    asked: list[Path] = []
    real = scenario_module.triton_input_settings

    def spy(*args, observation_file, **kwargs):
        asked.append(observation_file)
        return real(*args, observation_file=observation_file, **kwargs)

    monkeypatch.setattr(scenario_module, "triton_input_settings", spy)

    _write_loose(scen)

    assert scen.scen_paths.tritonloose_cfg.exists()
    assert asked == [tmp_path / "elsewhere" / scenario_module.OBSERVATION_FILE_NAME]


# --- a scenario that runs no hydrology reads its window from hydraulics.inp, whatever the toggle says -------------


def _real_sim_window(scen, tmp_path):
    """Use the scenario's own window-source rule instead of the fixture's stand-in."""
    del scen._swmm_inp_for_sim_duration
    scen.scen_paths.swmm_hydro_inp = tmp_path / "hydro.inp"


@pytest.mark.parametrize("enabled", [("tritonloose",), ("swmm",), ("swmm", "tritonloose")])
def test_an_analysis_that_runs_no_hydrology_reads_the_hydraulics_window_with_the_toggle_on(
    tmp_path, monkeypatch, enabled
):
    """Loose-only and swmm-only analyses with ``toggle_use_swmm_for_hydrology`` True: no hydro.inp is ever written."""
    scen, _ = _scenario(tmp_path, monkeypatch, hydrology=True)
    _real_sim_window(scen, tmp_path)
    scen._system.enabled_adapter_keys = enabled

    assert scen._swmm_inp_for_sim_duration() == scen.scen_paths.swmm_hydraulics_inp


def test_a_loose_only_analysis_with_the_hydrology_toggle_on_writes_its_cfg(tmp_path, monkeypatch):
    scen, _ = _scenario(tmp_path, monkeypatch, hydrology=True)
    _real_sim_window(scen, tmp_path)
    scen._system.enabled_adapter_keys = ("tritonloose",)

    assert "out_tritonloose" in _write_loose(scen)


def test_a_loose_only_analysis_with_the_hydrology_toggle_off_reads_the_hydraulics_window(tmp_path, monkeypatch):
    scen, _ = _scenario(tmp_path, monkeypatch, hydrology=False)
    _real_sim_window(scen, tmp_path)
    scen._system.enabled_adapter_keys = ("tritonloose",)

    assert scen._swmm_inp_for_sim_duration() == scen.scen_paths.swmm_hydraulics_inp
    assert "out_tritonloose" in _write_loose(scen)


@pytest.mark.parametrize(
    "enabled",
    [("triton", "tritonloose"), ("triton", "tritonswmm", "swmm", "tritonloose"), ("tritonswmm", "tritonloose")],
)
def test_an_analysis_that_also_runs_hydrology_reads_the_hydrology_window(tmp_path, monkeypatch, enabled):
    scen, _ = _scenario(tmp_path, monkeypatch, hydrology=True)
    _real_sim_window(scen, tmp_path)
    scen._system.enabled_adapter_keys = enabled

    assert scen._swmm_inp_for_sim_duration() == tmp_path / "hydro.inp"
    assert "out_tritonloose" in _write_loose(scen)


@pytest.mark.parametrize("enabled", [("swmm",), ("tritonloose",)])
def test_a_scenario_preparation_with_the_hydrology_toggle_on_reads_its_window_from_hydraulics_inp(
    tmp_path, monkeypatch, enabled
):
    """prepare_scenario of a swmm-only (and a loose-only) analysis, toggle True, reaches the window reader and passes.

    The stub system is the boundary-guard preparation stub; preparation runs to its end, where the forcing-window
    check is replaced by a spy that calls the scenario's real ``_swmm_inp_for_sim_duration``.
    """
    from tests.test_scenario_boundary_guards import _scenario_for_preparation

    scen, calls = _scenario_for_preparation(tmp_path, "FLOW_UNITS CMS")
    scen._system.enabled_adapter_keys = enabled
    assert scen._system.cfg_system.toggle_use_swmm_for_hydrology is True
    scen._input_generator.create_external_boundary_condition_files = lambda: None
    scen._write_adapter_inputs = lambda **kwargs: None
    scen._copy_triton_only_build_folder_to_sim = lambda: None
    scen._analysis = SimpleNamespace(cfg_analysis=SimpleNamespace(execution_environment="container"))
    # The runoff models are not what this test asks about (a loose-only run writes its model through the real
    # role writer); only which window file the reader picks is.
    monkeypatch.setattr(scenario_module.runoff, "prepare_runoff", lambda scenario, **kwargs: None)
    monkeypatch.setattr(scenario_module.runoff, "write_runoff_hydrographs", lambda scenario: None)
    window_files: list[Path] = []
    monkeypatch.setattr(
        scenario_module,
        "_assert_scenario_forcing_window_agreement",
        lambda scenario: window_files.append(scenario._swmm_inp_for_sim_duration()),
    )
    scen.scen_paths.swmm_hydro_inp = tmp_path / "sim" / "hydro.inp"

    scen.prepare_scenario()

    assert window_files == [scen.scen_paths.swmm_hydraulics_inp]
    assert "hydrology run" not in calls
