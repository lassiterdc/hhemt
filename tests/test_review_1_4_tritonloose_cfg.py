"""Reviewer probes for chunk 1.4 (DR-6, AC-B-2, G22 Q2): what the coder's cfg tests do not pin.

No solver is compiled or run: rendered cfg text and stand-in scenarios only.
"""

from __future__ import annotations

import pytest

from hhemt import scenario as scenario_module
from hhemt.adapters import registry
from tests.test_tritonloose_cfg import _real_sim_window, _scenario, _write_loose

ALLOWED_DIFFERENCES = {
    "# TRITON-SWMM config file - evt_triton_only",
    "hydrograph_filename",
    "output_folder",
    "src_loc_file",
}


def test_the_descriptor_output_dirs_are_the_literals_the_writer_used_to_hard_code() -> None:
    assert registry.descriptor("triton").output_dir == "out_triton"
    assert registry.descriptor("tritonloose").output_dir == "out_tritonloose"


def test_the_two_cfgs_differ_only_where_the_adapter_owns_the_value(tmp_path, monkeypatch) -> None:
    scen, _ = _scenario(tmp_path, monkeypatch, loose_rows=2)
    scen._n_hydrograph_sources = lambda: 2
    scen._generate_TRITON_cfg()
    _write_loose(scen)
    triton = scen.scen_paths.triton_cfg.read_text().splitlines()
    loose = scen.scen_paths.tritonloose_cfg.read_text().splitlines()
    assert len(triton) == len(loose)
    differing = [(a, b) for a, b in zip(triton, loose, strict=True) if a != b]
    assert differing, "the two cfgs are identical"
    keys = {a.split("=")[0].strip() for a, _ in differing}
    assert keys <= ALLOWED_DIFFERENCES, keys
    assert "out_tritonloose" not in "\n".join(triton)
    assert "out_tritonloose" in "\n".join(loose)


def test_the_loose_cfg_never_names_the_hydrology_hydrograph_pair(tmp_path, monkeypatch) -> None:
    scen, _ = _scenario(tmp_path, monkeypatch)
    written = _write_loose(scen)
    assert str(scen.scen_paths.hyg_timeseries) not in written
    assert str(scen.scen_paths.hyg_locs) not in written


def test_a_none_cfg_path_reads_no_hydrograph_attribute_either(tmp_path, monkeypatch) -> None:
    scen, _ = _scenario(tmp_path, monkeypatch)
    scen.scen_paths.tritonloose_cfg = None
    del scen.scen_paths.hyg_loose_timeseries
    del scen.scen_paths.hyg_loose_locs
    assert (
        scen._write_surface_triton_cfg(
            "tritonloose",
            cfg_attr="tritonloose_cfg",
            hyg_timeseries_attr="hyg_loose_timeseries",
            hyg_locs_attr="hyg_loose_locs",
            case_suffix="_triton_loose",
            n_sources=0,
        )
        is False
    )


def test_a_zero_source_loose_cfg_still_renders_and_states_zero_sources(tmp_path, monkeypatch) -> None:
    scen, seen = _scenario(tmp_path, monkeypatch, loose_rows=0, hydrology=False)
    written = _write_loose(scen)
    assert seen["NUM_SOURCES"] == 0
    assert "out_tritonloose" in written


@pytest.mark.parametrize("enabled", [("tritonloose",), ("swmm",)])
def test_a_loose_only_or_swmm_only_analysis_with_the_toggle_on_reads_its_window_from_hydraulics_inp(
    tmp_path, monkeypatch, enabled
) -> None:
    """G23: no hydrology source runs for these analyses, so the window comes from hydraulics.inp, never a refusal."""
    scen, _ = _scenario(tmp_path, monkeypatch, hydrology=True)
    _real_sim_window(scen, tmp_path)
    scen._system.enabled_adapter_keys = enabled
    assert scen._swmm_inp_for_sim_duration() == scen.scen_paths.swmm_hydraulics_inp


@pytest.mark.parametrize("enabled", [("triton",), ("tritonswmm",), ("triton", "tritonloose")])
def test_an_analysis_with_a_hydrology_source_reads_hydro_inp(tmp_path, monkeypatch, enabled) -> None:
    scen, _ = _scenario(tmp_path, monkeypatch, hydrology=True)
    _real_sim_window(scen, tmp_path)
    scen._system.enabled_adapter_keys = enabled
    assert scen._swmm_inp_for_sim_duration() == scen.scen_paths.swmm_hydro_inp


def test_a_swmm_only_analysis_with_the_toggle_off_reads_the_hydraulics_window(tmp_path, monkeypatch) -> None:
    scen, _ = _scenario(tmp_path, monkeypatch, hydrology=False)
    _real_sim_window(scen, tmp_path)
    scen._system.enabled_adapter_keys = ("swmm",)
    assert scen._swmm_inp_for_sim_duration() == scen.scen_paths.swmm_hydraulics_inp


def test_a_rain_on_grid_analysis_with_the_toggle_on_counts_zero_sources_without_reading_the_file(
    tmp_path, monkeypatch
) -> None:
    """Only SWMM hydrology writes ``strmflow/loc.txt``: under ``rain_on_grid`` the count is 0, whatever the toggle."""
    scen, _ = _scenario(tmp_path, monkeypatch, hydrology=True)
    del scen._n_hydrograph_sources  # the fixture stubs the count; this test is about the real one
    scen._system.enabled_adapter_keys = ("triton",)
    scen.scen_paths.hyg_locs = tmp_path / "strmflow" / "loc.txt"  # never written, as under rain_on_grid
    scen._analysis.cfg_analysis.runoff_source = "rain_on_grid"
    assert scen._n_hydrograph_sources() == 0

    scen._analysis.cfg_analysis.runoff_source = "swmm_hydrographs"
    scen.scen_paths.hyg_locs.parent.mkdir()
    scen.scen_paths.hyg_locs.write_text("%X-Location,Y-Location\n1,1\n2,2\n")
    assert scen._n_hydrograph_sources() == 2


def test_the_old_wrapper_name_is_gone_but_the_gate_stays(tmp_path, monkeypatch) -> None:
    assert callable(scenario_module.TRITONSWMM_scenario._generate_TRITON_cfg)
    assert callable(scenario_module.TRITONSWMM_scenario._write_surface_triton_cfg)
