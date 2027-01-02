"""Reviewer check of launch patch 3: the plan-end clip reaches the plan file the adapter writes (the committed tests
cover only the helper), for a hydrograph that ends before the SWMM window does."""

from __future__ import annotations

import json
import re

from hhemt.adapters import _hecras_family as family
from hhemt.adapters import _hecras_names as names
from hhemt.adapters import registry
from tests.test_hecras2d_adapter import _scenario  # the committed build_inputs harness


def _plan_dates(tmp_path, hyg_text: str) -> str:
    scenario = _scenario(tmp_path)
    system = scenario._system
    extra = registry.get("hecras2d").shared_stamp_extra(system)
    mesh = family.hp.MeshSettings("grid_matched")
    shared = family.shared_build_dir(system, mesh, family.prepared_grid(system), extra=extra)
    shared.mkdir(parents=True)
    (shared / "shared_result.json").write_text(json.dumps({"steps": [{"ok": True}]}))
    (shared / "proj.g01").write_text("geometry text")
    (shared / f"proj.g{names.GEOMETRY_NUMBER}.hdf").write_bytes(b"")
    (shared / "inflow_points.json").write_text(json.dumps([["n1", 1015.0, 2025.0]]))
    (tmp_path / "hyg.csv").write_text(hyg_text)
    (tmp_path / "locs.csv").write_text("1016.0,2024.0\n")
    inp = tmp_path / "x.inp"
    inp.write_text("[OPTIONS]\nSTART_DATE 01/01/2020\nSTART_TIME 00:00:00\nEND_DATE 01/01/2020\nEND_TIME 00:30:00\n")
    cfg = scenario._analysis.cfg_analysis
    cfg.hydraulic_timestep_s, cfg.TRITON_reporting_timestep_s = 5, 300
    cfg.toggle_external_boundaries, cfg.external_boundary_gis = False, None
    scenario.scen_paths.hyg_timeseries, scenario.scen_paths.hyg_locs = tmp_path / "hyg.csv", tmp_path / "locs.csv"
    scenario._swmm_inp_for_sim_duration = lambda: inp
    registry.get("hecras2d").build_inputs(scenario)
    plan = (tmp_path / "sim" / "out_hecras2d" / "proj.p01").read_text()
    return re.search(r"Simulation Date=(.*)", plan).group(1)


def test_a_hydrograph_ending_before_the_swmm_window_shortens_the_written_plan(tmp_path):
    dates = _plan_dates(tmp_path, "0,0.0\n0.125,1.0\n0.25,2.0\n")  # covers 15 min of a 30 min window
    assert dates == "01JAN2020,0000,01JAN2020,0015"


def test_a_hydrograph_covering_the_swmm_window_keeps_the_written_plan_end(tmp_path):
    assert _plan_dates(tmp_path, "0,0.0\n0.25,1.0\n0.5,2.0\n") == "01JAN2020,0000,01JAN2020,0030"
