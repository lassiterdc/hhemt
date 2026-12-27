"""Reviewer test for chunk 1o.1: the cfg lines of every solver option at once, as literal text.

The solver reads each line by its exact spelling, so the lines are written out here and not derived from
``SOLVER_OPTIONS``: a row that loses its quoting, its cfg kind or its place in the table changes the bytes.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from hhemt.triton_cfg import render_triton_cfg, triton_cfg_settings
from tests.test_triton_cfg_render import MAPPING, ONLY

_UNSET = {
    "TRITON_courant_number": 0.5,
    "TRITON_hextra_m": 0.001,
    "TRITON_fixed_timestep": False,
    "TRITON_domain_decomposition": "static",
    "TRITON_domain_decomposition_check_factor": None,
    "TRITON_progress_print_iterations": 10000,
}

_ALL_SET = {
    "toggle_coupling_diagnostics": True,
    "swmm_diagnostic_node_path3_per_step": True,
    "swmm_diagnostic_node_volume": True,
    "swmm_stock_ponding": True,
    "swmm_flood_head_cap": 1,
    "swmm_diagnostic_exchange_hold": True,
    "swmm_diagnostic_conduit_attribution": True,
    "swmm_diagnostic_node_trace": "/nodes.txt",
    "swmm_test_ponded_state_consistent": True,
    "swmm_test_store_drop_booked": True,
    "swmm_test_min_surfarea_off": True,
    "swmm_test_relaxation_converged": True,
    "swmm_test_crown_area_off": True,
    "test_print_step_shared": True,
    "swmm_diagnostic_links": "/links.txt",
    "swmm_coupling_interval": 4,
    "swmm_coupling_lag": 1,
    "swmm_substep": True,
    "swmm_book_surface_flood": True,
}

_SURFACE_LINES = ["diag_domain_balance=1", "diag_wet_cells=1", "diag_dt_limiter=1"]

_COUPLED_LINES = [
    "swmm_diag_steps=1",
    *_SURFACE_LINES,
    "swmm_diag_node_path3_per_step=1",
    "swmm_diag_node_volume=1",
    "swmm_stock_ponding=1",
    "swmm_flood_head_cap=1",
    "swmm_diag_exchange_hold=1",
    "swmm_diag_conduit_attribution=1",
    'swmm_diag_node_trace="/nodes.txt"',
    "swmm_test_ponded_state_consistent=1",
    "swmm_test_store_drop_booked=1",
    "swmm_test_min_surfarea_off=1",
    "swmm_test_relaxation_converged=1",
    "swmm_test_crown_area_off=1",
    "test_print_step_shared=1",
    'swmm_diag_links="/links.txt"',
    "swmm_coupling_interval=4",
    "swmm_coupling_lag=1",
    "swmm_substep=1",
    "swmm_book_surface_flood=1",
]


@pytest.mark.contract("solver-option-key-refusal")
@pytest.mark.parametrize(
    "mapping, coupled, expected",
    [(MAPPING, True, _COUPLED_LINES), (ONLY, False, _SURFACE_LINES)],
    ids=["coupled", "triton-only"],
)
def test_every_solver_option_at_once_appends_exactly_these_lines(mapping, coupled, expected) -> None:
    unset = triton_cfg_settings(SimpleNamespace(**_UNSET), None)
    every = triton_cfg_settings(SimpleNamespace(**_UNSET, **_ALL_SET), None)
    plain = render_triton_cfg({**mapping, **unset}, coupled=coupled)
    rendered = render_triton_cfg({**mapping, **every}, coupled=coupled)
    assert rendered == plain.rstrip("\n") + "\n" + "\n".join(expected) + "\n"
