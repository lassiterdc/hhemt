"""Reviewer probe for chunk 1b.2 (uncommitted): the ruled contract, typed from the base constructor.

The base gated these fields on a model switch and left every other path set. ``triton_swmm_cfg`` and
``sim_tritonswmm_executable`` were NOT gated at the base (``sim_folder / "TRITONSWMM.cfg"`` and
``sim_folder / "build" / "triton.exe"`` unconditionally).
"""

from __future__ import annotations

from pathlib import Path

import pytest

from hhemt.scenario import build_scenario_paths

SIM = Path("/s/sims/e0")

#: Fields the base set to None when the owning model was switched off.
BASE_GATED = {
    "triton": {
        "out_triton",
        "triton_cfg",
        "sim_triton_executable",
        "output_triton_only_performance_timeseries",
        "output_triton_only_performance_summary",
        "output_triton_only_timeseries",
        "output_triton_only_summary",
    },
    "tritonswmm": {
        "out_tritonswmm",
        "swmm_hydraulics_rpt",
        "output_tritonswmm_performance_timeseries",
        "output_tritonswmm_performance_summary",
        "output_tritonswmm_triton_timeseries",
        "output_tritonswmm_triton_summary",
        "output_tritonswmm_link_time_series",
        "output_tritonswmm_link_summary",
        "output_tritonswmm_node_time_series",
        "output_tritonswmm_node_summary",
    },
    "swmm": {
        "swmm_full_rpt_file",
        "swmm_full_out_file",
        "sim_swmm_executable",
        "output_swmm_only_link_time_series",
        "output_swmm_only_link_summary",
        "output_swmm_only_node_time_series",
        "output_swmm_only_node_summary",
        "output_swmm_only_system_time_series",
    },
}
#: Set at the base whatever the switches say.
BASE_UNGATED_MODEL_FIELDS = ("triton_swmm_cfg", "sim_tritonswmm_executable")


class _System:
    def __init__(self, *, triton: bool, tritonswmm: bool, swmm: bool) -> None:
        # The selection is the analysis's adapter list, which the analysis hands the system (ADR-4).
        self.enabled_adapter_keys = tuple(
            key for key, on in (("triton", triton), ("tritonswmm", tritonswmm), ("swmm", swmm)) if on
        )
        self.swmm_probes = 0
        self._swmm = swmm

    @property
    def swmm_executable(self):
        self.swmm_probes += 1
        return Path("/x/runswmm")


def _build(**switches):
    system = _System(**switches)
    paths, directories = build_scenario_paths(sim_folder=SIM, out_type="nc", system=system)
    return system, paths, directories


@pytest.mark.parametrize("triton", [True, False])
@pytest.mark.parametrize("tritonswmm", [True, False])
@pytest.mark.parametrize("swmm", [True, False])
def test_disabled_models_paths_are_none_enabled_set_and_ungated_fields_stay_set(triton, tritonswmm, swmm):
    on = {"triton": triton, "tritonswmm": tritonswmm, "swmm": swmm}
    system, paths, directories = _build(triton=triton, tritonswmm=tritonswmm, swmm=swmm)
    for key, fields in BASE_GATED.items():
        for name in fields:
            value = getattr(paths, name)
            assert (value is not None) == on[key], f"{key}:{name}"
    for name in BASE_UNGATED_MODEL_FIELDS:
        assert getattr(paths, name) is not None, f"{name} was not gated at the base"
    assert {d.name for d in directories} == {f"out_{k}" for k, v in on.items() if v}
    assert system.swmm_probes == (1 if swmm else 0)
