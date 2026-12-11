"""Chunk 3a.1 review probes (DR-10): the root-attribute refactor keeps the coupling stamps; the label is order-free."""

from __future__ import annotations

from types import SimpleNamespace

from hhemt.processing_analysis import TRITONSWMM_analysis_post_processing
from hhemt.report_renderers._hydrology_panel import runoff_source_comparison_label


def _root_attrs(enabled_models, **cfg_fields):
    analysis = SimpleNamespace(
        cfg_analysis=SimpleNamespace(analysis_id="probe", **cfg_fields),
        _get_enabled_model_types=lambda: enabled_models,
    )
    return TRITONSWMM_analysis_post_processing(analysis)._consolidated_root_attrs("fp")


def test_a_coupled_analysis_keeps_its_coupling_stamps_beside_the_runoff_source() -> None:
    attrs = _root_attrs(["tritonswmm"], runoff_source="rain_on_grid", swmm_coupling_interval=4, swmm_coupling_lag=2)
    assert (attrs["swmm_coupling_interval"], attrs["swmm_coupling_lag"], attrs["runoff_source"]) == (
        4,
        2,
        "rain_on_grid",
    )


def test_an_uncoupled_analysis_stamps_no_coupling_value() -> None:
    attrs = _root_attrs(["triton"], runoff_source="swmm_hydrographs")
    assert "swmm_coupling_interval" not in attrs and "swmm_coupling_lag" not in attrs


def test_the_label_does_not_depend_on_the_order_of_the_runs() -> None:
    assert runoff_source_comparison_label(["a", "b"]) == runoff_source_comparison_label(["b", "a"])
