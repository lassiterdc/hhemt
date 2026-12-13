"""FQ1: conduit_flow is SWMM-derived and must not be emitted for a TRITON-only analysis.

The load-bearing property is not "the figure disappears" but that EMISSION and
ENUMERATION move together. A renderer dropped from emission while left in `rule all`
yields ``MissingInputException`` at Snakemake parse time; the inverse yields an orphan
rule. Those two halves live in different functions (``_emit_plot_rule`` at the emission
site, ``_per_sim_per_member_rule_all_inputs`` for enumeration), so nothing but a test that
inspects the generated Snakefile can establish they agree.

Both arms below are SATISFYING states of the invariant, occupying different correct
positions: coupled must contain conduit_flow in both halves, TRITON-only in neither.
An implementation that gated only one half passes one arm and fails the other.
"""

from __future__ import annotations

import re
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest
import xarray as xr

from hhemt.report_renderers import model_selection as ms
from hhemt.report_renderers.per_sim_conduit_flow import _draw_not_available, link_variable, link_variable_values
from hhemt.sensitivity_classes import ClassPair, ClassTable


def _conduit_counts(snakefile: str) -> tuple[int, int]:
    """(rule-definition count, rule-all entry count) for conduit_flow per-member figures."""
    rule_defs = len(re.findall(r"^rule plot_per_sim_per_member_conduit_flow:", snakefile, re.M))
    m = re.search(r"^rule all:\n    input:\n((?:        .*\n)+)", snakefile, re.M)
    rule_all_body = m.group(1) if m else ""
    rule_all_entries = rule_all_body.count("conduit_flow__member.")
    return rule_defs, rule_all_entries


@pytest.mark.parametrize(
    ("model_types", "expect_present"),
    [
        (["tritonswmm", "triton"], True),  # coupled: SWMM link outputs exist
        (["triton"], False),  # TRITON-only: they do not
    ],
    ids=["coupled-emits-conduit", "triton-only-omits-conduit"],
)
def test_conduit_flow_emission_and_enumeration_agree(
    synth_sensitivity_analysis, monkeypatch, model_types, expect_present
):
    master = synth_sensitivity_analysis.sensitivity._workflow_builder.experiment
    monkeypatch.setattr(master, "_get_enabled_model_types", lambda: list(model_types))

    builder = synth_sensitivity_analysis.sensitivity._workflow_builder
    generated = builder.generate_master_snakefile_content(which="both", compression_level=5)
    rule_defs, rule_all_entries = _conduit_counts(generated)

    if expect_present:
        assert rule_defs > 0, "coupled analysis must emit the conduit_flow rule"
        assert rule_all_entries > 0, "coupled analysis must enumerate conduit_flow in rule all"
    else:
        assert rule_defs == 0, "TRITON-only analysis emitted a conduit_flow rule; the emission gate did not fire"
        assert rule_all_entries == 0, (
            "TRITON-only analysis still enumerates conduit_flow in rule all — emission and "
            "enumeration have DESYNCED, which is MissingInputException at parse time"
        )

    # peak_flood_depth is model-agnostic and must survive BOTH arms. This is what
    # catches an over-firing gate that drops the whole per_member selection rather than
    # the one SWMM-derived template.
    assert re.search(r"^rule plot_per_sim_per_member_peak_flood_depth:", generated, re.M), (
        "peak_flood_depth must be emitted regardless of model type"
    )


# ---------------------------------------------------------------------------
# DR-8: a link summary that lacks a conduit-flow variable reads as not available.
# ---------------------------------------------------------------------------


def _links(**variables):
    return xr.Dataset(
        {name: (("event_iloc", "link_id"), np.array([values], dtype=float)) for name, values in variables.items()},
        coords={"event_iloc": [0], "link_id": ["C1", "C2"]},
    )


def test_link_variable_reads_present_and_reports_absent_as_none():
    ds = _links(max_flow=[1.0, 2.0])
    assert link_variable(ds, "max_flow").identical(ds["max_flow"])
    assert link_variable(ds, "max_over_full_flow") is None


def test_link_variable_values_returns_event_slice_with_name_and_attrs():
    ds = _links(max_flow=[1.0, 2.0])
    ds["max_flow"].attrs["units"] = "m3 s-1"
    values, name, attrs = link_variable_values(ds, "max_flow", 0)
    assert values.tolist() == [1.0, 2.0]
    assert name == "max_flow"
    assert attrs == {"units": "m3 s-1"}


def test_link_variable_values_for_an_absent_variable_is_none_without_keyerror():
    assert link_variable_values(_links(max_flow=[1.0, 2.0]), "max_over_full_flow", 0) == (None, None, {})


def test_not_available_panel_is_labelled_and_hides_its_colorbar():
    fig, (ax, cax) = plt.subplots(1, 2)
    try:
        _draw_not_available(ax, cax, "max / full flow")
        assert ax.get_title() == "max / full flow"
        assert [t.get_text() for t in ax.texts] == ["not available"]
        assert not cax.axison
    finally:
        plt.close(fig)


def _comparison_inputs(tree_vars):
    """Base member ``base`` and head ``a``, both swmm-only; ``tree_vars`` maps each to its link variables."""
    nodes = {
        f"/member_{member}/swmm_only/swmm_link/summary": _links(**variables) for member, variables in tree_vars.items()
    }
    tree = xr.DataTree.from_dict(nodes)
    cfg_analysis = SimpleNamespace(
        run_mode="serial", n_mpi_procs=1, n_omp_threads=1, n_gpus=0, n_nodes=1, hpc_ensemble_partition=None
    )
    member = SimpleNamespace(
        cfg_analysis=cfg_analysis,
        _system=SimpleNamespace(
            cfg_system=SimpleNamespace(
                target_dem_resolution=1.0, SWMM_model="network.inp", crs=SimpleNamespace(horizontal_epsg=32618)
            )
        ),
    )
    table = ClassTable(("swmm",), (ClassPair("a", "swmm", "head", "a"),))
    return tree, table, {"a": member, "base": member}, SimpleNamespace(head="base", adapter_key="swmm")


def test_model_selection_marks_a_conduit_variable_the_solver_lacks_as_absent_and_still_compares_the_rest():
    full = {"max_flow": [1.0, 2.0], "max_over_full_flow": [0.1, 0.2], "max_over_full_depth": [0.3, 0.4]}
    lacking = {"max_flow": [2.0, 4.0], "max_over_full_depth": [0.3, 0.4]}
    tree, table, members, base = _comparison_inputs({"base": full, "a": lacking})

    rows = {r["quantity"]: r for r in ms.comparison_rows(tree, table, members, base)}

    assert rows["max_over_full_flow"]["error"] is None
    assert rows["max_over_full_flow"]["absence"].startswith("Absent")
    assert rows["max_flow"]["error"] == pytest.approx(np.sqrt((1.0 + 4.0) / 2))
    assert rows["max_over_full_depth"]["error"] == pytest.approx(0.0)
