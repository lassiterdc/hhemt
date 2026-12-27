"""Reviewer instruments for chunk 3b.4 (DR-14's model-selection report, DR-4's renderer edits).

Each test compares the chunk against the OTHER object it could have been compared with: the base
tables the renderer arms replaced, the descriptor a renderer should have asked, or the class table
the page should have read. Local-workstation-safe: stand-in analyses and in-memory trees, no solver.
"""

from __future__ import annotations

import ast
import itertools
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import xarray as xr

from hhemt.adapters import registry
from hhemt.config.report import ModelSelectionConfig, report_config, validate_model_selection_base
from hhemt.exceptions import ConfigurationError
from hhemt.report_renderers import _model_arms as arms
from hhemt.report_renderers import model_selection as ms
from hhemt.sensitivity_classes import ClassPair, ClassTable
from hhemt.surface.locator import SurfaceProducts
from tests.adapter_double import REGISTERED_DOUBLE_MODULE

REPO = Path(__file__).resolve().parent.parent

# The tables the renderer arms held at the parent commit, restated so the comparison is against the
# base's bytes and not against the new derivation.
BASE_ARM_GROUPS = {
    "peak_flood_depth": {"tritonswmm": "/tritonswmm/surface/summary", "triton": "/triton_only/surface/summary"},
    "conduit_flow": {"tritonswmm": "/tritonswmm/swmm_link/summary", "swmm": "/swmm_only/swmm_link/summary"},
}
BASE_MODEL_ORDER = ("tritonswmm", "swmm", "triton")
BASE_PAGE_ORDER = ("triton", "tritonswmm", "swmm")
BASE_NAMES = {"tritonswmm": "TRITON-SWMM", "swmm": "SWMM", "triton": "TRITON"}


def _subsets():
    keys = ("triton", "tritonswmm", "swmm")
    for size in range(len(keys) + 1):
        yield from itertools.combinations(keys, size)


@pytest.mark.parametrize("enabled", list(_subsets()))
def test_the_descriptor_derived_arms_equal_the_bases_tables_for_every_selection(enabled):
    base_arms = {
        kind: [m for m in BASE_MODEL_ORDER if m in groups and m in enabled] for kind, groups in BASE_ARM_GROUPS.items()
    }
    for kind, expected in base_arms.items():
        assert arms.arms_for(kind, enabled) == expected, kind
        assert arms.groups_for(kind, enabled) == [BASE_ARM_GROUPS[kind][m] for m in expected], kind
    base_sections = [
        (model, kind, BASE_ARM_GROUPS[kind][model])
        for model in BASE_PAGE_ORDER
        for kind in ("peak_flood_depth", "conduit_flow")
        if model in enabled and model in BASE_ARM_GROUPS[kind]
    ]
    assert arms.page_sections(enabled) == base_sections
    if "tritonswmm" in enabled:
        expected_label = BASE_NAMES["tritonswmm"]
    elif "triton" in enabled:
        expected_label = BASE_NAMES["triton"]
    else:
        expected_label = ""
    assert arms.arm_label(enabled) == expected_label


def test_the_display_names_equal_the_base_names():
    for key, name in BASE_NAMES.items():
        assert arms.MODEL_DISPLAY_NAMES[key] == name


@pytest.mark.contract("adapter-registry-leak")
def test_a_registered_double_appears_in_the_arms_through_its_descriptor():
    """Fresh process, double registered by environment: the renderer arms name it with no edit."""
    code = (
        "from hhemt.report_renderers import _model_arms as a\n"
        "print(a.arms_for('peak_flood_depth', ['double', 'triton']))\n"
        "print(a.groups_for('peak_flood_depth', ['double']))\n"
    )
    env = {**os.environ, "HHEMT_TEST_ADAPTER_MODULES": REGISTERED_DOUBLE_MODULE}
    env["PYTHONPATH"] = os.pathsep.join([str(REPO / "src"), str(REPO)])
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, cwd=REPO)
    assert out.returncode == 0, out.stderr
    first, second = out.stdout.strip().splitlines()
    assert "double" in first and "triton" in first, first
    assert second == "['/double/double/summary']", second


# ---------------------------------------------------------------------------------------
# DR-14: the base and its refusals
# ---------------------------------------------------------------------------------------


def _table():
    return ClassTable(
        ("triton", "tritonswmm", "swmm"),
        (
            ClassPair("a", "triton", "head", "a"),
            ClassPair("a", "tritonswmm", "head", "a"),
            ClassPair("b", "tritonswmm", "shared", "a"),
            ClassPair("b", "triton", "skipped", None, "unsupported parallel forms: gpu"),
        ),
    )


def _cfg(key, member, sets="model_selection"):
    return report_config(
        reporting_set=sets, model_selection=ModelSelectionConfig(base_adapter_key=key, base_member_id=member)
    )


def test_a_valid_base_is_not_refused_in_either_reporting_set_spelling():
    assert validate_model_selection_base(_cfg("triton", "a", "model_selection"), _table()).head == "a"
    assert validate_model_selection_base(_cfg("triton", "a", ["default", "model_selection"]), _table()).head == "a"


def test_a_shared_base_resolves_to_its_head_and_keeps_the_requested_member():
    pair = validate_model_selection_base(_cfg("tritonswmm", "b"), _table())
    assert (pair.member_id, pair.head) == ("b", "a")


def test_a_skipped_base_is_refused_naming_the_plan_reason():
    with pytest.raises(ConfigurationError) as raised:
        validate_model_selection_base(_cfg("triton", "b"), _table())
    assert "unsupported parallel forms" in str(raised.value)


def test_an_unselected_report_set_never_judges_the_base():
    """A garbage base is not refused when model_selection is not the selected set."""
    assert validate_model_selection_base(_cfg("nonsense", "zzz", "default"), _table()) is None


def test_the_launch_check_refuses_a_selected_set_with_no_base():
    from hhemt.config.report import validate_active_reporting_set

    with pytest.raises(ConfigurationError) as raised:
        validate_active_reporting_set(
            report_config(reporting_set="model_selection"), is_sensitivity=True, sensitivity_csv_path=None
        )
    assert "base_adapter_key" in str(raised.value) and "base_member_id" in str(raised.value)


def test_the_launch_check_passes_a_selected_set_with_a_base():
    from hhemt.config.report import validate_active_reporting_set

    composed = validate_active_reporting_set(
        _cfg("triton", "a", ["sensitivity", "model_selection"]), is_sensitivity=True, sensitivity_csv_path=None
    )
    assert composed is not None


# ---------------------------------------------------------------------------------------
# DR-14: the pages read descriptors and the class table
# ---------------------------------------------------------------------------------------


def _member(resolution=10.0):
    return SimpleNamespace(
        _system=SimpleNamespace(
            cfg_system=SimpleNamespace(
                target_dem_resolution=resolution,
                SWMM_model="m.inp",
                crs=SimpleNamespace(horizontal_epsg=3857),
            )
        ),
        cfg_analysis=SimpleNamespace(
            run_mode="serial", n_mpi_procs=1, n_omp_threads=1, n_gpus=0, n_nodes=1, hpc_ensemble_partition="p"
        ),
    )


def _field(values):
    return xr.DataArray(np.asarray(values, float), dims=("y", "x"), coords={"y": [1.5, 0.5], "x": [0.5, 1.5]})


@pytest.mark.contract("adapter-registry-leak")
@pytest.mark.usefixtures("registered_double")
def test_a_head_is_compared_through_the_group_its_descriptor_declares(tmp_path, monkeypatch):
    """The double declares only peak depth at its own group; the comparison finds it there with no key edit."""
    monkeypatch.setenv(registry.TEST_ADAPTER_MODULES_ENV, REGISTERED_DOUBLE_MODULE)
    assert "double" in registry.keys()
    table = ClassTable(
        ("triton", "double"),
        (ClassPair("a", "triton", "head", "a"), ClassPair("a", "double", "head", "a")),
    )
    base_depth = _field([[1, 1], [1, 1]])
    member = _member(resolution=1.0)
    cfg = member._system.cfg_system
    cfg.system_directory = tmp_path
    cfg.processed_xllcorner = cfg.processed_yllcorner = 0
    cfg.nrows = cfg.ncols = 2
    stamp = SurfaceProducts.for_system(cfg).common_grid_id()
    tree = xr.DataTree.from_dict(
        {
            "/": xr.Dataset(),
            "/member_a/triton_only/surface/summary": xr.Dataset(
                {"max_flood_depth": base_depth}, attrs={"common_grid_id": stamp}
            ),
            "/member_a/double/double/summary": xr.Dataset({"max_flood_depth": base_depth + 2.0}),
        }
    )
    base = table.pair("a", "triton")

    rows = ms.comparison_rows(tree, table, {"a": member}, base)

    depth = {r["adapter"]: r for r in rows if r["quantity"] == "max_flood_depth"}
    assert depth["double"]["error"] == pytest.approx(2.0)
    flow = [r for r in rows if r["adapter"] == "double" and r["quantity"] == "max_flow"]
    assert flow
    assert all(r["error"] is None and r["absence"] for r in flow), "an undeclared quantity must be absent"


def _row(member, adapter, error):
    return {
        "member": member,
        "adapter": adapter,
        "label": adapter,
        "resolution": 10.0,
        "SWMM_model": "m",
        "compute_config": "c",
        "quantity": "max_flood_depth",
        "unit": "m",
        "error": error,
        "absence": "" if error is not None else "Absent",
    }


def test_an_absent_quantity_is_not_plotted_as_a_ranked_zero_error():
    rows = [_row("a", "triton", 0.0), _row("b", "swmm", None)]
    costs = {("a", "triton"): {"compute_hours": 1.0}, ("b", "swmm"): {"compute_hours": 0.1}}

    _html, points = ms._selection(rows, costs, "cdn")

    absent = next(p for p in points if p["adapter"] == "swmm")
    assert absent["pareto"] is False, "a point with no accuracy was marked non-dominated"


def test_the_model_selection_set_has_four_templates_each_with_a_caption_file():
    from hhemt.report_renderers._reporting_sets import MODEL_SELECTION_TEMPLATES, get_reporting_set

    assert len(MODEL_SELECTION_TEMPLATES) == len(ms.PAGES) == 4
    captions = REPO / "src" / "hhemt" / "report_templates" / "captions"
    for template in MODEL_SELECTION_TEMPLATES:
        name = Path(template.report_kwargs["caption"]).name
        assert (captions / name).is_file(), name
    assert get_reporting_set("model_selection").shape == "sensitivity"


def test_no_renderer_arm_module_spells_a_registered_key_in_a_comparison():
    """DR-4's boundary: the arms and the overview ask descriptors, so neither names a key."""
    keys = set(registry.ADAPTER_MODULES)
    for rel in ("report_renderers/_model_arms.py", "report_renderers/system_overview.py"):
        tree = ast.parse((REPO / "src" / "hhemt" / rel).read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Compare):
                literals = {n.value for n in ast.walk(node) if isinstance(n, ast.Constant) and isinstance(n.value, str)}
                assert not (literals & keys), (rel, node.lineno, literals & keys)
            if isinstance(node, ast.Set | ast.Tuple | ast.List):
                literals = {e.value for e in node.elts if isinstance(e, ast.Constant) and isinstance(e.value, str)}
                assert len(literals & keys) < 2, (rel, node.lineno, literals & keys)


@pytest.mark.contract("adapter-registry-leak")
@pytest.mark.usefixtures("registered_double")
def test_system_overview_asks_the_descriptor_about_the_swmm_network(monkeypatch):
    from hhemt.report_renderers.system_overview import _master_renders_swmm

    def analysis(types):
        return SimpleNamespace(
            cfg_analysis=SimpleNamespace(toggle_sensitivity_analysis=False), _get_enabled_model_types=lambda: types
        )

    assert _master_renders_swmm(analysis(["swmm"])) is True
    assert _master_renders_swmm(analysis(["tritonswmm"])) is True
    assert _master_renders_swmm(analysis(["triton"])) is False
    monkeypatch.setenv(registry.TEST_ADAPTER_MODULES_ENV, REGISTERED_DOUBLE_MODULE)
    assert "double" in registry.keys()
    assert _master_renders_swmm(analysis(["double"])) is False
