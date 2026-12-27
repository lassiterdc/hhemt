"""AC-4.4 report refusals, shared bases, adapter costs and selection points; no solver."""

import json
import os
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from hhemt.adapters import registry
from hhemt.config.report import ModelSelectionConfig, report_config, validate_model_selection_base
from hhemt.exceptions import ConfigurationError, ProcessingError
from hhemt.report_renderers import model_selection as ms
from hhemt.report_renderers._reporting_sets import MODEL_SELECTION_TEMPLATES, get_reporting_set
from hhemt.report_renderers.sensitivity_benchmarking import _collect_rows, _find_perf_node
from hhemt.sensitivity_classes import ClassPair, ClassTable
from hhemt.surface.locator import SurfaceProducts
from tests.adapter_double import REGISTERED_DOUBLE_MODULE


def _table():
    return ClassTable(
        ("triton", "tritonswmm", "swmm"),
        (
            ClassPair("a", "triton", "head", "a"),
            ClassPair("a", "tritonswmm", "head", "a"),
            ClassPair("a", "swmm", "head", "a"),
            ClassPair("b", "swmm", "shared", "a"),
            ClassPair("b", "triton", "skipped", None, "unsupported parallel forms"),
        ),
    )


def _cfg(key="swmm", member="b"):
    return report_config(
        reporting_set="model_selection",
        model_selection=ModelSelectionConfig(base_adapter_key=key, base_member_id=member),
    )


def test_no_base_names_both_required_fields():
    with pytest.raises(ConfigurationError) as error:
        validate_model_selection_base(report_config(reporting_set="model_selection"), _table())
    assert "base_adapter_key" in str(error.value)
    assert "base_member_id" in str(error.value)


@pytest.mark.parametrize(
    ("key", "member", "message"),
    [("double", "a", "not listed"), ("swmm", "absent", "not in"), ("triton", "b", "skipped")],
)
def test_invalid_base_is_refused(key, member, message):
    with pytest.raises(ConfigurationError, match=message):
        validate_model_selection_base(_cfg(key, member), _table())


def test_shared_base_resolves_without_rewriting_requested_member():
    pair = validate_model_selection_base(_cfg(), _table())
    assert (pair.member_id, pair.adapter_key, pair.head) == ("b", "swmm", "a")


def test_performance_read_is_exactly_one_adapter():
    tree = xr.DataTree.from_dict(
        {
            f"/member_a/{registry.family_for(key)}/performance/summary": xr.Dataset({"Total": ("event_iloc", [value])})
            for key, value in (("triton", 10.0), ("tritonswmm", 90.0))
        }
    )
    assert float(_find_perf_node(tree, "a", "triton").Total.item()) == 10
    assert float(_find_perf_node(tree, "a", "tritonswmm").Total.item()) == 90
    assert _find_perf_node(tree, "a", "swmm") is None


def _analysis(tmp_path, *, surface_stamp_override=None):
    table = _table()
    table.write(tmp_path)
    cfg_path = tmp_path / "cfg_analysis.yaml"
    cfg_path.write_text("report: {reporting_set: model_selection}\n")
    cfg = SimpleNamespace(
        adapter_keys=list(table.adapter_keys),
        run_mode="serial",
        n_mpi_procs=1,
        n_omp_threads=1,
        n_gpus=0,
        n_nodes=1,
        hpc_ensemble_partition=None,
    )
    member = SimpleNamespace(
        cfg_analysis=cfg,
        df_sims=pd.DataFrame(index=[0]),
        _system=SimpleNamespace(
            cfg_system=SimpleNamespace(
                system_directory=tmp_path,
                processed_xllcorner=0,
                processed_yllcorner=0,
                nrows=2,
                ncols=2,
                target_dem_resolution=1.0,
                SWMM_model="network.inp",
                crs=SimpleNamespace(horizontal_epsg=32618),
            )
        ),
    )
    grid_id = SurfaceProducts.for_system(member._system.cfg_system).common_grid_id()
    nodes = {}
    for key, cost in (("triton", 10.0), ("tritonswmm", 90.0), ("swmm", 2.0)):
        nodes[f"/member_a/{registry.family_for(key)}/performance/summary"] = xr.Dataset(
            {"Total": ("event_iloc", [cost])}, coords={"event_iloc": [0]}
        )
        for kind, group in registry.descriptor(key).consolidated_groups.items():
            if kind == "peak_flood_depth":
                ds = xr.Dataset(
                    {"max_flood_depth": (("event_iloc", "y", "x"), np.ones((1, 2, 2)))},
                    coords={"event_iloc": [0], "x": [0.5, 1.5], "y": [1.5, 0.5]},
                )
                stamp = grid_id if surface_stamp_override is None else surface_stamp_override.get(key, grid_id)
                if stamp is not None:
                    ds.attrs["common_grid_id"] = stamp
            else:
                ds = xr.Dataset(
                    {
                        name: (("event_iloc", "link"), [[1.0]])
                        for name in ("max_flow", "max_over_full_flow", "max_over_full_depth")
                    },
                    coords={"event_iloc": [0], "link": ["C1"]},
                )
            nodes[f"/member_a{group}"] = ds
    xr.DataTree.from_dict(nodes).to_zarr(tmp_path / "sensitivity_datatree.zarr", consolidated=False)
    shared_member = SimpleNamespace(**vars(member))
    shared_member.cfg_analysis = SimpleNamespace(**{**vars(cfg), "adapter_keys": ["swmm", "triton"]})
    return SimpleNamespace(
        analysis_paths=SimpleNamespace(analysis_dir=tmp_path),
        analysis_config_yaml=cfg_path,
        sensitivity=SimpleNamespace(class_table=table, members={"a": member, "b": shared_member}),
    )


def test_collector_keeps_adapter_axis_and_counts_shared_cost_once(tmp_path):
    rows, _ = _collect_rows(_analysis(tmp_path), "performance.Total")
    assert {(r["sa_id"], r["adapter_key"], r["value"]) for r in rows} == {
        ("a", "triton", 10.0),
        ("a", "tritonswmm", 90.0),
        ("a", "swmm", 2.0),
    }


def test_four_pages_disclose_shared_base_and_all_planned_points(tmp_path):
    analysis = _analysis(tmp_path)
    assert get_reporting_set("model_selection").shape == "sensitivity"
    assert len(MODEL_SELECTION_TEMPLATES) == len(ms.PAGES)
    for page in ms.PAGES:
        path = tmp_path / "plots" / "model_selection" / f"model_selection__{page}.html"
        assert ms.render(analysis, _cfg(), path) == path
        text = path.read_text()
        assert "member b, adapter swmm, resolved head a" in text
        manifest = json.loads(path.with_suffix(".manifest.json").read_text())["renderer_data"]
        assert manifest["base_member"] == "b"
        assert manifest["base_head"] == "a"
        if page == "selection":
            assert manifest["data_point_count"] == 3
            assert {(p["member"], p["adapter"]) for p in manifest["points"]} == {
                ("a", key) for key in ("triton", "tritonswmm", "swmm")
            }
            absent = next(p for p in manifest["points"] if p["adapter"] == "triton")
            assert absent["error"] is None and absent["pareto"] is False
        if page == "hydraulic_comparison":
            assert "Absent: quantity not declared" in text


@pytest.mark.parametrize("adapter, family", [("triton", "triton_only"), ("tritonswmm", "tritonswmm")])
@pytest.mark.parametrize(
    "stamp, message", [(None, "re-consolidate this analysis"), ("different", "differs from the prepared grid")]
)
def test_hydraulic_comparison_refuses_invalid_surface_grid(tmp_path, adapter, family, stamp, message):
    analysis = _analysis(tmp_path, surface_stamp_override={adapter: stamp})
    if stamp is None and adapter == "triton":
        # Diagnose the missing stamp before attempting to resolve the base's unavailable grid.
        analysis.sensitivity.members["a"]._system.cfg_system.processed_xllcorner = None
    path = tmp_path / "plots" / "model_selection" / "model_selection__hydraulic_comparison.html"
    with pytest.raises(ProcessingError, match=message) as error:
        ms.render(analysis, _cfg("triton", "a"), path)
    assert f"/member_a/{family}/surface/summary" in str(error.value)
    assert not path.exists()


def test_pareto_frontier_keeps_ties_and_rejects_dominated_points():
    assert ms.pareto_mask([1, 2, 2, 3], [4, 2, 2, 5]) == [True, True, True, False]
    assert ms.pareto_mask([1, 2], [2, 2]) == [True, False]


def test_cross_grid_rmse_uses_guarded_resolution_kernel():
    coarse = xr.DataArray(np.ones((2, 2)), dims=("y", "x"), coords={"x": [1, 3], "y": [3, 1]})
    fine = xr.DataArray(
        np.full((4, 4), 2.0),
        dims=("y", "x"),
        coords={"x": [0.5, 1.5, 2.5, 3.5], "y": [3.5, 2.5, 1.5, 0.5]},
    )
    assert ms._rmse(fine, coarse, epsg=32618) == pytest.approx(1.0)
    assert ms._rmse(coarse, fine, epsg=32618) == pytest.approx(1.0)


@pytest.mark.contract("adapter-registry-leak")
def test_double_key_reaches_renderers_and_model_cli_in_fresh_session():
    env = {**os.environ, "HHEMT_TEST_ADAPTER_MODULES": REGISTERED_DOUBLE_MODULE}
    script = """
from hhemt.adapters import registry
from hhemt.adapters.base import ScenarioInput
from hhemt.cli import _validate_cli_arguments
from hhemt.report_renderers._model_arms import MODEL_DISPLAY_NAMES, PAGE_MODEL_ORDER
from hhemt.report_renderers.system_overview import _master_renders_swmm
from types import SimpleNamespace
assert 'double' in registry.keys()
assert 'double' in PAGE_MODEL_ORDER
assert MODEL_DISPLAY_NAMES['double'] == registry.descriptor('double').label
_validate_cli_arguments(verbose=False, quiet=False, overwrite=False, override_force_rerun=None,
                        model='double', which='both', redownload='none', log_level='INFO', walltime=None)
a = SimpleNamespace(cfg_analysis=SimpleNamespace(toggle_sensitivity_analysis=False),
                    _get_enabled_model_types=lambda: ['double'])
assert _master_renders_swmm(a) == registry.descriptor('double').accepts_input(ScenarioInput.SWMM_NETWORK)
"""
    result = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr


def test_registry_pages_are_emitted_and_enumerated_by_same_templates():
    from hhemt.workflow import _ReportingSetDispatchMixin

    class Builder(_ReportingSetDispatchMixin):
        analysis = SimpleNamespace(cfg_analysis=SimpleNamespace(report=_cfg(), toggle_sensitivity_analysis=True))

    builder = Builder()
    assert builder._model_selection_templates() == MODEL_SELECTION_TEMPLATES
    builder.analysis.cfg_analysis.report.disabled_renderers = ["model_selection"]
    assert builder._model_selection_templates() == ()


@pytest.mark.contract("adapter-registry-leak")
def test_imported_arm_views_follow_late_registration_without_changing_the_core_matrix():
    env = dict(os.environ)
    env.pop("HHEMT_TEST_ADAPTER_MODULES", None)
    script = """
import os
from hhemt.report_renderers._model_arms import (
    ARM_GROUPS, MODEL_DISPLAY_NAMES, MODEL_ORDER, PAGE_MODEL_ORDER, groups_for, page_sections,
)
before = {kind: dict(groups) for kind, groups in ARM_GROUPS.items()}
assert 'double' not in PAGE_MODEL_ORDER
assert 'double' not in MODEL_ORDER
assert 'double' not in MODEL_DISPLAY_NAMES
os.environ['HHEMT_TEST_ADAPTER_MODULES'] = '@DOUBLE_MODULE@'
assert 'double' in PAGE_MODEL_ORDER
assert 'double' in MODEL_ORDER
assert MODEL_DISPLAY_NAMES['double']
assert groups_for('peak_flood_depth', ['double']) == ['/double/double/summary']
assert page_sections(['double']) == [('double', 'peak_flood_depth', '/double/double/summary')]
assert {kind: dict(groups) for kind, groups in ARM_GROUPS.items()} == before
""".replace("@DOUBLE_MODULE@", REGISTERED_DOUBLE_MODULE)
    result = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr


def test_model_selection_caption_repairs_follow_the_published_style_brief():
    from pathlib import Path

    from tests.docs.test_docs_style import check_style, load_allowlist
    from tests.docs.test_published_surfaces_style import surface_pages

    names = {"model_selection.rst", "sensitivity_benchmarking.rst", "system_map.rst"}
    pages = {path: text for path, text in surface_pages("caption").items() if Path(path).name in names}
    assert len(pages) == len(names)
    entries = [entry for entry in load_allowlist() if entry["page"] in pages]
    assert check_style(pages, entries, surface="caption") == []
