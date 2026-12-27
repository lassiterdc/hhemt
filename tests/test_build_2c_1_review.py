"""Reviewer instruments for chunk 2c.1 (consolidate acts, family helpers, DR-7 and DR-3's family modules).

The coder's tests read the declarations and walk the source. These drive what the declarations
reach at run time: the import of the core under the registry's test-module hook (DR-3's
``HHEMT_TEST_ADAPTER_MODULES``), a key registered after import, the parser's refusal text and the
order of a table whose order a message reads. No solver and no SWMM run is reached.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from hhemt import summary_paths, timeseries_selection
from hhemt.adapters import registry
from tests.adapter_double import REGISTERED_DOUBLE_MODULE
from tests.test_consolidate_family_registry import swmm_family_double  # noqa: F401  (fixture)

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.contract("adapter-registry-leak")
@pytest.mark.parametrize("module", ["hhemt.summary_paths", "hhemt.processing_analysis", "hhemt.analysis"])
def test_core_imports_with_the_shipped_double_registered(module):
    """DR-3: a child started with ``HHEMT_TEST_ADAPTER_MODULES`` names the double and must still import the core."""
    env = dict(os.environ)
    env["HHEMT_TEST_ADAPTER_MODULES"] = REGISTERED_DOUBLE_MODULE
    env["PYTHONPATH"] = os.pathsep.join([str(REPO_ROOT / "src"), str(REPO_ROOT)])
    done = subprocess.run(
        [sys.executable, "-c", f"import {module}"], env=env, capture_output=True, text=True, cwd=REPO_ROOT
    )
    assert done.returncode == 0, done.stderr[-600:]


def test_a_key_registered_after_import_is_read_by_the_derived_tables(swmm_family_double):  # noqa: F811
    """AC-2.3 sentence 3: a new SWMM-family adapter needs no core edit, so the per-model tables must include it."""
    from hhemt.process_simulation import TRITONSWMM_sim_post_processing as post

    key = swmm_family_double
    assert key in summary_paths._SUMMARY_ATTRS_BY_MODEL
    assert key in post._TIMESERIES_ATTRS_BY_MODEL


def test_the_parser_refuses_an_unknown_family_in_the_bases_words():
    """Messages must not move: the base refused a family other than swmm and tritonswmm with this text."""
    from hhemt.swmm_output_parser import return_swmm_outputs

    with pytest.raises(ValueError, match=r"family must be 'swmm' or 'tritonswmm', not 'bogus'"):
        return_swmm_outputs(Path("a.inp"), Path("a.out"), [], [], [], family="bogus")


def test_the_parser_refuses_the_triton_key_in_the_bases_words():
    """The base refused every key but swmm and tritonswmm, 'triton' included, with the same sentence."""
    from hhemt.swmm_output_parser import return_swmm_outputs

    with pytest.raises(ValueError, match=r"family must be 'swmm' or 'tritonswmm', not 'triton'"):
        return_swmm_outputs(Path("a.inp"), Path("a.out"), [], [], [], family="triton")


def test_families_by_kind_keeps_the_bases_kind_order():
    """The validator walks the kinds in this table's order and its error list and ``_domain``'s message print it."""
    assert list(timeseries_selection.FAMILIES_BY_KIND) == ["swmm_node", "swmm_link", "swmm_system", "triton_gridded"]


@pytest.mark.parametrize(
    ("key", "which"),
    [("triton", "TRITON"), ("swmm", "SWMM"), ("tritonswmm", "both")],
)
def test_each_consolidate_act_drives_the_per_scenario_reader_with_its_own_key(monkeypatch, key, which):
    """DR-7 / G16: the act owns the family decision (which arms) and hands the reader its own key."""
    import hhemt.process_simulation as ps

    calls: list[tuple] = []

    class _Recorder:
        def __init__(self, run, model_log=None):
            calls.append(("init", run, model_log))

        def write_summary_outputs(self, **kwargs):
            calls.append(("write", kwargs))

    monkeypatch.setattr(ps, "TRITONSWMM_sim_post_processing", _Recorder)
    scenario = SimpleNamespace(run="RUN", get_log=lambda k: f"LOG-{k}")
    registry.get(key).consolidate(scenario)
    assert calls == [("init", "RUN", f"LOG-{key}"), ("write", dict(which=which, model_type=key, verbose=True))]


def test_no_core_module_reads_an_attribute_of_the_swmm_role_literal():
    """``SwmmRole`` is a ``Literal`` of role strings, not an enum: ``SwmmRole.FULL`` raises AttributeError at run time.

    ``consolidate_workflow.validate_resource_usage`` read it on every row of every consolidation.
    """
    import ast

    offenders = []
    for path in (REPO_ROOT / "src" / "hhemt").rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Attribute) and getattr(node.value, "id", None) == "SwmmRole":
                offenders.append(f"{path.relative_to(REPO_ROOT)}:{node.lineno} SwmmRole.{node.attr}")
    assert not offenders, offenders


def test_domain_tables_equal_the_bases_literals_in_value_and_order():
    """F11: the derived DOMAIN and _DEFAULT_EXCLUDED are the base's literals, with the same order."""
    ts = timeseries_selection
    node_common = ts._NODE_COMMON
    coupled_node = (
        *node_common,
        "coupling_exchange_flow",
        *ts._COUPLING_DIAGNOSTIC_NODE,
        *ts._OPEN_WATER_OUTFALL_NODE,
    )
    gridded = ts._GRIDDED
    expected_domain = {
        ("swmm_node", "tritonswmm"): coupled_node,
        ("swmm_node", "swmm_only"): node_common,
        ("swmm_link", "tritonswmm"): (*ts._LINK_COMMON, "capacity_setting"),
        ("swmm_link", "swmm_only"): (*ts._LINK_COMMON, "capacity"),
        ("swmm_system", "swmm_only"): ts._SYSTEM,
        ("triton_gridded", "tritonswmm"): gridded,
        ("triton_gridded", "triton_only"): gridded,
    }
    drop = ("max_flood_depth", "unit_discharge_x", "unit_discharge_y")
    expected_excluded = {
        ("swmm_node", "tritonswmm"): ("flooding",),
        ("triton_gridded", "tritonswmm"): drop,
        ("triton_gridded", "triton_only"): drop,
    }
    # The loose TRITON family (DR-9) follows the base families in registration order; the base rows keep their
    # value-and-order check above it.
    loose_domain = {("triton_gridded", "triton_loose"): gridded}
    loose_excluded = {("triton_gridded", "triton_loose"): drop}
    assert list(ts.DOMAIN.items()) == [*expected_domain.items(), *loose_domain.items()]
    assert list(ts._DEFAULT_EXCLUDED.items()) == [*expected_excluded.items(), *loose_excluded.items()]


def test_a_registered_family_is_accepted_by_resolve_keep_and_the_fingerprint(swmm_family_double):  # noqa: F811
    """F11 / AC-2.3 sentence 3: a SWMM-family adapter under a NEW family name needs no core edit."""
    from hhemt.processing_analysis import TRITONSWMM_analysis_post_processing as post

    key = swmm_family_double
    family = registry.family_for(key)
    assert family not in {"tritonswmm", "swmm_only", "triton_only"}
    for kind in ("swmm_node", "swmm_link", "swmm_system"):
        assert family in timeseries_selection.FAMILIES_BY_KIND[kind]
        assert timeseries_selection.resolve_keep(kind, family, None)
    stub = SimpleNamespace(
        _analysis=SimpleNamespace(
            _get_enabled_model_types=lambda: [key],
            cfg_analysis=SimpleNamespace(),
        )
    )
    out = post._timeseries_keep_for_fingerprint(stub)
    assert f"swmm_node/{family}" in out
