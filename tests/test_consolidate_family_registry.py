"""AC-2.3: the family declarations are the registry's, and a new SWMM-family adapter needs no core edit.

No solver, no project fixture: every case here registers a stand-in adapter or walks source ASTs.

The three claims this module pins are the acceptance criterion's three sentences:

1. ``processing_analysis.py`` contains no ``family_of`` literal;
2. ``utils.py`` and ``timeseries_selection.py`` hold no tree-family display;
3. adding a test adapter of the SWMM family edits no file outside the adapters package and ``tests/``
   -- which is proved by registering one and asking the seam every question the core asks: its
   declaration resolves through ``_swmm_family.family_for``, its descriptor answers "reads SWMM"
   and "is coupled", and the source walk below still reports zero boundary sites outside
   ``adapters/``.
"""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest

from hhemt.adapters import _swmm_family, _triton_family, base, registry
from hhemt.adapters.license import LicenseDeclaration

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC = REPO_ROOT / "src" / "hhemt"

#: The three registered keys and the two pinned tree families: the boundary census's domain.
_KEYS = frozenset({"triton", "tritonswmm", "swmm"})
_FAMILIES = frozenset({"triton_only", "swmm_only"})
_TOGGLES = frozenset({"toggle_triton_model", "toggle_tritonswmm_model", "toggle_swmm_model"})


class _SWMMFamilyDouble:
    """A stand-in adapter of the SWMM family: it declares the link summary and nothing else."""

    def __init__(self, key: str) -> None:
        self._key = key

    def declare(self) -> base.Descriptor:
        return base.Descriptor(
            key=self._key,
            license_declaration=LicenseDeclaration(),
            label="TEST-SWMM",
            launch_capabilities=base.LaunchCapabilities(frozenset({base.ParallelForm.SERIAL})),
            accepted_scenario_inputs=frozenset({base.ScenarioInput.SWMM_NETWORK}),
            translated_swmm_sections={"full": frozenset()},
            consolidated_groups={_swmm_family.LINK_SUMMARY_RENDERER: "/swmm_only/swmm_link/summary"},
        )

    # The seam's six acts, only as callable attributes (registration checks the set).
    def provision(self, system) -> None:  # pragma: no cover - never called here
        raise AssertionError("provision must not run in this test")

    def build_inputs(self, scenario) -> None:  # pragma: no cover
        raise AssertionError("build_inputs must not run in this test")

    def compose_launch(self, run, *, pickup_where_leftoff: bool, debug: bool = False, verbose: bool = True):
        raise AssertionError("compose_launch must not run in this test")

    def judge_completion(self, run, stage):  # pragma: no cover
        raise AssertionError("judge_completion must not run in this test")

    def consolidate(self, scenario) -> None:  # pragma: no cover
        raise AssertionError("consolidate must not run in this test")


@pytest.fixture
def swmm_family_double():
    """Register one double and one family declaration, then restore both registries exactly.

    ``registry.keys()`` is read FIRST so the three in-tree adapters are imported and registered
    before the snapshot is taken: a snapshot of an empty registry would be restored as "no
    adapter registered", and the registry would not re-import a module it already imported.
    """
    key = "testswmm"
    registry.keys()
    saved_adapters = dict(registry._ADAPTERS)
    saved_descriptors = dict(registry._DESCRIPTORS)
    saved_order = list(registry._REGISTRATION_ORDER)
    saved_families = dict(_swmm_family._FAMILIES)
    saved_triton_families = dict(_triton_family._FAMILIES)
    try:
        adapter = _SWMMFamilyDouble(key)
        registry.register(adapter)
        _swmm_family.register(
            _swmm_family.SwmmFamily(
                key=key,
                capacity_name="capacity",
                report_required=False,
                cms_only=False,
                runoff_continuity=True,
                include_runoff_quality=True,
                output_note="TEST-SWMM",
                summary_note="TEST-SWMM",
                inp_attr="swmm_full_inp",
                rpt_attr="swmm_full_rpt_file",
                binary_attr="swmm_full_out_file",
                node_series_attr="output_swmm_only_node_time_series",
                link_series_attr="output_swmm_only_link_time_series",
                system_series_attr="output_swmm_only_system_time_series",
                node_summary_attr="output_swmm_only_node_summary",
                link_summary_attr="output_swmm_only_link_summary",
                node_mode="swmm_only_node",
                link_mode="swmm_only_link",
                series_attrs=("output_swmm_only_node_time_series",),
                summary_stems=("SWMM_only_node_summary",),
            )
        )
        yield key
    finally:
        registry._ADAPTERS.clear()
        registry._ADAPTERS.update(saved_adapters)
        registry._DESCRIPTORS.clear()
        registry._DESCRIPTORS.update(saved_descriptors)
        registry._REGISTRATION_ORDER[:] = saved_order
        _swmm_family._FAMILIES.clear()
        _swmm_family._FAMILIES.update(saved_families)
        _triton_family._FAMILIES.clear()
        _triton_family._FAMILIES.update(saved_triton_families)


def _sites(path: Path) -> dict[str, int]:
    """The boundary census's site counts for one file (its domain, not its line numbers)."""
    tree = ast.parse(path.read_text())

    def is_key(node: ast.AST) -> bool:
        return isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value in (_KEYS | _FAMILIES)

    def literal_subscript(node: ast.AST) -> bool:
        return isinstance(node, ast.Subscript) and (
            getattr(node.value, "id", getattr(node.value, "attr", None)) == "Literal"
        )

    skip: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Compare):
            skip.update(id(operand) for operand in [node.left, *node.comparators])
        elif literal_subscript(node):
            skip.add(id(node.slice))

    counts = dict(cmp=0, dict=0, read=0, str=0, lit=0, coll=0)
    for node in ast.walk(tree):
        if isinstance(node, ast.Compare):
            operands = [node.left, *node.comparators]
            hit = any(is_key(op) for op in operands) or any(
                isinstance(op, (ast.Tuple, ast.List, ast.Set)) and any(is_key(e) for e in op.elts) for op in operands
            )
            counts["cmp"] += int(hit)
        elif isinstance(node, ast.Dict):
            counts["dict"] += int(sum(1 for k in node.keys if k is not None and is_key(k)) >= 2)
        elif isinstance(node, ast.Attribute) and node.attr in _TOGGLES:
            counts["read"] += 1
        elif isinstance(node, ast.Constant) and node.value in _TOGGLES:
            counts["str"] += 1
        elif literal_subscript(node):
            slice_node = node.slice
            elements = slice_node.elts if isinstance(slice_node, ast.Tuple) else [slice_node]
            values = {e.value for e in elements if isinstance(e, ast.Constant)}
            counts["lit"] += int(_KEYS <= values)
        elif isinstance(node, (ast.List, ast.Tuple, ast.Set)) and id(node) not in skip:
            counts["coll"] += int(len({e.value for e in node.elts if is_key(e)}) >= 2)
    return counts


def test_processing_analysis_holds_no_family_of_literal():
    """AC-2.3, sentence 1: the hand-typed family table is gone and its readers ask the registry."""
    source = (SRC / "processing_analysis.py").read_text()
    assert "family_of = {" not in source
    assert "family_of[" not in source


def test_utils_and_timeseries_selection_hold_no_tree_family_display():
    """AC-2.3, sentence 2: both modules hold no display of two or more tree families or keys."""
    for name in ("utils.py", "timeseries_selection.py"):
        counts = _sites(SRC / name)
        assert counts["coll"] == 0, f"{name} still holds a family display: {counts}"
        assert sum(counts.values()) == 0, f"{name} still holds a boundary site: {counts}"


def test_a_test_adapter_of_the_swmm_family_resolves_through_the_declarations(swmm_family_double):
    """AC-2.3, sentence 3: the seam answers every per-family question for a NEW key, unaided."""
    key = swmm_family_double
    assert registry.is_registered(key)
    assert _swmm_family.writes_swmm_outputs(key) is True
    assert _triton_family.writes_triton_outputs(key) is False
    assert registry.descriptor(key).is_coupled is False

    family = _swmm_family.family_for(key)
    assert family.key == key
    assert family.node_summary_attr == "output_swmm_only_node_summary"
    assert key in _swmm_family.families()


@pytest.mark.parametrize(
    ("key", "which"),
    [("triton", "TRITON"), ("swmm", "SWMM"), ("tritonswmm", "both")],
)
def test_each_consolidate_act_drives_the_per_scenario_reader_with_its_own_key(monkeypatch, key, which):
    """F6 / DR-7: the act owns the family DECISION (which arms) and hands the reader its own key.

    The readers stay in place (G16): what the act contributes is the ``which`` it consolidates
    and the key it names, so a new adapter of a family carries its own answer instead of the
    core comparing a name.
    """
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


def test_a_registered_swmm_family_is_accepted_by_the_keep_tables(swmm_family_double):
    """AC-2.3 sentence 3, past the seam: a NEW family name is served by DOMAIN and the fingerprint.

    The three in-tree families are the ones the base's literals named, so a new one must be
    described by its own declaration: its store kinds come from what it declared, its link
    domain carries the capacity series name it declared, and the keep resolver and the
    consolidation fingerprint both accept it with no edit outside the adapters package.
    """
    import hhemt.timeseries_selection as ts
    from hhemt.processing_analysis import TRITONSWMM_analysis_post_processing as pp

    key = swmm_family_double
    family = registry.family_for(key)
    assert family not in {"tritonswmm", "swmm_only", "triton_only"}
    for kind in ("swmm_node", "swmm_link", "swmm_system"):
        assert family in ts.FAMILIES_BY_KIND[kind]
        assert ts.resolve_keep(kind, family, None) == ts.DOMAIN[(kind, family)]
    # The capacity series name is the one this adapter DECLARED, so the link domain carries it.
    assert "capacity" in ts.DOMAIN[("swmm_link", family)]

    cfg = SimpleNamespace(timeseries_keep_swmm_link=["capacity"])
    stub = pp.__new__(pp)
    stub._analysis = SimpleNamespace(cfg_analysis=cfg, _get_enabled_model_types=lambda: {key})
    resolved = stub._timeseries_keep_for_fingerprint()
    assert resolved[f"swmm_link/{family}"] == ["capacity"]


def test_the_only_files_that_now_carry_no_boundary_site_are_the_chunks_own():
    """AC-2.3, sentence 3, as a SOURCE walk: the chunk's core files report zero KEY sites.

    A key site is a comparison with, a dict keyed by, a ``Literal`` of, or a display of two or more
    registered keys or tree families -- the sites tables T7 assigns chunk 2.3. ``consolidate_workflow.py``
    keeps its three toggle READS, which T7 assigns chunk 4.1; the other files listed here own their
    toggle sites too, so they must be wholly clean.
    """
    key_kinds = ("cmp", "dict", "lit", "coll")
    wholly_clean = (
        "process_simulation.py",
        "processing_analysis.py",
        "swmm_output_parser.py",
        "utils.py",
        "timeseries_selection.py",
        "summary_paths.py",
        "process_timeseries_runner.py",
        "eda/raw_byte_identity.py",
        "bundle/_combine.py",
        "bundle/combined_snakefile_generator.py",
    )
    for name in (*wholly_clean, "consolidate_workflow.py"):
        counts = _sites(SRC / name)
        key_sites = sum(counts[kind] for kind in key_kinds)
        assert key_sites == 0, f"{name} still holds a key site: {counts}"
        if name in wholly_clean:
            assert sum(counts.values()) == 0, f"{name} still holds a boundary site: {counts}"
