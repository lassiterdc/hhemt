"""The vocabulary gate accepts every variable the real writers store, for every adapter that writes a group.

The committed golden trees (``tests/goldens/SPEC.md``) hold what a finished analysis stores: the consolidated
``analysis_datatree.zarr`` groups and the per-scenario stores consolidation reads. Each data variable of each group,
and of each per-scenario store under the group family its writer consolidates it into, is run through the gate's own
``_refuse_unknown_variables``, so a name the writers produce and the vocabulary lacks fails here and not on a real run.
No solver is compiled or run.

``parameters`` (the sensitivity master's own table) is written by the sensitivity writer, which is not a consolidation
writer of the analysis store and is not gated, so it is not walked.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import xarray as xr

from hhemt import cf_conventions
from hhemt.adapters import base, registry
from hhemt.processing_analysis import TRITONSWMM_analysis_post_processing as PP
from tests.fixtures.golden_trees import extract_golden

KINDS = ("multisim", "sensitivity")

#: Per-scenario store name prefix -> the tree family its consolidation writes into.
STORE_FAMILY = {
    "TRITONSWMM_": "tritonswmm",
    "TRITON_only_": "triton_only",
    "SWMM_only_": "swmm_only",
    "hydrology_": "tritonswmm",
}


def _gate(tmp_path: Path) -> PP:
    gate = PP.__new__(PP)
    gate._analysis = SimpleNamespace(analysis_paths=SimpleNamespace(analysis_datatree_zarr=tmp_path / "store.zarr"))
    return gate


@pytest.fixture(scope="module", params=KINDS)
def golden_root(request, tmp_path_factory):
    return extract_golden(request.param, tmp_path_factory.mktemp(f"vocab_{request.param}") / "g")


def _groups(root: Path):
    """``(label, group, dataset)`` for each non-empty group of each consolidated tree under ``root``."""
    for store in sorted(root.rglob("*datatree.zarr")):
        tree = xr.open_datatree(store, engine="zarr", consolidated=False)
        for node in tree.subtree:
            group = node.path.strip("/")
            if node.ds.data_vars and group != "parameters":
                yield f"{store.name}/{group}", group, node.to_dataset()


def _scenario_stores(root: Path):
    for store in sorted(root.rglob("*.zarr")):
        if any(p.suffix == ".zarr" for p in store.parents) or store.name.endswith("datatree.zarr"):
            continue
        family = next((fam for prefix, fam in STORE_FAMILY.items() if store.name.startswith(prefix)), None)
        yield store, family


def test_the_walk_reaches_the_swmm_and_triton_groups(golden_root):
    groups = [group for _label, group, _ds in _groups(golden_root)]
    for needle in ("swmm_node", "swmm_link", "surface", "performance"):
        assert any(needle in group for group in groups), f"no group matching {needle!r}: {groups}"


def test_every_consolidated_group_variable_passes_the_gate(golden_root, tmp_path):
    gate = _gate(tmp_path)
    for label, group, ds in _groups(golden_root):
        try:
            gate._refuse_unknown_variables(ds, group)
        except Exception as error:  # noqa: BLE001 - name the group the gate refused
            pytest.fail(f"{label}: {error}")


def test_every_per_scenario_store_variable_passes_the_gate_under_its_family(golden_root, tmp_path):
    gate = _gate(tmp_path)
    seen = 0
    for store, family in _scenario_stores(golden_root):
        assert family is not None, f"{store.name}: no family is mapped to this store; extend STORE_FAMILY"
        ds = xr.open_zarr(store, consolidated=False)
        try:
            gate._refuse_unknown_variables(ds, f"{family}/{store.stem}/timeseries")
        except Exception as error:  # noqa: BLE001 - name the store the gate refused
            pytest.fail(f"{store.name}: {error}")
        seen += 1
    assert seen > 0


@pytest.mark.parametrize("key", sorted(registry.ADAPTER_MODULES))
def test_each_adapter_that_consolidates_swmm_report_tables_declares_their_string_columns(key):
    """The Node and Link Flow Summary ``type`` column is a stored variable of every SWMM-reading adapter's groups."""
    descriptor = registry.descriptor(key)
    reads_swmm = descriptor.accepts_input(base.ScenarioInput.SWMM_NETWORK)
    names = cf_conventions.known_variable_names(registry.get(key))
    assert ("type" in names) == reads_swmm, f"{key}: SWMM-reading={reads_swmm} but 'type' known={'type' in names}"
