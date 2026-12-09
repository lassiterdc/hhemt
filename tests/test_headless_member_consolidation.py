"""A sensitivity member whose every class-table pair is shared or skipped owns no run, no tree and no master node.

ADR-18: a shared or skipped pair has no run rule and no process rule, so a member with no head pair has no
``analysis_datatree.zarr``. The master consolidation, its fingerprints, its provenance and its early return, and the
validation populations, must all read that one fact. These tests run the real master built from the committed golden
(no solver, no Snakemake).
"""

from __future__ import annotations

import shutil
from types import SimpleNamespace

import pytest

from hhemt.analysis_validation import _head_bearing, check_analysis_summaries_created
from hhemt.sensitivity_analysis import _planned_members
from hhemt.sensitivity_classes import ClassPair, ClassTable
from hhemt.utils import open_store
from tests.fixtures.golden_trees import construct_golden_analysis


def _set_pairs(sens, member_id: str, status: str, head: str | None) -> None:
    table = sens.class_table
    pairs = tuple(
        ClassPair(p.member_id, p.adapter_key, status, head) if p.member_id == member_id else p for p in table.pairs
    )
    sens.class_table = ClassTable(table.adapter_keys, pairs)


def _forget_tree(member) -> None:
    """The state a member that never ran is in: no tree, no fingerprint, no completion mark."""
    tree = member.analysis_paths.analysis_datatree_zarr
    if tree is not None and tree.exists():
        shutil.rmtree(tree)
    member._refresh_log()
    for name in ("consolidation_inputs_fingerprint", "datatree_consolidation_complete"):
        field = getattr(member.log, name, None)
        if field is not None:
            field.clear()


def _master_without_a_store(golden_extractor, *, headless: bool):
    """The golden master with its own master store removed and, when ``headless``, its last member made headless."""
    master = construct_golden_analysis(golden_extractor("sensitivity"))
    sens = master.sensitivity
    ids = list(sens.members)
    assert len(ids) >= 3, ids
    target = ids[-1]
    if headless:
        _set_pairs(sens, target, "shared", ids[0])
        _forget_tree(sens.members[target])
    for member_id, member in sens.members.items():
        if not (headless and member_id == target):
            member.process.consolidate_to_datatree()
    existing = sens.analysis_paths.experiment_datatree_zarr
    if existing is not None and existing.exists():
        shutil.rmtree(existing)
    sens.experiment._refresh_log()
    flag = getattr(sens.experiment.log, "sensitivity_datatree_consolidation_complete", None)
    if flag is not None:
        flag.clear()
    return master, ids, target


def _consolidate_twice(sens, monkeypatch, capsys):
    import hhemt.provenance as provenance

    seen: dict[str, list[str]] = {}
    original = provenance.emit_provenance

    def spy(*args, **kwargs):
        seen["relpaths"] = list(kwargs.get("sub_dataset_relpaths") or [])
        return original(*args, **kwargs)

    monkeypatch.setattr(provenance, "emit_provenance", spy)
    # The early return is what is under test; a store never reads as built by another build, whatever state the
    # checkout running the suite is in (a dirty tree makes every store read as mismatched).
    monkeypatch.setattr(provenance, "store_build_mismatch", lambda store, stored: None)
    store = sens.consolidate_sensitivity_datatree(verbose=True)
    capsys.readouterr()
    nodes = set(open_store(str(store)).children)
    sens.consolidate_sensitivity_datatree(verbose=True)
    return " ".join(seen["relpaths"]), nodes, capsys.readouterr().out


def test_a_headless_member_is_neither_consolidated_named_nor_recreated_and_a_repeat_returns_early(
    golden_extractor, capsys, monkeypatch
):
    master, ids, headless = _master_without_a_store(golden_extractor, headless=True)
    sens = master.sensitivity
    tree = sens.members[headless].analysis_paths.analysis_datatree_zarr

    provenance, nodes, repeat = _consolidate_twice(sens, monkeypatch, capsys)

    assert f"member_{headless}/" not in provenance
    assert all(f"member_{member_id}/" in provenance for member_id in ids if member_id != headless)
    assert f"member_{headless}" not in nodes
    assert {f"member_{member_id}" for member_id in ids if member_id != headless} <= nodes
    assert not tree.exists()
    assert "already present" in repeat and "rebuilding" not in repeat


def test_with_no_headless_member_every_member_is_consolidated_and_a_repeat_returns_early(
    golden_extractor, capsys, monkeypatch
):
    """Control: an active member with a head key consolidates and is named exactly as before."""
    master, ids, _ = _master_without_a_store(golden_extractor, headless=False)

    provenance, nodes, repeat = _consolidate_twice(master.sensitivity, monkeypatch, capsys)

    assert all(f"member_{member_id}/" in provenance for member_id in ids)
    assert {f"member_{member_id}" for member_id in ids} <= nodes
    assert "already present" in repeat and "rebuilding" not in repeat


def test_an_active_member_with_no_class_table_row_is_refused_by_name_not_dropped(golden_extractor):
    master = construct_golden_analysis(golden_extractor("sensitivity"))
    sens = master.sensitivity
    missing = list(sens.members)[-1]
    table = sens.class_table
    sens.class_table = ClassTable(table.adapter_keys, tuple(p for p in table.pairs if p.member_id != missing))

    with pytest.raises(KeyError, match=missing):
        sens.consolidate_sensitivity_datatree()
    with pytest.raises(KeyError, match=missing):
        check_analysis_summaries_created(master)


def _table() -> ClassTable:
    return ClassTable(
        ("triton", "swmm"),
        (
            ClassPair("a", "triton", "head", "a"),
            ClassPair("a", "swmm", "head", "a"),
            ClassPair("b", "triton", "shared", "a"),
            ClassPair("b", "swmm", "skipped", None, "unsupported"),
            ClassPair("gone", "triton", "head", "gone"),
        ),
    )


def test_the_planned_set_keeps_head_members_drops_headless_ones_and_leaves_removed_pairs_in_the_table():
    master = SimpleNamespace(members={"a": object(), "b": object()}, class_table=_table())

    assert list(_planned_members(master)) == ["a"]
    # A removed member is not in ``members``: its carried pair is read where it is needed, and stays in the table.
    assert master.class_table.head_keys("gone") == ("triton",)


def test_the_validation_population_keeps_a_removed_member_with_a_carried_head_and_drops_a_headless_one():
    members = {"a": object(), "b": object(), "gone": object()}

    assert list(_head_bearing(SimpleNamespace(class_table=_table()), members)) == ["a", "gone"]
    assert _head_bearing(SimpleNamespace(), members) is members
    with pytest.raises(KeyError, match="stranger"):
        _head_bearing(SimpleNamespace(class_table=_table()), {**members, "stranger": object()})
