"""Reviewer instruments for chunk 3b.3 (the multi-adapter sensitivity analysis, DR-13, AC-4.3).

Local-workstation-safe: stand-in members, real SWMM role derivation, string checks of the keyed rule grammar and the
real allocation parsers; no solver and no compilation. They ask what the coder's tests could still miss: members that
differ only in generated identity not sharing a class, a head and the members that share it not being named
consistently in the class table, an adapter-key regex that disagrees with the registry's key grammar, a keyed
token the allocation parser cannot read, and a non-sensitivity analysis whose plan moved.
"""

from __future__ import annotations

import re
from itertools import product
from pathlib import Path
from types import SimpleNamespace

from hhemt.adapters import registry
from hhemt.adapters.registry import DEFAULT_ADAPTER_KEYS
from hhemt.config.analysis import ordered_adapter_keys
from hhemt.run_plan import run_plan
from hhemt.sensitivity_classes import (
    GENERATED_MEMBER_IDENTITY_FIELDS,
    build_class_table,
)
from tests.test_sensitivity_multi_adapter import _member, _model


def _all_keys() -> list[str]:
    """Every adapter the registry knows now, selected explicitly: the default selection covers three keys only."""
    return list(registry.keys())


def _grid(tmp_path):
    models = [_model(tmp_path, d) for d in (1, 2, 3)]
    keys = _all_keys()
    return {
        str(i): _member(tmp_path, str(i), model, resolution, mode, adapter_keys=keys)
        for i, (model, resolution, mode) in enumerate(product(models, (1, 2, 3, 4), ("serial", "openmp", "mpi")))
    }


def test_members_differing_only_in_generated_identity_share_every_class(tmp_path):
    """The excluded set is exactly the two generated fields, and it is enough: a clone with only them changed shares."""
    assert GENERATED_MEMBER_IDENTITY_FIELDS == {"analysis.analysis_id", "analysis.analysis_dir"}
    model = _model(tmp_path, 1)
    first = _member(tmp_path, "first", model, adapter_keys=_all_keys())
    clone = _member(tmp_path, "second", model, adapter_keys=_all_keys())  # new analysis_id and analysis_dir only
    table = build_class_table({"first": first, "second": clone}, first.cfg_analysis)
    for key in first.cfg_analysis.adapter_keys:
        assert table.pair("second", key).status == "shared"
        assert table.pair("second", key).head == "first"


def test_the_class_table_names_a_head_for_every_shared_pair_in_table_order(tmp_path):
    """A shared pair names a head that is itself a head for that key and is the FIRST member of its class."""
    members = _grid(tmp_path)
    table = build_class_table(members, next(iter(members.values())).cfg_analysis)
    order = {mid: n for n, mid in enumerate(members)}
    by_key: dict[str, dict[str, list[str]]] = {}
    for pair in table.pairs:
        if pair.status == "skipped":
            assert pair.head is None and pair.reason
            continue
        assert pair.head is not None
        head = table.pair(pair.head, pair.adapter_key)
        assert head.status == "head" and head.head == pair.head
        by_key.setdefault(pair.adapter_key, {}).setdefault(pair.head, []).append(pair.member_id)
    for key, classes in by_key.items():
        for head, mids in classes.items():
            assert min(mids, key=order.get) == head  # the head is the first member in table order
            assert set(table.sharing_members(head, key)) == set(mids)
    # every pair of the grid appears exactly once per key (member x key), events not included
    assert len(table.pairs) == len(members) * len(next(iter(members.values())).cfg_analysis.adapter_keys)


def test_a_skipped_pair_is_never_a_head_and_the_serial_only_swmm_is_never_skipped(tmp_path):
    """The skip rule: ``swmm`` declares serial only, so it is run-mode-blind and no member of it is skipped.

    A pair is skipped only for an adapter that is not serial-only and lacks a form the run mode asks for
    (``tests/test_class_table_serial_only.py`` carries that arm); every skipped pair names a reason and no head.
    """
    members = _grid(tmp_path)
    table = build_class_table(members, next(iter(members.values())).cfg_analysis)
    assert [p for p in table.pairs if p.adapter_key == "swmm" and p.status == "skipped"] == []
    assert {p.member_id for p in table.pairs if p.adapter_key == "swmm" and p.status == "head"}
    assert all("parallel forms" in p.reason for p in table.pairs if p.status == "skipped")
    assert not [p for p in table.pairs if p.status == "skipped" and p.head]


def test_the_registry_key_grammar_is_what_the_keyed_rule_regexes_read():
    """The parsers read the key as ``[a-z][a-z0-9]*``; every registered key must match it."""
    pattern = re.compile(r"^[a-z][a-z0-9]*$")
    for key in registry.keys():
        assert pattern.match(key), key


def test_the_allocation_parser_reads_the_keyed_token_and_not_the_retired_one():
    """``simulation_{key}_member_{m}_evt_{e}`` parses to (member, event); the retired unkeyed token does not."""
    import hhemt.snakemake_snakefile_parsing as parsing

    regexes = [v for k, v in vars(parsing).items() if k.endswith("_RE") and hasattr(v, "match")]
    keyed = [r for r in regexes if r.match("simulation_tritonswmm_member_12_evt_event_id_4")]
    assert keyed, "no parser regex reads the keyed simulation rule name"
    retired = [r for r in keyed if r.match("simulation_member_12_evt_event_id_4")]
    assert not retired, "a parser regex still reads the retired unkeyed token the same way"


def test_a_non_sensitivity_analysis_keeps_its_plan_and_its_enabled_model_order(tmp_path):
    """No class table is consulted outside an experiment member: the plan is the registration-ordered list."""
    cfg = SimpleNamespace(adapter_keys=list(reversed(registry.keys())), is_experiment_member=False)
    analysis = SimpleNamespace(
        cfg_analysis=cfg,
        analysis_paths=SimpleNamespace(analysis_dir=Path(tmp_path)),
        df_sims=[0],
        _retrieve_weather_indexer_using_integer_index=lambda i: {"event_id": str(i)},
    )
    assert run_plan(analysis).adapter_keys == tuple(ordered_adapter_keys(cfg))
    assert run_plan(analysis).adapter_keys == tuple(registry.keys())


def test_a_member_plan_reads_the_persisted_class_table_not_its_own_list(tmp_path):
    """A member's plan is its class-head keys; with no persisted table it falls back to its own selection."""
    members = _grid(tmp_path)
    first = next(iter(members.values()))
    table = build_class_table(members, first.cfg_analysis)
    # the stand-in member dir is {tmp}/members/member_{id}; the table lives two levels up
    table.write(tmp_path)
    for mid, member in members.items():
        assert run_plan(member).adapter_keys == table.head_keys(mid)
    empty = tmp_path / "other"
    (empty / "members" / "member_x").mkdir(parents=True)
    (empty / "members" / "member_y").mkdir(parents=True)
    lone = _member(empty, "x", _model(empty, 1), adapter_keys=_all_keys())
    assert run_plan(lone).adapter_keys == tuple(registry.keys())
    assert run_plan(lone).adapter_keys == tuple(ordered_adapter_keys(lone.cfg_analysis))
    unselected = _member(empty, "y", _model(empty, 1), adapter_keys=None)
    assert run_plan(unselected).adapter_keys == DEFAULT_ADAPTER_KEYS
