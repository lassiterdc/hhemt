"""Solver-free review regressions of the two-pass fallback setting (chunk 1a.5, design K5, DR-19, G40).

Every test runs on the committed multi-sim golden tree. They close the gaps the build's own tests leave: the event
job's exit code through the real runner, the refusal that names the FIRST outside event, and the refusals of the
serial step on a mixed store (a record that lays out other events, an event with neither a final done record nor a
source).
"""

import json
import re
import shutil
import sys

import pytest

from hhemt.exceptions import ProcessingError
from hhemt.processing_analysis import WriteThroughRefused
from tests.fixtures.golden_trees import construct_golden_analysis
from tests.test_golden_tier_equality import VARIABLE_SET_COORD, golden_tier  # noqa: F401  (a fixture, reused)
from tests.test_write_through_consolidation import (
    _NODE_ATTR,
    _ready,
    _serial_series,
    _store,
    _switch_on,
    _zarr_documents,
)
from tests.test_write_through_consolidation import _source as _source_of

_SETTING = "toggle_timeseries_two_pass_fallback"


def _group_documents(analysis) -> dict[str, bytes]:
    """Every metadata document of the store but the root one, which a deferred block rewrites on entry and exit."""
    return {k: v for k, v in _zarr_documents(_store(analysis)).items() if k != "zarr.json"}


def test_the_event_job_exits_1_naming_the_setting_when_the_store_holds_no_allocation(
    golden_extractor, monkeypatch, caplog
):
    """Property: with the setting off, the per-event runner of a write-through-configured analysis whose store holds
    no complete allocation record exits 1 and names the setting.

    Class: NEW CAPABILITY (DR-19 (b): write_event_series raises where it returned False, "and consolidate_workflow
    exits 1"); the build's tests call the method and never the runner. Plausible wrong implementation: the runner
    swallowing the refusal and exiting 0, so the job reads as done and the series is silently never written.
    Reachability: the real runner entry point on the golden. Control: the scenario directory the runner needs exists,
    so the exit is the refusal's and not the missing-directory exit. Killed by: an exit code of 0, or 1 for another
    reason.
    """
    from hhemt.consolidate_workflow import main

    system_dir = golden_extractor("multisim")
    cfg = system_dir / "analysis_config.yaml"
    cfg.write_text(
        cfg.read_text()
        + "toggle_consolidate_timeseries: true\ntoggle_clear_scenario_timeseries_after_consolidation: false\n"
        + f"{_SETTING}: false\n"
    )
    analysis = construct_golden_analysis(system_dir)
    event_id = analysis.process._event_slug(0)
    assert (analysis.analysis_paths.analysis_dir / "sims" / event_id).exists(), "control: the runner finds the scenario"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "consolidate_workflow",
            "--system-config",
            str(system_dir / "system_config.yaml"),
            "--analysis-config",
            str(cfg),
            "--event-id",
            event_id,
            "--event-iloc",
            "0",
        ],
    )
    assert main() == 1
    assert _SETTING in caplog.text


def test_a_subset_allocation_refusal_names_the_first_outside_event_that_is_not_final(golden_extractor):
    """Property: with the setting off, an allocation for a subset whose outside events are not final refuses naming
    the FIRST such event in df_sims order and writes no record.

    Class: NEW CAPABILITY (DR-17 as G40 amends it: the refusal names the first outside event). Plausible wrong
    implementations: a refusal that names the setting only, one that names the last outside event, and one that names
    an event of the subset. Both-states anchor: scheduling [0] leaves 1 and 2 outside and names 1; scheduling [0, 1]
    leaves only 2 outside and names 2. Killed by: any of the three.
    """
    a = _ready(golden_extractor)
    first, second, third = (a.process._event_slug(i) for i in (0, 1, 2))
    with pytest.raises(WriteThroughRefused) as err:
        a.process.allocate_timeseries_store(0, [0])
    assert second in str(err.value) and third not in str(err.value) and first not in str(err.value)
    with pytest.raises(WriteThroughRefused) as err:
        a.process.allocate_timeseries_store(0, [0, 1])
    assert third in str(err.value) and second not in str(err.value) and first not in str(err.value)
    assert a.process._allocation_record_on_disk() is None


def test_a_mixed_store_whose_record_lays_out_other_events_is_refused_naming_the_first_and_writes_nothing(
    golden_extractor,
):
    """Property: with the setting on, a store whose allocation record lays out another event than df_sims holds at
    some position refuses, naming the first mismatched event of the analysis, before any event is visited: no done
    record is written and no group document changes.

    Class: NEW CAPABILITY (DR-19 mixed store step 1: no slot is added or relabelled over a store that may hold the only
    copy of a cleared event). Plausible wrong implementations: the plain two-pass loop run over the store, and a step
    that completes the record and writes the events it can. Both-states anchor: the documents and the done records
    before and after. Reachability: the real allocation, then the real serial step. Killed by: either.
    """
    a = _ready(golden_extractor)
    a.process.allocate_timeseries_store(0)
    record_path = a.process._status_dir() / a.process._ALLOCATION_RECORD
    record = json.loads(record_path.read_text(encoding="utf-8"))
    record["event_ids"][1] = "an_event_the_analysis_no_longer_holds"
    record_path.write_text(json.dumps(record), encoding="utf-8")
    before = _group_documents(a)
    _switch_on(a)
    with pytest.raises(ProcessingError) as err:
        _serial_series(a)
    assert a.process._event_slug(1) in str(err.value)
    assert "no series was written" in str(err.value)
    assert _group_documents(a) == before
    assert not any(a.process._written_record_path(a.process._event_slug(i)).exists() for i in (0, 1, 2))


def test_a_mixed_store_event_with_no_final_record_and_no_source_is_refused_naming_it_and_writes_nothing(
    golden_extractor,
):
    """Property: with the setting on, an event that holds no final done record and whose source series store is gone
    cannot be consolidated by either path: the serial step refuses naming it, and no other event is written first.

    Class: NEW CAPABILITY (DR-19: "A cleared event with no final done record cannot be consolidated by either path and
    the serial step refuses naming it"). Plausible wrong implementations: the plain two-pass loop (it raises on the
    missing source only after the events before it were rewritten) and a write of the events that have a source before
    the check. Both-states anchor: the done records of the events that do have a source stay absent. Reachability: the
    real allocation, the golden's own source store of event 1 removed, the real serial step. Killed by: either.
    """
    a = _ready(golden_extractor)
    a.process.allocate_timeseries_store(0)
    lost = a.process._event_slug(1)
    shutil.rmtree(_source_of(a, 1, _NODE_ATTR))
    _switch_on(a)
    with pytest.raises(ProcessingError) as err:
        _serial_series(a)
    assert lost in str(err.value) and "no source series store" in str(err.value)
    assert not any(a.process._written_record_path(a.process._event_slug(i)).exists() for i in (0, 1, 2))


_UNIFORM_RECORD = re.compile(r"^uniform: this event \(event_iloc (?P<iloc>\d+)\) .*?(?P<k>\d+) variable\(s\)")


def test_the_variable_set_record_names_the_same_variable_count_at_the_base_and_the_head(golden_tier):  # noqa: F811
    """Property: the per-event variable-set record, which test_golden_tier_equality leaves out of its exact comparison
    (G50 Q1), still says the same thing at the base and the head: the same class (uniform or not), the same event and,
    for a uniform record, the same variable COUNT, although the wording differs by design (DR-18).

    Class: HARDENING of a waived comparison. The waiver skips the whole coordinate, so a head that counted the
    group's variables wrongly (or called a uniform group heterogeneous) would pass the base-versus-head comparison
    with every other array equal. The record is a sentence, so names cannot be compared as sets; the count can.
    Plausible wrong implementation: the head's record counting the event's own variables where the group holds more,
    or a record that reads HETEROGENEOUS for a group the base calls uniform. Control: at least one record is compared,
    so a golden whose datasets carry no record cannot pass vacuously. Killed by: a count, a class or an event that
    differs.
    """
    base, head, _ = golden_tier
    compared = 0
    problems: list[str] = []
    for tier in ("stores", "tree"):
        for key in sorted(set(base[tier]) & set(head[tier])):
            if VARIABLE_SET_COORD not in base[tier][key].coords or VARIABLE_SET_COORD not in head[tier][key].coords:
                continue
            before = [str(v) for v in base[tier][key][VARIABLE_SET_COORD].values.ravel()]
            after = [str(v) for v in head[tier][key][VARIABLE_SET_COORD].values.ravel()]
            if len(before) != len(after):
                problems.append(f"{tier} {key}: {len(before)} records at the base, {len(after)} at the head")
                continue
            for index, (old, new) in enumerate(zip(before, after, strict=True)):
                old_match, new_match = _UNIFORM_RECORD.match(old), _UNIFORM_RECORD.match(new)
                if (old_match is None) != (new_match is None):
                    problems.append(f"{tier} {key}[{index}]: uniform at one side only: {old!r} / {new!r}")
                elif old_match is not None and new_match is not None:
                    compared += 1
                    if old_match.groupdict() != new_match.groupdict():
                        problems.append(f"{tier} {key}[{index}]: {old!r} / {new!r}")
    assert problems == [], "\n".join(problems[:20])
    assert compared > 0, "no uniform variable-set record was compared"
