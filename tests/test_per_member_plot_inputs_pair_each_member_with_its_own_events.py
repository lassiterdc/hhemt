"""The master ``rule all`` asks for one per-member plot per (member, its own event).

A sensitivity matrix whose members run different storms carries the pairs as two parallel lists. Snakemake's
``expand`` pairs them only when ``zip`` is passed as its combinator; ``zip=True`` is read as one more
wildcard, which asks for every member with every event, and the DAG then fails with a ``KeyError`` on an event
the member does not run.
"""

import pytest

pytest.importorskip("snakemake")

from snakemake.io import expand

from hhemt.workflow import _per_sim_per_member_rule_all_inputs

MEMBERS = ["dorian_7m", "hermine_7m", "dorian_pilot"]
EVENTS = [
    "year.14_event_type.surge_event_id.1",
    "year.11_event_type.compound_event_id.2",
    "year.14_event_type.surge_event_id.1",
]


def test_members_with_different_events_get_no_plot_of_another_members_event() -> None:
    entries = _per_sim_per_member_rule_all_inputs(
        member_event_pairs_member=MEMBERS,
        disabled=None,
        ext={"per_sim_per_member_peak_flood_depth": "html", "per_sim_per_member_conduit_flow": "html"},
        has_swmm_link_outputs=True,
        set_carries_renderer=True,
    )
    names = {"expand": expand, "zip": zip, "MEMBER_EVENT_PAIRS_MEMBER": MEMBERS, "MEMBER_EVENT_PAIRS_EVT": EVENTS}
    targets = [path for entry in entries for path in eval(entry, dict(names))]  # the entry is Snakefile source

    assert len(targets) == 2 * len(MEMBERS)
    for path in targets:
        member = path.split("/")[3].removeprefix("member-")
        assert path.split("/")[4] == EVENTS[MEMBERS.index(member)], path
