"""The simulation census names every simulation-list node and every completed-fixture holder exactly once (DR-3).

``tests/simulation_census.toml`` has one ``[[node]]`` row per node of the census population: a node on
``tests/simulation_list.txt`` or one whose fixture closure holds a ``synthetic_*_completed*`` fixture. A row carries
``id`` (an exact node id), ``kind`` (one of five) and ``fate`` (``listed`` while the node stays on the list, otherwise
the file or fixture it moved to). The table is checked here against pytest's own collection and against the list: a
population member with no row is a test no chunk will classify, and a row naming no collected node is a stale claim.

The population is read from a real collection run in a child interpreter (collecting the suite inside this session
would re-enter the root conftest), so a fixture reached through another fixture or a ``usefixtures`` mark counts as
held. The checks are ``census_problems``, a pure function; the mutation arms run it on synthetic populations and prove
each named failure fires, so a check cannot pass by seeing nothing.
"""

from __future__ import annotations

import fnmatch
import json
import os
import subprocess
import sys
import tomllib
from collections import Counter
from pathlib import Path

import pytest

from tests.fixtures import golden_trees

pytestmark = pytest.mark.contract("cluster-only-membership")

ROOT = Path(__file__).resolve().parents[1]
CENSUS = ROOT / "tests" / "simulation_census.toml"
SIMULATION_LIST = ROOT / "tests" / "simulation_list.txt"
RECORD = ROOT / "tests" / "admission_record.json"

KINDS = frozenset({"post-run-read", "post-run-launch", "launch-side", "piece", "solver"})
LISTED = "listed"
COMPLETED_PATTERN = "synthetic_*_completed*"
_ROW_KEYS = {"id", "kind", "fate"}

# Run in a child interpreter. argv[1] is a JSON object: ``target`` (what to collect), ``pattern`` (the completed-fixture
# name glob) and ``wanted`` (node ids whose collection is asked about). It reports the nodes whose closure holds a
# fixture matching the glob, which of the wanted nodes were collected, and every matching fixture name it met.
_PROBE = r"""
import fnmatch, json, sys
import pytest

args = json.loads(sys.argv[1])

class Probe:
    def pytest_collection_modifyitems(self, items):
        wanted = set(args["wanted"])
        holders, collected, names = [], [], set()
        for it in items:
            held = [n for n in it.fixturenames if fnmatch.fnmatchcase(n, args["pattern"])]
            if held:
                holders.append(it.nodeid)
                names.update(held)
            if it.nodeid in wanted:
                collected.append(it.nodeid)
        out = {"holders": holders, "collected": collected, "names": sorted(names)}
        sys.stdout.write("\n@@CENSUS@@" + json.dumps(out) + "@@END@@\n")

sys.exit(pytest.main(["--collect-only", "-q", "-p", "no:cacheprovider", args["target"]], plugins=[Probe()]))
"""


def _probe(cwd: Path, target: str, wanted: list[str]) -> dict:
    request = {"target": target, "pattern": COMPLETED_PATTERN, "wanted": wanted}
    done = subprocess.run(
        [sys.executable, "-c", _PROBE, json.dumps(request)],
        cwd=cwd,
        capture_output=True,
        text=True,
        timeout=900,
    )
    assert "@@CENSUS@@" in done.stdout, (
        f"collection of {target!r} failed:\n{done.stdout[-2000:]}\n{done.stderr[-2000:]}"
    )
    return json.loads(done.stdout.split("@@CENSUS@@", 1)[1].split("@@END@@", 1)[0])


def _rows() -> list[dict]:
    return tomllib.loads(CENSUS.read_text(encoding="utf-8")).get("node", [])


def _listed_nodes() -> list[str]:
    return [line for line in SIMULATION_LIST.read_text(encoding="utf-8").split("\n") if line]


def _is_well_formed(row: dict) -> bool:
    return set(row) == _ROW_KEYS and all(isinstance(row[key], str) and row[key].strip() for key in _ROW_KEYS)


def census_problems(
    rows: list[dict], listed: list[str], holders: set[str], collected: set[str]
) -> dict[str, list[str]]:
    """Every way the census can disagree with the list and with collection, by name; an empty dict is agreement."""
    ids = [row.get("id") for row in rows]
    listed_set = set(listed)
    problems = {
        "malformed_row": sorted(str(row) for row in rows if not _is_well_formed(row)),
        "duplicate_id": sorted(str(i) for i, n in Counter(ids).items() if n > 1),
        "population_member_without_row": sorted((listed_set | holders) - set(ids)),
        "row_names_no_collected_node": sorted(str(i) for i in set(ids) - collected),
        "kind_outside_the_five": sorted(
            f"{row.get('id')}: {row.get('kind')!r}" for row in rows if row.get("kind") not in KINDS
        ),
        "listed_fate_not_on_list": sorted(
            str(row.get("id")) for row in rows if row.get("fate") == LISTED and row.get("id") not in listed_set
        ),
        "on_list_without_listed_fate": sorted(
            str(row.get("id")) for row in rows if row.get("id") in listed_set and row.get("fate") != LISTED
        ),
    }
    return {name: found for name, found in problems.items() if found}


@pytest.fixture(scope="module")
def probe() -> dict:
    wanted = sorted({str(row.get("id")) for row in _rows()} | set(_listed_nodes()))
    return _probe(ROOT, "tests", wanted)


def test_the_census_agrees_with_the_list_and_with_collection(probe):
    """AC-B1-1: no population member lacks a row, no row names an uncollected node, every kind is one of the five,
    and the ``listed`` fates are exactly the list's lines."""
    problems = census_problems(_rows(), _listed_nodes(), set(probe["holders"]), set(probe["collected"]))
    assert not problems, "\n".join(f"{name} ({len(found)}): {found[:5]}" for name, found in problems.items())


def test_the_population_is_read_from_a_non_empty_list_and_holder_set(probe):
    """A probe that saw no list and no holder would satisfy every check above with an empty population."""
    assert _listed_nodes(), "the simulation list is empty"
    assert probe["holders"], "no collected test holds a completed fixture"
    assert probe["names"], "no completed fixture name was met"


def test_every_completed_fixture_the_suite_requests_is_one_the_golden_migration_replaces(probe):
    """The population is read by the ``synthetic_*_completed*`` glob and the golden-migration check by the names
    ``COMPLETED_FIXTURE_REPLACEMENTS`` holds: a completed fixture outside that mapping is a census holder the
    migration check cannot see."""
    unmapped = sorted(set(probe["names"]) - set(golden_trees.COMPLETED_FIXTURE_REPLACEMENTS))
    assert not unmapped, f"completed fixtures with no golden replacement: {unmapped}"


def test_the_recorded_list_length_equals_the_lines_of_the_list():
    """The plugin refuses a collection whose list length differs from the record; every census chunk moves both, so
    a drift is caught here before any collection under the plugin."""
    record = json.loads(RECORD.read_text(encoding="utf-8"))
    assert record["simulation_listed"] == len(_listed_nodes())


# --- mutation arms: each named failure fires on a synthetic population ------------------------------------------------

_LISTED = ["tests/a.py::test_one", "tests/a.py::test_two[x]"]
_HOLDERS = {"tests/a.py::test_one", "tests/b.py::test_held"}
_COLLECTED = {"tests/a.py::test_one", "tests/a.py::test_two[x]", "tests/b.py::test_held", "tests/c.py::test_moved"}
_GOOD = [
    {"id": "tests/a.py::test_one", "kind": "solver", "fate": LISTED},
    {"id": "tests/a.py::test_two[x]", "kind": "piece", "fate": LISTED},
    {"id": "tests/b.py::test_held", "kind": "post-run-read", "fate": "golden_multisim_analysis"},
]


def _mutate(how: str) -> list[dict]:
    rows = [dict(r) for r in _GOOD]
    if how == "drop_listed_row":
        return rows[1:]
    if how == "drop_holder_row":
        return rows[:2]
    if how == "row_for_uncollected_node":
        return [*rows, {"id": "tests/zzz.py::test_gone", "kind": "piece", "fate": "somewhere"}]
    if how == "kind_outside_five":
        rows[0]["kind"] = "post-run"
    elif how == "duplicate_row":
        rows.append(dict(rows[0]))
    elif how == "listed_fate_off_list":
        rows.append({"id": "tests/c.py::test_moved", "kind": "launch-side", "fate": LISTED})
    elif how == "on_list_row_marked_moved":
        rows[1]["fate"] = "tests/adapter_double"
    elif how == "missing_key":
        del rows[0]["fate"]
    elif how == "blank_fate":
        rows[2]["fate"] = " "
    else:
        raise AssertionError(how)
    return rows


def test_the_synthetic_good_census_has_no_problem():
    assert census_problems(_GOOD, _LISTED, _HOLDERS, _COLLECTED) == {}


@pytest.mark.parametrize(
    ("how", "named"),
    [
        ("drop_listed_row", "population_member_without_row"),
        ("drop_holder_row", "population_member_without_row"),
        ("row_for_uncollected_node", "row_names_no_collected_node"),
        ("kind_outside_five", "kind_outside_the_five"),
        ("duplicate_row", "duplicate_id"),
        ("listed_fate_off_list", "listed_fate_not_on_list"),
        ("on_list_row_marked_moved", "on_list_without_listed_fate"),
        ("missing_key", "malformed_row"),
        ("blank_fate", "malformed_row"),
    ],
)
def test_each_census_failure_fires_on_a_synthetic_population(how, named):
    problems = census_problems(_mutate(how), _LISTED, _HOLDERS, _COLLECTED)
    assert named in problems, (how, problems)


def test_the_probe_reports_a_holder_through_closure_and_usefixtures_and_only_those(tmp_path):
    """Mutation arm for the collection read: a holder by fixture closure or by ``usefixtures`` is reported, a
    non-holder is not, an uncollected wanted id is not reported as collected, and a completed fixture name the
    golden mapping lacks is surfaced."""
    (tmp_path / "test_probe_target.py").write_text(
        "import pytest\n\n"
        "@pytest.fixture\n"
        "def synthetic_multisim_completed():\n"
        "    return 1\n\n"
        "@pytest.fixture\n"
        "def synthetic_multisim_completed_isolated(synthetic_multisim_completed):\n"
        "    return synthetic_multisim_completed\n\n"
        "@pytest.fixture\n"
        "def synthetic_novel_completed_variant():\n"
        "    return 1\n\n"
        "def test_holds_by_closure(synthetic_multisim_completed_isolated):\n"
        "    pass\n\n"
        "@pytest.mark.usefixtures('synthetic_novel_completed_variant')\n"
        "def test_holds_by_usefixtures():\n"
        "    pass\n\n"
        "def test_holds_none():\n"
        "    pass\n",
        encoding="utf-8",
    )
    wanted = ["test_probe_target.py::test_holds_none", "test_probe_target.py::test_missing"]
    found = _probe(tmp_path, ".", wanted)
    assert sorted(found["holders"]) == [
        "test_probe_target.py::test_holds_by_closure",
        "test_probe_target.py::test_holds_by_usefixtures",
    ]
    assert found["collected"] == ["test_probe_target.py::test_holds_none"]
    unmapped = set(found["names"]) - set(golden_trees.COMPLETED_FIXTURE_REPLACEMENTS)
    assert unmapped == {"synthetic_novel_completed_variant"}
    assert fnmatch.fnmatchcase("synthetic_sensitivity_completed_isolated", COMPLETED_PATTERN)


# ---- the survivor rule's record agrees with the list and the census (RC-B) -----------------------------------------

KILL_MATRIX_REPORT = ROOT / "tests" / "kill_matrix_report.json"


def _survivor_section() -> dict:
    return json.loads(KILL_MATRIX_REPORT.read_text(encoding="utf-8"))["survivor_rule"]


def test_the_survivor_record_validates_against_the_recorded_list_length_and_the_list():
    """Property: the survivor record carries exactly one verdict per list node and its length is the recorded one."""
    from tests.test_kill_matrix_report import validate_survivor_rule

    validate_survivor_rule(
        _survivor_section(), json.loads(RECORD.read_text(encoding="utf-8")), SIMULATION_LIST.read_text(encoding="utf-8")
    )


def test_the_survivor_verdicts_name_exactly_the_census_rows_that_stay_listed():
    """Property: a node has a survivor verdict iff the census row of that node has fate ``listed``.

    Kills it: a census row marked listed that the survivor run never judged, or a verdict for a node the census moved.
    """
    rows = tomllib.loads(CENSUS.read_text(encoding="utf-8"))["node"]
    listed_rows = {row["id"] for row in rows if row["fate"] == LISTED}
    assert set(_survivor_section()["verdicts"]) == listed_rows


def test_a_measured_survivor_record_leaves_no_removable_node_on_the_list():
    """Final-build check, skipped while the record is a draft: every node the rule removes has left the list.

    A removal is closed by the DR-8 step (list lines, census rows, admission count, rise ruling); until then a measured
    record with a removable node on the list is red, by design. The one exception is a node the record marks
    ``removed_from_repository: false`` with a ``kept_reason`` (another test depends on it, ruling G29 Q1): it must be
    on the list and in the census as ``listed``, and no other removable node may be.
    """
    section = _survivor_section()
    if section["status"] == "draft":
        # The run's landing gate runs this file with HHEMT_SURVIVOR_FINAL=1, so a draft cannot close the run.
        if os.environ.get("HHEMT_SURVIVOR_FINAL") == "1":
            pytest.fail("the survivor record is still a draft")
        pytest.skip("the survivor record is a draft built from partial data")
    on_list = set(SIMULATION_LIST.read_text(encoding="utf-8").split("\n"))
    kept = {n for n, d in section["removable_detail"].items() if not d["removed_from_repository"]}
    still_listed = sorted(set(section["removable"]) & on_list - kept)
    assert not still_listed, still_listed
    listed_rows = {
        row["id"] for row in tomllib.loads(CENSUS.read_text(encoding="utf-8"))["node"] if row["fate"] == LISTED
    }
    assert kept <= on_list & listed_rows, sorted(kept - (on_list & listed_rows))
