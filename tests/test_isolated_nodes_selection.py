"""The isolated-node list, its two selections, and the workflows that must not restate it.

Problem this file pins. `tests/isolated_nodes.toml` is the ONE place a listed node id is written. The CI shard step
and the fan-in's unsharded collection exclude the list through `--isolated-nodes exclude`; test.yml's
`isolated-nodes` job and memory-budget.yml run the `gating` and `nonrequired` groups through
`scripts/ci/run_isolated_nodes.py`. Two failures are silent: a workflow that spelled a listed id keeps running a test
the list moved (or stops running one it did not), and a selection that excludes less than the list says lets a
measured test back into a shared xdist worker, where its peak depends on whichever test ran before it. Both are
cheap to write and invisible in a green run, so both are measured here against the list itself, never against a
second copy of it.

The selections are executed exactly as AC-2.1 spells them. `tests/conftest.py` registers the options and owns the
matching rule (`_isolated_entry_matches`), so this file compares the collection with the list using the production
matcher rather than a reimplementation.
"""

from __future__ import annotations

import ast
import re
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest
import yaml

from tests.conftest import _isolated_entry_matches  # the production matching rule

pytestmark = pytest.mark.contract("ci-node-isolation")


_REPO = Path(__file__).resolve().parents[1]
_LIST = _REPO / "tests" / "isolated_nodes.toml"
_TEST_WORKFLOW = _REPO / ".github" / "workflows" / "test.yml"
_MEMORY_WORKFLOW = _REPO / ".github" / "workflows" / "memory-budget.yml"

# The shape `pytest --collect-only -q` prints one selected node per line; warnings and the footer do not match.
_NODE_ID = re.compile(r"^\S+\.py::")


def _entries() -> list[dict[str, str]]:
    return tomllib.loads(_LIST.read_text(encoding="utf-8")).get("node", [])


def _collect(*arguments: str) -> list[str]:
    """The node ids `pytest --collect-only -q <arguments>` prints, from the repository root."""
    completed = subprocess.run(
        [sys.executable, "-m", "pytest", "--collect-only", "-q", *arguments],
        cwd=_REPO,
        capture_output=True,
        text=True,
        timeout=900,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    return [line for line in completed.stdout.splitlines() if _NODE_ID.match(line)]


def _matched_entries(node_ids: list[str], entries: list[dict[str, str]]) -> set[str]:
    """The entry ids that match at least one collected node id."""
    return {
        entry["id"] for entry in entries if any(_isolated_entry_matches(entry["id"], node_id) for node_id in node_ids)
    }


def _without_comment_lines(text: str) -> str:
    """The shell and YAML text without whole-line comments, so a comment naming an option is not read as using it."""
    return "\n".join(line for line in text.splitlines() if not line.lstrip().startswith("#"))


def _launcher_invocations(text: str, job: str) -> list[str]:
    """The named job's launcher commands, not a diagnostic job's separate harness invocation."""
    steps = yaml.safe_load(text)["jobs"][job]["steps"]
    commands = "\n".join(step.get("run", "") for step in steps)
    joined = re.sub(r"\\[ \t]*\n[ \t]*", " ", commands)
    return [" ".join(line.split()) for line in joined.splitlines() if "run_isolated_nodes.py" in line]


def test_exclude_lists_none_of_the_lists_items():
    """Property: `--isolated-nodes exclude` deselects every item the list's entries match, and nothing else.

    Class: NEW CAPABILITY. Plausible wrong implementations: matching only the exact node id (a function-level entry
    then misses each parametrised item); matching the entry as a PATH PREFIX
    (`tests/test_review_1j3_memory_budget_review` would also match a neighbouring file's name); ignoring the list
    file.
    Input class: every item `pytest --collect-only -q` prints over `tests` under the exclusion.
    Why required: the shard step and the fan-in's collection both rely on this being the list's population, node for
    node, so a measured test cannot return to a shared xdist worker.
    What kills it: dropping `[` from the match, or deselecting by file name prefix.
    Second correct implementation: any matcher that agrees with `_isolated_entry_matches`; the assertion reads ids.
    """
    entries = _entries()
    listed = _collect("--isolated-nodes", "exclude", "tests")

    leaked = [node_id for node_id in listed if any(_isolated_entry_matches(entry["id"], node_id) for entry in entries)]
    assert not leaked, f"{len(leaked)} listed item(s) survived `--isolated-nodes exclude`: {leaked[:10]}"


def test_only_gating_lists_exactly_the_gating_entries_items():
    """Property: `--isolated-nodes only --isolated-group gating` is exactly the gating entries' items.

    Class: NEW CAPABILITY. Plausible wrong implementations: `only` keeping the whole selection (the group ignored);
    `only` keeping the `nonrequired` group (a swapped literal); the group compared against the entry's `reason`
    instead of its `group`.
    Input class: every item `pytest --collect-only -q` prints over `tests` under the group selection.
    Why required: the `isolated-nodes` job is what runs the gating half, and memory-budget.yml the nonrequired half;
    a swapped group would leave the gating measurements in the shard and the nonrequired ones in a required job.
    What kills it: reading `reason` where the group is meant, or dropping the group comparison.
    Second correct implementation: any matching rule shared with production; the assertion compares matched ids.
    """
    entries = _entries()
    gating = {entry["id"] for entry in entries if entry["group"] == "gating"}
    listed = _collect("--isolated-nodes", "only", "--isolated-group", "gating", "tests")

    matched = _matched_entries(listed, entries)
    assert matched == gating, (
        f"the gating selection matched {sorted(matched)} but the gating entries are {sorted(gating)}"
    )
    # The exact-items half: each gating entry selects at least one printed id, and no printed id comes from another
    # entry (a file-level entry would otherwise pull a neighbour's items in with the group).
    for entry in entries:
        if entry["group"] != "gating":
            continue
        assert any(_isolated_entry_matches(entry["id"], node_id) for node_id in listed), entry["id"]
    assert all(any(_isolated_entry_matches(entry_id, node_id) for entry_id in gating) for node_id in listed)


def test_every_listed_id_names_a_test_that_exists():
    """Property: each entry's file exists and, when the id names a function, that function is defined there.

    Class: REGRESSION (a typo'd entry is silently inert: the exclude selects nothing and the run is green).
    Input class: every entry of tests/isolated_nodes.toml.
    Why required: a listed test that does not exist cannot be isolated, and its absence must be visible.
    What kills it: renaming or moving a listed test without moving its entry.
    Second correct implementation: a dynamic check against collection (`admission-plugin`'s list check, chunk 3a.1,
    is the same property over every configured list); this file reads the source because AC-2.1's gate collects a
    single selection and this property must hold for the nonrequired entries too.
    """
    for entry in _entries():
        path_text, _, function = entry["id"].partition("::")
        path = _REPO / path_text
        assert path.is_file(), f"{entry['id']}: {path_text} does not exist"
        if function:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            names = {node.name for node in ast.walk(tree) if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef)}
            assert function in names, f"{entry['id']}: no function named {function!r} in {path_text}"


def test_the_workflows_name_no_listed_node_id():
    """Property: neither test.yml nor memory-budget.yml spells a listed node id.

    Class: NEW CAPABILITY. Plausible wrong implementation: keeping the old hand-written `--deselect` names (or the
    old node list in memory-budget.yml) beside the new selection, so the workflow still owns a second copy of the
    list and the two drift.
    Input class: every entry of the list, as a full node id and as its `file::function` form.
    Why required: DR-7 makes the list authoritative; a workflow's copy is the failure the list exists to remove, and
    AC-2.1 asserts the absence.
    What kills it: pasting an entry id into a workflow comment or command.
    Second correct implementation: none; the id must live in the list only.
    """
    entries = _entries()
    for path in (_TEST_WORKFLOW, _MEMORY_WORKFLOW):
        text = path.read_text(encoding="utf-8")
        for entry in entries:
            node_id = entry["id"]
            without_tests_prefix = node_id.partition("/")[2]
            for spelling in (node_id, without_tests_prefix):
                assert spelling not in text, f"{path.name} names the listed node id {spelling!r}"


def test_the_workflows_select_by_the_list_and_run_each_item_through_the_launcher():
    """Property: test.yml excludes the list and runs `gating` through the launcher; memory-budget.yml runs
    `nonrequired` the same way; neither keeps a `--deselect` line.

    Class: NEW CAPABILITY. Plausible wrong implementations: the launcher added but the old `--deselect` lines left in
    place (the measured tests run twice); the `nonrequired` group left as the old hand-written node list; the
    launcher invoked without `--`, so its pytest arguments are read as its own.
    Input class: the command lines of both workflows (whole-line comments are not read).
    Why required: AC-2.1's "`--isolated-nodes exclude` replaces the four `--deselect` lines" and DR-7's "every job
    that selects a listed node runs it through the script".
    What kills it: restoring a `--deselect`, or passing a node id instead of the group.
    Second correct implementation: any argument order, any YAML spacing; the test reads substrings of the commands.
    """
    test_commands = _without_comment_lines(_TEST_WORKFLOW.read_text(encoding="utf-8"))
    memory_commands = _without_comment_lines(_MEMORY_WORKFLOW.read_text(encoding="utf-8"))

    assert "--deselect" not in test_commands, "test.yml still carries a --deselect line"
    assert test_commands.count("--isolated-nodes exclude") == 2, (
        "test.yml must pass `--isolated-nodes exclude` in the shard step and in the fan-in's unsharded collection"
    )
    launcher = "uv run --no-sync python scripts/ci/run_isolated_nodes.py -- "
    gating = _launcher_invocations(test_commands, "isolated-nodes")
    assert len(gating) == 1, gating
    assert gating[0].startswith(launcher), gating[0]
    assert gating[0].endswith("--isolated-nodes only --isolated-group gating"), gating[0]
    nonrequired = _launcher_invocations(memory_commands, "memory-budget")
    assert len(nonrequired) == 1, nonrequired
    assert nonrequired[0].startswith(launcher), nonrequired[0]
    assert nonrequired[0].endswith("--isolated-nodes only --isolated-group nonrequired"), nonrequired[0]


def test_launcher_listing_keeps_the_gating_job_separate_from_diagnostic_harness_commands():
    workflow = """
jobs:
  isolated-nodes:
    steps:
      - run: python scripts/ci/run_isolated_nodes.py -- tests --isolated-nodes only --isolated-group gating
  diagnostic:
    steps:
      - run: python other/scripts/ci/run_isolated_nodes.py --nodes test_subject.py::test_one
"""
    gating = _launcher_invocations(workflow, "isolated-nodes")
    assert len(gating) == 1
    assert gating[0].endswith("--isolated-group gating")
    assert _launcher_invocations(workflow, "diagnostic") != gating
