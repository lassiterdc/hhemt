"""Review of the solver-reaching test files: they are excluded from the local workstation tier and selected as
`rivanna_only`.

Three of the nine files first checked here (the two reprocess modules and the launch-environment guard) no longer hold a
test that needs a solver, so they left the set (DR-4). The launch-environment guard is checked below to be wholly off the
`rivanna_only` set. The two reprocess modules are split: their rows that start a Snakemake process are `rivanna_only`,
and their other rows are on the local workstation tier.

Each check is a collection-only pytest run in a child process (`--collect-only`), so no solver is compiled or run and
no test body executes. The node ids the child prints say which items each marker expression selects.
"""

import subprocess
import sys
from pathlib import Path

import pytest

REPOSITORY_ROOT = Path(__file__).resolve().parent.parent

NINE_FILES = (
    "tests/test_workflow_rerun_triggers_empirical.py",
    "tests/test_synth_sensitivity_csv_row_rerun.py",
    "tests/test_report_config_run_entry.py",
    "tests/test_version_migration_state.py",
    "tests/test_planning_cruft_code.py",
    "tests/test_license_gate.py",
)

# The files that left the set when their last solver-needing test moved off the solver.
MOVED_OFF_RIVANNA = ("tests/test_snakemake_launch_env_guard.py",)

# Files with rows on both tiers: their rows that start Snakemake are `rivanna_only`, their other rows are not.
SPLIT_FILES = (
    "tests/test_synth_08_sensitivity_reprocess.py",
    "tests/test_synth_07_reprocess.py",
)

# A file the chunk does not mark: the negative control that shows the expressions discriminate.
UNMARKED_CONTROL = "tests/test_cli_01_validation.py"

LOCAL_WORKSTATION_EXPRESSION = "not (compile_tier or rivanna_only)"


def _selected_files(marker_expression: str, files: tuple[str, ...]) -> set[str]:
    """Return the repo-relative files that own at least one item selected under `marker_expression`."""
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "--collect-only",
            "-q",
            "-p",
            "no:cacheprovider",
            "-m",
            marker_expression,
            *files,
        ],
        cwd=REPOSITORY_ROOT,
        capture_output=True,
        text=True,
        timeout=600,
    )
    # Exit 0 is "collected", 5 is "nothing selected"; anything else is a collection error.
    assert completed.returncode in (0, 5), completed.stdout + completed.stderr
    return {line.split("::", 1)[0] for line in completed.stdout.splitlines() if "::" in line}


@pytest.fixture(scope="module")
def local_workstation_selected() -> set[str]:
    files = (*NINE_FILES, *MOVED_OFF_RIVANNA, *SPLIT_FILES, UNMARKED_CONTROL)
    return _selected_files(LOCAL_WORKSTATION_EXPRESSION, files)


@pytest.fixture(scope="module")
def rivanna_selected() -> set[str]:
    return _selected_files("rivanna_only", (*NINE_FILES, *MOVED_OFF_RIVANNA, *SPLIT_FILES, UNMARKED_CONTROL))


@pytest.mark.parametrize("relative", NINE_FILES)
def test_file_is_excluded_from_the_local_workstation_tier(relative, local_workstation_selected):
    assert relative not in local_workstation_selected


@pytest.mark.parametrize("relative", NINE_FILES)
def test_file_is_selected_as_rivanna_only(relative, rivanna_selected):
    assert relative in rivanna_selected


@pytest.mark.parametrize("relative", MOVED_OFF_RIVANNA)
def test_moved_file_is_on_the_local_workstation_tier_and_not_rivanna_only(
    relative, local_workstation_selected, rivanna_selected
):
    assert relative in local_workstation_selected
    assert relative not in rivanna_selected


@pytest.mark.parametrize("relative", SPLIT_FILES)
def test_split_file_has_rows_on_both_tiers(relative, local_workstation_selected, rivanna_selected):
    assert relative in local_workstation_selected
    assert relative in rivanna_selected


def test_unmarked_control_stays_on_the_local_workstation_tier(local_workstation_selected, rivanna_selected):
    assert UNMARKED_CONTROL in local_workstation_selected
    assert UNMARKED_CONTROL not in rivanna_selected
