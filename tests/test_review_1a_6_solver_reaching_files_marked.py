"""Chunk 1a.6 review: nine solver-reaching test files are excluded from the laptop tier and selected as `rivanna_only`.

Each check is a collection-only pytest run in a child process (`--collect-only`), so no solver is compiled or run and
no test body executes. The node ids the child prints say which items each marker expression selects.
"""

import subprocess
import sys
from pathlib import Path

import pytest

REPOSITORY_ROOT = Path(__file__).resolve().parent.parent

NINE_FILES = (
    "tests/test_synth_08_sensitivity_reprocess.py",
    "tests/test_workflow_rerun_triggers_empirical.py",
    "tests/test_synth_sensitivity_csv_row_rerun.py",
    "tests/test_synth_07_reprocess.py",
    "tests/test_report_config_run_entry.py",
    "tests/test_version_migration_state.py",
    "tests/test_snakemake_launch_env_guard.py",
    "tests/test_planning_cruft_code.py",
    "tests/test_license_gate.py",
)

# A file the chunk does not mark: the negative control that shows the expressions discriminate.
UNMARKED_CONTROL = "tests/test_cli_01_validation.py"

LAPTOP_EXPRESSION = "not (compile_tier or rivanna_only)"


def _selected_files(marker_expression: str, files: tuple[str, ...]) -> set[str]:
    """Return the repo-relative files that own at least one item selected under `marker_expression`."""
    completed = subprocess.run(
        [sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider", "-m", marker_expression, *files],
        cwd=REPOSITORY_ROOT,
        capture_output=True,
        text=True,
        timeout=600,
    )
    # Exit 0 is "collected", 5 is "nothing selected"; anything else is a collection error.
    assert completed.returncode in (0, 5), completed.stdout + completed.stderr
    return {line.split("::", 1)[0] for line in completed.stdout.splitlines() if "::" in line}


@pytest.fixture(scope="module")
def laptop_selected() -> set[str]:
    return _selected_files(LAPTOP_EXPRESSION, (*NINE_FILES, UNMARKED_CONTROL))


@pytest.fixture(scope="module")
def rivanna_selected() -> set[str]:
    return _selected_files("rivanna_only", (*NINE_FILES, UNMARKED_CONTROL))


@pytest.mark.parametrize("relative", NINE_FILES)
def test_file_is_excluded_from_the_laptop_tier(relative, laptop_selected):
    assert relative not in laptop_selected


@pytest.mark.parametrize("relative", NINE_FILES)
def test_file_is_selected_as_rivanna_only(relative, rivanna_selected):
    assert relative in rivanna_selected


def test_unmarked_control_stays_on_the_laptop_tier(laptop_selected, rivanna_selected):
    assert UNMARKED_CONTROL in laptop_selected
    assert UNMARKED_CONTROL not in rivanna_selected
