# Justfile for TRITON-SWMM_toolkit

# Show available commands
list:
    @just --list

# Run all the formatting, linting, and testing commands. The final `just check` runs the
# static, admission, fast and isolated steps (scripts/check.py).
qa:
    scripts/hook_env.sh --python 3.12 ruff format .
    scripts/hook_env.sh --python 3.12 ruff check . --fix
    scripts/hook_env.sh --python 3.12 ruff check --select I --fix .
    scripts/hook_env.sh --python 3.12 python scripts/check_du_sentinel_sites.py
    scripts/hook_env.sh --python 3.12 python scripts/check_vocabulary_freeze.py
    just check

# The one local command: static, admission, eight fast slices and the isolated nodes
# (scripts/check.py). `--only STEP` runs one step, `--workers N` changes the default 4,
# and `--print-cluster-files` lists the files holding tests the local selections leave out.
check *ARGS:
    scripts/hook_env.sh --python 3.12 python scripts/check.py {{ARGS}}

# Run all the tests for all the supported Python versions
testall:
    scripts/hook_env.sh --python 3.11 pytest
    scripts/hook_env.sh --python 3.12 pytest

# Run all the tests, but allow for arguments to be passed.
# NOTE: the compile-dependent tests (test_synth_04/05, test_workflow_rerun_triggers_empirical)
# build TRITON-SWMM CPU, which needs cmake + mpic++ + mpi.h from the `hhemt` conda env.
# Under this shared-environment command they SKIP cleanly (tests/utils_for_testing.py::
# compile_toolchain_unavailable). To actually run them green, invoke under the conda env
# (drop the 3.12 pin; the hhemt env is python 3.11 and uv --active uses it):
#   conda run -n hhemt uv run --active --extra test pytest {{ARGS}}
test *ARGS:
    @echo "Running with arg: {{ARGS}}"
    scripts/hook_env.sh --python 3.12 pytest {{ARGS}}

# Authoritative gating run: the conda env supplies cmake+mpic++ AND
# HHEMT_REQUIRE_COMPILE_TIER=1 turns any compile-tier skip into a HARD FAILURE,
# so the coupled compile->run->process->report tier is GATED, not silently skipped.
# This is the invocation a toolchain-bearing CI job (or a pre-merge check) should run.
# GATE B. This is the invocation the D70 green-suite claim is made against, UNDESELECTED,
# run detached by an external wrapper (never from this file). It is the only invocation
# with no silent-skip arm, because HHEMT_REQUIRE_COMPILE_TIER=1 converts a compile-tier
# skip into a hard failure. --no-capture-output is load-bearing under detachment: without
# it `conda run` buffers the child's stdout AND stderr, so a killed run leaves an empty
# log and pyproject's faulthandler dumps are discarded (measured: 0 bytes on disk 3s into
# a 6s job). The JSONL ledger survives regardless -- the plugin writes its own fd.
# This recipe does NOT set HHEMT_COMPILE_VENUE: a local workstation session that runs it is not declared a permitted
# build venue. Export HHEMT_COMPILE_VENUE=toolchain yourself only on a machine that may build the solver.
test-gated *ARGS:
    @echo "Running GATED (compile tier required) with arg: {{ARGS}}"
    HHEMT_REQUIRE_COMPILE_TIER=1 PYTHONPATH="${PWD}/src/hhemt/suite" HHEMT_SUITE_LOGREPORT_OUT="${PWD}/suite_ledger_gated.jsonl" env -u VIRTUAL_ENV conda run --no-capture-output -n hhemt uv run --active --extra test --extra docs pytest -p _runner {{ARGS}}

# Run all the tests, but on failure, drop into the debugger
pdb *ARGS:
    @echo "Running with arg: {{ARGS}}"
    scripts/hook_env.sh --python 3.12 pytest --pdb --maxfail=10 --pdbcls=IPython.terminal.debugger:TerminalPdb {{ARGS}}

# Run coverage, and build to HTML
coverage:
    scripts/hook_env.sh --python 3.12 coverage run -m pytest .
    scripts/hook_env.sh --python 3.12 coverage report -m
    scripts/hook_env.sh --python 3.12 coverage html

# The documentation gates: the SAME script CI runs, in the shared environment that
# scripts/hook_env.sh keeps outside every tree, with this checkout's `src` first on the
# import path. Never `uv run --active` here: under a foreign VIRTUAL_ENV it re-points
# another tree's editable install at this one (measured).
docs-check:
    RUN="scripts/hook_env.sh --python 3.12" bash scripts/docs_gates.sh

# Build the project, useful for checking that packaging is correct
build:
    rm -rf build
    rm -rf dist
    uv build

VERSION := `grep -m1 '^version' pyproject.toml | sed -E 's/version = "(.*)"/\1/'`

# Print the current version of the project
version:
    @echo "Current version is {{VERSION}}"

# The ruleset file and the live GitHub ruleset must agree, and every required check must have a
# producing workflow job (scripts/check_ruleset_sync.py). The live half calls `gh api`, so this
# needs `gh auth login` or GH_TOKEN set; an unreachable GitHub is exit 2, never a pass.
ruleset-check:
    python scripts/check_ruleset_sync.py --static --live

# Stamp today's date into the two copies of the release date (CITATION.cff `date-released` and
# the HISTORY.md `## vX.Y.Z (date)` heading for the current version) in ONE commit, so they
# cannot disagree (scripts/check_release_metadata.py reads both at `just tag`). Run it on the day
# of the release, on a tree whose other changes are committed; it refuses a dirty CITATION.cff or
# HISTORY.md so the commit holds the stamp and nothing else. It creates no tag and pushes nothing.
stamp-release:
    #!/usr/bin/env bash
    set -euo pipefail
    git diff --quiet HEAD -- CITATION.cff HISTORY.md || { echo "CITATION.cff or HISTORY.md has uncommitted changes; commit or stash them so the stamp commit holds the stamp alone." >&2; exit 1; }
    python scripts/check_release_metadata.py --stamp
    if git diff --quiet HEAD -- CITATION.cff HISTORY.md; then
        echo "Release date already stamped; nothing to commit."
    else
        git add CITATION.cff HISTORY.md
        git commit -m "chore(release): stamp v{{VERSION}} release date" -- CITATION.cff HISTORY.md
    fi
    python scripts/check_release_metadata.py

# Tag the current version in git and put to github
tag:
    git diff --quiet HEAD -- CITATION.cff pyproject.toml HISTORY.md
    python scripts/check_release_metadata.py
    just ruleset-check
    git diff --quiet HEAD HEAD^2 && python scripts/release_gate.py --candidate HEAD^2
    echo "Tagging version v{{VERSION}}"
    git tag -a v{{VERSION}} -m "Creating version v{{VERSION}}"
    git push origin v{{VERSION}}

# remove all build, test, coverage and Python artifacts
clean: 
	clean-build
	clean-pyc
	clean-test

# remove build artifacts
clean-build:
	rm -fr build/
	rm -fr dist/
	rm -fr .eggs/
	find . -name '*.egg-info' -exec rm -fr {} +
	find . -name '*.egg' -exec rm -f {} +

# remove Python file artifacts
clean-pyc:
	find . -name '*.pyc' -exec rm -f {} +
	find . -name '*.pyo' -exec rm -f {} +
	find . -name '*~' -exec rm -f {} +
	find . -name '__pycache__' -exec rm -fr {} +

# remove test and coverage artifacts
clean-test:
	rm -f .coverage
	rm -fr htmlcov/
	rm -fr .pytest_cache