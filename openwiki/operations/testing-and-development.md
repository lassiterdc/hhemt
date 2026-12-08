---
type: operations
title: Development checks, suite campaigns, and fixture caches
description: Local test selections, CI admission and execution, build venues, campaign verdicts, and fixture-cache handling.
tags: [testing, development, cache, slurm]
verified:
  - by: openwiki/0.9.0
    at: 2026-12-08T05:14:51.964Z
sources:
  - id: openwiki-source-c76dbd374b147a4d382c3c19
    resource: repo://.github/workflows/compile-tests.yml
  - id: openwiki-source-2882cbcad6c855772ed9aeb8
    resource: repo://.github/workflows/determinism-rerun.yml
  - id: openwiki-source-5ce6899b10b8ff0812fc4d94
    resource: repo://.github/workflows/memory-budget.yml
  - id: openwiki-source-4f2678f93d3fd3835f9f2909
    resource: repo://.github/workflows/test.yml
  - id: openwiki-source-5fd879e8b1a9ca380f062f2d
    resource: repo://conftest.py
  - id: openwiki-source-193053215eb2d471ac4f675e
    resource: repo://docs/contributing.md
  - id: openwiki-source-6431b9f0656094a245085339
    resource: repo://docs/explanation/testing-the-toolkit.md
  - id: openwiki-source-c59fe4336a371ea1052a01dd
    resource: repo://justfile
  - id: openwiki-source-05ccef8d4cf1698187f20464
    resource: repo://pyproject.toml
  - id: openwiki-source-3726d7f6ee51c134f4876b71
    resource: repo://scripts/ci/run_isolated_nodes.py
  - id: openwiki-source-e4e3b234839bf932f2ec7085
    resource: repo://src/hhemt/_compile_venue.py
  - id: openwiki-source-96397097f3d27f30d5183c33
    resource: repo://src/hhemt/cache/clear.py
  - id: openwiki-source-0b9e3143cb7e518a58b03245
    resource: repo://src/hhemt/cache/keys.py
  - id: openwiki-source-a30422db6b64dbc6256e399b
    resource: repo://src/hhemt/cache/markers.py
  - id: openwiki-source-13a1f1ac9a3fefae37c7147d
    resource: repo://src/hhemt/suite/aggregate.py
  - id: openwiki-source-166ee737d9669c432b59eb8b
    resource: repo://src/hhemt/suite/partition.py
generated: { by: "omp", at: "2026-12-08T05:14:51.964Z" }
---

# Development checks, suite campaigns, and fixture caches

## Snapshot boundary

This checkout omits the Python test corpus and the admission and isolation manifests referenced by CI. Root `conftest.py`, recipes, workflow definitions, and suite/cache code describe the intended procedures, not present coverage or a passing suite. Fixture-closure marker derivation and list-based collection depend on the missing test-side `tests/conftest.py`.

## Environments and focused checks

The package supports Python 3.11 and 3.12 (`>=3.11,<3.13`). `docs/contributing.md` recommends the full conda installation and separate docs tooling. Shared hook commands use `scripts/hook_env.sh`, which the contributor guide describes as binding imports to the invoking checkout rather than installing a `.venv` there. Consult the installation guide before recreating the scientific/SWMM environment; a docs-only environment is not a solver toolchain.

Supported recipes, for a checkout with its test sources restored:

| Recipe | Population / consequence |
| --- | --- |
| `just test path/to/test.py` | Passes a narrow pytest selection through the Python 3.12 hook environment. |
| `just test-fast` | Conda-backed Gate A: excludes slow, compile-tier, and Snakemake-subprocess tests; forbids compile. |
| `just test-no-compile-no-subprocess` | Includes non-slow and slow tests outside those two special tiers; xdist uses all cores with `loadgroup`. |
| `just test-gated` | Gate B: no built-in marker filter, requires the compile tier, writes a JSONL ledger, and inherits rather than declares the build venue. |
| `just qa` | Formatting, fixing lint/import order, type checking, two structural scripts, then Gate A's marker expression in the hook environment. This recipe mutates formatting/lint findings. |
| `just docs-check` | Runs the same `docs_gates.sh` entrypoint as documented for CI. |

The hook-backed QA environment and conda Gate A use the same marker expression, but dependency differences can affect collection before markers run. Do not equate filtered expressions with measured identical populations. Pytest uses `tests` as its discovery root, retains failed temporary directories, and emits a traceback after 300 seconds without killing the test. The gated conda recipe uses `--no-capture-output` so detached diagnostics are not trapped in conda's buffers.

## CI checks and diagnostic runs

- **Admission** runs separately from execution. `pytest-admission check --base` checks the full test population against the PR base or push parent. `pyproject.toml` points the plugin at `tests/contracts.toml` and `tests/admission_record.json` and maps the developer (`D`), toolchain (`H`), and non-required destinations to workflow jobs.
- **Cluster-only membership declaration.** The admission configuration also registers `tests/cluster_only_nodes.toml` as a hand-kept TOML list with field `node.id`, alongside the isolation and override lists. This establishes the configured location and membership field, not a new CI execution destination. The list and test-side census implementation are absent from this working tree; the actual membership, completeness checks, and census receipt behavior cannot be verified here.
- **Required developer execution** uses eight fast-tier shards plus a separate `isolated-nodes` job. Shards exclude the isolated list and keep `xdist_group` tests on one worker within a shard. The required `build (ubuntu-latest, 3.12)` fan-in runs even after upstream failure, checks the shard node IDs against an unsharded collection with the same exclusions, and requires all shards, admission, and isolated gating to succeed.
- **Process isolation** is not another shard. The gating job selects `gating` entries from `tests/isolated_nodes.toml`, declares the toolchain venue, and covers the listed Snakemake-subprocess tests that have no laptop recipe. The launcher runs one pytest process per node with xdist disabled and emits one JUnit file per node. Failed or empty collection cannot read as a pass. The separate `memory-budget.yml` job applies the fast-tier marker filter to the `nonrequired` group, also one process per item. The workflow describes this check as non-required; failures still report red.
- **Locked gating versus diagnostics.** Developer checks use `uv sync --locked --extra test --extra docs`; the separate compile gate uses a conda toolchain and a locked test install. Determinism reruns resolve the subject to one commit before repeating the workflow and comparing artifacts. Named-node diagnostics use a separate harness checkout and run in the subject environment. They can run nodes alone or deliberately install an experimental constrained package set; the workflow checks that set against the recorded environment. That arm is not a substitute for the locked required checks.

The test extra pins `pytest-admission==0.3.0`. The project fixes the uv resolution cutoff and grants a separate cutoff to this plugin rather than moving the cutoff for all dependencies.

The isolated launcher also accepts `--nodes` to bypass collection and run explicitly supplied node IDs in order. When `HHEMT_EFFECTIVE_INPUTS` is set, it loads `record_effective_inputs` explicitly on each node's pytest command line rather than via inherited plugin environment, so a child pytest launched by a test does not inherit that setting.

## Two independent compile declarations

`HHEMT_COMPILE_VENUE=toolchain` permits guarded launches in tests; an unknown or absent venue does not grant permission. `HHEMT_REQUIRE_COMPILE_TIER=1` is a separate anti-silence requirement: compile-tier skips must not count as a gated success. `just test-gated` sets only the requirement. The isolated CI job, compile-bearing CI step, and cluster suite scripts supply venue permission.

The `pytest-admission` launch guard replaces the former root collection fixture guard. The configured sink and launch lists cover test-time launches such as compilers, solver executables, MPI, and Snakemake; the toolchain token relaxes that refusal. The application-side venue predicate still refuses guarded SWMM execution in a pytest phase without permission; it does not prohibit ordinary non-pytest runs.

The root worktree guard prepends this checkout's `src` to `sys.path` and exports it at the front of `PYTHONPATH` for children. An unresolved mismatch exits 99; explicit installed-package allowance warns instead. This protects against accidentally testing another checkout's editable install.

## Campaign evidence and scope

The partitioner groups expensive session-fixture consumers so a shared build is not needlessly repeated across sessions, and rejects assignments that fail to cover the collected universe. The suite implementation persists a manifest of node IDs/chunks/source identity and consumes chunk status sidecars plus JUnit XML.

Chunk results are not interchangeable with individual assertions:

- `MISSING`: a declared chunk has no status.
- `VOID`: preconditions or execution provenance failed, such as missing expected session-fixture setup, source drift/dirty tree, inconsistent import resolution, interruption, scheduler kill, or absent JUnit. Missing fixture setup is advisory rather than voiding if every recorded holder has a non-xfail JUnit skip.
- `FAIL`: completed without a voiding cause but returned nonzero.
- `PASS`: completed without a voiding cause and returned zero.

Aggregation separately tracks failed, unevaluated, absent, structurally skipped, and incidentally skipped tests. Incidental skips are not automatically benign: their messages remain evidence for interpretation.

`scope=array` covers the scheduler-evaluable set only. `scope=union` requires complement evidence; absent complement chunks or unattempted declared complement nodes force scope back to array. Triage reruns prior failed/unevaluated tests and is bound to `scope=triage`; tier-restricted plans are bound to `scope=tier`. File-list plans are bound to `scope=selection` and write no campaign ledger entry. None of these narrower scopes supports a whole-suite green claim.

## Fixture identity and completion

The cache marker `_status/_fixture_complete.json` attests a fixture's required payload, not merely a workflow stage flag. Its state is `absent`, `stale`, `unsatisfied`, or `complete`: missing/unreadable records rebuild; changed provenance is stale; missing payload or a supplied live digest mismatch is unsatisfied; only complete is reusable. Live payload digest checking is optional at the API boundary, while existence checking still runs. `finish_build` refuses missing payload and writes the marker last with measured payload identity.

Builder provenance includes builder sources and a digest over sorted relative paths and bytes of every Python source beneath the checkout's `src/hhemt`. Uncommitted edits and renames therefore change identity; a commit without source changes does not. Solver, configuration, environment, case, and payload terms are supplied by the caller. The existing guide warns that stale/missing-cache rebuilds can be silent, so distinguish cold construction from warm reuse when interpreting observations.

## Clearing caches safely

`hhemt cache clear` separates model artifacts (T0), analysis trees at the current checkout address (T1), compiled builds (T2), and the canonical source checkout (T3). T0/T1 are in scope by default; T2 requires a permitted venue or `--include-compile-tier`; T3 requires `--include-source-clone`. T1 deletion walks children and excludes `_software`, preserving the independent T2 decision.

A compile-tier refusal is **partial apply**, not an all-or-nothing refusal: cheap tiers may be removed while compiled builds remain, and the CLI owes a nonzero gate result. Held per-build compile locks and the canonical provision lock cause busy T2/T3 roots to be skipped. T0/T1 have no liveness lock checks in this module; do not interpret the clear planner as protection for actively used analysis/model trees.

## Neighbors

- [Durable state](../architecture/durable-state.md)
- [Solver builds and containers](../integrations/solver-builds-and-containers.md)
- [HPC execution](hpc-execution.md)
- [Layout migrations](layout-migrations.md)

No test, compile, solver, or scheduler campaign was executed for this page.
