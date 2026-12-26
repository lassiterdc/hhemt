---
type: operations
title: Development checks, suite campaigns, and fixture caches
description: Local test selections, CI admission and execution, build venues, campaign verdicts, and fixture-cache handling.
tags: [testing, development, cache, slurm]
verified:
  - by: openwiki/0.9.0
    at: 2026-12-26T05:24:47.952Z
sources:
  - id: openwiki-source-c76dbd374b147a4d382c3c19
    resource: repo://.github/workflows/compile-tests.yml
  - id: openwiki-source-aaac71800db8e4e59696f0e6
    resource: repo://.github/workflows/credentialed.yml
  - id: openwiki-source-2882cbcad6c855772ed9aeb8
    resource: repo://.github/workflows/determinism-rerun.yml
  - id: openwiki-source-143f4478e1d2c47824bbe421
    resource: repo://.github/workflows/hosted-solver-measure.yml
  - id: openwiki-source-5ce6899b10b8ff0812fc4d94
    resource: repo://.github/workflows/memory-budget.yml
  - id: openwiki-source-32dd575794652a24e94320ac
    resource: repo://.github/workflows/release-gate.yml
  - id: openwiki-source-7220d091118f00cf48ebbac9
    resource: repo://.github/workflows/solver-remainder.yml
  - id: openwiki-source-4f2678f93d3fd3835f9f2909
    resource: repo://.github/workflows/test.yml
  - id: openwiki-source-ec50205dadc31ac04ae975c2
    resource: repo://.github/workflows/type-gate.yml
  - id: openwiki-source-5fd879e8b1a9ca380f062f2d
    resource: repo://conftest.py
  - id: openwiki-source-193053215eb2d471ac4f675e
    resource: repo://docs/contributing.md
  - id: openwiki-source-6431b9f0656094a245085339
    resource: repo://docs/explanation/testing-the-toolkit.md
  - id: openwiki-source-790678b0228405d401f13444
    resource: repo://environment.yaml
  - id: openwiki-source-c59fe4336a371ea1052a01dd
    resource: repo://justfile
  - id: openwiki-source-05ccef8d4cf1698187f20464
    resource: repo://pyproject.toml
  - id: openwiki-source-11f95d99cb2007407219ae98
    resource: repo://scripts/ci/kill_matrix/build_survivor_record.py
  - id: openwiki-source-3726d7f6ee51c134f4876b71
    resource: repo://scripts/ci/run_isolated_nodes.py
  - id: openwiki-source-46ea1595ba6af31adccb16ee
    resource: repo://scripts/full_suite.py
  - id: openwiki-source-aa3c3ea246171b46756de257
    resource: repo://scripts/release_gate.py
  - id: openwiki-source-e4e3b234839bf932f2ec7085
    resource: repo://src/hhemt/_compile_venue.py
  - id: openwiki-source-96397097f3d27f30d5183c33
    resource: repo://src/hhemt/cache/clear.py
  - id: openwiki-source-0b9e3143cb7e518a58b03245
    resource: repo://src/hhemt/cache/keys.py
  - id: openwiki-source-a30422db6b64dbc6256e399b
    resource: repo://src/hhemt/cache/markers.py
  - id: openwiki-source-fa85a49b136ccf9b9e0a40f2
    resource: repo://src/hhemt/suite/_runner.py
  - id: openwiki-source-13a1f1ac9a3fefae37c7147d
    resource: repo://src/hhemt/suite/aggregate.py
  - id: openwiki-source-166ee737d9669c432b59eb8b
    resource: repo://src/hhemt/suite/partition.py
  - id: openwiki-source-1eb6a61d042052ba1402c2eb
    resource: repo://uv.lock
generated: { by: "omp", at: "2026-12-26T05:24:47.952Z" }
---

# Development checks, suite campaigns, and fixture caches

## Snapshot boundary

This checkout omits the Python test corpus and the admission and isolation manifests referenced by CI. Root `conftest.py`, recipes, workflow definitions, and suite/cache code describe the intended procedures, not present coverage or a passing suite. Fixture-closure marker derivation and list-based collection depend on the missing test-side `tests/conftest.py`.

Both `tests/` and `test_data/` are tracked at `HEAD`; their files are omitted from this working snapshot, not deleted upstream.

## Environments and focused checks

The package supports Python 3.11 and 3.12 (`>=3.11,<3.13`). `docs/contributing.md` recommends the full conda installation and separate docs tooling. Shared hook commands use `scripts/hook_env.sh`, which the contributor guide describes as binding imports to the invoking checkout rather than installing a `.venv` there. Consult the installation guide before recreating the scientific/SWMM environment; a docs-only environment is not a solver toolchain.

Supported recipes, for a checkout with its test sources restored:

| Recipe | Population / consequence |
| --- | --- |
| `just test path/to/test.py` | Passes a narrow pytest selection through the Python 3.12 hook environment. |
| `just test-fast` | Conda-backed Gate A: excludes slow, compile-tier, and Snakemake-subprocess tests; it does not grant venue permission. |
| `just test-no-compile-no-subprocess` | Includes non-slow and slow tests outside those two special tiers; xdist uses all cores with `loadgroup`. |
| `just test-gated` | Gate B: no built-in marker filter, requires the compile tier, writes a JSONL ledger, and inherits rather than declares the build venue. |
| `just test-full` | Runs F via `scripts/full_suite.py`: disk-checked local selection with per-test evidence, not a release gate. |
| `just qa` | Formatting, fixing lint/import order, type checking, two structural scripts, then Gate A's marker expression in the hook environment. This recipe mutates formatting/lint findings. |
| `just docs-check` | Runs the same `docs_gates.sh` entrypoint as documented for CI. |

The hook-backed QA environment and conda Gate A use the same marker expression, but dependency differences can affect collection before markers run. Do not equate filtered expressions with measured identical populations. Pytest uses `tests` as its discovery root, retains failed temporary directories, and emits a traceback after 300 seconds without killing the test. The gated conda recipe uses `--no-capture-output` so detached diagnostics are not trapped in conda's buffers.

## CI checks and diagnostic runs

- **Admission** runs separately from execution. `pytest-admission check --base` checks the full test population against the PR base or the tested commit's parent. The manifest names `tests/contracts.toml` and `tests/admission_record.json` and registers D, H, nonrequired, solver-remainder, credentialed, and cluster destinations. The `cluster` destination is list-backed: `tests/cluster_only_nodes.toml` supplies `node.id` and is also a hand-kept list. This checkout does not establish actual membership or census results.
- **Simulation inventory** is separate from job selection. Admission reads exact node IDs from `tests/simulation_list.txt`; `tests/simulation_census.toml` is a hand-kept `node.id` table. The tracked census contract checks the union of listed nodes and holders of completed synthetic fixtures against pytest collection. Its `kind` and `fate` record classification and migration, not a venue or test result. The cluster catalogue is the list-backed job source; it is not the simulation census.
- **Hosted developer (D)** uses eight fast-tier shards plus a separate `isolated-nodes` job. Shards exclude `cluster_only` and listed isolated nodes, and keep `xdist_group` tests together within each shard. The required `build (ubuntu-latest, 3.12)` fan-in checks their node IDs against an unsharded collection with the same exclusions and requires shards, admission and the gating isolated job to succeed.
- **Process isolation** is not another shard. The gating job declares `toolchain` and selects non-cluster entries in the `gating` group. It runs one pytest process per node with xdist disabled and writes one JUnit file per node; failed or empty collection is not a pass. The same job runs a separate explicit gap selection serially in one pytest process, with failure reported but nonblocking. Dedicated Snakemake-subprocess selections belong to CI and cluster campaigns rather than the focused contributor recipes above. The separate `memory-budget.yml` check runs the fast-tier `nonrequired` isolated group one process per node. Its failures are visible but not required status checks.
- **Hosted toolchain (H)** runs six named modules serially with toolchain permission and the compile tier required, not the whole compile tier. The former single-simulation hydrology continuity node is no longer selected, and H does not select the single-simulation module. The multisim concurrency-monitoring node remains explicitly deselected; the former end-to-end multisim deselection is gone with the removed node. An exact pass record for the compile-relevant tree can replace a fresh run unless `force_full_run` is set. A cache hit is prior pass evidence, not a new compile or per-node record. The scheduled `solver-remainder` runs its own explicit serial selection.
- **Hosted solver measurement** is a separate manually dispatched diagnostic. Eight serial shards each compile independently and record the node inventory, compile and test wall times, and per-node outcomes. The report checks that the shards cover the literal selection exactly once with complete commit-bound records. It compares setup-plus-body seconds only where both the hosted and supplied Rivanna records have passing timings. Neither this comparison nor the remainder's provisional outcome file is itself release evidence.
- **Locked gating versus diagnostics.** Developer checks use `uv sync --locked --extra test --extra docs`; the separate compile gate uses a conda toolchain and a locked test install. Determinism reruns resolve the subject to one commit before repeating the workflow and comparing artifacts. Named-node diagnostics use a separate harness checkout and run in the subject environment. They can run nodes alone or deliberately install an experimental constrained package set; the workflow checks that set against the recorded environment. That arm is not a substitute for the locked required checks.
- **Certified-stack type gate** is separate from `just qa` and the pytest tiers. It caches the Conda environment by `environment.yaml`, installs the pinned SWMM packages without dependencies on every run, and points `HHEMT_TY_ENV` at that activated prefix. It checks the generated type overrides, verifies that they are in force, then runs `ty check --error-on-warning`. Reusing the environment does not reuse a type-check verdict.

Both solver diagnostics check `tests/cluster_only_nodes.toml` against the digest in `scripts/full_suite.py` before setting up the toolchain. That check binds the cluster catalogue; it does not select the hosted tests. Each diagnostic owns its own literal pytest node list. Both retain the bundle runnable-set and SWMM-only path checks, but no longer select the all-model or TRITON-only integration groups from the same module, or the single-simulation hydrology continuity node. The measurement includes the SWMM and TRITON-only compile nodes; the remainder does not. Use the workflow command, not the catalogue or a previous ledger, to identify either current selection.

Both diagnostics produce provisional rows against a digest-checked historical `unproven` population: `selected` comes from the workflow arguments; `outcome` comes from the run records and defaults to `not evaluated` when absent. The local F runner instead reads its own digest-bound catalogue and membership evidence from the checkout. Use the declared scope and its evidence together; a provisional row does not change catalogue membership.

The test extra and lock pin `pytest-admission==0.7.0`. Its package-specific uv cutoff is `2026-12-12T02:25:42Z`; the global cutoff for other packages remains `2026-11-16T17:00:00Z`.

The conda runtime also installs `pytest-admission==0.7.0` from the `pip:` subsection of `environment.yaml`. This makes the launch guard available in the conda environment; installing it neither declares a toolchain venue nor makes the compile tier required.

The isolated launcher also accepts `--nodes` to bypass collection and run explicitly supplied node IDs in order. When `HHEMT_EFFECTIVE_INPUTS` is set, it loads `record_effective_inputs` explicitly on each node's pytest command line rather than via inherited plugin environment, so a child pytest launched by a test does not inherit that setting.

## Two independent compile declarations

`HHEMT_COMPILE_VENUE=toolchain` permits guarded launches in tests; an unknown or absent venue does not grant permission. `HHEMT_REQUIRE_COMPILE_TIER=1` is a separate anti-silence requirement: only the exact value `1` makes a compile-tier skip a hard failure. `just test-gated` sets only the requirement. The isolated CI job, compile-bearing CI step, and cluster suite scripts supply venue permission.

The `pytest-admission` launch guard replaces the former root collection fixture guard. Its configured sinks include compilation, image-stage execution, and workflow launches; its executable and module lists cover build tools, solver binaries, MPI, scheduler and container launchers, and Snakemake. The toolchain token relaxes those launch refusals. Independently, the application refuses guarded compilation and SWMM execution during a pytest test phase without permission; ordinary non-pytest runs are outside that predicate.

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

`--select-files` reads and hashes an explicit newline-separated list of tracked `test_*.py` paths, not a list of node IDs. The runner validates it before warming or collecting, rejects combining it with a restricted tier, and requires the configured tail files unless the tail is disabled.

### Survivor evidence is bounded to its measured population

The survivor-record builder records the measured tree, per-group kill sets and pair validity, and reasons for not measuring some simulation-list nodes. The Rivanna measurement covered test-body reach into `src/hhemt`, capped at ten mutants per file with type checking omitted. Mutants were run only against nodes in their own group, so a removal comparison is valid only within that group. Incomplete pairs do not count as kills; unmeasured nodes, nodes with no recorded kill, and parametrized cases are not removal candidates. The record separates nodes judged removable from nodes actually deleted: some stay because other tests depend on them. None of this establishes whole-suite coverage or redundancy outside the measured matrix.

The [survivor landing](https://github.com/lassiterdc/hhemt/commit/5977bb3a97e80521f46f1e2dea5ec0d035be43d3) records the test-fixture-only `HHEMT_CHECKOUT_SLUG` override: a measuring job can pin one cache tier so its temporary checkout copies share a compiled solver folder. An unset or blank value uses the derived checkout address. This is not a general solver setting; the fixture implementation is omitted from this snapshot.

## Local coverage record and release evidence

F checks free disk against the shared and per-checkout footprint before starting one pytest child. It excludes the bound cluster catalogue and credentialed set. With enough disk, only the child gets toolchain permission. Below the disk threshold, F removes any inherited permission, deselects compile-tier items, and records H or solver-remainder selection as coverage by a job, not a pass. It refuses missing hosted selection coverage or drift between planned and actual selection.

F records the plan separately from the session's post-deselection selection. It uses the call result, a failed or skipped setup, or a failed teardown as the observed outcome. A planned node with no report remains `not evaluated`; a missing child selection is unknown, not an empty evaluated run.

The credentialed workflow uses a Zenodo sandbox and HydroShare test credentials, checks expiry and access before testing, and emits a commit-bound `result.json`. Its outcome is separate from hosted solver or cluster evidence.

The release workflow runs no tests. It checks the candidate commit's D and H check runs, the credentialed result, the cluster run's `summary.selection.json`, and the separately produced `scope=union` summary. The cluster summary must have `scope=selection`: its declared file list must cover files named by the cluster catalogue and may add only suite-tail files. That file-level check does not turn it into union evidence. Both summaries must name the candidate, report `GREEN` with nonzero coverage, and have no failed, unevaluated or absent tests. Failed, skipped, missing or wrong-commit evidence refuses release; unreadable evidence has a distinct failure exit.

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
