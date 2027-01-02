---
type: operations
title: Development checks, suite campaigns, and fixture caches
description: Local development checks, Rivanna suite scopes, commit-bound release evidence, and fixture-cache handling.
tags: [testing, development, cache, slurm]
verified:
  - by: openwiki/0.9.0
    at: 2027-01-02T05:35:57.396Z
sources:
  - id: openwiki-source-ed1ebbfedbbce786426dd817
    resource: repo://.github/rulesets/main.json
  - id: openwiki-source-32dd575794652a24e94320ac
    resource: repo://.github/workflows/release-gate.yml
  - id: openwiki-source-945455bed9ee01f874157e7b
    resource: repo://.github/workflows/release-pr-tree-identity.yml
  - id: openwiki-source-ec50205dadc31ac04ae975c2
    resource: repo://.github/workflows/type-gate.yml
  - id: openwiki-source-5fd879e8b1a9ca380f062f2d
    resource: repo://conftest.py
  - id: openwiki-source-193053215eb2d471ac4f675e
    resource: repo://docs/contributing.md
  - id: openwiki-source-134c00fd9a6e3f6dda00aff2
    resource: repo://docs/explanation/branching-and-release-model.md
  - id: openwiki-source-6431b9f0656094a245085339
    resource: repo://docs/explanation/testing-the-toolkit.md
  - id: openwiki-source-790678b0228405d401f13444
    resource: repo://environment.yaml
  - id: openwiki-source-c59fe4336a371ea1052a01dd
    resource: repo://justfile
  - id: openwiki-source-05ccef8d4cf1698187f20464
    resource: repo://pyproject.toml
  - id: openwiki-source-998f86849be36c8415518127
    resource: repo://scripts/check.py
  - id: openwiki-source-aeb90141b40bf188750ad0eb
    resource: repo://scripts/ci/credential_preflight.py
  - id: openwiki-source-11f95d99cb2007407219ae98
    resource: repo://scripts/ci/kill_matrix/build_survivor_record.py
  - id: openwiki-source-3726d7f6ee51c134f4876b71
    resource: repo://scripts/ci/run_isolated_nodes.py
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
generated: { by: "omp", at: "2027-01-02T05:35:57.396Z" }
---

# Development checks, suite campaigns, and fixture caches

## Snapshot boundary

This working snapshot omits the Python test corpus, job and admission manifests, and fixture data. Their tracked definitions can be consulted at `HEAD`; omission from the snapshot does not mean deletion upstream. The procedures below describe the contracts, not a passing campaign. Fixture-closure marker derivation and list-based collection depend on the missing test-side `tests/conftest.py`.

## Environments and focused checks

The package supports Python 3.11 and 3.12 (`>=3.11,<3.13`). `docs/contributing.md` recommends the full conda installation and separate docs tooling. Shared hook commands use `scripts/hook_env.sh`, which the contributor guide describes as binding imports to the invoking checkout rather than installing a `.venv` there. Consult the installation guide before recreating the scientific/SWMM environment; a docs-only environment is not a solver toolchain.

`just check` is the local gate. It runs `scripts/check.py` through the Python 3.12 hook environment and reports all four steps in order, even if one fails:

| Step | What it checks |
| --- | --- |
| `static` | Ruff; generated type overrides, enforcement, and `ty check --error-on-warning` against the local `hhemt` conda prefix; static ruleset sync; environment-lock consistency. Missing the conda environment fails this step. |
| `admission` | `pytest-admission check --base` uses the merge base with `origin/develop`, or `HEAD^` if `HEAD` is already reachable from `origin/develop`. The plugin binds `tests/contracts.toml` and `tests/admission_record.json`. |
| `fast` | Eight sequential, fresh pytest slices use xdist `loadgroup` with four workers by default. An unsliced reference collection must be nonempty; missing shard records, failed slices, and missing, extra, or duplicate IDs fail the step. |
| `isolated` | Runs the `local` isolation group, one pytest process per node with xdist disabled and a JUnit file per node. Failed or empty collection is not a pass. |

`tests/jobs.yml` defines the `local` commands and the `cluster` command (`pytest tests`); both the checker and pytest-admission consume it. The local marker filter excludes `slow`, `compile_tier`, `requires_snakemake_subprocess`, `cluster_only`, `rivanna_only`, `publish_e2e`, and `globus_e2e`. The fast command excludes isolated nodes; the isolated command selects the `local` group. The checker removes inherited venue, pytest option and plugin overrides, effective-input recording, and the publish opt-in from child environments.

Use `just check --only STEP` for one step or `--workers N` to change fast-slice parallelism. A full check refuses a dirty tree at entry, clears the prior record for the starting commit on a clean start, and atomically writes `~/.local/state/hhemt/check/{commit}.json` only when all four steps pass and `HEAD`, its tree, and cleanliness match the start. The record includes the worker count and each step's status and test count. `--only` does not write a release record.

`just qa` formats and fixes lint and import order, runs the two structural checks, then calls `just check`. `just test PATH` passes a focused selection directly to pytest through the hook environment; `just docs-check` runs `docs_gates.sh`. Pytest discovers under `tests`, retains failed temporary directories, and dumps a traceback after 300 seconds without killing the test. The gated conda recipe uses `--no-capture-output` so detached diagnostics are not trapped in conda's buffers.

The **hosted certified-stack type gate** is neither a hosted pytest run nor the local `static` step. It caches the Conda environment by `environment.yaml`, installs the pinned SWMM packages without dependencies on every run, and points `HHEMT_TY_ENV` at the activated prefix. It checks the generated type overrides, verifies that they are in force, then runs `ty check --error-on-warning`. Reusing the environment does not reuse a type-check verdict. The local static step runs those type checks against an existing prefix alongside the other static checks above.

The former hosted fast and compile pytest workflows (`test.yml` and `compile-tests.yml`) are retired. Use the local checker for the local selection and Rivanna for the compiling or venue-restricted selection. The hosted type gate runs on `develop` pushes and PRs into `develop`, or on manual dispatch; it is not itself a required context in the checked-in `main` ruleset.

**Simulation inventory is not job selection.** Admission reads `tests/simulation_list.txt` as a line list and checks `tests/simulation_census.toml` and `tests/cluster_only_nodes.toml` as separate hand-kept `node.id` lists. The tracked census contract compares the union of listed nodes and holders of completed synthetic fixtures against collection; its `kind` and `fate` classify tests rather than record results. Collection derives `cluster_only` from the cluster list; the `cluster` job itself is defined by the pytest command in `tests/jobs.yml`.

The test extra and lock pin `pytest-admission==0.7.0`. Its package-specific uv cutoff is `2026-12-12T02:25:42Z`; the global cutoff for other packages remains `2026-11-16T17:00:00Z`.

The conda runtime also installs `pytest-admission==0.7.0` from the `pip:` subsection of `environment.yaml`. This makes the launch guard available in the conda environment; installing it neither declares a toolchain venue nor makes the compile tier required.

The isolated launcher also accepts `--nodes` to bypass collection and run explicitly supplied node IDs in the caller's order.

## Two independent compile declarations

`HHEMT_COMPILE_VENUE=toolchain` permits guarded launches in tests; an unknown or absent venue does not grant permission. `HHEMT_REQUIRE_COMPILE_TIER=1` is a separate anti-silence requirement: only the exact value `1` makes a compile-tier skip a hard failure. `just test-gated` has no built-in marker filter, writes a JSONL ledger, and sets only the requirement. The cluster harness scripts declare the venue themselves.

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

Triage intersects the previous failed and unevaluated IDs with current collection and runs the surviving IDs **in collection order**, not sorted name order. That keeps selected producer-before-consumer chains in order. Vanished IDs are reported and dropped; a nonempty request with no surviving IDs is refused.

`--select-files` reads and hashes an explicit newline-separated list of tracked `test_*.py` paths, not a list of node IDs. The runner validates it before warming or collecting, rejects combining it with a restricted tier, and requires the configured tail files unless the tail is disabled.

### Survivor evidence is bounded to its measured population

The survivor-record builder records the measured tree, per-group kill sets and pair validity, and reasons for not measuring some simulation-list nodes. The Rivanna measurement covered test-body reach into `src/hhemt`, capped at ten mutants per file with type checking omitted. Mutants were run only against nodes in their own group, so a removal comparison is valid only within that group. Incomplete pairs do not count as kills; unmeasured nodes, nodes with no recorded kill, and parametrized cases are not removal candidates. The record separates nodes judged removable from nodes actually deleted: some stay because other tests depend on them. None of this establishes whole-suite coverage or redundancy outside the measured matrix.

The [survivor landing](https://github.com/lassiterdc/hhemt/commit/5977bb3a97e80521f46f1e2dea5ec0d035be43d3) records the test-fixture-only `HHEMT_CHECKOUT_SLUG` override: a measuring job can pin one cache tier so its temporary checkout copies share a compiled solver folder. An unset or blank value uses the derived checkout address. This is not a general solver setting; the fixture implementation is omitted from this snapshot.

## Rivanna landing and release campaigns

For a code landing, `just check --print-cluster-files` subtracts both local collections from the cluster collection by node ID, then emits the sorted unique files containing the omitted nodes. Run `HHEMT_TOOLKIT=$T ./rerun.sh uva --select-files LIST` from the suite harness with a real clone `$T` at the pushed commit. The file-based campaign can include local tests from the same files and produces `summary.selection.json`; it is not evidence of `scope=union`.

For a release candidate, clear caches in the compiling venue before submission and stop unless the clear succeeds. With both the toolchain venue and compile-tier requirement in force, run the full Rivanna array, run the structural complement under the same run ID (`--complement --run-id RID`), then request `--aggregate --run-id RID --scope union`. The complement checks Zenodo sandbox and HydroShare test credentials for access and expiry before testing and sets `HHEMT_CREDENTIALED_FAIL_NOT_SKIP=1` so missing credentials fail rather than skip. A separate Rivanna `gpu-a100-80` job runs `tests/test_native_gpu_link_rivanna.py` with `--result-record` and `--requested-subject`; the CPU suite skips its two GPU tests.

## Commit-bound release evidence

The release gate runs no tests. It reads three inputs tied to the candidate commit:

| Input | What the gate requires |
| --- | --- |
| Local check record | Candidate commit and tree, exactly four passed steps, positive fast and isolated counts. |
| `summary.json` | Candidate `source_sha`, `scope=union`, `GREEN`, positive coverage, no failed, unevaluated, absent, or declared-but-not-attempted tests. Covered tests plus incidental skips must equal collected tests. Every incidental skip needs a reason in `tests/release_allowed_skips.toml`; live-deposit tests are never allowed there, and only the two GPU tests may appear among solver tests. |
| `gpu_record.json` | Matching candidate subject, `PASS`, both named GPU tests passed, and no harness findings. |

Put the union and GPU files in `~/.local/state/hhemt/release-evidence/{commit}/`; the local check writes its own record. `python scripts/release_gate.py --candidate REF` evaluates those files (0 admitted, 1 refused, 2 unreadable). `--pack evidence.json` instead extracts the fields needed by the gate without judging them. Dispatch the required `release-gate` workflow on the candidate with the packed file base64-encoded in its `evidence` input. The job decodes it and checks it against `HEAD`. Before tagging a release merge, `just tag` checks that its tree matches `HEAD^2` and repeats the gate against that candidate.

`main` requires `release-gate` and `release-pr-tree-identity` as separate contexts, alongside the anonymization, docs-build, and citation checks. The release gate judges evidence against the candidate; the PR check compares GitHub's computed merge tree with the PR head tree. A mismatch means the candidate's evidence does not cover the tree that would land: bring `main` into `develop` and obtain evidence for the new head. A later push to `main` does not retrigger the check, and the ruleset does not require an up-to-date PR branch.

For focused verification in a full checkout, `tests/test_check_command.py` covers dropped or duplicated slice IDs and record invalidation on source drift. `tests/test_release_gate.py` covers packed-evidence round trips, wrong-commit refusal, and unreadable schemas. `tests/test_compile_venue.py` covers permission to launch inside versus outside pytest. Those are test contracts, not campaign results.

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
