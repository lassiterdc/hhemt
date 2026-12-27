# Testing the toolkit

The commands live in [Contributing](../contributing.md#workflow) and in the
[CLI reference](../reference/cli.md#hhemt-test-toolkit).

## Tiers and machine independence

A test that compiles the coupled solver or executes a simulation costs minutes. A
test that decides something before a simulation starts costs milliseconds. Running
both sets on every change would make the feedback loop useless, so the suite splits into a
fast tier and a compile tier. The fast tier holds everything the toolkit decides before
a simulation starts, plus the on-disk layout contract. The compile tier holds every test
that compiles TRITON-SWMM or asserts on a tree a simulation produced.

The split is derived and never declared. The `compile_tier` marker follows from the fixtures a
test requests, resolved when pytest collects the suite, so the same test lands in the same
tier on every machine. Deciding the tier from the contents of a contributor's `PATH`
would let contributors running a single recipe gate on different sets of tests.

The local selection is the part of the fast tier that runs on any machine, and `just check`
runs that selection. The compile tier and the tests a venue mark reserves run on Rivanna,
under [the solver-side runs](#the-solver-side-runs).

## Markers and the fast tier

The markers classify a test:

- `compile_tier` marks a test that compiles the solver or runs a simulation. Collection
  derives the marker from the fixture closure. A test that compiles directly in the body
  of the test carries the marker by hand.
- `requires_snakemake_subprocess` marks a test that starts Snakemake as a child process.
  A child scheduler under xdist is nested parallelism, so the local selection leaves the
  tests out. The `cluster` job and `just test-gated` run them.
- `cluster_only` marks a test that needs a cluster capability. Collection derives the
  marker for every node of `tests/cluster_only_nodes.toml`, the list of tests only a cluster
  can run.
- `rivanna_only` marks a test that reaches a solver-execution callable, so no local
  workstation session runs the test. `tests/conftest.py` skips the test unless
  `HHEMT_COMPILE_VENUE` is `toolchain`.
- `publish_e2e` marks an end-to-end deposit test that needs the live-deposit credentials
  and `HHEMT_PUBLISH_E2E=1`.
- `globus_e2e` marks an end-to-end Globus transfer test that needs activated endpoints and
  `HHEMT_GLOBUS_E2E=1`.
- `docs` marks a test that compares a published page with the code the page describes. Such
  a test runs no solver, and `tests/docs/conftest.py` applies the marker to every test under
  `tests/docs/`.

The local selection is `not slow and not compile_tier and not requires_snakemake_subprocess and not cluster_only and not rivanna_only and not publish_e2e and not globus_e2e`. The `local` job in
`tests/jobs.yml` holds the commands that `just check` runs. The `just check` recipe runs
`scripts/check.py` through `scripts/hook_env.sh --python 3.12`, in 8 slices plus the isolated
`local` group. The `cluster` job is `pytest tests`.

In every pytest session, `pytest-admission` replaces the declared sinks with refusals
unless `HHEMT_COMPILE_VENUE=toolchain` explicitly relaxes them. The replacement happens before
collection, regardless of tier selection. An unexpected solver build is refused, never launched.
The sink table and relaxing token live in `pyproject.toml`. Solver compilation and execution
belong on a cluster's scratch directory. `just --list` prints the recipe names. Each recipe is a single shell
command, and the `justfile` holds the exact text, so a machine without `just` runs the
command directly.

The fast tier needs no solver. A test that needs a finished analysis tree starts from a
committed golden tree and reprocesses that tree. The golden tree is a small finished
analysis that a generator builds. The tests that build a private tree of their own form a
committed, reviewed list. A test compares the list with the census of build requests,
so a new test of that class fails the comparison until the list names the test.

## The compile tier and the venue

Solver compiles and solver runs need a cluster that provides the toolchain and a scratch
filesystem for the build trees. The fast tier runs on any machine. The compile tier
runs as a scheduler array through `hhemt test toolkit`. The
[CLI reference](../reference/cli.md#hhemt-test-toolkit) describes the command.

## The solver-side runs

The project runs the solver-side tests on Rivanna, from the pytest suite harness, in 2
campaigns. A landing run follows each landing that touches code. A release run takes the
whole suite at the candidate commit.

**The landing selection.** `just check --print-cluster-files` prints each file that holds a
test the local selection leaves out, so the landing run needs no hand-written list. From a
login node in the pytest suite harness directory, with `$T` a real clone at the pushed commit
and the printed list in `LIST`:

```bash
HHEMT_TOOLKIT=$T ./rerun.sh uva --select-files LIST
```

**The release run.** Clear the caches on the machine that runs the suite before submitting,
and stop unless the command exits 0:

```bash
( cd $T && HHEMT_COMPILE_VENUE=toolchain PYTHONPATH=$T/src hhemt cache clear --apply )
```

From the harness directory, run the suite, the complement step, and the aggregation:

```bash
HHEMT_TOOLKIT=$T ./rerun.sh uva
HHEMT_TOOLKIT=$T ./rerun.sh uva --complement --run-id RID
HHEMT_TOOLKIT=$T ./rerun.sh uva --aggregate --run-id RID --scope union
```

The array declines the tests a structural gate declares, and the complement step runs that set
under the `complement` role. The aggregation then reports `scope=union`. The complement job
checks the live-deposit credentials with `$T/scripts/ci/credential_preflight.py check` after
loading `e2e.env`, stops on failure, and sets `HHEMT_CREDENTIALED_FAIL_NOT_SKIP=1` for that
job. A missing credential then fails in place of skipping.

A single `gpu-a100-80` job runs `tests/test_native_gpu_link_rivanna.py` with `--result-record`
and `--requested-subject`. The CPU suite skips both GPU tests in that module. Copy
`summary.json` and `gpu_record.json` to `~/.local/state/hhemt/release-evidence/{commit}/`.
[The release step venues](branching-and-release-model.md#release-step-venues) lists the venue
and tool of each release-walk command.

## The release evidence

`scripts/release_gate.py` admits a candidate commit on the evidence gathered at that commit,
and every file must name the candidate commit:

- the `just check` record. The record names the tree of the commit and holds all 4 passed
  steps. The fast and isolated counts are above zero.
- the union `summary.json`. The summary is `GREEN` with `scope=union`. The `failed`,
  `unevaluated`, `absent` and `declared_not_attempted` lists are empty. Every incidental skip
  appears with a reason in `tests/release_allowed_skips.toml`, and covered plus incidental
  skips equals collected. The live-deposit tests never appear on that list.
- the GPU record. Both GPU tests are `passed` and the verdict is `PASS`. The 2 tests are the
  only solver tests the skip list may name.

The gate exits 0, 1, or 2. `just tag` repeats the gate before creating the tag, with the second
parent of the merge commit as the candidate.

## The fixture cache, and why a rebuild is silent

The expensive fixtures build an analysis tree once and reuse the tree. Reuse makes
the compile tier bearable, and a marker file governs the reuse. The builder writes
the marker into the tree when the build finishes.

The marker records the provenance of the code that built the tree. The provenance holds a digest over
the builder sources in `tests/`, a digest over the toolkit's Python sources under
`src/hhemt/`, and the terms that identify the case, the pinned solver source, and the
environment. Any difference makes the marker stale, and **a stale marker rebuilds the
tree as a missing marker does.** Only a tree that is present but incomplete prints
anything. Stale and missing trees both rebuild in silence.

**Every edit to the toolkit's Python sources invalidates the shared cache.** Provenance
includes a digest of every `*.py` file under `src/hhemt/`, read from the working tree, so
editing any of the files makes every cached tree stale. Committing the edit changes no digest term, because the digest reads
the working tree. The digest carries no
commit identity, so a commit that edits none of the files leaves the term unchanged.

**A first run at a new provenance is not comparable to an earlier run.** A test that
goes red on such a run may show a regression, or the red may come from the rebuild that ran
underneath the test, and the run separates neither case because the rebuild is silent.
Run the test a second time at the same provenance before treating a new red as a
regression.

The triggers are any edit to a Python file under `src/hhemt/`, any edit to a
builder source, and anything that relocates the analysis tree, such as the component split
of the array suite. The [CLI reference](../reference/cli.md#hhemt-test-toolkit) covers
the component split. Relocation turns a single shared fixture build into one build per relocated part.

Pytest sessions against one checkout share one build cache, and the failures that
result look like real ones. Run one session per checkout.

## The compile venue token

A guard runs under both tiers and is armed by default. A pytest session refuses to
build the solver and refuses to execute a simulation unless the session declares a
permitted *venue*.

The guard exists because building the solver and executing a simulation reach
outside the process, and a machine that lacks support for them fails in ways that read
as test failures and hide the environment problem. Declaring a venue makes the
requirement explicit at the point of binding.

The token relaxes and never arms. Absent, misspelled, or unrecognised, the token lands on the
safe side at both places that read the token, so a typo tightens the guard and never
disables the guard. A guard whose failure mode is silent
permission is worse than no guard, because the guard reports success from a machine that
never ran the tests.

The token names a capability and no machine. `PERMITTED_VENUES` in
`src/hhemt/_compile_venue.py` holds `toolchain` alone. The project rule places the compile tier on a cluster,
and [Contributing](../contributing.md#workflow) states the rule.

## Array execution of the long suite

The compile tier takes hours. Run end to end on one machine, the tier is long enough that
nobody runs the tier, and a gate that nobody runs becomes a formality. Chunking the tier
across a scheduler array converts waiting time into a scheduling problem.

Chunking changes how results are read. Each chunk reports a separate outcome, so a verdict for
the suite is a computation over chunks and not a single exit code. The computation
accounts for chunks that never reported. Aggregation is therefore a separate step with a
separate output, and the last chunk skips the aggregation on the way out.

## Scope of a green claim

The harness records the coverage of a run in a `scope` token, and results from different scopes
support different claims.

- `scope=array` is the array alone. A set of tests declines to run inside an array chunk, so an array run
  covers that complement not at all.
- `scope=union` is the array plus the complement, and only that scope supports a claim
  about the suite. The complement step of the suite runner earns the scope.
  `python -m hhemt.suite._runner --complement --run-dir {run directory}` appends the complement chunk to the
  manifest of the run and runs the chunk as a separate job, and `--scope union` then reads the array and the
  complement together.

A triage run is narrower than both scopes. The triage reruns the failing and unevaluated
set of the previous run, so a green triage covers only the selected tests and the tests the
triage left out stay unevaluated. The toolkit enforces the distinction in the
filenames the toolkit writes and trusts no reader to remember the distinction. The
[CLI reference](../reference/cli.md#hhemt-test-toolkit) states both rules precisely.

A file-list selection is narrower than both scopes. A plan given a list of test files covers only the listed
files, so a green selection says only that the listed files passed. The aggregator binds `scope=selection`
whenever the manifest carries the list. The aggregator refuses a request for `scope=union` and names the manifest
key in the problem that the aggregator prints. The aggregator writes no ledger line and writes the summary to
`summary.selection.json` and `summary.selection.md`, so a reader that looks for the newest `summary.json` never
takes the selection for a suite run. The summary carries the digest of the list file, so a reader can tie the
verdict to the input. The [CLI reference](../reference/cli.md#hhemt-test-toolkit) states the rules that the
planner enforces on the list.
