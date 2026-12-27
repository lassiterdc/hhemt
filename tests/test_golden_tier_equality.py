"""The golden tier (DR-10 tier 1, AC-2.4): one golden's raw layer, consolidated twice and compared.

WHAT RUNS. ``tests/fixtures/goldens/multisim.zip`` carries the raw layer (``sims/{event}/out_*``) and the
summary layer the generator wrote from it. This module extracts that zip TWICE, once per side, and drops the
summary layer from each copy so both sides must rebuild it from the raw outputs; it then runs the tree that
wrote the copy -- the design's measurement commit ``76e0fe3f``, materialized as a detached worktree, and this
chunk tree -- as ONE driver process per tree, over the same per-side copy. Each driver processes every
(event, model) pair the way ``process_timeseries_runner`` does and then consolidates the analysis, and every
decoded array of the resulting two tiers is compared with ``eda.cross_sim_identity.compare_variable_exact``:
the per-scenario summaries under ``sims/{event}/processed/`` and every dataset of ``analysis_datatree.zarr``.

WHY IT IS TWO COPIES. The extraction re-roots the ``@GOLDEN_ROOT@`` token in every text member to the copy's
own absolute path (``tests/goldens/SPEC.md`` section 5.2), so each side needs its own copy to be
self-consistent; every array a side writes still lands in a path the comparison never reads, because the
comparison keys are relative to the analysis directory. The copies also differ in LAYOUT: the head side keeps the
archive's current layout (its code reads the surface stanza and the analysis's adapter list), while the base side
is rebuilt by the extraction helper into the layout-34 form, because the code at ``BASE_COMMIT`` requires
``DEM_fullres`` and the three system switches and forbids the stanza and the list. Only config text and the layout
stamps differ; the raw layer both sides read is the archive's own.

WHAT IS NOT COMPARED, AND WHY IT MUST NOT BE. Two coordinates NAME the tree that wrote an array rather than
describe the array: ``hhemt_producing_sha`` (the toolkit's ``git rev-parse``) and ``hhemt_producing_version``
(the semver that embeds the same short sha). They MUST differ between the two sides -- a side that stamped the
other side's sha would be a side that did not run -- so each side's stamp is asserted against that side's OWN
HEAD sha, the two sides' reported shas are asserted to be ``BASE_COMMIT`` and this tree's ``rev-parse HEAD`` and
to differ from each other, and both stamp coordinates are excluded from the array comparison. A THIRD coordinate is
excluded for a different reason: ``variable_set_across_members``, the per-event variable-set record of a series group.
DR-18 (Gate 21 Q3) words that record one way on both paths of the new code, which differs from the older code's wording
by design, and the run-close comparison lists it as an expected difference; the base side here runs the older code, so
the record cannot agree. Nothing else is excluded: every other data variable and every other coordinate is compared,
exactly.

WHAT IS NAMED TWO WAYS. The measurement commit writes each TRITON-family arm's consolidated groups under the kind
``triton`` (``/triton_only/triton/summary``), and this tree writes the same decoded data under the kind ``surface``.
The base side's tree keys are translated in that one path component, for the arms' families and the ``summary``
and ``timeseries`` branches only, before the key sets are compared; a translation that lands on a key the base
side already holds is refused, and the full key set and every array are then compared as above.

WHAT THE DRIVER REACHES, AND WHAT IT LEAVES OUT. It drives the per-scenario readers and the family tables
through ``TRITONSWMM_sim_post_processing`` and ``consolidate_to_datatree``, which is the path
``process_timeseries_runner`` takes. It does NOT call the adapters' ``consolidate`` acts or the registry
directly: those acts are thin wrappers over the same ``write_summary_outputs`` call, so this tier exercises the
readers and the family tables they feed and leaves the acts' own wiring to
tests/test_consolidate_family_registry.py (the real acts) and the conformance suite (the double's). That
division is the shape's ruling G16, which keeps the readers where they are, and it is stated here so a reader of
a green run does not conclude the acts themselves were executed.

VENUE. No cell compiles or runs a solver: the driver only reads the raw outputs the zip stores and writes the
summary layers from them. The whole module runs on the local workstation, and none of it is deferred to Rivanna.

AC-2.4: the golden tier test passes, with every decoded array equal between base and head for the three arms.
"""

from __future__ import annotations

import copy
import os
import pickle
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from hhemt.eda.cross_sim_identity import compare_variable_exact
from tests.fixtures.golden_trees import extract_golden
from tests.test_launch_command_check_roles import BASE_COMMIT

REPO_ROOT = Path(__file__).resolve().parents[1]

pytestmark = pytest.mark.contract("golden-tier-equality")

#: The three arms of the multi-sim golden (SPEC section 1), each with the prefix its per-scenario stores carry
#: and the consolidated-tree family it lands in (SPEC section 8). Both spellings are the golden's own published
#: layout, written here rather than read from the registry: a check that DERIVED them from the code under test
#: would agree with that code by construction and could not see a family renamed underneath it.
ARMS: dict[str, tuple[str, str]] = {
    "triton": ("TRITON_only_", "triton_only"),
    "tritonswmm": ("TRITONSWMM_", "tritonswmm"),
    "swmm": ("SWMM_only_", "swmm_only"),
}

#: The consolidated group kind of the TRITON-family arms at the measurement commit, the kind this tree writes, and
#: the branches that carry it. Written here for the reason ``ARMS`` is: a check reading them from the code under
#: test would agree with it by construction.
BASE_SURFACE_KIND = "triton"
SURFACE_KIND = "surface"
SURFACE_BRANCHES = ("summary", "timeseries")

#: The two coordinates that name the tree which wrote an array. See the module docstring: they must differ.
PRODUCING_COORDS = ("hhemt_producing_sha", "hhemt_producing_version")

#: The variable-set record, worded differently by design (DR-18) at the base and the head; see the module docstring.
VARIABLE_SET_COORD = "variable_set_across_members"

#: The sha the golden generator writes into every config, replaced per side by that side's own identity
#: (``tests/goldens/SPEC.md`` section 5.1, ``tests/fixtures/golden_trees.py::GOLDEN_PLACEHOLDER_SHA``).
PLACEHOLDER_SHA = "0" * 40

#: Written per side into the work directory and run with that side's ``src`` on ``PYTHONPATH``. It takes only
#: what BOTH trees provide: the analysis constructor, ``TRITONSWMM_scenario``, the per-scenario processing
#: object and ``analysis.process.consolidate_to_datatree``. Nothing here names a file under ``tests/``, because
#: the base tree predates this run's fixtures.
DRIVER = r'''"""Golden-tier driver: rebuild one golden copy's summary layers with the tree on ``PYTHONPATH``."""

from __future__ import annotations

import argparse
import dataclasses
import pickle
import shutil
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

PLACEHOLDER_SHA = "0" * 40

#: Turned OFF so the per-scenario tier survives the analysis consolidation. With the golden's silence this
#: switch resolves True, the consolidation clears each scenario's summaries and removes its directory, and the
#: per-scenario half of the comparison would compare nothing.
KEEP_TOGGLE = "toggle_clear_scenario_timeseries_after_consolidation: false"


def reroot_toolkit_sha(system_dir: Path, sha: str) -> None:
    """Replace the generator's placeholder sha with this tree's identity, in every extracted YAML."""
    for yaml_path in system_dir.rglob("*.yaml"):
        text = yaml_path.read_text()
        if PLACEHOLDER_SHA in text:
            yaml_path.write_text(text.replace(PLACEHOLDER_SHA, sha))


def keep_scenario_summaries(system_dir: Path) -> None:
    """Turn off the clearing switch, unless the golden already states one."""
    cfg = system_dir / "analysis_config.yaml"
    text = cfg.read_text()
    if "toggle_clear_scenario_timeseries_after_consolidation" in text:
        return
    cfg.write_text(text + KEEP_TOGGLE + "\n")


def drop_summary_layer(analysis_dir: Path) -> None:
    """Remove the summary layer the zip carries, so this side WRITES it from the raw layer it also carries."""
    tree = analysis_dir / "analysis_datatree.zarr"
    if tree.exists():
        shutil.rmtree(tree)
    for processed in sorted(analysis_dir.glob("sims/*/processed")):
        shutil.rmtree(processed)


def clear_processing_records(analysis) -> None:
    """Clear every per-model ``processing_log.outputs`` record, the invalidation force-rerun performs.

    ``TRITONSWMM_sim_post_processing::_already_written`` gates on that record rather than on the store, so a
    record left over the deleted summaries makes every writer skip. The analysis's
    ``_invalidate_processing_log_for_force_rerun`` clears the same dict for scope ``all``; this is that body
    without the flag deletion this driver does not need.
    """
    from hhemt.scenario import TRITONSWMM_scenario

    for event_iloc in range(len(analysis.df_sims)):
        scenario = TRITONSWMM_scenario(event_iloc, analysis)
        for model_type in scenario.run.model_types_enabled:
            model_log = scenario.get_log(model_type)
            model_log.processing_log.outputs.clear()
            model_log.write()


def process_every_event(analysis) -> None:
    """Run the ``d_process`` stage for every (event, model) pair, as ``process_timeseries_runner`` does."""
    from hhemt.process_simulation import TRITONSWMM_sim_post_processing
    from hhemt.scenario import TRITONSWMM_scenario

    for event_iloc in range(len(analysis.df_sims)):
        scenario = TRITONSWMM_scenario(event_iloc, analysis)
        scenario.log.refresh()
        for model_type in scenario.run.model_types_enabled:
            model_log = scenario.get_log(model_type)
            proc = TRITONSWMM_sim_post_processing(scenario.run, model_log=model_log)
            proc.write_timeseries_outputs(which="both", model_type=model_type, verbose=False)
            proc.write_summary_outputs(which="both", model_type=model_type, verbose=False)
            model_log.write()


def dump_arrays(analysis_dir: Path, out: Path, identity_sha: str) -> None:
    """Pickle every dataset of both tiers, fully loaded, keyed relative to the analysis directory."""
    import xarray as xr

    payload: dict[str, object] = {"stores": {}, "tree": {}, "sha": identity_sha}
    for store in sorted(analysis_dir.glob("sims/*/processed/*.zarr")):
        payload["stores"][str(store.relative_to(analysis_dir))] = xr.open_zarr(store, consolidated=None).load()
    tree_path = analysis_dir / "analysis_datatree.zarr"
    if tree_path.exists():
        for node in xr.open_datatree(tree_path, consolidated=None).load().subtree:
            dataset = node.dataset
            if node.path != "/" and dataset is not None and (dataset.data_vars or dataset.coords):
                payload["tree"][node.path] = dataset
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(pickle.dumps(payload))
    if not payload["stores"] or not payload["tree"]:
        raise SystemExit("the consolidation produced no arrays to compare")
    print(f"dumped {len(payload['stores'])} stores and {len(payload['tree'])} tree nodes", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--system-dir", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    system_dir = Path(args.system_dir)

    import hhemt.analysis as analysis_module
    import hhemt.validation as validation_module

    identity = validation_module.running_identity()
    # A working tree under edit is dirty, and the analysis constructor refuses a dirty toolkit checkout. That
    # gate is about which toolkit runs, not about the golden; the sha is untouched, as the test fixture does.
    analysis_module.running_identity = lambda: dataclasses.replace(identity, dirty=False)
    reroot_toolkit_sha(system_dir, identity.sha)
    keep_scenario_summaries(system_dir)

    from hhemt.analysis import TRITONSWMM_analysis
    from hhemt.system import TRITONSWMM_system

    system = TRITONSWMM_system(system_dir / "system_config.yaml")
    analysis = TRITONSWMM_analysis(system_dir / "analysis_config.yaml", system)
    analysis_dir = Path(analysis.analysis_paths.analysis_dir)

    drop_summary_layer(analysis_dir)
    clear_processing_records(analysis)
    process_every_event(analysis)
    analysis.process.consolidate_to_datatree(compression_level=5, verbose=False)
    dump_arrays(analysis_dir, Path(args.out), identity.sha)
    return 0


if __name__ == "__main__":
    sys.exit(main())
'''


def _driver_env(tree: Path) -> dict[str, str]:
    """This tree's ``src`` first on ``PYTHONPATH``, with the scheduler's environment removed.

    ``PYTHONPATH`` is what makes the driver run the tree it was handed rather than the main checkout's editable
    install. Existing entries are preserved after ``tree/src`` so a wrapper's distribution-metadata record (the
    hook environment's ``hhemt_meta`` dist-info) still resolves ``importlib.metadata`` while the driver's own
    tree supplies the code. A SLURM variable left set would make the analysis construct a cluster launch path.
    """
    env = dict(os.environ)
    existing = env.get("PYTHONPATH")
    env["PYTHONPATH"] = f"{tree / 'src'}{os.pathsep}{existing}" if existing else str(tree / "src")
    for name in list(env):
        if name.startswith("SLURM"):
            env.pop(name)
    return env


def _head_sha() -> str:
    """This tree's ``HEAD``, read from git directly rather than from the toolkit's own identity.

    The driver reports the sha the TOOLKIT resolves, and the two are only equal while the driver's tree is the
    one this test runs in. Reading ``rev-parse HEAD`` here is what makes a fixture that materialized the wrong
    tree detectable: the assertion below compares the reported sha against this independent reading, so a head
    driver that ran in some other tree fails instead of agreeing with itself.
    """
    completed = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    )
    return completed.stdout.strip()


def _run_driver(tree: Path, work: Path, system_dir: Path, *, tag: str) -> dict:
    """Run one tree's driver over one golden copy and return the arrays it dumped."""
    driver = work / f"driver_{tag}.py"
    driver.write_text(DRIVER)
    out = work / f"arrays_{tag}.pickle"
    completed = subprocess.run(
        [sys.executable, str(driver), "--system-dir", str(system_dir), "--out", str(out)],
        cwd=str(tree),
        env=_driver_env(tree),
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode != 0:
        raise AssertionError(f"the {tag} tree failed to consolidate the golden:\n{completed.stderr[-4000:]}")
    payload = pickle.loads(out.read_bytes())
    return payload


@pytest.fixture(scope="module")
def golden_tier(tmp_path_factory):
    """Both trees' consolidated arrays for the multi-sim golden, from ONE driver process per tree."""
    work = tmp_path_factory.mktemp("hhemt-golden-tier")
    base_tree = work / "base"
    present = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "cat-file", "-e", f"{BASE_COMMIT}^{{commit}}"],
        capture_output=True,
    )
    if present.returncode != 0:
        pytest.skip(
            f"the design's measurement commit {BASE_COMMIT} is not in this clone, so the base tree cannot be "
            "materialized; the tier needs a full clone of the run branch"
        )
    subprocess.run(
        ["git", "-C", str(REPO_ROOT), "worktree", "add", "--detach", str(base_tree), BASE_COMMIT],
        check=True,
        capture_output=True,
        text=True,
    )
    try:
        payloads = {}
        event_ids: tuple[str, ...] = ()
        for tag, tree in (("base", base_tree), ("head", REPO_ROOT)):
            # The archive holds the current layout, which only the HEAD code reads. The BASE side runs the
            # code at BASE_COMMIT, whose system model requires DEM_fullres and the three switches, so its
            # copy is rebuilt into that layout-34 form from the same archive.
            system_dir = extract_golden("multisim", work / f"golden_{tag}", measurement_layout=(tag == "base"))
            if tag == "head":
                # Only the head tree knows this setting (the base code rejects an unknown key): its process
                # consolidates the golden by the two passes with no allocation, which the setting permits.
                head_cfg = Path(system_dir) / "analysis_config.yaml"
                head_cfg.write_text(head_cfg.read_text() + "\ntoggle_timeseries_two_pass_fallback: true\n")
            analysis_dir = Path(system_dir) / "synth_multi_sim"
            event_ids = tuple(sorted(p.name for p in (analysis_dir / "sims").iterdir() if p.is_dir()))
            payloads[tag] = _run_driver(tree, work, system_dir, tag=tag)
        yield payloads["base"], payloads["head"], event_ids
    finally:
        subprocess.run(
            ["git", "-C", str(REPO_ROOT), "worktree", "remove", "--force", str(base_tree)],
            check=False,
            capture_output=True,
        )
        # A run killed between `worktree add` and its removal leaves a registered detached worktree whose
        # directory the pytest temp cleanup then deletes, so the registration outlives the tree that carried
        # it and every later `git worktree` call on this clone lists a path that does not exist. `prune`
        # removes every registration clone-wide whose directory is missing; existing and locked worktrees are
        # left alone, so beyond our own dangling entry the only thing it can take is another session's
        # already-dangling one.
        subprocess.run(
            ["git", "-C", str(REPO_ROOT), "worktree", "prune"],
            check=False,
            capture_output=True,
        )
        shutil.rmtree(work, ignore_errors=True)


def _producing_stamp(payload: dict) -> tuple[str, str]:
    """The single ``(sha, version)`` this side stamped into its arrays, and a refusal on a mixed or empty set.

    A side that stamped two different shas wrote one run over another's arrays, and a side that stamped none
    wrote no array through the path this comparison reads; either state would make the equality below a claim
    about nothing.
    """
    stamps: set[str] = set()
    versions: set[str] = set()
    for tier in ("stores", "tree"):
        for dataset in payload[tier].values():
            if "hhemt_producing_sha" in dataset.coords:
                stamps |= {str(value) for value in np.unique(dataset["hhemt_producing_sha"].values)}
            if "hhemt_producing_version" in dataset.coords:
                versions |= {str(value) for value in np.unique(dataset["hhemt_producing_version"].values)}
    assert len(stamps) == 1, f"the side stamped {len(stamps)} producing shas: {sorted(stamps)}"
    assert len(versions) == 1, f"the side stamped {len(versions)} producing versions: {sorted(versions)}"
    return stamps.pop(), versions.pop()


def _dataset_differences(tier: str, key: str, base, head) -> list[str]:
    """Every array of one dataset that differs, its name set, or its dtype/coordinate set."""
    problems: list[str] = []
    base_names = set(base.data_vars) | set(base.coords)
    head_names = set(head.data_vars) | set(head.coords)
    for name in sorted(base_names - head_names):
        problems.append(f"{tier} {key}: {name!r} exists at the base and not at the head")
    for name in sorted(head_names - base_names):
        problems.append(f"{tier} {key}: {name!r} exists at the head and not at the base")
    for name in sorted(base_names & head_names):
        if name in PRODUCING_COORDS or name == VARIABLE_SET_COORD:
            continue
        result = compare_variable_exact(base[name], head[name])
        if not result["identical"]:
            problems.append(
                f"{tier} {key}: {name!r} differs (dtype_match={result['dtype_match']}, "
                f"coord_match={result['coord_match']}, max_abs_diff={result['max_abs_diff']})"
            )
    return problems


def _canonical_variable_set(dataset, family: str):
    """``dataset`` with ``{family}/triton/timeseries`` read as ``{family}/surface/timeseries`` in its label coordinate.

    The ``variable_set_across_members`` coordinate of a ``timeseries`` group is one sentence per event that names the
    group by its path, so the label carries the kind component the key translation renames. Only that exact
    substring, for the node's own family, is replaced, element by element, and the array keeps its stored dtype: a
    different variable count, a lacks clause or another family's path still differs from the head.
    """
    name = "variable_set_across_members"
    if name not in dataset.coords:
        return dataset
    coord = dataset[name]
    base_path = f"{family}/{BASE_SURFACE_KIND}/timeseries"
    head_path = f"{family}/{SURFACE_KIND}/timeseries"
    values = coord.values
    rewritten = np.array([str(v).replace(base_path, head_path) for v in values.ravel()], dtype=values.dtype)
    rewritten = rewritten.reshape(values.shape)
    return dataset.assign_coords({name: coord.copy(data=rewritten)})


def _canonical_base_tree(tree: dict) -> dict:
    """The base side's tree tier with each arm family's ``triton`` kind component written as ``surface``.

    Only ``/{family}/triton/{summary|timeseries}`` and the nodes under it are translated, for the families of
    ``ARMS``; no family name, branch or variable changes, and in a translated ``timeseries`` node the group path in
    its variable-set label is translated with it (``_canonical_variable_set``). A translated key that equals another
    key of the base side is refused, because two base datasets would then answer one head key and one of them would
    go unread.
    """
    families = {family for _, family in ARMS.values()}
    canonical: dict = {}
    for key, dataset in tree.items():
        parts = key.split("/")
        if len(parts) >= 4 and parts[1] in families and parts[2] == BASE_SURFACE_KIND and parts[3] in SURFACE_BRANCHES:
            parts[2] = SURFACE_KIND
            if len(parts) == 4 and parts[3] == "timeseries":
                dataset = _canonical_variable_set(dataset, parts[1])
        translated = "/".join(parts)
        if translated in canonical:
            raise AssertionError(f"tree {key!r} of the base side translates onto {translated!r}, which it also holds")
        canonical[translated] = dataset
    return canonical


def _differences(base: dict, head: dict) -> list[str]:
    """Every difference between the two sides' decoded arrays, over both tiers."""
    base = {**base, "tree": _canonical_base_tree(base["tree"])}
    problems: list[str] = []
    for tier in ("stores", "tree"):
        base_keys, head_keys = set(base[tier]), set(head[tier])
        for key in sorted(base_keys - head_keys):
            problems.append(f"{tier} {key!r} exists at the base and not at the head")
        for key in sorted(head_keys - base_keys):
            problems.append(f"{tier} {key!r} exists at the head and not at the base")
        for key in sorted(base_keys & head_keys):
            problems.extend(_dataset_differences(tier, key, base[tier][key], head[tier][key]))
    return problems


def _first_numeric_cell(payload: dict, tier: str = "tree") -> tuple[str, str, int]:
    """A (dataset key, variable, flat index) of ``tier`` whose value is finite and numeric, for a failing arm.

    ``tier`` is ``"tree"`` for a consolidated-tree node and ``"stores"`` for a per-scenario summary store, so
    each tier's sensitivity test perturbs an array of ITS OWN tier rather than borrowing the other's.
    """
    for key in sorted(payload[tier]):
        dataset = payload[tier][key]
        for name in sorted(dataset.data_vars):
            values = dataset[name].values
            if not np.issubdtype(values.dtype, np.number):
                continue
            finite = np.flatnonzero(np.isfinite(values.astype("float64", copy=False)).ravel())
            if finite.size:
                return key, name, int(finite[0])
    raise AssertionError(f"no numeric array in the {tier} tier to perturb")


def _perturb_one_cell(payload: dict, tier: str) -> tuple[str, str]:
    """Add 1.0 to one finite cell of one array of ``tier``, in place; return the (key, variable) that moved."""
    key, name, index = _first_numeric_cell(payload, tier)
    values = payload[tier][key][name].values
    values.flat[index] = values.flat[index] + 1
    return key, name


def test_ac_2_4_the_three_arms_are_present(golden_tier):
    """Both tiers carry every arm, at every event, before the equality below is allowed to mean anything.

    A consolidation that silently wrote nothing, or that dropped an arm, would pass an equality of two empty
    sets; this test is what refuses that.
    """
    base, head, event_ids = golden_tier
    assert event_ids == ("event_index.0", "event_index.1", "event_index.2")
    for side in (base, head):
        assert side["stores"], "the per-scenario tier is empty"
        assert side["tree"], "the consolidated tree is empty"
        for arm, (prefix, family) in ARMS.items():
            for event_id in event_ids:
                matching = [key for key in side["stores"] if f"sims/{event_id}/processed/{prefix}" in key]
                assert matching, f"arm {arm!r} wrote no summary store for {event_id}: {sorted(side['stores'])}"
            assert any(key.startswith(f"/{family}/") for key in side["tree"]), (
                f"arm {arm!r} has no /{family}/ family in the consolidated tree: {sorted(side['tree'])}"
            )


def test_ac_2_4_every_decoded_array_is_equal(golden_tier):
    """The comparison itself: every array of both tiers, base against head, for the three arms.

    G1 (the reviewer's finding, closed here): the stamps are checked against OUTSIDE facts rather than only
    against each side's self-report -- the base side's sha against ``BASE_COMMIT``, the head side's against this
    tree's ``rev-parse HEAD``, and the two against each other. Without those three, a fixture that materialized
    the wrong commit, or ran the head driver in the base tree, would produce two sides that each agree with
    themselves and a comparison that passes over two copies of ONE tree.
    """
    base, head, _ = golden_tier

    head_sha = _head_sha()
    assert base["sha"] == BASE_COMMIT, (
        f"the base driver reported sha {base['sha']!r}, not the design's measurement commit {BASE_COMMIT!r}; "
        "the base side is not the tree this tier claims to compare against"
    )
    assert head["sha"] == head_sha, (
        f"the head driver reported sha {head['sha']!r}, not this tree's HEAD {head_sha!r}; "
        "the head side ran in some other tree"
    )
    assert base["sha"] != head["sha"], (
        f"both sides reported sha {base['sha']!r}: the comparison would be two copies of one tree, "
        "and every equality below would be a tautology"
    )

    base_stamp, base_version = _producing_stamp(base)
    head_stamp, head_version = _producing_stamp(head)
    assert base["sha"].startswith(base_stamp), (base["sha"], base_stamp)
    assert head["sha"].startswith(head_stamp), (head["sha"], head_stamp)
    assert base_stamp != head_stamp, (base_stamp, head_stamp)
    assert base_stamp in base_version, (base_stamp, base_version)
    assert head_stamp in head_version, (head_stamp, head_version)

    problems = _differences(base, head)
    assert problems == [], "\n".join(problems[:40])


def test_the_comparison_detects_one_perturbed_array(golden_tier):
    """The failing arm of the CONSOLIDATED TREE tier: one tampered cell, reported once, and nothing else.

    This is the sensitivity proof for the tree tier. Without it a comparison whose keys never met -- two empty
    tiers, two differently-keyed tiers -- would pass the equality above exactly as a real agreement does.
    """
    base, head, _ = golden_tier
    perturbed = copy.deepcopy(head)
    key, name = _perturb_one_cell(perturbed, "tree")

    problems = _differences(base, perturbed)
    assert len(problems) == 1, problems
    assert key in problems[0] and name in problems[0], problems


def test_the_comparison_detects_one_perturbed_store_array(golden_tier):
    """The failing arm of the PER-SCENARIO tier: one tampered cell of one summary store, reported once.

    G2 (the reviewer's finding, closed here): the tree tier's failing arm above shares ``_differences`` with
    this tier, so a regression confined to the store half of the walk -- a key that stopped matching, a store
    read that returned an empty dataset -- would leave the landed suite green. This is the twin that keeps the
    store tier's contribution honest on its own.
    """
    base, head, _ = golden_tier
    perturbed = copy.deepcopy(head)
    key, name = _perturb_one_cell(perturbed, "stores")

    problems = _differences(base, perturbed)
    assert len(problems) == 1, problems
    assert key in problems[0] and name in problems[0], problems


def test_the_variable_set_label_translation_still_reports_any_other_difference():
    """Control for ``_canonical_variable_set``: only the node's own ``{family}/triton/timeseries`` substring moves.

    The variable-set record is excluded from the array comparison (``_dataset_differences``), so the translation is
    read off the translated base tree itself: a base label equal to the head's apart from that substring becomes
    equal to it, with the stored dtype kept; a label that differs in any other text, or that names another family's
    path, is still different from the head's after the translation.
    """
    import xarray as xr

    def tree(key: str, label: str) -> dict:
        coord = np.array([label], dtype="<U2048")
        dataset = xr.Dataset(
            {"depth": ("event_iloc", np.array([1.0]))},
            coords={"event_iloc": [0], "variable_set_across_members": ("event_iloc", coord)},
        )
        return {key: dataset}

    def translated_label(tree_: dict) -> str:
        canonical = _canonical_base_tree(tree_)["/triton_only/surface/timeseries"]["variable_set_across_members"]
        assert canonical.dtype == np.dtype("<U2048")
        return str(canonical.values[0])

    sentence = "uniform: this event (event_iloc 0) created {} and carries its 4 variable(s)"
    head_label = sentence.format("triton_only/surface/timeseries")
    key = "/triton_only/triton/timeseries"
    assert translated_label(tree(key, sentence.format("triton_only/triton/timeseries"))) == head_label

    other_text = sentence.format("triton_only/triton/timeseries").replace("4", "5")
    other_family = sentence.format("tritonswmm/triton/timeseries")
    for changed in (other_text, other_family):
        assert translated_label(tree(key, changed)) != head_label
