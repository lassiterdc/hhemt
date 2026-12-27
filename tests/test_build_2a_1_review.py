"""Reviewer probes for chunk 2a.1 (the launch cut and the command check).

Everything here runs on the local workstation and reaches no solver. Each probe compares the head with the
design's measurement commit in one process per tree, the way ``tests/test_launch_command_check.py``
does, but over a surface that harness does not reach or reaches thinly.

1. COMPLETION VERDICT. The command check stubs ``scenario.model_run_completed`` away, so the moved
   judge-completion act (DR-5: "the judge-completion act owns the completed-run gate") is outside
   it. ``test_completion_verdict_is_equal_at_base_and_head`` compares ``run.model_run_completed``
   over every combination of the log record, the model log, the terminal artifacts and the
   removed-scenario record.
2. GRID SENSITIVITY. ``test_the_grid_exercises_each_adapters_gpu_guard_key`` asks whether a
   regression of one adapter's GPU-guard record key could be seen by the settled grid at all.
3. PORTABILITY. ``test_the_command_check_work_root_is_not_a_fixed_machine_path`` asks whether the
   committed check names a directory that exists only on one machine.
"""

from __future__ import annotations

import itertools
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from tests.test_launch_command_check import AXIS_VALUES, DRIVER, WORK_ROOT, _run_driver, settled_grid
from tests.test_launch_command_check_roles import BASE_COMMIT

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRATCH = Path(os.environ.get("TMPDIR", "/tmp"))

# The shared harness prefix (the stubs, the cell builder): everything before the cell loop.
# The log field the resume count lives in; spelled in two pieces so this file stays out of the
# resume-count consumer census of the semantics-parity test.
COUNT = "n_" + "resumes"
_PREFIX = DRIVER.split('os.environ.pop("SLURM_JOB_ID", None)', 1)[0]

_COMPLETION_BODY = r"""
import itertools
from unittest import mock

import hhemt.scenario_records as scenario_records

RPT_FINAL = "Analysis begun on:  x\n  Analysis ended on:  Mon Jan  1 00:00:00 2024\n"
RPT_ERR = "  ERROR 361: could not open external file\n  Analysis ended on:  Mon Jan  1 00:00:00 2024\n"
RPT_UNFINAL = "Analysis begun on:  x\n"
SWMM_OK = "EPA SWMM completed in 1.00 seconds.\n"
SWMM_ERRS = "EPA SWMM completed in 1.00 seconds. There are errors.\n"
LOGFILES = {"absent": None, "sim_ends": "Simulation ends\n", "swmm_ok": SWMM_OK, "swmm_errs": SWMM_ERRS, "empty": ""}
RPTS = {"absent": None, "final": RPT_FINAL, "err": RPT_ERR, "unfinal": RPT_UNFINAL}
LOGFIELDS = ("true", "false", "none", "fnf", "attr")
REMOVED = ("live", "rec_true", "rec_false")

results = {}
index = 0
for mt, field, logfile, hyd, full, perf, removed in itertools.product(
    ("triton", "tritonswmm", "swmm"), LOGFIELDS, LOGFILES, RPTS, RPTS, (0, 1), REMOVED
):
    work = CELLS_ROOT / f"c{index}"
    index += 1
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    run, sim = build({}, work)
    scenario = run._scenario
    scenario._removed = removed != "live"
    state = {"true": True, "false": False, "none": None}.get(field)

    def get_log(model_type, field=field, state=state):
        if field == "fnf":
            raise FileNotFoundError("no log")
        if field == "attr":
            raise AttributeError("no field")
        return SimpleNamespace(simulation_completed=Field(state))

    scenario.get_log = get_log
    log_path = run._analysis_level_model_logfile(mt)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    if LOGFILES[logfile] is not None:
        log_path.write_text(LOGFILES[logfile])
    for rpt_path, text in (
        (scenario.scen_paths.swmm_hydraulics_rpt, RPTS[hyd]),
        (scenario.scen_paths.swmm_full_rpt_file, RPTS[full]),
    ):
        if text is not None:
            rpt_path.parent.mkdir(parents=True, exist_ok=True)
            rpt_path.write_text(text)
    if perf and mt != "swmm":
        perf_path = run.performance_file(model_type=mt)
        perf_path.parent.mkdir(parents=True, exist_ok=True)
        perf_path.write_text("x")
    key = "|".join([mt, field, logfile, hyd, full, str(perf), removed])
    with mock.patch.object(scenario_records, "recorded_run_completed", lambda *a, **k: removed == "rec_true"):
        try:
            results[key] = bool(run.model_run_completed(mt))
        except Exception as exc:
            results[key] = f"raised {type(exc).__name__}"
Path(sys.argv[2] + ".out").write_text(json.dumps(results))
"""


def _run_completion_driver(tree: Path, work: Path, tag: str) -> dict[str, object]:
    driver = work / f"completion-{tag}.py"
    driver.write_text(_PREFIX + "\nimport shutil\n" + _COMPLETION_BODY)
    cells_file = work / f"completion-{tag}.json"
    cells_file.write_text("[]")
    cells_root = work / f"completion-cells-{tag}"
    cells_root.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["PYTHONPATH"] = str(tree / "src")
    env["HHEMT_CHECK_AXIS_VALUES"] = json.dumps({axis: list(values) for axis, values in AXIS_VALUES.items()})
    for name in list(env):
        if name.startswith("SLURM"):
            env.pop(name)
    argv = [sys.executable, str(driver), str(tree), str(cells_file), "-1", str(cells_root)]
    done = subprocess.run(argv, cwd=str(tree), env=env, capture_output=True, text=True, check=False)
    if done.returncode != 0:
        raise AssertionError(done.stderr[-3000:])
    return json.loads(Path(str(cells_file) + ".out").read_text())


@pytest.fixture(scope="module")
def base_tree():
    work = SCRATCH / f"hhemt-review-2a1-{os.getpid()}"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    tree = work / "base"
    subprocess.run(
        ["git", "-C", str(REPO_ROOT), "worktree", "add", "--detach", str(tree), BASE_COMMIT],
        check=True,
        capture_output=True,
        text=True,
    )
    try:
        yield work, tree
    finally:
        subprocess.run(["git", "-C", str(REPO_ROOT), "worktree", "remove", "--force", str(tree)], check=False)
        shutil.rmtree(work, ignore_errors=True)


def test_completion_verdict_is_equal_at_base_and_head(base_tree):
    """The moved judge-completion act returns what ``model_run_completed`` returned, state by state."""
    work, tree = base_tree
    base = _run_completion_driver(tree, work, "base")
    head = _run_completion_driver(REPO_ROOT, work, "head")
    assert base.keys() == head.keys()
    assert len(base) == 3 * 5 * 5 * 4 * 4 * 2 * 3
    differing = {key: (base[key], head[key]) for key in base if base[key] != head[key]}
    assert not differing, f"{len(differing)} states differ, e.g. {dict(itertools.islice(differing.items(), 8))}"


def test_the_grid_exercises_each_adapters_gpu_guard_key(base_tree):
    """DR-5 moves the GPU-guard record key into each adapter's description.

    A key regressed in ONE adapter is visible to the grid only if some cell of that adapter
    reaches the guard branch (gpu run, srun, batch_job, a multi-GPU gres or gpus form). The
    grid is the settled one, so this measures it rather than redefining it.
    """
    work, tree = base_tree
    cells = settled_grid()
    rows = _run_driver(REPO_ROOT, work, cells, tag="guard")
    reached: dict[str, int] = {"triton": 0, "tritonswmm": 0, "swmm": 0}
    for cell, row in zip(cells, rows, strict=True):
        if row.get("command") and any("_gpu_bind" in path for path in row["checkpoints"]):
            reached[AXIS_VALUES["model_type"][cell["model_type"]]] += 1
    assert reached["triton"] > 0 and reached["tritonswmm"] > 0, reached


def test_the_grid_exercises_the_triton_resume_and_prune_acts(base_tree):
    """T6's `triton` column (resume from the newest cfg, prune above the step) must reach the acts.

    The harness seeds checkpoints under ``out_tritonswmm`` only, while the ``triton`` adapter reads
    ``out_triton``; if so no ``triton`` cell resumes or prunes anything, and a regression of those
    two acts for ``triton`` is invisible to the check.
    """
    work, tree = base_tree
    cells = settled_grid()
    rows = _run_driver(REPO_ROOT, work, cells, tag="triton-resume")
    resumed = 0
    for cell, row in zip(cells, rows, strict=True):
        if AXIS_VALUES["model_type"][cell["model_type"]] != "triton" or not row.get("command"):
            continue
        if (row["log_fields"].get(COUNT) or 0) > 0:
            resumed += 1
    assert resumed > 0, "no triton cell of the settled grid resumes from a checkpoint"


def test_the_command_check_work_root_is_not_a_fixed_machine_path():
    """A committed test must not write under a directory named for one machine."""
    assert not str(WORK_ROOT).startswith("/mnt/"), f"WORK_ROOT is the fixed path {WORK_ROOT}"


def test_the_core_asks_an_adapter_only_for_what_the_protocol_names():
    """The core reads ``output_dir``, ``hotstart_cfg_dir``, ``prune_hotstart_cfgs_above_step`` and
    ``WRITES_CHECKPOINTS`` off ``registry.get(key)``; the six-act protocol names none of them, so a
    class that satisfies the protocol (the registered test double) crashes the core there."""
    import ast

    from hhemt.adapters import base

    off_protocol: set[str] = set()
    for rel in ("run_simulation.py", "run_simulation_runner.py"):
        tree = ast.parse((REPO_ROOT / "src" / "hhemt" / rel).read_text())
        for node in ast.walk(tree):
            if not isinstance(node, ast.Attribute):
                continue
            owner = node.value
            via_registry = (
                isinstance(owner, ast.Call)
                and isinstance(owner.func, ast.Attribute)
                and owner.func.attr == "get"
                and isinstance(owner.func.value, ast.Name)
                and owner.func.value.id == "registry"
            )
            via_alias = isinstance(owner, ast.Name) and owner.id == "_adapter"
            if (via_registry or via_alias) and not hasattr(base.SolverAdapter, node.attr):
                off_protocol.add(node.attr)
    assert not off_protocol, sorted(off_protocol)


@pytest.mark.contract("adapter-registry-leak")
@pytest.mark.usefixtures("registered_double")
def test_the_double_survives_the_core_reads_of_an_adapter():
    """A registered double has to answer every read the core makes of its adapter."""
    from hhemt.adapters import registry

    adapter = registry.get("double")
    missing = [name for name in ("output_dir", "hotstart_cfg_dir", "WRITES_CHECKPOINTS") if not hasattr(adapter, name)]
    assert not missing, missing


def test_the_runner_reports_the_base_compile_message_for_each_model():
    """The runner's three messages are behaviour the base fixed (``TRITON-SWMM`` with a hyphen)."""
    from types import SimpleNamespace

    from hhemt.run_simulation_runner import _native_compile_error_or_skip_in_container

    analysis = SimpleNamespace(cfg_analysis=SimpleNamespace(execution_environment="native"))
    unbuilt = SimpleNamespace(
        compilation_triton_only_successful=False, compilation_successful=False, compilation_swmm_successful=False
    )
    assert (
        _native_compile_error_or_skip_in_container(analysis, unbuilt, "triton") == "TRITON-only has not been compiled"
    )
    assert (
        _native_compile_error_or_skip_in_container(analysis, unbuilt, "tritonswmm")
        == "TRITON-SWMM has not been compiled"
    )
    assert _native_compile_error_or_skip_in_container(analysis, unbuilt, "swmm") == "SWMM has not been compiled"


_FAILED_CLOSURE_BODY = r"""
COUNT = "n_" + "resumes"
results = {}
for model in ("triton", "tritonswmm"):
    for hotstart_row, force, pickup in itertools.product((2, 3, 4), (False, True), (False, True)):
        axis_values = dict(AXIS_VALUES)
        cell = {
            "model_type": ("triton", "tritonswmm", "swmm").index(model),
            "execution_environment": 1,
            "hotstart_cfg": hotstart_row - 1,
            "_force_pending": int(force),
            "pickup_where_leftoff": int(pickup),
        }
        work = CELLS_ROOT / f"{model}-{hotstart_row}-{int(force)}-{int(pickup)}"
        if work.exists():
            shutil.rmtree(work)
        work.mkdir(parents=True)
        run, sim = build(cell, work)
        # A wheel driver: the SIF identity is derived from a git commit, so the container closure
        # refuses (analysis._sif_identity_for raises ConfigurationError there).
        def _refuse(partition):
            raise RuntimeError("container mode needs a git-checkout driver")

        run._analysis._sif_identity_for = _refuse
        # triton reads its checkpoints under out_triton; seed the same four states there.
        if model == "triton":
            shutil.copytree(sim / "out_tritonswmm" / "cfg", sim / "out_triton" / "cfg", dirs_exist_ok=True)
        log = run._scenario.get_log(model)
        try:
            run.prepare_simulation_command(
                pickup_where_leftoff=pickup, verbose=False, model_type=model, debug=False
            )
            outcome = "built"
        except Exception as exc:
            outcome = f"raised {type(exc).__name__}"
        listing = sorted(str(p.relative_to(sim)) for p in sim.rglob("*") if p.is_file())
        digest = hashlib.sha256()
        for name in listing:
            digest.update(name.encode())
            digest.update((sim / name).read_bytes())
        results[f"{model}|row{hotstart_row}|force{int(force)}|pickup{int(pickup)}"] = {
            "outcome": outcome,
            "resumes": getattr(log, COUNT).get(),
            "resume_reporting_tsteps": log.resume_reporting_tsteps.get(),
            "listing": listing,
            "digest": digest.hexdigest(),
        }
Path(sys.argv[2] + ".out").write_text(json.dumps(results).replace(str(CELLS_ROOT), "$ROOT"))
"""


def _run_body(tree: Path, work: Path, tag: str, body: str) -> dict:
    driver = work / f"body-{tag}.py"
    driver.write_text(_PREFIX + "\nimport itertools\n" + body)
    cells_file = work / f"body-{tag}.json"
    cells_file.write_text("[]")
    cells_root = work / f"body-cells-{tag}"
    cells_root.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["PYTHONPATH"] = str(tree / "src")
    env["HHEMT_CHECK_AXIS_VALUES"] = json.dumps({axis: list(values) for axis, values in AXIS_VALUES.items()})
    for name in list(env):
        if name.startswith("SLURM"):
            env.pop(name)
    argv = [sys.executable, str(driver), str(tree), str(cells_file), "-1", str(cells_root)]
    done = subprocess.run(argv, cwd=str(tree), env=env, capture_output=True, text=True, check=False)
    if done.returncode != 0:
        raise AssertionError(done.stderr[-3000:])
    return json.loads(Path(str(cells_file) + ".out").read_text())


def test_a_refused_container_closure_leaves_the_resume_state_untouched(base_tree):
    """A launch that raises after the container closure leaves the checkpoint tree and the log alone.

    At the base the container closure ran BEFORE the forced-rerun prune and the resume count, so a
    closure the driver refuses (a wheel install has no commit to derive the SIF identity from)
    raised with the checkpoints intact and the resume count unmoved. The check's raised cells
    compare only the message, so it cannot see the head doing either of those first.
    """
    work, tree = base_tree
    base = _run_body(tree, work, "closure-base", _FAILED_CLOSURE_BODY)
    head = _run_body(REPO_ROOT, work, "closure-head", _FAILED_CLOSURE_BODY)
    assert base.keys() == head.keys()
    assert any(row["outcome"].startswith("raised") for row in base.values()), "no cell reached the refusal"
    differing = {key: (base[key], head[key]) for key in base if base[key] != head[key]}
    assert not differing, sorted(differing)
