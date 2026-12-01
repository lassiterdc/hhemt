"""The command check (DR-10 tier 2): base against head, over the settled grid and the T6 states.

AC-1.2a: the check passes for all three adapters over the settled grid -- 8 path-condition
blocks and 6,190 rows under tables T3 -- every pair of values of every two axes meets in some
row, and the check fails when a name is removed from its role table (that failing arm lives in
``tests/test_launch_command_check_roles.py``, its pair). The base walk's output and the grid it
yields are this module's first artifacts.

HOW THE COMPARISON RUNS. The base implementation is the one at the design's measurement
commit, materialized as a detached worktree; the head is this chunk tree. ONE driver process
per tree executes every cell and emits the five artifacts DR-10 names -- the command string,
the environment, the digest of the cfg file the call leaves, the checkpoint listing and the
log fields ``n_resumes`` / ``force_rerun_pending`` / ``resume_reporting_tsteps`` -- and the
test compares them cell by cell.

THE ONE RULE THE HARNESS EXISTS TO KEEP. Nothing that reaches a byte may be a ``MagicMock``:
its repr embeds a process-local id, so two processes could never agree. Every axis value is an
explicit literal, every path is derived from the cell's own fixture directory, and each driver
prints its own root as ``$ROOT`` so the two trees' absolute paths compare equal.

VENUE. No cell compiles or runs a solver: the driver only builds a run's launch command over a
throwaway scenario directory. Every cell therefore runs on the laptop, and none is deferred.

AC-1.2b: on the T6 directory "newest unusable, earlier usable", the ``tritonswmm`` command, its
cfg file bytes, the checkpoint listing and the log fields are equal at base and head.
AC-1.2d: ``run_simulation.py`` holds one library-path block, and a ``swmm`` run under a
container spec with ``cray_mpich_abi_module`` set emits the bind-only environment.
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

from tests.test_launch_command_check_roles import AXES, BASE_COMMIT, _size, base_source, path_condition_blocks

REPO_ROOT = Path(__file__).resolve().parents[1]
#: The default scratch root for a DIRECT run of the drivers (the fixture below uses pytest's
#: own `tmp_path_factory`). It is the user's cache directory, never a fixed path named for one
#: host and never the ambient `TMPDIR` -- a test must not depend on where the runner points
#: that. It is exported because the reviewer's probe imports it to assert exactly this.
WORK_ROOT = Path.home() / ".cache" / "hhemt" / "command-check"

#: T3's axis values, in the order the grid crosses them. Index into this table IS the axis
#: value a cell carries, so a cell is a dict of axis -> index.
AXIS_VALUES: dict[str, tuple] = {
    "model_type": ("triton", "tritonswmm", "swmm"),
    "pickup_where_leftoff": (False, True),
    "execution_environment": ("native", "container"),
    "run_mode": ("serial", "openmp", "mpi", "hybrid", "gpu"),
    "n_mpi_procs": (1, 2),
    "n_omp_threads": (1, 4),
    "n_gpus": (0, 1, 2),
    "multi_sim_run_method": ("local", "batch_job", "1_job_many_srun_tasks"),
    "execution_locus": (None, "local", "slurm"),
    "gpu_allocation_flavor": (None, "gres", "gpus"),
    "hpc_ensemble_partition": (None, "gpu-a6000"),
    "_force_pending": (False, True),
    "hotstart_cfg": (1, 2, 3, 4),
    "model_run_completed": (False, True),
    "swmm_dir": (None, "/fixture/swmm"),
    "modules": ("", "gcc/12.4.0"),
    "os.environ": ("none", "slurm"),
    "TRITON_extra_env": (0, 1),
    **{name: (0, 1) for name in AXES if name.startswith("cspec.")},
}

#: Artifacts DR-10 names, in the order the comparison reports them.
ARTIFACTS = ("command", "env", "cfg_digest", "checkpoints", "log_fields")


def _cell_id(cell: dict[str, int]) -> str:
    return "__".join(f"{axis}-{index}" for axis, index in sorted(cell.items()))


def settled_grid() -> list[dict[str, int]]:
    """The settled grid: one row per combination of each maximal path-condition block's axes,
    plus the pairwise fill the design allows but which adds no row on these blocks."""
    blocks = path_condition_blocks(base_source())
    axis_list = sorted(AXES)
    uncovered = {
        (first, second, first_index, second_index)
        for first, second in itertools.combinations(axis_list, 2)
        for first_index in range(AXES[first])
        for second_index in range(AXES[second])
    }
    rows: list[dict[str, int]] = []

    def cover(row: dict[str, int]) -> None:
        for first, second in itertools.combinations(sorted(row), 2):
            uncovered.discard((first, second, row[first], row[second]))

    def fill(row: dict[str, int], offset: int = 0) -> dict[str, int]:
        round_of_row = offset
        """Assign each FREE axis the value that completes the most uncovered pairs with the
        axes already set, preferring the least-used value among equals -- the design's greedy
        fill with a spreading tie-break, applied to every block row.

        The free axes are visited in a per-row ROTATION of their sorted order. Without it the
        first free axis absorbs the pair coverage of every row and the later ones fill from the
        exhausted tail, so an adapter key could miss the guard branch entirely (measured: one
        adapter at 0 reach, then the other); the rotation decorrelates a free axis from the
        block's combination index at no cost to the pairwise guarantee.
        """
        order = axis_list[offset % len(axis_list) :] + axis_list[: offset % len(axis_list)]
        for axis in order:
            if axis in row:
                continue
            best, best_count = 0, -1
            for candidate in range(AXES[axis]):
                count = 0
                for other, other_value in row.items():
                    pair = (min(axis, other), max(axis, other))
                    if pair[0] == axis:
                        key = (axis, other, candidate, other_value)
                    else:
                        key = (other, axis, other_value, candidate)
                    if key in uncovered:
                        count += 1
                ties_better = count == best_count and (
                    # Among equals, prefer the value this row's rotation names, then the
                    # least-used one. The rotation is what puts EVERY adapter key on a guard
                    # row: with a pure least-used tie-break one key can still miss the
                    # conjunction the guard branch needs, and a key regression in it would be
                    # compared by nothing.
                    candidate == (round_of_row + len(row)) % AXES[axis] and used[axis][candidate] <= used[axis][best]
                )
                if count > best_count or ties_better:
                    best, best_count = candidate, count
            row[axis] = best
        for axis, value in row.items():
            used[axis][value] += 1
        return row

    for block in sorted(blocks, key=lambda block: (-_size(block), sorted(block))):
        # How often each axis VALUE has been emitted WITHIN THIS BLOCK. Tie-breaks below prefer
        # the least used value, which spreads the free axes across the block's rows: without it a
        # free `model_type` fills to the first key everywhere, and no `tritonswmm` cell meets a
        # `gpu` + `srun` row, so that adapter's GPU-guard key would be compared by nothing, and
        # no `triton` cell would reach the resume acts (both measured as 0 before this).
        used: dict[str, list[int]] = {axis: [0] * AXES[axis] for axis in axis_list}
        for position, combination in enumerate(itertools.product(*[range(AXES[axis]) for axis in sorted(block)])):
            row = fill(dict(zip(sorted(block), combination, strict=True)), offset=position)
            rows.append(row)
            cover(row)

    used = {axis: [0] * AXES[axis] for axis in axis_list}
    block_rows = len(rows)
    while uncovered:
        first, second, first_index, second_index = min(uncovered)
        row = fill({first: first_index, second: second_index})
        rows.append(row)
        cover(row)
    assert len(rows) == block_rows + 0, f"the settled grid needs no pairwise fill row ({len(rows) - block_rows} added)"
    return rows


# --------------------------------------------------------------------------------------
# The driver: one process per tree, every cell, the five artifacts as JSON
# --------------------------------------------------------------------------------------

DRIVER = r'''"""Command-check driver: build every cell's launch on whichever hhemt tree is importable."""
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(sys.argv[1])
CELLS = json.loads(Path(sys.argv[2]).read_text())
TAMPER = int(sys.argv[3]) if len(sys.argv) > 3 else -1
CELLS_ROOT = Path(sys.argv[4]) if len(sys.argv) > 4 else ROOT / "work"

AXIS_VALUES = json.loads(os.environ["HHEMT_CHECK_AXIS_VALUES"])

from hhemt.run_simulation import TRITONSWMM_run  # noqa: E402


class Field:
    def __init__(self, value=None):
        self.value = value

    def get(self):
        return self.value

    def set(self, value):
        self.value = value


def value(cell, axis):
    return AXIS_VALUES[axis][cell.get(axis, 0)]


def cfg_text(sim_start_time, extra=""):
    return (
        'output_folder="out_tritonswmm"\n'
        f'sim_start_time={sim_start_time}\n'
        "print_interval=60\n"
        f"{extra}"
    )


def write_cfg(path, sim_start_time):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(cfg_text(sim_start_time))


def identity(cell):
    """A deterministic SifIdentity: the container closure reads its ``family`` and ``stem``."""
    from hhemt.sif.identity import SifIdentity

    return SifIdentity(
        mpi_family="cray-mpich" if value(cell, "cspec.cray_mpich_abi_module") else "openmpi",
        accel="rocm" if value(cell, "cspec.gpu_flag") else "cpu",
        gpu_hardware=value(cell, "hpc_ensemble_partition"),
        gpu_compilation_backend="cuda",
        kokkos_arch="Kokkos_ARCH_AMPERE86",
        triton_url="https://example.invalid/triton.git",
        triton_sha="0" * 40,
        swmm_tag="v5.2.4",
        hhemt_sha="1" * 40,
        base_digest="sha256:" + "2" * 64,
        recipe_sha256="3" * 64,
    )


def _identity_for(cell):
    """The SIF identity the container closure derives, or the REAL refusal a wheel install hits.

    ``analysis._sif_identity_for`` derives a SifIdentity from the running toolkit's commit, so a
    wheel install has none and the closure raises. That refusal fires INSIDE
    ``container_executable`` -- the one step that can refuse a launch -- which is exactly the
    boundary the base placed ahead of the forced-rerun prune and the resume count (DR-5). One
    cell value of ``hpc_ensemble_partition`` realizes it, so the check compares the resume state
    a REFUSED cell leaves behind rather than its message alone (reviewer finding R2-1).
    """

    def _identity(partition):
        if (
            value(cell, "execution_environment") == "container"
            and value(cell, "hpc_ensemble_partition") == "gpu-a6000"
        ):
            raise RuntimeError("container mode needs a git-checkout driver")
        return identity(cell)

    return _identity


def seed_checkpoints(sim, row):
    """Seed T6's four checkpoint states under every per-model output directory of ``sim``.

    The states go under BOTH ``out_tritonswmm`` and ``out_triton``: T6 gives a column per
    model, the coupled adapter reads ``out_tritonswmm/cfg`` and the standalone one reads
    ``out_triton/cfg``, and a grid seeded in one directory cannot see the other adapter's
    resume and prune acts at all. The SWMM state snapshots are the coupled model's alone, so
    they live under ``out_tritonswmm/swmm`` only.
    """
    coupled = sim / "out_tritonswmm"
    standalone = sim / "out_triton"
    for out in (coupled, standalone):
        (out / "cfg").mkdir(parents=True, exist_ok=True)
    (coupled / "swmm").mkdir(parents=True, exist_ok=True)
    snap = coupled / "swmm" / "hydraulics_state_cp{}.snapshot"
    states = {
        2: ((2, 120), (3, 180)),
        3: ((2, 120), (3, 180)),
        4: ((2, 120), (3, 180), (4, 240)),
    }.get(row, ())
    for step, start in states:
        for out in (coupled, standalone):
            write_cfg(out / "cfg" / f"config_{step}.cfg", start)
    if row == 2:
        for step in (2, 3):
            Path(str(snap).format(step)).write_bytes(b"x")
    elif row == 3:
        Path(str(snap).format(2)).write_bytes(b"x")
        Path(str(snap).format(3) + ".part").write_bytes(b"x")
    elif row == 4:
        for step in (2, 3, 4):
            Path(str(snap).format(step)).write_bytes(b"x")


def build(cell, work):
    sim = work / "sim"
    sim.mkdir(parents=True, exist_ok=True)
    seed_checkpoints(sim, value(cell, "hotstart_cfg"))
    write_cfg(sim / "TRITONSWMM.cfg", 0)
    write_cfg(sim / "TRITON.cfg", 0)

    scen_paths = SimpleNamespace(
        scenario_prep_log=sim / "scenario_prep.json",
        sim_folder=sim,
        weather_timeseries=sim / "weather.nc",
        dir_weather_datfiles=sim / "dats",
        swmm_hydro_inp=sim / "swmm" / "hydrology.inp",
        swmm_hydraulics_inp=sim / "swmm" / "hydraulics.inp",
        swmm_hydraulics_rpt=sim / "out_tritonswmm" / "swmm" / "hydraulics.rpt",
        swmm_full_inp=sim / "swmm" / "full.inp",
        swmm_full_rpt_file=sim / "out_swmm" / "full.rpt",
        swmm_full_out_file=sim / "out_swmm" / "full.out",
        extbc_dir=sim / "extbc",
        extbc_loc=sim / "extbc_loc.csv",
        hyg_timeseries=sim / "hyg_tseries.csv",
        hyg_locs=sim / "hyg_locs.csv",
        triton_swmm_cfg=sim / "TRITONSWMM.cfg",
        triton_cfg=sim / "TRITON.cfg",
        logs_dir=sim / "logs",
        out_triton=sim / "out_triton",
        out_tritonswmm=sim / "out_tritonswmm",
        sim_tritonswmm_executable=sim / "build" / "triton.exe",
        sim_triton_executable=sim / "build_triton" / "triton.exe",
        sim_swmm_executable=work / "runswmm",
    )
    (sim / "out_triton" / "cfg").mkdir(parents=True, exist_ok=True)
    (sim / "out_swmm").mkdir(parents=True, exist_ok=True)
    (sim / "build").mkdir(parents=True, exist_ok=True)
    (sim / "build" / "triton.exe").write_bytes(b"")
    (sim / "build_triton").mkdir(parents=True, exist_ok=True)
    (sim / "build_triton" / "triton.exe").write_bytes(b"")
    (work / "runswmm").write_bytes(b"")

    swmm_dir = value(cell, "swmm_dir")
    cfg_system = SimpleNamespace(
        SWMM_software_directory=None if swmm_dir is None else Path(swmm_dir),
        system_directory=work / "system",
    )
    system = SimpleNamespace(
        cfg_system=cfg_system,
        additional_modules=value(cell, "modules"),
        compilation_successful=True,
        compilation_triton_only_successful=True,
        compilation_swmm_successful=True,
    )

    log = SimpleNamespace(
        force_rerun_pending=Field(value(cell, "_force_pending")),
        n_resumes=Field(0),
        resume_reporting_tsteps=Field(None),
        triton_launch_settings=Field(None),
    )
    cfg_analysis = SimpleNamespace(
        run_mode=value(cell, "run_mode"),
        n_mpi_procs=value(cell, "n_mpi_procs"),
        n_omp_threads=value(cell, "n_omp_threads"),
        n_gpus=value(cell, "n_gpus"),
        n_nodes=1,
        multi_sim_run_method=value(cell, "multi_sim_run_method"),
        execution_environment=value(cell, "execution_environment"),
        hpc_ensemble_partition=value(cell, "hpc_ensemble_partition"),
        is_experiment_member=False,
        analysis_id="check",
        swmm_snapshot_failed_replay=True,
        resume_interruption_schedule=None,
        TRITON_raw_output_type="raw",
        TRITON_extra_env={} if value(cell, "TRITON_extra_env") == 0 else {"OMP_STACKSIZE": "4M"},
        TRITON_kokkos_print_configuration=False,
        TRITON_kokkos_disable_warnings=False,
        TRITON_kokkos_tune_internals=False,
        TRITON_kokkos_tools_libs=None,
        TRITON_kokkos_tools_args=None,
        # The TRITON settings ``triton_cfg_settings`` records: explicit literals so the record
        # (and anything derived from it) is byte-stable across the two driver processes.
        TRITON_courant_number=0.5,
        TRITON_domain_decomposition=False,
        TRITON_domain_decomposition_check_factor=1,
        TRITON_fixed_timestep=30.0,
        TRITON_hextra_m=0.0,
        TRITON_progress_print_iterations=100,
        TRITON_observation_interval_s=60.0,
        TRITON_initial_depth_raster_kind=None,
        TRITON_initial_depth_raster_units=None,
        TRITON_initial_depth_raster_datum_offset=0.0,
        TRITON_initial_depth_nodata_fill=-9999.0,
        TRITON_initial_depth_raster=None,
        TRITON_initial_qx_raster=None,
        TRITON_initial_qy_raster=None,
    )
    from hhemt.config.hpc_system import ContainerSpec

    container = ContainerSpec(
        sif_root=str(work / "sifs"),
        gpu_flag="--rocm" if value(cell, "cspec.gpu_flag") else None,
        exe_in_sif={"triton": "/opt/hhemt/bin/triton.exe", "tritonswmm": "/opt/hhemt/bin/triton.exe",
                    "swmm": "/opt/hhemt/bin/runswmm"},
        binds=[],
        apptainer_module="apptainer" if value(cell, "cspec.apptainer_module") else None,
        # A cray ABI bind REQUIRES the LD_LIBRARY_PATH shell-template, so a cell that turns
        # the bind on supplies the template whatever its own row says (the cell stays counted).
        apptainerenv_ld_library_path=(
            "/opt/mpich/lib"
            if value(cell, "cspec.apptainerenv_ld_library_path") or value(cell, "cspec.cray_mpich_abi_module")
            else None
        ),
        containlibs=["/opt/lib"] if value(cell, "cspec.containlibs") else [],
        cray_mpich_abi_module=bool(value(cell, "cspec.cray_mpich_abi_module")),
        extra_exec_args=["--cleanenv"] if value(cell, "cspec.extra_exec_args") else [],
        pre_exec_modules=["apptainer-enable-mpi"] if value(cell, "cspec.pre_exec_modules") else [],
        # T3 crosses the two MPI-transport rows independently, but ContainerSpec REFUSES them
        # together: a host Cray-MPICH ABI bind and an outer `--mpi=pmix` describe the two
        # different clusters. The legal realisation of a cell that turns both on is the
        # Frontier host bind, so `srun_mpi` yields to it -- the cell stays counted and compared.
        srun_mpi=(
            "pmix"
            if value(cell, "cspec.srun_mpi") and not value(cell, "cspec.cray_mpich_abi_module")
            else None
        ),
    )
    hpc = SimpleNamespace(
        container=container,
        gpu_allocation_flavor=value(cell, "gpu_allocation_flavor"),
        partitions={"gpu-a6000": SimpleNamespace(gpu_hardware="a6000", gpu_compilation_backend="cuda")},
        gpu_aware_mpi=False,
        mpich_ofi_nic_policy=None,
        hsa_xnack=None,
        cuda_managed_force_device_alloc=None,
        pmix_gds=None,
    )
    analysis = SimpleNamespace(
        cfg_analysis=cfg_analysis,
        cfg_hpc_system=hpc,
        analysis_paths=SimpleNamespace(
            simlog_directory=work / "logs" / "sims", analysis_dir=work / "analysis"
        ),
        _system=system,
        in_slurm=value(cell, "os.environ") == "slurm",
        _sif_identity_for=_identity_for(cell),
        _retrieve_weather_indexer_using_integer_index=lambda iloc: {"event": int(iloc)},
    )
    scenario = SimpleNamespace(
        _analysis=analysis,
        _system=system,
        _removed=False,
        event_iloc=0,
        event_id="event",
        weather_event_indexers={},
        scen_paths=scen_paths,
        get_log=lambda model_type: log,
        model_run_completed=lambda model_type: value(cell, "model_run_completed"),
    )
    run = TRITONSWMM_run.__new__(TRITONSWMM_run)
    run._scenario = scenario
    run._analysis = analysis
    run.stepback_record = None
    return run, sim


def artifacts(run, sim, work):
    model_type = value(run._cell, "model_type")
    result = run.prepare_simulation_command(
        pickup_where_leftoff=value(run._cell, "pickup_where_leftoff"),
        verbose=False,
        model_type=model_type,
        execution_locus=value(run._cell, "execution_locus"),
        debug=False,
    )
    log = run._scenario.get_log(model_type)
    fields = {
        "n_resumes": log.n_resumes.get(),
        "force_rerun_pending": log.force_rerun_pending.get(),
        "resume_reporting_tsteps": log.resume_reporting_tsteps.get(),
        "stepback_record": run.stepback_record,
    }
    listing = sorted(
        str(path.relative_to(sim)) for path in sim.rglob("*") if path.is_file()
    )
    digest = hashlib.sha256()
    for name in listing:
        digest.update(name.encode())
        digest.update((sim / name).read_bytes())
    if result is None:
        return {"command": None, "env": None, "cfg_digest": None, "checkpoints": listing, "log_fields": fields}
    cmd, env, logfile, start = result
    return {
        "command": cmd[2],
        "env": dict(sorted(env.items())),
        "cfg_digest": digest.hexdigest(),
        "checkpoints": listing,
        "log_fields": fields,
        "start_step": start,
        "logfile": str(logfile),
    }


def normalise(payload, root):
    text = json.dumps(payload, sort_keys=True).replace(str(root), "$ROOT")
    return json.loads(text)


os.environ.pop("SLURM_JOB_ID", None)
os.environ.pop("SLURM_JOBID", None)
os.environ.pop("SLURM_NTASKS", None)
os.environ.pop("SLURM_CPUS_PER_TASK", None)
os.environ.pop("SLURM_CPUS_ON_NODE", None)

out = []
for index, cell in enumerate(CELLS):
    if value(cell, "os.environ") == "slurm":
        os.environ["SLURM_JOB_ID"] = "1001"
        os.environ["SLURM_JOBID"] = "1001"
        os.environ["SLURM_NTASKS"] = str(value(cell, "n_mpi_procs"))
        os.environ["SLURM_CPUS_PER_TASK"] = str(value(cell, "n_omp_threads"))
        os.environ["SLURM_CPUS_ON_NODE"] = "8"
        os.environ["SLURM_GPUS_ON_NODE"] = str(value(cell, "n_gpus"))
    else:
        for name in list(os.environ):
            if name.startswith("SLURM"):
                os.environ.pop(name, None)
    work = CELLS_ROOT / f"cell-{index}"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    run, sim = None, None
    try:
        run, sim = build(cell, work)
        run._cell = cell
        payload = artifacts(run, sim, work)
    except Exception as exc:  # a raise is an artifact: both trees must raise alike
        if os.environ.get("HHEMT_CHECK_DEBUG"):
            import traceback

            traceback.print_exc()
        payload = {"raised": f"{type(exc).__name__}: {exc}"}
        # A RAISED CELL IS COMPARED BY THE RESUME STATE IT LEFT BEHIND, not by its message
        # alone. The base computed the container closure BEFORE the forced-rerun prune and the
        # resume pick, so a refused closure left the checkpoint tree and `n_resumes` untouched;
        # comparing only the message would let a regression that moved the closure below the
        # prune and the resume count pass this check (reviewer finding R2-1).
        if run is not None:
            payload["checkpoints"] = sorted(str(p.relative_to(sim)) for p in sim.rglob("*") if p.is_file())
            payload["log_fields"] = {"n_resumes": run._scenario.get_log(value(cell, "model_type")).n_resumes.get()}
    if index == TAMPER and payload.get("command"):
        payload["command"] = payload["command"] + " # tampered"
    out.append(normalise(payload, CELLS_ROOT))
Path(sys.argv[2] + ".out").write_text(json.dumps(out))
'''


def _driver_env(tree: Path) -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(tree / "src")
    env["HHEMT_CHECK_AXIS_VALUES"] = json.dumps({axis: list(values) for axis, values in AXIS_VALUES.items()})
    for name in list(env):
        if name.startswith("SLURM"):
            env.pop(name)
    return env


def _run_driver(
    tree: Path, work: Path, cells: list[dict[str, int]], *, tag: str = "run", tamper: int = -1
) -> list[dict]:
    driver = work / "driver.py"
    driver.write_text(DRIVER)
    cells_file = work / f"cells-{tag}.json"
    cells_file.write_text(json.dumps(cells))
    cells_root = work / f"cells-{tag}"
    cells_root.mkdir(parents=True, exist_ok=True)
    argv = [sys.executable, str(driver), str(tree), str(cells_file), str(tamper), str(cells_root)]
    completed = subprocess.run(argv, cwd=str(tree), env=_driver_env(tree), capture_output=True, text=True, check=False)
    if completed.returncode != 0:
        raise AssertionError(f"driver failed for {tree}:\n{completed.stderr[-4000:]}")
    return json.loads(Path(str(cells_file) + ".out").read_text())


def _differences(base_rows: list[dict], head_rows: list[dict], cells: list[dict[str, int]]) -> list[str]:
    problems: list[str] = []
    assert len(base_rows) == len(head_rows) == len(cells)
    for index, (base, head, cell) in enumerate(zip(base_rows, head_rows, cells, strict=True)):
        keys = sorted(set(base) | set(head))
        for key in keys:
            if base.get(key) != head.get(key):
                problems.append(
                    f"cell {index} ({_cell_id(cell)}) differs on {key}: base={base.get(key)!r} head={head.get(key)!r}"
                )
    return problems


@pytest.fixture(scope="module")
def command_check(tmp_path_factory):
    """Both trees' artifacts for the settled grid, from ONE process per tree."""
    work = tmp_path_factory.mktemp("hhemt-command-check")
    base_tree = work / "base"
    present = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "cat-file", "-e", f"{BASE_COMMIT}^{{commit}}"],
        capture_output=True,
    )
    if present.returncode != 0:
        pytest.skip(
            f"the design's measurement commit {BASE_COMMIT} is not in this clone, so the base "
            "tree cannot be materialized; the check needs a full clone of the run branch"
        )
    subprocess.run(
        ["git", "-C", str(REPO_ROOT), "worktree", "add", "--detach", str(base_tree), BASE_COMMIT],
        check=True,
        capture_output=True,
        text=True,
    )
    try:
        cells = settled_grid()
        base_rows = _run_driver(base_tree, work, cells, tag="base")
        head_rows = _run_driver(REPO_ROOT, work, cells, tag="head")
        yield cells, base_rows, head_rows, work, base_tree
    finally:
        subprocess.run(
            ["git", "-C", str(REPO_ROOT), "worktree", "remove", "--force", str(base_tree)],
            check=False,
            capture_output=True,
        )
        shutil.rmtree(work, ignore_errors=True)


def test_ac_1_2a_the_grid_is_the_settled_one(command_check):
    """8 path-condition blocks and 6,190 rows, with every pair of axis values met."""
    cells, _, _, _, _ = command_check
    assert len(cells) == 6190
    for first, second in itertools.combinations(sorted(AXES), 2):
        pairs = {(cell[first], cell[second]) for cell in cells}
        assert len(pairs) == AXES[first] * AXES[second], f"axes {first} x {second} are not covered pairwise"


def test_ac_1_2a_the_command_check_passes_for_all_three_adapters(command_check):
    """The comparison itself: five artifacts per cell, base against head, 6,190 cells."""
    cells, base_rows, head_rows, _, _ = command_check
    problems = _differences(base_rows, head_rows, cells)
    assert problems == [], "\n".join(problems[:40])
    adapters = {row.get("command") is not None for row in head_rows}
    assert adapters == {True, False}, "the grid must exercise both a built command and the completed-gate return"


def test_the_comparison_detects_a_one_cell_difference(command_check):
    """The comparison's own failing arm: one tampered cell MUST be reported, and only that cell.

    This is the sensitivity proof. The driver appends a marker to ONE cell's command when asked
    to; the detector must report exactly that cell, so a green grid means equality rather than a
    detector that never fires.
    """
    cells, _, head_rows, work, base_tree = command_check
    marker = next(index for index, row in enumerate(head_rows) if row.get("command"))
    tampered = _run_driver(base_tree, work, cells, tag="tamper", tamper=marker)
    problems = _differences(tampered, head_rows, cells)
    assert problems, "a tampered command was not detected"
    assert all(problem.startswith(f"cell {marker} ") for problem in problems), problems[:5]
    assert len(problems) == 1, problems


def test_ac_1_2b_cut_off_newest_snapshot_is_equal(command_check):
    """On T6's "newest unusable, earlier usable" state, the coupled launch is equal at base and head.

    The four artifacts AC-1.2b names -- command, cfg bytes, checkpoint listing, log fields -- on
    cells built FOR that directory state: the coupled adapter, the cut-off checkpoint row 3,
    pickup on, no force marker and no completion record, crossed with every run mode, every
    execution environment and the three dispatch methods. The state is built here rather than
    selected out of the settled grid because the grid's fill decides those free axes, and the
    criterion names the DIRECTORY, not a slice of the fill.
    """
    _, _, _, work, base_tree = command_check
    cells = [
        {
            "model_type": 1,  # tritonswmm
            "hotstart_cfg": 2,  # T6 row 3: newest cut off, earlier usable
            "pickup_where_leftoff": 1,
            "_force_pending": 0,
            "model_run_completed": 0,
            "run_mode": run_mode,
            "execution_environment": environment,
            "multi_sim_run_method": method,
        }
        for run_mode in range(AXES["run_mode"])
        for environment in range(AXES["execution_environment"])
        for method in range(AXES["multi_sim_run_method"])
    ]
    base_rows = _run_driver(base_tree, work, cells, tag="ac12b-base")
    head_rows = _run_driver(REPO_ROOT, work, cells, tag="ac12b-head")
    assert _differences(base_rows, head_rows, cells) == []
    launched = [row for row in head_rows if row.get("command")]
    assert launched, "no cell of the T6 cut-off state built a command"
    stepped = [row for row in head_rows if (row.get("log_fields") or {}).get("stepback_record")]
    assert stepped, "the cut-off state must realize at least one step-back"
    for row in stepped:
        assert row["log_fields"]["stepback_record"]["used_step"] == 2, row["log_fields"]["stepback_record"]


def test_the_gpu_block_is_compared_for_every_adapter(command_check):
    """DR-5's GPU-guard record key is compared for every adapter the settled grid reaches.

    The key is the third adapter-owned item DR-5 names. A key regressed in ONE adapter is
    visible only if some cell of that adapter reaches the guard branch (a gpu run, srun, the
    batch method and a multi-GPU gres or gpus form), so this measures the grid's reach the way
    the reviewer's probe does: at least one cell of each coupled/standalone adapter must write
    the guard script, or the comparison would be silent about that adapter's key.
    """
    cells, _, head_rows, _, _ = command_check
    reached = {"triton": 0, "tritonswmm": 0, "swmm": 0}
    for cell, row in zip(cells, head_rows, strict=True):
        if row.get("command") and any("_gpu_bind" in path for path in row["checkpoints"]):
            reached[AXIS_VALUES["model_type"][cell["model_type"]]] += 1
    assert reached["triton"] > 0 and reached["tritonswmm"] > 0, reached


def test_ac_1_2d_the_library_path_block_is_shared(command_check):
    """``run_simulation.py`` holds ONE library-path block, shared by every launch form."""
    source = (REPO_ROOT / "src" / "hhemt" / "run_simulation.py").read_text()
    assert source.count("__MPI_LD=") == 1, "one derivation of the MPI lib dir"
    assert source.count('if [ -n "$(command -v mpicc') == 2, "the two capability guards"


def test_ac_1_2d_swmm_in_a_container_emits_the_bind_only_environment(command_check):
    """A serial-only adapter under a container spec gets APPTAINER_BIND and nothing else."""
    cells, base_rows, head_rows, _, _ = command_check
    selected = [
        index
        for index, cell in enumerate(cells)
        if AXIS_VALUES["model_type"][cell["model_type"]] == "swmm"
        and AXIS_VALUES["execution_environment"][cell["execution_environment"]] == "container"
        and AXIS_VALUES["cspec.cray_mpich_abi_module"][cell["cspec.cray_mpich_abi_module"]]
        and AXIS_VALUES["model_run_completed"][cell["model_run_completed"]] is False
    ]
    assert selected, "the grid pins no swmm container cell"
    selected = [index for index in selected if head_rows[index].get("command")]
    for index in selected:
        base, head = base_rows[index], head_rows[index]
        assert base.get("command") == head.get("command"), f"{_cell_id(cells[index])} command differs"
        command = head["command"]
        assert "APPTAINER_BIND" in command
        assert "cray-mpich-abi" not in command
        assert "APPTAINERENV_LD_LIBRARY_PATH" not in command
        assert "APPTAINER_CONTAINLIBS" not in command
        assert "srun" not in command


if __name__ == "__main__":  # pragma: no cover - manual probe
    grid = settled_grid()
    print(f"{len(grid)} cells; {len({tuple(sorted(cell)) for cell in grid})} distinct axis sets")
