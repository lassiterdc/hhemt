# %%
"""Launch, resume and completion bookkeeping for one scenario's simulation.

A scenario runs up to three models -- TRITON alone, TRITON coupled with SWMM, and SWMM
alone -- on a workstation, inside a SLURM allocation, or inside an Apptainer image.
``TRITONSWMM_run.prepare_simulation_command`` turns the analysis config into the one
``bash -lc`` command that launches a model correctly in that setting: the thread and GPU
environment, module loads, the shared-library search order, srun or mpirun wrapping, the
container wrap, and the hotstart checkpoint to resume from. The same class decides whether
a model has already finished, so a rerun skips it, and where its logs and checkpoints live.

The module-level functions resolve the model runtime-log path (``model_logfile_for``), read
the append-only per-attempt ledger the runner writes beside that log, ask SLURM for an
allocation's queue time, and parse a checkpoint's reporting step from its filename.
"""

import glob
import json
import logging
import math
import os
import re
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import IO, TYPE_CHECKING, Literal

import numpy as np

from hhemt import resume_events
from hhemt.adapters import base, registry
from hhemt.config.analysis import system_adapter_keys
from hhemt.config.hpc_system import resolve_container_spec, system_directory_bind
from hhemt.coupling_exchange import EXCHANGE_LOG_MAGIC_V2, EXCHANGE_LOG_MAGIC_V3
from hhemt.exceptions import ConfigurationError, SimulationError
from hhemt.resource_management import _parse_slurm_allocated_gpus
from hhemt.scenario import TRITONSWMM_scenario, compute_event_id_slug
from hhemt.swmm_markers import (
    CONTAINER_SWMM_SOURCE_ROOT,
    SWMM_COMPLETION_MARKER,  # noqa: F401 -- re-export: callers read it through this module
    SWMM_ERROR_MARKER,  # noqa: F401 -- re-export: callers read it through this module
    producer_check,
)
from hhemt.triton_cfg import triton_cfg_settings

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)


# ``SWMM_COMPLETION_MARKER`` and ``SWMM_ERROR_MARKER`` are IMPORTED above, not declared here:
# ``hhemt.swmm_markers`` is their ONE home, and this import keeps
# ``run_simulation.SWMM_COMPLETION_MARKER`` resolving for every caller that reads them
# through this module. Do not re-declare the literals below -- a second copy is the drift
# this consolidation removed.


#: Source roots whose producer drift has already been reported. The CHECK is memoised (one
#: ``stat`` per call after the first, via ``swmm_markers.producer_check``) but the WARNING is
#: emitted once per process per root: a drifted producer is a standing fact about third-party
#: source, not a per-run event, and a resumed campaign would otherwise repeat it per event.
_SWMM_PRODUCER_WARNED: set[str] = set()


def _warn_if_swmm_producer_drifted(
    source_root: Path | str = CONTAINER_SWMM_SOURCE_ROOT,
) -> tuple[str, ...] | None:
    """Warn once per process when the SWMM source behind a run no longer prints a literal this
    toolkit's completion verdict reads.

    Called from ``model_run_completed``'s ``model_type == "swmm"`` arm -- the ONE
    standalone-SWMM verdict site -- so the check reaches the program whose log is being read.
    ``hhemt.swmm_markers.producer_check`` memoises the file read, so all but the first call
    cost one ``stat``.

    Returns ``None`` when no source tree was retained, ``()`` when both literals are present,
    and the missing literals otherwise. Returning the verdict rather than only logging it is
    what lets a test assert this without capturing log records.
    """
    missing = producer_check(source_root)
    if not missing:
        return missing
    key = os.fspath(source_root)
    if key in _SWMM_PRODUCER_WARNED:
        return missing
    _SWMM_PRODUCER_WARNED.add(key)
    logger.warning(
        "model_run_completed: the standalone SWMM source tree at %s does not print %s, which "
        "this toolkit reads to decide a `swmm` run completed. Every such run will read "
        "INCOMPLETE until the literal and the configured SWMM tag agree again. This is drift "
        "in third-party source, not a simulation failure (see hhemt.swmm_markers).",
        source_root,
        " and ".join(repr(marker) for marker in missing),
    )
    return missing


# In-SIF default binary NAMES, used when a ContainerSpec does not pin an explicit
# `exe_in_sif` entry for the model: the container closure builds the in-SIF path as
# /opt/hhemt/bin/{name}, where the `.def` build installs the binaries.
#
# DERIVED FROM THE ADAPTER DESCRIPTORS, not typed here. A name that carries an adapter key is
# generated from the registry (DR-3), and the name itself is a property of the solver's build:
# each adapter declares `in_sif_executable` on the descriptor it returns. The table stays
# module-level and keyed because `tests/test_default_exe_names_match_recipe_installs.py`
# cross-checks it against what every shipped image recipe installs, which keeps the fallback
# name and the recipe from drifting. An adapter whose solver is not in the cluster SIF (the HEC-RAS stages run in
# images named by digest) declares no name and has no entry.
_DEFAULT_EXE_NAME: dict[str, str] = {
    key: registry.descriptor(key).in_sif_executable
    for key in registry.ADAPTER_MODULES
    if registry.descriptor(key).in_sif_executable
}


def container_executable(
    run,
    host_executable: Path | str | None,
    *,
    in_sif_key: str,
    in_sif_default: str,
    output_dir: Path | None,
) -> str:
    """The executable a launch stage names, closed over the container when one is used.

    The container host environment is the core's (DR-5), and so is this closure: it reads the
    run's execution environment, resolves the per-architecture SIF and spells the
    ``apptainer exec`` form. The ADAPTER supplies the three facts only it owns -- its key (for
    a pinned ``exe_in_sif`` entry), its in-SIF fallback name, and the host output directory it
    writes outside the analysis tree (``None`` for an adapter that writes none).
    """
    text = "" if host_executable is None else str(host_executable)
    if run._analysis.cfg_analysis.execution_environment != "container":
        return text
    cspec = resolve_container_spec(run._analysis.cfg_hpc_system)
    if cspec is None:
        return text
    exe_in_sif = cspec.exe_in_sif.get(in_sif_key) or f"/opt/hhemt/bin/{in_sif_default}"
    # Per-arch SIF resolution (one image per GPU architecture): resolve THIS row's arch
    # (gpu_hardware) from its (member) partition and pick the matching image by resolving its
    # identity under container.sif_root -- there is no pointer map and no fallback. Key is
    # gpu_hardware ("a100"/"a6000") -- the same namespace resolve_gpu_target[0] returns.
    from hhemt.config.hpc_system import resolve_gpu_target
    from hhemt.sif.identity import resolve_sif

    resolve_gpu_target(run._analysis.cfg_hpc_system, run._analysis.cfg_analysis.hpc_ensemble_partition)
    sif = resolve_sif(
        cspec.sif_root, run._analysis._sif_identity_for(run._analysis.cfg_analysis.hpc_ensemble_partition)
    )
    gpu = f"{cspec.gpu_flag} " if (run._analysis.cfg_analysis.run_mode == "gpu" and cspec.gpu_flag) else ""
    extra = (" ".join(cspec.extra_exec_args) + " ") if cspec.extra_exec_args else ""
    # Why container runs once produced zero output: TRITON derives its output base dir from
    # argv[0] two directory levels up (config_utils get_root_dir). In-SIF the exe is
    # /opt/hhemt/bin/{exe} -> two-up = /opt/hhemt INSIDE the read-only SIF, so the relative
    # output_folder write silently fails (native runs .../sims/<evt>/build/{exe} -> two-up =
    # the writable sim dir). Bind the host scenario output dir onto the in-SIF
    # {project_dir}/{out_dir} so output lands on the writable host fs. An adapter that writes
    # no output directory of its own (the standalone SWMM model, whose exe writes the .rpt and
    # .out it is handed) passes ``None`` and gets no bind.
    #
    # The dir is MODEL-KEYED and must stay so: _generate_TRITON_cfg writes
    # output_folder="out_triton" while _generate_TRITON_SWMM_cfg writes
    # output_folder="out_tritonswmm" (scenario.py). output_folder is the ONLY relative path in
    # either generated cfg -- DEM/MANNINGS/HYDROGRAPH/HYDO_SRC_LOC/EXTBC are absolute and
    # already inside the APPTAINER_BIND closure (cspec.binds + system_directory_bind +
    # {analysis_dir}:{analysis_dir}), so this one keyed entry is the complete bind map.
    out_bind = ""
    if output_dir is not None:
        proj_dir = "/".join(exe_in_sif.split("/")[:-2])  # two-up from in-SIF exe = TRITON project_dir
        out_bind = f"-B {output_dir}:{proj_dir}/{output_dir.name} "
    return f"apptainer exec {gpu}{extra}{out_bind}{sif} {exe_in_sif}"


def image_stage_executable(run, stage: base.LaunchStage, model_type: str) -> str:
    """The command prefix of an image-bearing launch stage: ``apptainer exec`` over the stage's own image (DR-5).

    ``stage.image`` is the image's SHA-256, resolved to a file under ``container.sif_root`` by digest, so no path
    is configured. The core wraps such a stage whatever ``execution_environment`` says, and
    ``stage.executable`` is the executable's path INSIDE that image: the cluster SIF's ``exe_in_sif`` closure of
    :func:`container_executable` never applies to it. A cluster without a ``container`` block cannot run it, and
    preflight refuses that configuration before a launch.
    """
    from hhemt.sif.identity import resolve_solver_image

    cspec = resolve_container_spec(run._analysis.cfg_hpc_system)
    if cspec is None:
        raise ConfigurationError(
            field="container",
            message=(
                f"adapter {model_type!r}, launch stage {stage.name!r} runs in image {stage.image} but "
                "hpc_system_config.container is unset"
            ),
        )
    sif = resolve_solver_image(cspec.sif_root, model_type, stage.name, str(stage.image))
    gpu = f"{cspec.gpu_flag} " if (run._analysis.cfg_analysis.run_mode == "gpu" and cspec.gpu_flag) else ""
    extra = (" ".join(cspec.extra_exec_args) + " ") if cspec.extra_exec_args else ""
    return f"apptainer exec {gpu}{extra}{sif} {stage.executable}"


def run_image_stage(
    system,
    model_type: str,
    stage_name: str,
    *,
    image: str,
    executable: str,
    arguments: tuple[str, ...] = (),
    logfile: Path,
    workdir: Path,
    timeout_s: float | None = None,
) -> int:
    """Run one image-bearing stage OUTSIDE a run with the core's own wrapping, and return its exit code (DR-5).

    The provision act of an adapter whose build runs in an image (the HEC-RAS shared build) has no run to launch a
    stage through, so this is the one place that wraps such a stage: ``apptainer exec`` over the image the digest
    names under ``container.sif_root``, the cluster's apptainer module and binds, and the system and working
    directories. The stage's output goes to ``logfile``.
    """
    from hhemt.sif.identity import resolve_solver_image

    # A system built by setup_workflow carries no hpc config of its own; it is on the analysis the system is linked to.
    cspec = resolve_container_spec(
        getattr(system, "cfg_hpc_system", None) or getattr(getattr(system, "_analysis", None), "cfg_hpc_system", None)
    )
    if cspec is None:
        raise ConfigurationError(
            field="container",
            message=(
                f"adapter {model_type!r}, stage {stage_name!r} runs in image {image} but "
                "hpc_system_config.container is unset"
            ),
        )
    sif = resolve_solver_image(cspec.sif_root, model_type, stage_name, image)
    binds = [
        *cspec.binds,
        *system_directory_bind(system.cfg_system.system_directory, cspec.binds),
        f"{workdir}:{workdir}",
    ]
    extra = (" ".join(cspec.extra_exec_args) + " ") if cspec.extra_exec_args else ""
    module = f"module load {cspec.apptainer_module}; " if cspec.apptainer_module else ""
    command = (
        f'{module}export APPTAINER_BIND="{",".join(binds)}${{APPTAINER_BIND:+,$APPTAINER_BIND}}"; '
        f"apptainer exec {extra}{sif} {executable} {' '.join(arguments)}"
    )
    Path(logfile).parent.mkdir(parents=True, exist_ok=True)
    with open(logfile, "w") as handle:
        done = subprocess.run(
            ["bash", "-lc", command], stdout=handle, stderr=subprocess.STDOUT, timeout=timeout_s, check=False
        )
    return done.returncode


def record_hotstart_resume(run, model_type: str, cfg: Path, sim_start_reporting_tstep: int, *, verbose: bool) -> None:
    """Count this resume on the model log and persist the reporting step it realized.

    ``n_resumes`` is a first-class per-model-log field and is CUMULATIVE -- this increment is
    its only writer -- so the resume-sensitivity predicates that read it are correct only
    because nothing resets it. The realized step is persisted on the SAME log object, so the
    b4b same-timestep-interruption experiment is answerable from the data forever.
    """
    model_log = run._scenario.get_log(model_type)
    model_log.n_resumes.set((model_log.n_resumes.get() or 0) + 1)
    prior_tsteps = list(model_log.resume_reporting_tsteps.get() or [])
    model_log.resume_reporting_tsteps.set(prior_tsteps + [int(sim_start_reporting_tstep)])
    if verbose:
        print(f"Resuming {model_type} from hotstart: {cfg}", flush=True)


def model_logfile_name(
    model_type: str,
    event_id: str,
    analysis_id: str = "",
) -> str:
    """The ONE expression of this convention's FILENAME grammar.

    ``model_{model_type}[_{analysis_id}]evt-{event_id}.log``, where ``event_id`` is the
    STABLE slug minted by ``scenario.compute_event_id_slug`` -- the same ``evt-{event_id}``
    segment ``constants.py``'s flag-name GRAMMAR block mints for the ``_status/`` flags.

    Split out of ``model_logfile_for`` for callers that hold NO analysis object:
    ``eda/raw_byte_identity.read_sub_resume_context`` resolves a completed arm's log from
    plain directories and a member yaml, so it cannot call ``model_logfile_for`` -- and
    re-typing this string there is exactly the hand-built-duplicate drift the parent
    function's docstring records. One expression of the grammar, shared by producer and
    reader, is what makes that drift impossible rather than merely unlikely.
    """
    _prefix = f"{analysis_id}_" if analysis_id else ""
    return f"model_{model_type}_{_prefix}evt-{event_id}.log"


def _event_id_for(analysis, event_iloc: int) -> str:
    """The event's STABLE identity slug for one row of ``analysis.df_sims``.

    Path-only, following the published pattern in ``summary_paths.py`` (see
    ``analysis_summaries_complete``): projects the row onto
    ``cfg_analysis.weather_event_indices`` through the analysis's own projection helper and
    mints the slug with ``compute_event_id_slug``. No ``TRITONSWMM_scenario`` is
    instantiated, so the resolver still mutates nothing.

    An ``event_iloc`` ABSENT from ``df_sims`` raises ``ConfigurationError`` naming that iloc
    rather than leaking the pandas ``KeyError`` the projection raises. No caller in the
    current population passes an out-of-range iloc, so this is a LEGIBILITY requirement on a
    latent failure rather than a new guard: a bare ``KeyError`` raised inside a path resolver
    names neither the row nor the caller that asked for it.
    """
    try:
        indexer = analysis._retrieve_weather_indexer_using_integer_index(event_iloc)
    except KeyError as exc:
        raise ConfigurationError(
            field="analysis.weather_events_to_simulate",
            message=(
                f"event_iloc {event_iloc!r} is not a row of this analysis's df_sims, so no "
                "stable event id can be resolved for the model-log name. The model log is "
                "keyed on the event's identity rather than on its row position, which means "
                "a position with no event has no name."
            ),
            fix_hint="Pass an event_iloc taken from analysis.df_sims.index.",
        ) from exc
    return compute_event_id_slug(indexer)


def model_logfile_for(analysis, event_iloc: int, model_type: str) -> Path:
    """The analysis-level model runtime-log path for one (analysis, event, model).

    SINGLE SOURCE OF TRUTH for this naming convention. The PRODUCER
    (``run_launch_stages``, which writes each launch stage's output to this path)
    and EVERY consumer (``TRITONSWMM_run.model_run_completed``,
    ``_classify_model_log_failure``, ``report_renderers/per_analysis_summary.py``,
    ``analysis_validation.check_coupled_resume_validity``) MUST resolve through this
    function. NEVER hand-build the path.

    Why this is a free function and not just a method: a hand-built duplicate is exactly
    how ``check_coupled_resume_validity``'s replay-marker arm came to read
    ``{sim_folder}/logs/run_tritonswmm.log`` -- the vestigial ``ScenarioPaths.log_run_*``
    convention that NOTHING writes -- so its ``except Exception: continue`` fired on every
    row and the check passed VACUOUSLY on every experiment (28/28 rows skipped on
    synth_cc_resume, 2026-07-15). One expression of the convention, shared by producer and
    detector, is what makes that class of drift impossible rather than merely unlikely.

    PATH-ONLY, mirroring ``summary_paths.py``: derives from ``analysis`` + ``event_iloc``
    only and MUST NOT instantiate ``TRITONSWMM_scenario`` (whose constructor mkdir's
    ``processed/`` / ``swmm/`` / ``out_swmm/``). This is what lets a read-only validator
    resolve the path without mutating the tree.

    .. warning::
       It DOES need one projection off ``analysis`` -- ``df_sims`` /
       ``_retrieve_weather_indexer_using_integer_index`` (see ``_event_id_for``) -- because
       the name is derived from the event's identity. A duck-typed analysis stub must carry
       that projection; the stub supplies the weather INDEXERS, and this module remains the
       only place the filename grammar is written.

    The file this resolves to holds the CURRENT launch attempt only. ``run_launch_stages`` moves an
    earlier attempt's log to the numbered sibling ``{name}.attempt{N}`` before a new attempt writes
    (``_set_aside_earlier_attempt_log``), so a consumer reading this path never reads an earlier
    attempt's completion or failure lines. No toolkit-written line reaches this file -- the runner's
    ``Command:`` line and the ``Resuming ... from hotstart`` notice go to the RUNNER's stderr, not
    here; the file carries only the model subprocess's own stdout/stderr.

    NAMING CONVENTION -- keyed on the event's STABLE IDENTITY, never on its row position
    (empirically ``model_tritonswmm_member_gpu_0_r1_evt-event.2019-09-06.log`` on a synth
    resume arm -- note the segment is the full ``analysis_id``, NOT ``member{N}``):
    - Sensitivity member:
      ``{master_analysis_dir}/logs/sims/model_{model_type}_{analysis_id}_evt-{event_id}.log``
    - Regular analysis:
      ``{simlog_directory}/model_{model_type}_evt-{event_id}.log``

    ``event_id`` is ``compute_event_id_slug`` of the row's weather indexers -- the same
    ``evt-{event_id}`` segment the ``_status/`` completion flags carry (``constants.py``'s
    flag-name GRAMMAR block), and the same key a scenario directory uses. THE ROW ORDINAL
    USED TO BE THE KEY, and that made three durable record families change hands between
    events on any insert / delete / reorder of the events CSV: this log, its
    ``_walltime`` ledger and its ``_resume_events`` ledger, both DERIVED from this file's
    stem and therefore re-keyed by the same expression. A record now follows its EVENT
    rather than its slot, and no identity marker has to be written into any of the three.
    """
    log_dir = analysis.analysis_paths.simlog_directory
    analysis_id = ""
    if getattr(analysis.cfg_analysis, "is_experiment_member", False):
        analysis_id = str(analysis.cfg_analysis.analysis_id)
        # Derive the MASTER analysis dir STRUCTURALLY, from this sub's own analysis_dir.
        # A sub's dir is always `{master_analysis_dir}/members/{analysis_id}` (single
        # writer: TRITONSWMM_sensitivity_analysis, whose __init__ sets `members_dir` and
        # whose _create_members places each member under it; du_sentinels._infer_scope
        # detects the same two-level convention via parent.name == "members"), so
        # `.parent.parent` IS the master analysis_dir and this expression equals the
        # master's `analysis_paths.simlog_directory` (`{analysis_dir}/logs/sims`, set in
        # TRITONSWMM_analysis.__init__) by construction.
        #
        # DO NOT restore the previous `experiment_cfg_yaml.parent / "logs" / "sims"`
        # form. `experiment_cfg_yaml` is the USER'S config-file path
        # (_create_members assigns it experiment.analysis_config_yaml), so
        # that form anchored the model logs to an arbitrary directory that
        # `run(from_scratch=True)`'s fast_rmtree(analysis_dir) does not cover. Empirically
        # (Rivanna, 2026-08-01, synth_cc_resume_triton): the wipe ran, out_triton/ was
        # emptied, and 28/28 week-stale `Simulation ends` logs survived in the platformdirs
        # cache -- so model_run_completed's raw-marker fallback reported every sim complete,
        # all 28 sims skipped execution, and 168 process_* rules died on a missing
        # performance/ dir. The docstring above ALREADY specified {master_analysis_dir};
        # this restores agreement between the spec and the code.
        #
        # Deliberately NO fallback to the old location here. A fallback would silently
        # re-admit the stale-evidence skip this fixes. The one place a fallback IS correct
        # is eda/raw_byte_identity.py, which reads historical completed arms and gates
        # nothing.
        log_dir = analysis.analysis_paths.analysis_dir.parent.parent / "logs" / "sims"
    return log_dir / model_logfile_name(model_type, _event_id_for(analysis, event_iloc), analysis_id)


def walltime_ledger_for(model_logfile: Path) -> Path:
    """The append-only per-attempt wall-time and queue-time ledger of one sim's model log."""
    return model_logfile.parent / "_walltime" / f"{model_logfile.stem}.jsonl"


def stage_record_for(model_logfile: Path) -> Path:
    """The record of which launch stages the model log holds."""
    return model_logfile.with_name(f"{model_logfile.name}.stages")


_ATTEMPT_INFIX = ".attempt"


def attempt_log_for(model_logfile: Path, number: int) -> Path:
    """Where the model log of earlier attempt ``number`` is kept."""
    return model_logfile.with_name(f"{model_logfile.name}{_ATTEMPT_INFIX}{number}")


def _attempt_numbers(model_logfile: Path) -> list[int]:
    """The numbers of the earlier-attempt logs present beside ``model_logfile``, ascending."""
    prefix = f"{model_logfile.name}{_ATTEMPT_INFIX}"
    suffixes = (p.name[len(prefix) :] for p in model_logfile.parent.glob(f"{glob.escape(prefix)}*"))
    return sorted(int(s) for s in suffixes if s.isdigit())


def model_log_family(model_logfile: Path) -> list[Path]:
    """Every file of one model log's family: what has to go when the sim starts over.

    The log, each earlier attempt's log that is present, the stage record, the wall-time ledger and
    the resume-event ledger. All but the attempt logs are named whether or not they exist.
    """
    return [
        model_logfile,
        *(attempt_log_for(model_logfile, n) for n in _attempt_numbers(model_logfile)),
        stage_record_for(model_logfile),
        walltime_ledger_for(model_logfile),
        resume_events.ledger_path_for(model_logfile),
    ]


def model_logs_matching(log_dir: Path, stem_pattern: str) -> list[Path]:
    """The model logs in ``log_dir`` that have any family file and whose stem matches ``stem_pattern``.

    A log is listed whether or not it exists: the runner appends queue time to the wall-time ledger
    before the first launch creates the log.
    """
    any_log = log_dir / "any.log"
    ledger_dirs = (walltime_ledger_for(any_log).parent, resume_events.ledger_path_for(any_log).parent)
    stems = {p.name.rpartition(".log")[0] for p in log_dir.glob(f"{stem_pattern}.log*")}
    stems.update(p.stem for d in ledger_dirs for p in d.glob(f"{stem_pattern}.jsonl"))
    return [log_dir / f"{stem}.log" for stem in sorted(stems)]


def read_walltime_ledger_total_s(model_logfile: Path) -> float | None:
    """Sum the append-only per-attempt wall-time ledger written by run_simulation_runner at
    each sim-finalize. Returns the total wall seconds across ALL attempts of a (possibly
    resumed) sim, or None when the ledger is absent (caller falls back to the perf-summary
    total). The ledger is the ONLY kill-survivable per-attempt wall source — the perf files
    and sim_run_time_minutes are overwrite-prone (see the runner's ledger comment)."""
    import json as _json

    p = walltime_ledger_for(model_logfile)
    if not p.exists():
        return None
    total = 0.0
    try:
        for line in p.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            total += float(_json.loads(line).get("wall_s", 0.0) or 0.0)
    except (OSError, ValueError):
        return None
    return total


def probe_slurm_planned_seconds(jobid: str) -> float | None:
    """This allocation's SLURM queue ('Planned') time in seconds, or None if unobtainable.

    Called ONCE per sim allocation, at worker start, when the job is RUNNING -- which is
    what makes the value final (a job that has STARTED necessarily has a Start, so Planned
    cannot still move) and what makes the scontrol fallback viable (slurmctld has not yet
    aged the record out per MinJobAge).

    Two paths, first success wins:
      1. `sacct --format=Planned` -- the field directly, no arithmetic. Queries slurmdbd,
         whose reachability FROM A COMPUTE NODE is site policy, not a SLURM guarantee.
      2. `scontrol show job` SubmitTime/StartTime -- queries slurmctld, which every compute
         node must reach for the job to be running at all. Both timestamps are local-time
         `%Y-%m-%dT%H:%M:%S` with no offset, so subtracting them is offset-free PROVIDED
         both are taken from the same command output, which they are.

    Returns None -- never 0.0 -- on any failure. The distinction is load-bearing all the way
    to the rendered table: 0.0 asserts the sim did not wait, None says it was not measured,
    and the report renders them differently (metadata.py's em-dash vs a numeral).
    """
    import subprocess as _sp

    def _hms_to_s(text: str) -> float | None:
        # Planned renders as [DD-]HH:MM:SS.
        text = text.strip()
        if not text:
            return None
        days = 0
        if "-" in text:
            d, _, text = text.partition("-")
            days = int(d)
        parts = text.split(":")
        if len(parts) != 3:
            return None
        h, m, s = (float(p) for p in parts)
        return days * 86400.0 + h * 3600.0 + m * 60.0 + s

    try:
        out = _sp.run(
            ["sacct", "-X", "-j", str(jobid), "--format=Planned", "-P", "-n"],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if out.returncode == 0:
            val = _hms_to_s(out.stdout.splitlines()[0] if out.stdout.splitlines() else "")
            if val is not None:
                return val
    except (OSError, ValueError, _sp.SubprocessError):
        pass

    try:
        out = _sp.run(
            ["scontrol", "show", "job", str(jobid)],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if out.returncode == 0:
            import re as _re
            from datetime import datetime as _dt

            found = dict(_re.findall(r"(SubmitTime|StartTime)=(\S+)", out.stdout))
            if "SubmitTime" in found and "StartTime" in found:
                fmt = "%Y-%m-%dT%H:%M:%S"
                delta = _dt.strptime(found["StartTime"], fmt) - _dt.strptime(found["SubmitTime"], fmt)
                return max(0.0, delta.total_seconds())
    except (OSError, ValueError, _sp.SubprocessError):
        pass

    return None


def read_queue_ledger_seconds(model_logfile: Path) -> tuple[float | None, str, dict[str, float]]:
    """Queue-time totals from the same append-only ledger `read_walltime_ledger_total_s` reads.

    Returns `(total_seconds_or_None, coverage, by_jobid)`:
      * total  -- the sum across every allocation that recorded a queue row, or None when
                  NO row carries `queue_s` (a tree written before the runner recorded
                  queue time, or 1_job_many_srun_tasks, where the capture is deliberately
                  absent). None is NOT zero; see the probe.
      * coverage -- "k/n", k = allocations with a queue row, n = allocations seen (counted
                  from `wall_s` rows plus queue rows, deduplicated on slurm_jobid). A tree
                  that resumed across the point where queue capture began reports e.g.
                  "2/5", so a PARTIAL total is legible as partial rather than passing as
                  complete -- a bare total cannot distinguish "summed 5 of 5" from "summed
                  2 of 5".
      * by_jobid -- per-allocation queue seconds, so the report can show each SLURM row its
                  OWN wait rather than repeating the sim total across every row of a
                  resumed sim (which would read as each allocation having waited the total).
    """
    import json as _json

    p = walltime_ledger_for(model_logfile)
    if not p.exists():
        return (None, "0/0", {})
    by_jobid: dict[str, float] = {}
    seen: set[str] = set()
    try:
        for line in p.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            rec = _json.loads(line)
            jid = str(rec.get("slurm_jobid") or "")
            if jid:
                seen.add(jid)
            if rec.get("queue_s") is not None and jid:
                by_jobid[jid] = float(rec["queue_s"])
    except (OSError, ValueError):
        return (None, "0/0", {})
    if not by_jobid:
        return (None, f"0/{len(seen)}", {})
    return (sum(by_jobid.values()), f"{len(by_jobid)}/{len(seen)}", by_jobid)


def read_attempt_index_by_jobstep(model_logfile: Path) -> dict[str, int]:
    """`{f"{slurm_jobid}.{slurm_step_id}": attempt}` from the same append-only ledger.

    The user's ask is a row per resume, numbered. That row ALREADY EXISTS in the SLURM
    efficiency table and is already joined to its simulation -- measured on the delivered
    generation, a resumed sim is ONE allocation carrying several srun STEPS (28 sims,
    `n_resumes: 3`, 18 allocations with 4 steps and 10 with 5, totalling the 122 sim rows).
    What is missing is only the label. So this returns a LABEL index, not new capture:
    `run_simulation_runner` already appends `slurm_jobid` and `slurm_step_id` alongside
    `attempt` on every attempt, and the efficiency CSV's `JobID` column is exactly
    `{jobid}.{step}` -- so the two join directly, with no heuristic and no ordering
    assumption.

    Keyed on the FULL job-step id rather than on the allocation, because the allocation is
    shared by every attempt of the sim; keying on it would label all four rows identically
    and reintroduce the "a per-sim figure no attempt experienced" error the queue-time note
    already warns about.

    Coverage is strictly better than the queue ledger's: the `wall_s` row is appended on
    every attempt regardless of `multi_sim_run_method`, whereas the `queue_s` row is
    `batch_job`-only. A row whose `slurm_step_id` is null (a pre-capture tree, or a local
    run) is SKIPPED rather than keyed on a bare allocation id -- an unlabelled row is
    correct, a wrongly-labelled one is not.

    Returns `{}` on any read or parse failure, so a damaged ledger degrades to today's
    unlabelled rendering instead of to a partial index that would mislabel some rows.
    """
    import json as _json_a

    p = walltime_ledger_for(model_logfile)
    if not p.exists():
        return {}
    out: dict[str, int] = {}
    try:
        for line in p.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            rec = _json_a.loads(line)
            if rec.get("attempt") is None:
                continue
            jid = str(rec.get("slurm_jobid") or "")
            step = rec.get("slurm_step_id")
            if not jid or step is None or str(step) == "":
                continue
            out[f"{jid}.{step}"] = int(rec["attempt"])
    except (OSError, ValueError, TypeError):
        return {}
    return out


def failed_write_resume_message(f_step: int, n_step: int, failed_replay: bool) -> str:
    """The picker's message when it resumes at a checkpoint F whose snapshot write FAILED.

    ``failed_replay`` is the value the launch writes into F's cfg (`set_swmm_snapshot_failed_replay`),
    so the message states what the solver will do with the cfg it is actually given.
    """
    then = (
        "the solver replays the SWMM exchange history there (swmm_snapshot_failed_replay) and continues."
        if failed_replay
        else "the solver stops there with its write-failed error."
    )
    return (
        f"Snapshot at checkpoint {f_step} failed to write (below unusable checkpoint {n_step}); "
        f"resuming at checkpoint {f_step}, where {then}"
    )


#: The solver's refusal when the exchange-replay side-file ends before the checkpoint a coupled resume
#: asked for (``position_exchange_log`` in the solver's ``swmm_triton.h``). It prints two lines, the
#: break falling before the first figure, and it prints both times with the default stream precision
#: (six significant digits, so a million seconds reads ``1.0368e+06``). Builds 3a832f7 and b3820a44 word
#: the first half ``replayed up to {cum} s`` and later builds ``reached t={cum} s``, so the pattern
#: anchors on the line's own tail, ``{cum} s but checkpoint_id requires {Y} s``, and takes both figures
#: from it whatever the wording before the first one. Deliberately NOT keyed on the sentence that
#: follows, "Re-run this coupled simulation from a clean start": the solver's missing-side-file and
#: bad-header refusals end with it too, and neither carries a time to decide on.
_EXCHANGE_REPLAY_REFUSAL_MARKER = "Exchange-replay side-file is incomplete for this checkpoint"
_EXCHANGE_REPLAY_REFUSAL_RE = re.compile(r"\s(?:t=)?([0-9][^\s]*) s but checkpoint_id requires ([0-9][^\s]*) s")


def parse_exchange_replay_refusal(text: str) -> tuple[float, float] | None:
    """The ``(reached_s, required_s)`` times of the solver's incomplete-side-file refusal, or None.

    ``reached_s`` is how far the side-file's records run and ``required_s`` is the simulated time of
    the checkpoint the resume asked for. Returns None for any text that is not this refusal, and for
    a refusal whose figures do not parse: a coverage time that cannot be read is not evidence to
    rearrange a checkpoint directory on.
    """
    marker_at = text.find(_EXCHANGE_REPLAY_REFUSAL_MARKER)
    match = _EXCHANGE_REPLAY_REFUSAL_RE.search(text, marker_at) if marker_at >= 0 else None
    if match is None:
        return None
    try:
        return float(match.group(1)), float(match.group(2))
    except ValueError:
        return None


#: The solver's own ``EPS`` for the exchange-replay coverage test (``swmm_triton.h`` line 3109 at the
#: pinned build). Its refusal is ``cum < up_to_time - EPS`` (line 3243), so a checkpoint at ``t`` is
#: accepted exactly when ``t <= cum + EPS``. The picker copies the tolerance; it does not choose one.
_EXCHANGE_REPLAY_EPS_S = 1e-6

#: Bytes one block of side-file records copies while the coverage is summed: the memory use is this and
#: not the file's size, which grows with the simulated length.
_EXCHANGE_REPLAY_COVERAGE_BLOCK_BYTES = 32 * 1024 * 1024


def exchange_replay_coverage_s(path: Path | str) -> float | None:
    """How far the exchange-replay side-file's whole records run, in simulated seconds, or None.

    The coverage is the sum of ``dt`` over the whole records, accumulated one record at a time in the
    file's value width (``float32`` for width 4, ``float64`` for width 8). That is how the solver's
    ``position_exchange_log`` accumulates ``cum`` in ``value_t`` (``swmm_triton.h`` lines 3103 to 3224
    at ``7ef072f4``), so the figure is the solver's own and a pairwise or widened sum would differ from
    it at rounding level. A trailing partial record is not counted.

    Returns None, and the resume picker then behaves as it did before this reader existed, for a path
    that is not a readable file, a header shorter than 12 bytes, a magic that is not
    ``EXCHANGE_LOG_MAGIC_V2`` or ``EXCHANGE_LOG_MAGIC_V3`` (whose 16-byte header carries a fourth
    ``coupling_flags`` word before the records), a V3 header shorter than 16 bytes, a value width other than 4 or 8,
    or a negative node count. A layout the toolkit does not know is never guessed at.
    """
    path = Path(path)
    try:
        size = path.stat().st_size
        if size < 12:
            return None
        magic, num_nodes, value_width = (int(v) for v in np.fromfile(path, dtype="<i4", count=3))
    except OSError:
        return None
    if magic not in (EXCHANGE_LOG_MAGIC_V2, EXCHANGE_LOG_MAGIC_V3) or value_width not in (4, 8) or num_nodes < 0:
        return None
    header_bytes = 16 if magic == EXCHANGE_LOG_MAGIC_V3 else 12
    if size < header_bytes:
        return None
    dtype = np.dtype("<f4") if value_width == 4 else np.dtype("<f8")
    n_records = (size - header_bytes) // (value_width * (1 + num_nodes))
    if n_records == 0:
        return 0.0
    records = np.memmap(path, dtype=dtype, mode="r", offset=header_bytes, shape=(n_records, 1 + num_nodes))
    block_records = max(1, _EXCHANGE_REPLAY_COVERAGE_BLOCK_BYTES // (value_width * (1 + num_nodes)))
    cum = dtype.type(0)
    for start in range(0, n_records, block_records):
        dts = np.array(records[start : start + block_records, 0], dtype=dtype)
        dts[0] = dtype.type(cum + dts[0])  # carry the running sum in value_t into this block
        cum = np.cumsum(dts, dtype=dtype)[-1]  # cumsum adds one element at a time, as the solver does
    del records
    return float(cum)


@dataclass(frozen=True)
class ExchangeReplayFallback:
    """What ``TRITONSWMM_run.fall_back_from_exchange_replay_refusal`` did to the checkpoint tree.

    ``action`` is ``"stepped_back"`` (the uncovered checkpoint cfgs in ``renamed`` were set aside and
    ``chosen_step`` is the newest covered checkpoint) or ``"fresh_start"`` (no checkpoint was covered, so
    the whole output directory moved to ``aside_dir`` and ``chosen_step`` is None). ``message`` is the
    one-sentence record for the runner log: which checkpoint was chosen and why.
    """

    action: Literal["stepped_back", "fresh_start"]
    reached_s: float
    required_s: float
    resumed_step: int
    chosen_step: int | None
    renamed: tuple[Path, ...]
    aside_dir: Path | None
    message: str


def _checkpoint_time_s(cfg: Path) -> float | None:
    """The simulated time a checkpoint cfg restarts from: its ``sim_start_time=`` line, or None."""
    for raw in cfg.read_text(errors="replace").splitlines():
        line = raw.strip()
        if line.startswith("sim_start_time="):
            try:
                return float(line.split("=", 1)[1])
            except ValueError:
                return None
    return None


def _unused_aside_path(path: Path, suffix: str) -> Path:
    """``path`` with ``suffix`` appended, numbered ``-2``, ``-3`` ... until no such path exists.

    ``Path.rename`` onto an existing name replaces it silently on POSIX, so a second set-aside in the
    same minute would destroy the first one's data.
    """
    candidate = path.with_name(path.name + suffix)
    n = 2
    while candidate.exists():
        candidate = path.with_name(f"{path.name}{suffix}-{n}")
        n += 1
    return candidate


#: The text both known PMIx ``gds/shmem2`` startup failures print, and the one the detector below matches:
#: ``PMIX_ERR_FILE_OPEN_FAILURE in file gds_shmem2.c at line ...`` (a job-private ``/tmp`` the store's backing
#: file cannot be opened in) and ``OUT-OF-RESOURCE in file gds_shmem2.c at line ...`` (a segment that cannot
#: allocate). The toolkit matches on the text rather than on a return code: a failed MPI launch exits with a
#: generic nonzero status that says nothing about which component failed.
PMIX_GDS_FAILURE_TEXT = "in file gds_shmem2.c"


def omp_thread_count(cfg_analysis) -> int:
    """The OpenMP thread count a run launches with, by run mode (1.h.2, DR-36).

    ``openmp``, ``hybrid`` and ``gpu`` runs use ``n_omp_threads``; ``serial`` and ``mpi`` runs use 1. The launch
    environment (``OMP_NUM_THREADS``), the standalone SWMM's default thread count (``swmm_thread_request``) and the
    SWMM thread checks (V24) all call this one function, so they cannot disagree about what a run mode allows.
    """
    if cfg_analysis.run_mode in ("openmp", "hybrid", "gpu"):
        return int(cfg_analysis.n_omp_threads or 1)
    return 1


def swmm_thread_request(cfg_analysis, role: str) -> int:
    """The thread count a SWMM role model REQUESTS, before SWMM's link-count clamp.

    The coupled SWMM (role ``hydraulics``) takes ``swmm_threads``. The standalone SWMM (role ``full``) takes
    ``swmm_standalone_threads`` when it is set and the run mode's OpenMP count (``omp_thread_count``) otherwise.
    """
    if role == "hydraulics":
        return int(cfg_analysis.swmm_threads)
    if role == "full":
        explicit = cfg_analysis.swmm_standalone_threads
        return int(explicit) if explicit is not None else omp_thread_count(cfg_analysis)
    raise ValueError(f"role {role!r} takes no SWMM thread count; expected 'hydraulics' or 'full'")


def triton_launch_env(cfg_analysis, cfg_hpc_system, run_mode: str, *, cray: bool = False) -> tuple[dict, dict]:
    """The environment the TRITON launch adds for the TRITON settings that are config fields.

    Returns ``(env, settings)``: ``env`` maps each exported variable to its value (a field left at its default
    exports nothing, except the MPI NIC policy, which keeps the toolkit's BLOCK for MPI and hybrid runs), and
    ``settings`` is the cfg-side record. A GPU-aware MPI on a run that uses no GPU is refused earlier, when the two
    configs are validated (``validation.validate_analysis_config``). A run with no HPC system config (a local run)
    launches as one whose HPC config holds its defaults: no machine variable is exported.
    """
    env: dict[str, str] = {}
    if cfg_hpc_system is None:
        gpu_aware_mpi, nic, hsa_xnack, cuda_managed_force_device_alloc, pmix_gds = False, None, None, None, None
    else:
        gpu_aware_mpi = cfg_hpc_system.gpu_aware_mpi
        nic = cfg_hpc_system.mpich_ofi_nic_policy
        hsa_xnack = cfg_hpc_system.hsa_xnack
        cuda_managed_force_device_alloc = cfg_hpc_system.cuda_managed_force_device_alloc
        pmix_gds = cfg_hpc_system.pmix_gds
    if gpu_aware_mpi and cray:
        env["MPICH_GPU_SUPPORT_ENABLED"] = "1"
    if nic is not None:
        env["MPICH_OFI_NIC_POLICY"] = nic
    elif run_mode in ("mpi", "hybrid"):
        env["MPICH_OFI_NIC_POLICY"] = "BLOCK"
    for name, value in (
        ("HSA_XNACK", hsa_xnack),
        ("CUDA_MANAGED_FORCE_DEVICE_ALLOC", cuda_managed_force_device_alloc),
    ):
        if value is not None:
            env[name] = "1" if value else "0"
    if pmix_gds is not None:
        env["PMIX_MCA_gds"] = pmix_gds
    for name, flag in (
        ("KOKKOS_PRINT_CONFIGURATION", cfg_analysis.TRITON_kokkos_print_configuration),
        ("KOKKOS_DISABLE_WARNINGS", cfg_analysis.TRITON_kokkos_disable_warnings),
        ("KOKKOS_TUNE_INTERNALS", cfg_analysis.TRITON_kokkos_tune_internals),
    ):
        if flag:
            env[name] = "1"
    for name, value in (
        ("KOKKOS_TOOLS_LIBS", cfg_analysis.TRITON_kokkos_tools_libs),
        ("KOKKOS_TOOLS_ARGS", cfg_analysis.TRITON_kokkos_tools_args),
    ):
        if value is not None:
            env[name] = value
    env.update(cfg_analysis.TRITON_extra_env)
    return env, triton_cfg_settings(cfg_analysis, cfg_hpc_system)


def _pmix_cause(matched_line: str) -> str:
    """The cause sentence for the matched ``gds/shmem2`` failure line, naming only what that line shows."""
    if "PMIX_ERR_FILE_OPEN_FAILURE" in matched_line:
        return (
            "PMIx could not open the backing file of its shared-memory data store (gds/shmem2), which\n"
            "         happens on a cluster whose job-private /tmp holds no file it can open."
        )
    if "OUT-OF-RESOURCE" in matched_line:
        return (
            "PMIx could not allocate the shared-memory segment of its data store (gds/shmem2),\n"
            "         which the matched line reports as OUT-OF-RESOURCE."
        )
    return "PMIx could not start its shared-memory data store (gds/shmem2), as the matched line reports."


class PMIxSharedMemoryError(SimulationError):
    """A solver launch failed because PMIx's ``gds/shmem2`` store could not start.

    Raised by ``raise_if_pmix_gds_failure`` when a failed solver's log carries
    ``PMIX_GDS_FAILURE_TEXT``. Rivanna has hit the ``PMIX_ERR_FILE_OPEN_FAILURE`` form: a job-private ``/tmp``
    leaves the store's backing file unopenable, and the ranks die at startup. The ``OUT-OF-RESOURCE`` form
    is a segment that cannot allocate. The message states the cause the matched line shows and no other.
    The toolkit exports ``PMIX_MCA_gds=hash`` only when the HPC system config sets ``pmix_gds: hash``, so a
    profile that omits the field launches unchanged and meets this error. The message names the log, the
    matched line, the cause and the edit that fixes it.

    Attributes
    ----------
    matched_line : str
        The solver-log line that carried ``PMIX_GDS_FAILURE_TEXT``, stripped.
    """

    def __init__(self, event_iloc: int, model_type: str, logfile: Path | None, matched_line: str):
        super().__init__(event_iloc, model_type, logfile)
        self.matched_line = matched_line
        self.args = (
            f"{self.args[0]}\n"
            f"  Matched log line: {matched_line}\n"
            f"  Cause: {_pmix_cause(matched_line)}\n"
            "  Fix: add 'pmix_gds: hash' to the HPC system config passed as --hpc-system-config, then rerun.\n"
            "       'hash' makes PMIx use a store that needs no shared-memory file or segment. The\n"
            "       analysis must pin a toolkit that contains the pmix_gds field (set hhemt_sha to a\n"
            "       commit that reads it); an older toolkit rejects the key as unknown.\n"
            "  See: docs/how-to/diagnosing-a-failed-run.md, 'The solver log names gds/shmem2'.",
        )


def raise_if_pmix_gds_failure(logfile: Path | None, *, event_iloc: int, model_type: str) -> None:
    """Raise ``PMIxSharedMemoryError`` when the solver log at ``logfile`` carries the PMIx text.

    Call it for a solver that already failed. It returns silently when the log is missing,
    unreadable or free of the text, so a failure with any other cause keeps its own handling.
    The log is streamed line by line and the scan stops at the first match, because a solver
    log can be large. The error carries that matched line.
    """
    if logfile is None or not logfile.is_file():
        return
    try:
        with open(logfile, errors="replace") as handle:
            for line in handle:
                if PMIX_GDS_FAILURE_TEXT in line:
                    raise PMIxSharedMemoryError(event_iloc, model_type, logfile, line.strip())
    except OSError:
        return


def raise_if_failed_solver_exit_names_pmix(
    returncode: int, logfile: Path | None, *, event_iloc: int, model_type: str
) -> None:
    """Run the PMIx detector for a solver that exited non-zero, and for no other exit.

    A solver that exited 0 never raises, even when its log quotes the PMIx text, because the
    text in a log of a completed run is not a failure. This is the check ``finalize_sim`` makes
    after the solver's process has been waited on.
    """
    if returncode != 0:
        raise_if_pmix_gds_failure(logfile, event_iloc=event_iloc, model_type=model_type)


class TRITONSWMM_run:
    """Launch and completion surface for one scenario's simulations.

    Bound to one ``TRITONSWMM_scenario`` and its analysis. Builds each model's launch
    command (``prepare_simulation_command``), decides whether a model already completed
    (``model_run_completed``), locates raw outputs, performance files and hotstart
    checkpoints, prunes checkpoints for a deterministic resume, and drives the optional
    mid-run kill the multi-resume harness uses.
    """

    def __init__(self, scenario: "TRITONSWMM_scenario") -> None:
        self._scenario = scenario
        self._analysis = scenario._analysis
        self.weather_event_indexers = scenario.weather_event_indexers
        # The coupled snapshot step-back taken by the last prepare_simulation_command call, or
        # None. Written by adapters/tritonswmm.py's pick_resume_cfg_past_unusable_snapshot, read by
        # the runner.
        self.stepback_record: dict | None = None

    @property
    def _triton_swmm_raw_output_directory(self):
        """Directory containing raw TRITON outputs from the TRITON-SWMM coupled model."""
        raw_type = self._analysis.cfg_analysis.TRITON_raw_output_type
        out_dir = self._scenario.scen_paths.out_tritonswmm
        if out_dir is not None and out_dir.exists():
            raw_dir = out_dir / raw_type
            if raw_dir.exists() and any(raw_dir.iterdir()):
                return out_dir
        # Fallback for legacy directory structure
        fallback = self._scenario.scen_paths.sim_folder / "output"
        if fallback.exists():
            raw_dir = fallback / raw_type
            if raw_dir.exists() and any(raw_dir.iterdir()):
                return fallback
        return out_dir if out_dir is not None else fallback

    def _analysis_level_model_logfile(self, model_type: str) -> Path:
        """Return the analysis-level model runtime-log path for this scenario.

        Thin delegate to the module-level ``model_logfile_for`` free function, which is
        the SINGLE SOURCE OF TRUTH for this convention (read its docstring before
        touching either). Retained as a method because ``TRITONSWMM_run`` is the
        producer-side call surface (``prepare_simulation_command`` writes through it,
        ``model_run_completed`` / ``_classify_model_log_failure`` read through it) and
        several tests patch it by name.
        """
        return model_logfile_for(self._analysis, self._scenario.event_iloc, model_type)

    def _hotstart_cfg_dir(self, model_type: str) -> Path | None:
        """Directory of this run's ``config_NNNN.cfg`` checkpoints for ``model_type``, or None.

        The per-solver answer is the adapter's (it owns which output directory it writes), and
        this delegate is the run-level read surface the kill watcher and the exchange-replay
        fallback keep using. It compares no key.
        """
        return registry.get(model_type).hotstart_cfg_dir(self)

    def raw_triton_output_dir(self, model_type: str = "tritonswmm"):
        """Directory containing raw TRITON binary output files (H, QX, QY, MH).

        ``model_type`` names the adapter whose own per-scenario output directory holds them;
        the adapter declares that directory (DR-6), so this method compares no key.

        Returns
        -------
        Path
            Directory containing raw TRITON outputs
        """
        raw_type = self._analysis.cfg_analysis.TRITON_raw_output_type

        root = registry.get(model_type).output_dir(self)
        if root is None:
            # Fallback for legacy directory structure
            root = self._scenario.scen_paths.sim_folder / "output"

        raw_dir = root / raw_type
        if raw_dir.exists() and any(raw_dir.iterdir()):
            return raw_dir
        return root

    @property
    def sim_run_completed(self):
        """Legacy completion check for the coupled TRITON-SWMM model."""
        return self.model_run_completed("tritonswmm")

    def _coupled_swmm_report_finalized(self, model_type: str) -> bool:
        """Whether this scenario's own terminal artifact for ``model_type`` is finalized.

        ``model_run_completed`` ANDs its verdict with this gate, so a completion marker alone can
        never certify a run whose outputs are missing or truncated. Which artifact is decided by
        the adapter's DESCRIPTOR, not by a key comparison: the standalone SWMM adapter (network
        only) is judged on its report; the TRITON-only adapter (surface products only) on its log
        marker AND this scenario's ``performance.txt``; a coupled adapter on the coupled SWMM
        hydraulics report.
        """
        descriptor = registry.descriptor(model_type)
        if descriptor.is_coupled:
            # Coupled completion is detected from the TRITON "Simulation ends" marker, which does
            # NOT prove the coupled SWMM report was written. A resumed (or crashed / early-exited)
            # coupled run can leave a 0-byte or truncated hydraulics.rpt; requiring it to be
            # finalized and error-free converts a silent bad output into a RETRIABLE failure.
            rpt = self._scenario.scen_paths.swmm_hydraulics_rpt
            if rpt is None or not rpt.exists():
                return False
            from hhemt.swmm_output_parser import rpt_is_complete

            return rpt_is_complete(rpt)

        if descriptor.accepts_input(base.ScenarioInput.SURFACE_PRODUCTS):
            # TRITON-only writes no rpt, so its terminal artifact is the run log's `Simulation
            # ends` marker -- the same evidence the fallback scan uses. Checking it HERE is what
            # stops a stale True certifying a LATER failure: a scenario that ran successfully once
            # and then crashed on a hotstart resume, a retry, or a force-rerun would otherwise
            # return True from the cached field forever, with no dishonest marker involved.
            log_file = self._analysis_level_model_logfile(model_type)
            if not log_file.exists():
                return False
            if "Simulation ends" not in log_file.read_text(errors="replace"):
                return False
            # SECOND conjunct, and it is about ARTIFACT EVIDENCE, not about completion: the marker
            # goes False when a LATER exec crashed, and the artifact goes False when a marker has
            # outlived the outputs it describes. `out_triton/performance.txt` is hereby a LIVE
            # COMPLETION PREDICATE, not an output, and MUST NEVER be added to a reclaim allowlist.
            # Why that survives the reclaim BY CONSTRUCTION is stated ONCE, beside the constant it
            # depends on, in process_simulation.py's `_CLEAR_RAW_DELETE_SUBDIRS` comment block.
            perf_file = self.performance_file(model_type=model_type)
            if not perf_file.exists():
                logger.warning(
                    "model_run_completed: the %s log at %s carries the completion marker but this "
                    "scenario's %s is absent. Both are keyed on the SAME stable event identity, so "
                    "this is not another event's marker: the marker survived without the outputs it "
                    "describes. Reporting NOT complete so the simulation runs. Suspect an "
                    "output_folder / scen_paths.out_triton disagreement, a file-level reclaim "
                    "added under out_triton/, or a failed rank-0 write (TRITON's ofstream is "
                    "unchecked, so a full disk or a bad path prints Simulation ends anyway).",
                    model_type,
                    log_file,
                    perf_file,
                )
                return False
            return True

        # Standalone SWMM: its own artifact, and BOTH conjuncts are load-bearing. The terminal
        # marker alone is NOT sufficient -- SWMM writes `Analysis ended on` at swmm_report()
        # whether or not the analysis produced anything -- and both facts come from ONE pass in
        # rpt_status, which owns the trailer literal and the anchored error match.
        rpt = self._scenario.scen_paths.swmm_full_rpt_file
        if rpt is None:
            return False
        from hhemt.swmm_output_parser import rpt_status

        status = rpt_status(rpt)
        return status.finalized and not status.has_errors

    def model_run_completed(self, model_type: str) -> bool:
        """Whether this scenario's ``model_type`` run completed -- the adapter's verdict.

        The per-solver evidence rule lives in the adapter's judge-completion act (DR-5): its model
        log's POSITIVE ``simulation_completed`` field first, then that solver's raw log-marker rule,
        each gated by the solver's own terminal artifact. A chain of launch stages completed only when
        EVERY stage reads COMPLETE (DR-2). This method is the scenario-level read surface every caller
        keeps using (``analysis``, ``process_simulation``, the runners), and it compares no key.
        """
        adapter = registry.get(model_type)
        return all(
            adapter.judge_completion(self, stage) is base.CompletionVerdict.COMPLETE
            for stage in range(launch_stage_count(adapter, self))
        )

    def _classify_model_log_failure(self, model_type: str) -> str:
        """Classify the failure mode of an incomplete simulation from its model log.

        Reads the analysis-level model log and searches for known SLURM failure markers. Intended
        to be called only when ``model_run_completed()`` returns False for the same model_type.

        Returns
        -------
        str
            ``"timeout"`` (SLURM wall-time kill), ``"unclassified"`` (log exists, no known
            marker) or ``"no_log"`` (the model log file does not exist).
        """
        log_file = self._analysis_level_model_logfile(model_type)

        if not log_file.exists():
            return "no_log"

        log_content = log_file.read_text(errors="replace")

        if "DUE TO TIME LIMIT" in log_content:
            return "timeout"

        return "unclassified"

    @property
    def performance_timeseries_dir(self):
        """The ``performance/`` subdirectory of the coupled model's raw output directory.

        TRITON writes its per-checkpoint performance files there. Coupled TRITON-SWMM only:
        the base is ``_triton_swmm_raw_output_directory``, and this takes no model_type.
        """
        return self._triton_swmm_raw_output_directory / "performance"

    def performance_file(self, model_type: str) -> Path:
        """Get performance.txt file for a specific model type.

        The directory is the adapter's own declared per-scenario output directory (DR-6), so this
        method compares no key. ``None`` (a switched-off model) falls back to the legacy
        ``{sim_folder}/output`` location.

        Parameters
        ----------
        model_type : str
            Which model's performance file to retrieve

        Returns
        -------
        Path
            Path to performance.txt (may not exist)
        """
        output_dir = registry.get(model_type).output_dir(self)
        if output_dir is None:
            # Fallback for legacy structure
            output_dir = self._scenario.scen_paths.sim_folder / "output"

        return output_dir / "performance.txt"

    @property
    def model_types_enabled(self):
        """Return list of enabled model types for this scenario.

        Registration order -- DR-4's page order -- filtered by the analysis's adapter list, the
        one derivation (ADR-4). This property names no key and reads no switch field itself.
        """
        return list(system_adapter_keys(self._scenario._system))

    def fall_back_from_exchange_replay_refusal(
        self,
        model_logfile: Path,
        *,
        resumed_step: int,
        model_type: str = "tritonswmm",
        stamp: str | None = None,
    ) -> ExchangeReplayFallback | None:
        """Repair the checkpoint tree after the solver refused a resume over a short exchange-replay side-file.

        THE PROBLEM. A coupled simulation killed at its wall limit or by a node loss can leave a
        checkpoint ``config_N.cfg`` whose exchange-replay side-file stops short of it. A resume
        launched at N then makes the solver abort with ``Exchange-replay side-file is incomplete for
        this checkpoint: reached t=X s but checkpoint_id requires Y s``. The resume picker reads the
        side-file's own coverage before it launches (``exchange_replay_coverage_s``) and skips every
        checkpoint it does not cover, so this refusal reaches the log only for a side-file whose bytes
        and the solver's verdict disagree, or one in a layout the picker does not read (it then picks
        the newest complete cfg whatever the side-file holds and every retry repeats the abort until
        the failure budget is spent). This method is the backstop for those cases. The refusal is the
        solver's and is not changed; this is the toolkit's side of it.

        THE RULE, applied to the model log of a resume that just ran (the log holds one attempt's text:
        an earlier attempt's log is set aside before the next one writes):

        - Not this refusal, a launch that did not resume (``resumed_step`` 0), a model without the
          side-file (anything but ``tritonswmm``), or an unreadable log: return None and touch nothing.
        - Otherwise the side-file reaches ``X``. A checkpoint is UNCOVERED when its ``sim_start_time=``
          is past ``X`` (the solver prints ``X`` to six significant digits, so the comparison allows
          half a unit of the sixth), and the cfg the refused launch used is uncovered whatever its
          time says. Checkpoint times rise with the step, so everything from the lowest uncovered step
          up is set aside by renaming ``config_N.cfg`` to ``config_N.cfg.stale-resume-{HHMM}``; the
          picker's ``*.cfg`` glob no longer sees them and the next attempt resumes from the newest
          covered checkpoint.
        - When no checkpoint is covered, the whole ``out_tritonswmm`` directory is renamed to
          ``out_tritonswmm.stale-resume-{HHMM}`` and an empty one is created in its place (the
          scenario constructor makes the same empty directory), so the next attempt starts at step 0.

        Nothing is deleted. A name already taken, by a repair earlier in the same minute, gets a
        ``-2``, ``-3`` ... tail rather than being overwritten.

        Deliberately NOT done here: the SWMM state snapshots (``*_state_cp{K}.snapshot``) of the set-aside
        checkpoints are left in place, because the deterministic solver rewrites the same state when the resumed
        run reaches them again and ``adapters/tritonswmm.py``'s
        ``pick_resume_cfg_past_unusable_snapshot`` already leaves snapshots above its
        step-back target; the cfg files are not rewritten, the side-file is not read, and
        the retry is not launched in-process. The caller returns the attempt as failed as it always
        did, so the failure budget counts it as it counted it before and the existing retry re-launches
        from the repaired tree. Not established: that one refusal is the only repair a tree needs.
        A checkpoint inside the rounding of ``X`` that the solver in fact rejects is caught by the
        refusal of the next attempt, which sets it aside in turn; each round removes at least the
        cfg it resumed from, so the sequence ends.
        """
        if not registry.descriptor(model_type).is_coupled or resumed_step <= 0:
            return None
        try:
            text = Path(model_logfile).read_text(errors="replace")
        except OSError:
            return None
        parsed = parse_exchange_replay_refusal(text)
        if parsed is None:
            return None
        reached_s, required_s = parsed

        cfg_dir = self._hotstart_cfg_dir(model_type)
        out_dir = self._scenario.scen_paths.out_tritonswmm
        if cfg_dir is None or out_dir is None or not cfg_dir.is_dir():
            return None

        suffix = f".stale-resume-{stamp or time.strftime('%H%M')}"
        tolerance_s = max(1e-6, 0.5 * 10 ** (math.floor(math.log10(reached_s)) - 5)) if reached_s > 0 else 1e-6
        checkpoints: list[tuple[int, Path, float | None]] = []
        for f_cfg in cfg_dir.glob("*.cfg"):
            try:
                step = return_the_reporting_step_from_a_cfg(f_cfg)
            except (ValueError, IndexError):
                continue  # unparseable name: leave it alone rather than guess
            checkpoints.append((step, f_cfg, _checkpoint_time_s(f_cfg)))
        checkpoints.sort(key=lambda c: c[0])

        first_uncovered = min(
            [resumed_step, *(step for step, _, t in checkpoints if t is not None and t > reached_s + tolerance_s)]
        )
        covered = [c for c in checkpoints if c[0] < first_uncovered]
        uncovered = [c for c in checkpoints if c[0] >= first_uncovered]
        times = f"the side-file reaches t={reached_s:.10g} s but the checkpoint requires t={required_s:.10g} s"

        if covered:
            renamed = []
            for _, f_cfg, _ in uncovered:
                aside = _unused_aside_path(f_cfg, suffix)
                f_cfg.rename(aside)
                renamed.append(aside)
            chosen_step, _, chosen_t = covered[-1]
            at = f" (t={chosen_t:.10g} s)" if chosen_t is not None else ""
            return ExchangeReplayFallback(
                action="stepped_back",
                reached_s=reached_s,
                required_s=required_s,
                resumed_step=resumed_step,
                chosen_step=chosen_step,
                renamed=tuple(renamed),
                aside_dir=None,
                message=(
                    f"Exchange-replay side-file refusal resuming from checkpoint {resumed_step}: {times}. "
                    f"Set aside {len(renamed)} checkpoint cfg(s) the side-file does not cover "
                    f"({', '.join(c[1].name for c in uncovered)}, renamed with the {suffix} suffix); "
                    f"the next resume starts from checkpoint {chosen_step}{at}, the newest it covers."
                ),
            )

        aside_dir = _unused_aside_path(out_dir, suffix)
        out_dir.rename(aside_dir)
        out_dir.mkdir()
        return ExchangeReplayFallback(
            action="fresh_start",
            reached_s=reached_s,
            required_s=required_s,
            resumed_step=resumed_step,
            chosen_step=None,
            renamed=(),
            aside_dir=aside_dir,
            message=(
                f"Exchange-replay side-file refusal resuming from checkpoint {resumed_step}: {times}, and no "
                f"checkpoint is covered. Renamed {out_dir.name} to {aside_dir.name}; the next attempt starts "
                "fresh from step 0."
            ),
        )

    def wait_with_deterministic_checkpoint_kill(
        self,
        proc,
        *,
        model_type: str,  # The checkpoint-directory lookup resolves the key through the registry.
        n_checkpoints: int,
        poll_interval_s: float = 2.0,
    ) -> int:
        """Wait for the sim subprocess, forcing AT MOST ONE mid-sim hard-kill per
        ATTEMPT of the multi-resume interruption schedule.

        ``n_checkpoints`` is the ABSOLUTE schedule entry for THIS attempt —
        ``resume_interruption_schedule[k]`` where ``k`` is the persisted
        ``n_resumes`` count read by the caller. It is NOT a per-attempt delta and
        MUST NOT be offset by a baseline: the hotstart cfg dir accumulates
        monotonically across attempts (the resume picker globs all cfgs and prunes
        nothing), so at the start of the attempt following ``k`` resumes the dir
        holds about ``schedule[k-1] + 1`` files, and because the schedule is
        STRICTLY INCREASING (enforced by the field validator) the predicate
        ``len(cfgs) >= schedule[k] + 1`` is by construction not yet satisfied.
        Subtracting a baseline while passing an absolute entry would push kill ``k``
        to ``baseline + schedule[k] + 1``: with ``schedule = (25, 50, 75)`` the
        second kill lands near index 76 and the third never fires at all.

        Polls the hotstart cfg dir; once ``>= n_checkpoints + 1`` ``config_NNNN.cfg``
        files exist (the newest may be mid-write, so N+1 present guarantees N are
        complete), issues a process-group SIGTERM (``os.killpg`` on the
        ``bash -lc "... srun ... triton.exe"`` wrapper's session) so the sim exits
        INCOMPLETE and the Snakemake ``retries:`` re-dispatch resumes from the
        latest complete checkpoint. If the sim COMPLETES before the threshold, no
        kill fires (graceful degradation — the sim just finishes). Returns the
        subprocess return code.

        The kill is a process-group SIGTERM, NOT ``proc.kill()``/SIGKILL: ``proc``
        is the bash WRAPPER, and the sim itself is a remote ``srun`` STEP under a
        step ``slurmstepd``. A group SIGKILL reaps bash + the srun client too fast
        for srun to tear the step down, so ``triton.exe`` ORPHANS and runs to t=end
        (empirically confirmed on Rivanna, ``proctrack/cgroup``). A
        group SIGTERM is CAUGHT by the srun client, which force-terminates the step
        and delivers an UNCATCHABLE SIGKILL to the task (``srun: ... task 0:
        Killed``) — so TRITON still cannot finalize-and-exit-0, but the kill is
        routed through srun's signal handler (which SIGKILL bypasses). Requires the
        launcher's ``Popen(..., start_new_session=True)`` so the wrapper leads its
        own group.
        """
        import signal
        import time

        cfg_dir = self._hotstart_cfg_dir(model_type)
        killed = False
        while proc.poll() is None:
            if not killed and cfg_dir is not None and cfg_dir.exists():
                if len(list(cfg_dir.glob("*.cfg"))) >= n_checkpoints + 1:
                    # Rivanna srun-step teardown (SchedMD SLURM, proctrack/cgroup):
                    # process-group SIGTERM, NOT proc.kill()/SIGKILL. `proc` is the
                    # `bash -lc "... srun ... triton.exe"` wrapper (launched with
                    # start_new_session=True, so it leads its own group). A group
                    # SIGKILL reaps bash + the srun client too fast for srun to tear
                    # the step down -> triton.exe ORPHANS and runs to t=end
                    # (empirically confirmed on Rivanna). A group
                    # SIGTERM is CAUGHT by the srun client, which force-terminates the
                    # step and delivers an UNCATCHABLE SIGKILL to the task ("srun:
                    # ... task 0: Killed") -- so TRITON still cannot
                    # finalize-and-exit-0, but the kill is routed through srun's
                    # handler, which a group SIGKILL fatally bypasses. New session
                    # isolates the group: no sibling step / batch job / orchestrator
                    # is signalled.
                    try:
                        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                    except (ProcessLookupError, PermissionError):
                        # Group already gone (sim raced to completion) or perms -
                        # fall back to a direct terminate so the watcher progresses.
                        proc.terminate()
                    killed = True
            time.sleep(poll_interval_s)
        return proc.returncode

    def _write_repro_script(
        self,
        script_path,
        module_load_cmd,
        env,
        launch_cmd_str,
    ):
        lines = []

        lines.append("#!/usr/bin/env bash")
        lines.append("# --- Modules ---")
        if module_load_cmd:
            # strip trailing semicolon for readability
            lines.append(module_load_cmd.rstrip("; "))
        else:
            lines.append("# (no modules)")
        lines.append("")
        lines.append("# --- Environment ---")
        for k, v in sorted(env.items()):
            lines.append(f'export {k}="{v}"')
        lines.append("")
        lines.append("# --- Launch ---")
        lines.append("")
        lines.append(launch_cmd_str)
        lines.append("")

        script_path.write_text("\n".join(lines))
        script_path.chmod(0o755)

    def prepare_simulation_command(
        self,
        pickup_where_leftoff: bool,
        verbose: bool = True,
        model_type: str = "tritonswmm",
        *,
        execution_locus: str | None = None,
        debug: bool = False,
        stage: int | None = None,
    ):
        """Prepare the simulation command for one adapter key.

        DR-5's split: the adapter's compose-launch act returns a ``LaunchStage`` tuple; this method assembles
        its first stage -- the
        executable (closed over the container when one is used), its arguments, its own
        environment, the reporting step it starts at and its GPU-guard record key. This method
        is the core assembly: the srun predicate, the OpenMP/MPI/GPU environment, the allocation
        guards, the srun and mpirun forms, the container host environment, module loads and the
        one library-path block.

        Parameters
        ----------
        pickup_where_leftoff : bool
            Resume from last checkpoint if available
        verbose : bool
            Print progress messages
        model_type : str
            A registered adapter key (``registry.keys()``)
        execution_locus : {"local", "slurm"} or None
            The driver-resolved execution locus. "slurm" makes the launch srun-wrapped even
            under a ``local`` dispatch label; None (legacy CLI,
            ``_create_subprocess_sim_run_launcher``) leaves ``multi_sim_run_method`` alone to
            decide. See the two-axis comment at the top of the body.
        debug : bool
            The run's ``--debug`` flag. It reaches the adapter's compose-launch act, which owns
            the only cfg line it changes (the coupled clean-start snapshot retention line).
        stage : int or None
            The position of the launch stage to assemble. ``None`` takes the first stage the adapter does
            not judge COMPLETE (stage 0 under a pending forced rerun), which is where a resumed chain
            starts; :func:`run_launch_stages` passes each later position explicitly. The chosen position
            and the chain's stage names are left on ``launch_stage_index`` and ``launch_stage_names``.

        Returns
        -------
        tuple or None
            (cmd, env, logfile, sim_start_reporting_tstep) or None if already completed
        """
        adapter = registry.get(model_type)
        descriptor = adapter.declare()
        # Reset per call, so a record left by an earlier call on this run object can never be
        # written into the ledger row of a launch that did not step back.
        self.stepback_record = None

        multi_sim_run_method = self._analysis.cfg_analysis.multi_sim_run_method
        # Execution locus is a TWO-AXIS property, exactly as workflow.py resolves it in
        # SnakemakeWorkflowBuilder._make_rule_emission_context's `_runs_under_slurm` predicate
        # (`multi_sim_run_method != "local" or self._resolved_execution_locus == "slurm"`):
        # the dispatch-family label OR the driver-resolved locus. A config-only
        # predicate here CANNOT express it, because `multi_sim_run_method="local"` +
        # `execution_mode="slurm"` (the doi_emitter path) routes every sim to a
        # per-rule sbatch while keeping the `local` label. Keying on the label alone
        # dropped the srun entirely for that path -- a 2-GPU sim ran as ONE rank with
        # HIP_VISIBLE_DEVICES set to the full list (the 0%-util failure the GPU block
        # below documents). Keying on `in_slurm` alone is equally wrong in the other
        # direction: a synth fixture inside a pytest chunk would srun-wrap against a
        # 1-task allocation. The driver knows the locus and now threads it; when it is
        # absent (legacy CLI, _create_subprocess_sim_run_launcher) the label alone
        # decides, which is correct for that path because it is always `local`.
        # DISJUNCTION, not a flag-wins conditional: the one cell where they differ
        # is an allocation-resident dispatch family carrying an explicit `local`
        # locus, and there the disjunction keeps the srun. A silent srun loss is
        # the failure this predicate exists to prevent, so the fail-safe arm
        # wins over the marginally-more-precise one. Same shape as workflow.py's
        # own two-axis resolver, which is the authority cited above.
        using_srun = multi_sim_run_method in {"1_job_many_srun_tasks", "batch_job"} or execution_locus == "slurm"

        # DR-5: the descriptor's DECLARED parallel forms -- not run_mode -- gate the container
        # closure, the allocation guards and srun. An adapter that declares only the serial form
        # (the standalone SWMM model) is never srun-wrapped, runs no allocation guard, and takes
        # the bind-only container host environment below. ``using_srun`` itself is left as the
        # two-axis predicate resolved it, because the GPU environment block reads it and the
        # standalone form's env must stay exactly what it was.
        serial_only = descriptor.launch_capabilities.serial_only

        # compute config
        run_mode = self._analysis.cfg_analysis.run_mode
        n_mpi_procs = self._analysis.cfg_analysis.n_mpi_procs
        n_omp_threads = self._analysis.cfg_analysis.n_omp_threads
        n_gpus = self._analysis.cfg_analysis.n_gpus
        n_nodes_per_sim = self._analysis.cfg_analysis.n_nodes
        model_logfile = self._analysis_level_model_logfile(model_type)

        # THE CONTAINER CLOSURE RUNS FIRST, where the base computed it: before the completed-run
        # gate, before the forced-rerun prune and before the resume pick. It is the one step that
        # can REFUSE a launch (a wheel install has no commit to derive the SIF identity from), and
        # a refusal must leave the log and the checkpoint tree untouched -- including on a run the
        # gate would have short-circuited. The adapter names the host binary and the output
        # directory; the core owns the closure itself (DR-5).
        executable = container_executable(
            self,
            adapter.host_executable(self),
            in_sif_key=model_type,
            in_sif_default=descriptor.in_sif_executable,
            output_dir=adapter.container_output_dir(self),
        )

        # Consult the POSITIVE force marker BEFORE the completion gate, exactly as before the
        # launch cut: a forced run bypasses the gate and the adapter's compose-launch act then
        # prunes the checkpoints the reset exists to discard. `is True`, not bool(): the marker
        # is a POSITIVE record exactly as simulation_completed is, and a truthiness read arms
        # the branch on any non-bool a caller hands it -- measured: the MagicMock scenario in
        # tests/test_in_rule_processing_markers.py reads True under bool() and the
        # completed-sim short-circuit that test pins is skipped.
        _force_pending = self._scenario.get_log(model_type).force_rerun_pending.get() is True
        # Check if already completed (SKIPPED when the force marker is set -- see above). The
        # predicate is the adapter's judge-completion act, read through the scenario delegate
        # every caller already uses.
        if not _force_pending and self._scenario.model_run_completed(model_type):
            if verbose:
                print(f"{model_type} simulation already completed", flush=True)
            return None

        chain = adapter.compose_launch(
            self,
            pickup_where_leftoff=pickup_where_leftoff,
            debug=debug,
            verbose=verbose,
            executable=executable,
        )
        if stage is None:
            # A one-stage chain needs no completion read: the gate above already established it is not
            # complete (or is forced), so stage 0 is the stage to run.
            stage = 0 if _force_pending or len(chain) == 1 else _first_incomplete_stage(adapter, self, len(chain))
        launch_stage = chain[stage]
        self.launch_stage_index = stage
        self.launch_stage_names = tuple(s.name for s in chain)
        exe = launch_stage.executable
        launch_args = " ".join(launch_stage.arguments)
        sim_start_reporting_tstep = launch_stage.sim_start_reporting_tstep

        cspec = resolve_container_spec(self._analysis.cfg_hpc_system)
        # DR-5: a stage that names an image runs in it whatever execution_environment says, so the container
        # host environment below applies to it exactly as it applies to a container-mode run.
        if launch_stage.image is not None:
            exe = image_stage_executable(self, launch_stage, model_type)
        container_wrapped = (
            launch_stage.image is not None or self._analysis.cfg_analysis.execution_environment == "container"
        )

        og_env = os.environ.copy()
        env = dict()
        # Always prepend ${CONDA_PREFIX}/lib so triton.exe finds the conda env's
        # libstdc++.so.6 at runtime (libstdc++ ABI fix -- matches the link-time
        # libstdc++ injected by system.py's compile script). Required because
        # gcc/12.4.0 module's libstdc++ maxes at GLIBCXX_3.4.30 but the conda
        # env's libgdal/libmuparser need GLIBCXX_3.4.31+.
        ld_segments = ["${CONDA_PREFIX}/lib"]
        swmm_dir = self._analysis._system.cfg_system.SWMM_software_directory
        if swmm_dir:
            swmm_path = swmm_dir / "swmm_build" / "bin"
            ld_segments.append(str(swmm_path))
        # Append the parent LD_LIBRARY_PATH so HPC-provided library paths (rocm,
        # libfabric, etc.) inherited from the SBATCH environment are preserved.
        # The SBATCH script loads all required modules before launching Snakemake,
        # so og_env["LD_LIBRARY_PATH"] already contains the full set of needed
        # paths on both login and compute nodes. Passing this via env= dict (not
        # via shell command string) avoids any ARG_MAX concerns since env vars go
        # through a separate execve() vector.
        ld_segments.append(og_env.get("LD_LIBRARY_PATH", "$LD_LIBRARY_PATH"))
        env["LD_LIBRARY_PATH"] = ":".join(ld_segments)

        # PATH is intentionally omitted from the env dict. The bash -lc (login shell)
        # rebuilds PATH from /etc/profile and the module load in the command string
        # adds the correct HPC paths. Copying os.environ["PATH"] here would propagate
        # the full accumulated module environment into the subprocess argument list,
        # which can exceed Linux's ARG_MAX limit and cause OSError: [Errno 7].

        # ----------------------------
        # OpenMP configuration
        # ----------------------------
        if run_mode in ("openmp", "hybrid"):
            env["OMP_NUM_THREADS"] = str(omp_thread_count(self._analysis.cfg_analysis))
            env["OMP_PROC_BIND"] = "true"
            env["OMP_PLACES"] = "cores"
        else:
            # OMP_NUM_THREADS=1 for serial/mpi/gpu modes.
            # OMP_PROC_BIND=true and OMP_PLACES=cores are REQUIRED even at 1 thread:
            # Kokkos initializes an OpenMP worker thread for every parallel_for,
            # and without binding the Linux scheduler will migrate that worker
            # across cores/sockets on a NUMA host. Post-migration, cache lines
            # first-touched on the original NUMA node become cross-socket fetches,
            # which on Cascade Lake-SP (Rivanna 'standard' partition) adds ~3-5x
            # latency to every DRAM access on TRITON's memory-bandwidth-bound
            # flux kernels. Empirically: missing the binding inflated member_32's
            # serial wallclock relative to a properly-bound baseline.
            env["OMP_NUM_THREADS"] = "1"
            env["OMP_PROC_BIND"] = "true"
            env["OMP_PLACES"] = "cores"

        # ----------------------------
        # MPI NIC policy (Frontier / Cray MPICH)
        # ----------------------------
        # Cray MPICH's default MPICH_OFI_NIC_POLICY=NUMA aborts MPI_Init when a rank's
        # allocated CPU set spans more than one NUMA domain. This happens whenever
        # cpus-per-task exceeds the allocatable cores per NUMA domain (14 on Frontier
        # with -S 8 core specialization), or when uneven task distribution across nodes
        # causes a rank to land on a non-NUMA-aligned core boundary.
        # BLOCK policy assigns NICs by rank block order instead of NUMA topology,
        # bypassing the confinement requirement entirely. It is safe for all MPI configs.
        # Empirically validated on Frontier 2026-02-27.
        if run_mode in ("mpi", "hybrid"):
            env["MPICH_OFI_NIC_POLICY"] = "BLOCK"

        # ----------------------------
        # GPU configuration
        # ----------------------------
        if run_mode == "gpu":
            # When running under srun with GPU binding flags (--gpus-per-task=1 in
            # "gpus" mode or --ntasks-per-gpu=1 in "gres" mode), SLURM automatically
            # sets CUDA_VISIBLE_DEVICES per task, remapping each task's assigned GPU
            # to local index 0. Setting CUDA_VISIBLE_DEVICES in the parent environment
            # would override this per-task remapping, causing all MPI ranks to see the
            # full GPU list and compete for GPU 0 (0% utilization on the others).
            # Only set device visibility explicitly when NOT using srun (local GPU execution).
            if not using_srun:
                gpu_list = ",".join(str(i) for i in range(n_gpus))  # type: ignore
                env["HIP_VISIBLE_DEVICES"] = gpu_list
                env["CUDA_VISIBLE_DEVICES"] = gpu_list
            env["OMP_NUM_THREADS"] = str(omp_thread_count(self._analysis.cfg_analysis))  # threads per GPU
            env["OMP_PROC_BIND"] = "true"
            env["OMP_PLACES"] = "cores"

        # ----------------------------
        # The adapter's own environment
        # ----------------------------
        # DR-5 gives the adapter's compose-launch act `triton_launch_env`; the core owns the
        # generic OpenMP/MPI/GPU environment above. Merged at the same point in the export order
        # the base wrote it, so native command bytes are unchanged. An adapter that declares no
        # environment of its own (the standalone SWMM model) contributes nothing.
        env.update(launch_stage.environment)

        # ----------------------------
        # Build command
        # ----------------------------
        # additional_modules is injected onto the system object; system_config no longer carries it.
        modules = self._scenario._system.additional_modules
        module_load_cmd = ""

        if modules:
            if verbose:
                print(f"loading modules {modules}")
            module_load_cmd = f"module load {modules}; "

        # apptainer is module-only on some clusters (UVA Rivanna);
        # the seam must `module load` it in container mode or `srun ... apptainer exec`
        # dies with `execve(): apptainer: No such file or directory` (the ambient
        # /opt/apptainer/current/bin PATH entry is a dead stub). Prepend the apptainer
        # module ahead of the build/runtime modules. Container-mode ONLY -- native rows
        # never load it (native byte-identical).
        if container_wrapped and cspec is not None and cspec.apptainer_module:
            module_load_cmd = f"module load {cspec.apptainer_module}; {module_load_cmd}"

        # ----------------------------
        # Container-mode host-side environment
        # ----------------------------
        # Apptainer does NOT import the host LD_LIBRARY_PATH. The host environment is the CORE's
        # (DR-5); its content is decided by the descriptor. An adapter that declares only the
        # serial form gets the BIND-ONLY environment: no Cray-MPICH ABI bind, no pre-exec
        # modules, no APPTAINERENV_* exports, because it runs neither MPI nor a GPU. In-container
        # it still needs analysis_dir bound to read and write under it. "" in native mode, so
        # every native command stays byte-identical.
        container_host_env_str = ""
        if container_wrapped and cspec is not None:
            adir = self._analysis.analysis_paths.analysis_dir
            binds = [
                *cspec.binds,
                *system_directory_bind(self._analysis._system.cfg_system.system_directory, cspec.binds),
                f"{adir}:{adir}",
            ]
            bind_export = f'export APPTAINER_BIND="{",".join(binds)}${{APPTAINER_BIND:+,$APPTAINER_BIND}}"'
            if serial_only:
                container_host_env_str = f"{bind_export}; "
            else:
                parts = []
                # Pre-exec modules FIRST (Frontier production: OLCF apptainer-enable-mpi/-gpu
                # + olcf-container-tools -- they bind the open-ended host MPI+ROCm+compiler-
                # runtime closure so it need not be hand-enumerated into containlibs). They
                # must precede cray-mpich-abi + the APPTAINERENV exports (validated by a
                # probe job). Empty list => byte-identical to the prior emission.
                for module_name in cspec.pre_exec_modules:
                    parts.append(f"module load {module_name} 2>/dev/null")
                if cspec.cray_mpich_abi_module:
                    parts.append("module load cray-mpich-abi 2>/dev/null")
                if cspec.apptainerenv_ld_library_path:
                    # SHELL-TEMPLATE in double quotes so ${CRAY_MPICH_DIR} etc. expand at runtime.
                    parts.append(f'export APPTAINERENV_LD_LIBRARY_PATH="{cspec.apptainerenv_ld_library_path}"')
                if cspec.containlibs:
                    parts.append(f'export APPTAINER_CONTAINLIBS="{",".join(cspec.containlibs)}"')
                parts.append(bind_export)
                container_host_env_str = "; ".join(parts) + "; "

        # Container mode (UVA host-OpenMPI): the OUTER srun carries --mpi={srun_mpi}
        # (e.g. pmix) so the in-container OpenMPI wires up via SLURM PMIx. Frontier
        # (srun_mpi=None) emits nothing (Cray-PALS path; no --mpi=pmix is ever emitted
        # for it). Precomputed as a token (NOT an inline conditional in the implicit-
        # concat srun tuple, which would be a syntax error); "" in native mode so the
        # srun string stays byte-identical.
        _mpi_flag = f"--mpi={cspec.srun_mpi} " if (cspec is not None and cspec.srun_mpi) else ""

        # ----------------------------
        # CRITICAL VALIDATION: SLURM allocation matches the configuration
        # ----------------------------
        # This prevents infinite hangs when SLURM allocates fewer CPUs than configured.
        # For multi-node jobs SLURM_CPUS_ON_NODE reflects only one node's CPUs; the
        # correct total is SLURM_NTASKS x SLURM_CPUS_PER_TASK across all allocated nodes.
        #
        # NOTE: This check is only valid for batch_job mode where each SLURM job is
        # purpose-sized to one simulation. In 1_job_many_srun_tasks mode, SLURM_NTASKS
        # reflects the parent job's task count (e.g. 8 for --gres=gpu:8), NOT the
        # per-srun-step budget. Individual srun steps can use any portion of the full
        # exclusive node allocation (SLURM_CPUS_ON_NODE x SLURM_JOB_NUM_NODES).
        #
        # The serial-only guard is DR-5's: an adapter that declares no srun-capable form is
        # never launched inside a step, so the step-shaped allocation it would be measured
        # against describes nothing about it.
        if (
            using_srun
            and not serial_only
            and "SLURM_JOB_ID" in os.environ
            and multi_sim_run_method != "1_job_many_srun_tasks"
        ):
            slurm_cpus_on_node = int(os.environ.get("SLURM_CPUS_ON_NODE", 0))
            slurm_ntasks = int(os.environ.get("SLURM_NTASKS", 0))
            slurm_cpus_per_task = int(os.environ.get("SLURM_CPUS_PER_TASK", 1))

            # Calculate what we expect vs what SLURM allocated.
            # Use NTASKS x CPUS_PER_TASK as the total -- this is correct for both
            # single-node (NTASKS x CPT == CPUS_ON_NODE) and multi-node jobs
            # (NTASKS x CPT > CPUS_ON_NODE, spread across multiple nodes).
            expected_cpus = n_mpi_procs * n_omp_threads if run_mode != "gpu" else n_gpus * n_omp_threads
            slurm_allocated = slurm_ntasks * slurm_cpus_per_task

            # Raise ONLY on an AUTHORITATIVE positive read. Under the Snakemake slurm
            # executor the 2-node MPI rows run in the slurm-jobstep MPI branch (no srun
            # wrap), so the runner inherits the raw batch env where the submit-side
            # --ntasks-per-gpu/--ntasks-per-node (derived forms) never export a resolved
            # SLURM_NTASKS -> os.environ.get("SLURM_NTASKS", 0) reads 0 even though the
            # per-rule sbatch was correctly sized. A slurm_allocated of 0 means the env
            # expresses no task budget here, NOT that 0 CPUs were allocated; raising on it
            # false-fires and blocks a correctly-allocated 2-node sim. This mirrors the GPU
            # guard below, which already raises only on `allocated_gpus > 0`. A genuine
            # under-allocation still presents SLURM_NTASKS >= 1 (a 0-task job never runs a
            # shell), so `0 < slurm_allocated < expected_cpus` still catches it.
            if 0 < slurm_allocated < expected_cpus:
                error_msg = (
                    f"\n{'=' * 80}\n"
                    f"SLURM RESOURCE ALLOCATION MISMATCH DETECTED\n"
                    f"{'=' * 80}\n"
                    f"Configuration requests: {expected_cpus} CPUs\n"
                    f"  - MPI ranks: {n_mpi_procs}\n"
                    f"  - OMP threads per rank: {n_omp_threads}\n"
                    f"  - Total: {n_mpi_procs} × {n_omp_threads} = {expected_cpus} CPUs\n"
                    f"\n"
                    f"SLURM actually allocated: {slurm_allocated} CPUs\n"
                    f"  - SLURM_NTASKS × SLURM_CPUS_PER_TASK: {slurm_ntasks} × "
                    f"{slurm_cpus_per_task} = {slurm_allocated}\n"
                    f"  - SLURM_CPUS_ON_NODE (single-node view): {slurm_cpus_on_node}\n"
                    f"  - SLURM_JOB_ID: {os.environ.get('SLURM_JOB_ID')}\n"
                    f"\n"
                    f"CONSEQUENCE:\n"
                    f"  If we proceed, srun will request {expected_cpus} CPUs but only\n"
                    f"  {slurm_allocated} are allocated, causing an infinite hang while waiting\n"
                    f"  for resources that will never become available.\n"
                    f"\n"
                    f"{'=' * 80}\n"
                )
                raise RuntimeError(
                    f"SLURM allocated {slurm_allocated} CPUs but configuration requires "
                    f"{expected_cpus} CPUs. Cannot proceed to avoid infinite hang. "
                    f"{error_msg}"
                )

        # NOTE: Same reasoning as CPU check above -- in 1_job_many_srun_tasks mode,
        # SLURM_GPUS_ON_NODE/SLURM_JOB_GPUS reflect the parent job's per-node GPU count
        # (e.g. 8), not the total pool available to srun steps. A 2-node GPU sim requesting
        # 16 GPUs is valid against a 64-GPU pool even though the parent env reports 8.
        if (
            using_srun
            and not serial_only
            and "SLURM_JOB_ID" in os.environ
            and run_mode == "gpu"
            and multi_sim_run_method != "1_job_many_srun_tasks"
        ):
            allocated_gpus = _parse_slurm_allocated_gpus(os.environ)
            expected_gpus = int(n_gpus or 0)
            if allocated_gpus > 0 and allocated_gpus < expected_gpus:
                raise RuntimeError(
                    f"\n{'=' * 80}\n"
                    f"SLURM GPU ALLOCATION MISMATCH DETECTED\n"
                    f"{'=' * 80}\n"
                    f"Configuration requires {expected_gpus} GPUs but SLURM allocation "
                    f"appears to provide {allocated_gpus}.\n"
                    f"Refusing launch to avoid hanging/oversubscription.\n"
                    f"Inspect SLURM_GPUS/SLURM_GPUS_ON_NODE/SLURM_JOB_GPUS and sbatch request.\n"
                    f"{'=' * 80}\n"
                )

        # ----------------------------
        # Launch form
        # ----------------------------
        if serial_only:
            # DR-5: an adapter that declares only the serial form is never wrapped -- no srun,
            # no mpirun, no guard. The standalone SWMM command is exactly its executable and
            # its three paths.
            launch_cmd_str = f"{exe} {launch_args}"
        elif run_mode != "gpu":
            if using_srun:
                launch_cmd_str = (
                    f"srun "
                    f"-N {n_nodes_per_sim} "
                    f"--ntasks={n_mpi_procs} "
                    f"--cpus-per-task={n_omp_threads} "
                    # "--exclusive "
                    "--cpu-bind=cores "
                    "--overlap "  # KEPT on the CPU form, UNMEASURED. The historical
                    # claim ("without this, srun blocks waiting for resources already consumed
                    # by the batch script process") was REFUTED for the GPU form on the executor's
                    # jobstep `mpi` path (UVA, 2026-09-21: no-overlap step rc=0 in
                    # seconds), where the rule shell IS the batch step and nothing else holds
                    # the cores. Dropping it here needs its own probe (CPU flag set).
                    "--kill-on-bad-exit=1 "  # If any task exits non-zero (e.g. partial PMI
                    # launch failure where only remote-node tasks fail), srun sends SIGKILL to
                    # all surviving tasks immediately rather than waiting for them to exit
                    # naturally. Prevents indefinite hangs when tasks are blocked at MPI_Init
                    # PMI_Barrier waiting for failed peers (observed as a 118-minute hang).
                    f"{_mpi_flag}"
                    f"{exe} {launch_args}"
                )
            elif run_mode in ("serial", "openmp"):
                launch_cmd_str = f"{exe} {launch_args}"
            elif run_mode in ("mpi", "hybrid"):
                # PRRTE sizes its slot pool from SLURM_TASKS_PER_NODE, never from the
                # CPUs the step holds. Under the pytest harness's
                # `--ntasks=1 --cpus-per-task=8` that reads 1, so `mpirun -np 2` is
                # refused ("There are not enough slots available in the system") while
                # the identical command succeeds off-scheduler, where PRRTE falls back
                # to core count. Neither a hostfile `slots=` clause nor `--host N` can
                # override it: under an RM the allocation wins, and `--host` then fails
                # one stage later in the mapper (rc=213). So correct the value PRRTE
                # reads. Do NOT reach for `--map-by :OVERSUBSCRIBE` -- it also clears
                # the refusal, but it leaves every rank UNBOUND, and because
                # OMP_PROC_BIND/OMP_PLACES are set above for every mode, two unbound
                # ranks each map their OpenMP master to place 0 and land on ONE shared
                # core. Measured, OMPI 5.0.10, 2 ranks x 1 thread: OVERSUBSCRIBE gives
                # both ranks affinity {0,1}; this form gives {0,1} and {2,3}, identical
                # to off-scheduler. Adding `--bind-to none` changes NOTHING -- PRRTE
                # already unbinds an oversubscribed job.
                # The guard tests BOTH spellings deliberately: PRRTE's SLURM RAS
                # activates on SLURM_JOBID and NOT on SLURM_JOB_ID (measured: the
                # former alone reproduces the refusal, the latter alone does not), so
                # keying on SLURM_JOB_ID alone would skip the fix in an environment
                # where the problem is present.
                if "SLURM_JOBID" in os.environ or "SLURM_JOB_ID" in os.environ:
                    _cpu_budget = int(os.environ.get("SLURM_NTASKS", 0)) * int(os.environ.get("SLURM_CPUS_PER_TASK", 1))
                    _needed = n_mpi_procs * n_omp_threads
                    # `0 <` mirrors the srun-arm guard above: under the slurm-jobstep
                    # MPI branch SLURM_NTASKS can read 0 in a correctly-sized job, and
                    # raising on that would block a sim whose allocation is fine.
                    if 0 < _cpu_budget < _needed:
                        raise RuntimeError(
                            f"MPI launch refused: this SLURM step holds {_cpu_budget} CPU(s) "
                            f"(SLURM_NTASKS x SLURM_CPUS_PER_TASK) but run_mode "
                            f"'{run_mode}' requires {n_mpi_procs} rank(s) x "
                            f"{n_omp_threads} thread(s) = {_needed}. Raise the allocation "
                            "or lower the compute config; proceeding would oversubscribe "
                            "and make any timing this run produces meaningless."
                        )
                    # Declare the real slot pool. `or n_mpi_procs` covers the
                    # SLURM_NTASKS=0 case the guard above deliberately tolerates.
                    # PRRTE keeps its own over-request refusal against this value.
                    env["SLURM_TASKS_PER_NODE"] = str(_cpu_budget or n_mpi_procs)
                launch_cmd_str = f"mpirun -np {str(n_mpi_procs)} {exe} {launch_args}"
        elif run_mode == "gpu":
            if using_srun:
                # GPU-to-task binding depends on the batch allocation mode.
                # The two SLURM GPU flag families are mutually exclusive:
                #
                # - "gpus" mode (Frontier): --gpus-per-task=1
                #   Assigns 1 GPU per task. Required because --ntasks-per-gpu=1
                #   expands task count to match full-node GPU count on exclusive
                #   allocations (gres.c:_handle_ntasks_per_tres_step).
                #
                # - "gres" mode (UVA): --ntasks-per-gpu=1
                #   SINGLE-GPU and 1_job_many_srun_tasks ONLY (the `else` branch below).
                #   There the parent carries --ntasks-per-gpu=1, the srun carries NO
                #   explicit --ntasks, and --gpus-per-task would conflict with the
                #   inherited SLURM_NTASKS_PER_GPU (fatal in SLURM).
                #
                # - "gres" mode (UVA), MULTI-GPU under the Snakemake slurm executor
                #   (the `elif n_gpus >= 2 and multi_sim_run_method != "1_job_many_srun_tasks"`
                #   branch, since 19ef9fa4): --ntasks=N --gpus-per-task=1 (tres_bind
                #   per_task:1), NO --overlap (SLURM Ticket 24862), and the
                #   hhemt.gpu_bind_guard wrapper. This is the branch every UVA
                #   multi-GPU benchmarking member takes.
                #
                # The allocation flavor is hpc_system_config.gpu_allocation_flavor
                # (system-level), reached through the analysis; "gpus" when unset.
                _cfg_hpc = self._analysis.cfg_hpc_system
                gpu_alloc_mode = (
                    _cfg_hpc.gpu_allocation_flavor
                    if (_cfg_hpc is not None and _cfg_hpc.gpu_allocation_flavor is not None)
                    else "gpus"
                )
                guard_prefix = ""  # set only on the guarded (UVA gres multi-GPU) branch below
                # Backend for the guard's device query; None-safe (native single-SIF/CPU rows).
                from hhemt.config.hpc_system import resolve_gpu_target as _rgt

                _row_backend = (
                    _rgt(_cfg_hpc, self._analysis.cfg_analysis.hpc_ensemble_partition)[1]
                    if _cfg_hpc is not None
                    else None
                )
                if gpu_alloc_mode == "gpus":
                    gpu_bind_flag = "--gpus-per-task=1 "
                    # Frontier: --gpus-per-task=1 honors --ntasks=N exactly; the
                    # whole-node parent would otherwise over-expand --ntasks-per-gpu
                    # to the full node GPU count, so clamp with explicit --ntasks.
                    ntasks_flag = f"--ntasks={n_gpus} "
                    overlap_flag = "--overlap "  # kept (not probed on Frontier)
                elif n_gpus >= 2 and multi_sim_run_method != "1_job_many_srun_tasks":
                    # UVA gres mode, MULTI-GPU (n_gpus>=2, single- OR multi-node) under
                    # the Snakemake slurm executor (per-rule jobstep). The per-rule sbatch
                    # is routed by workflow.py's gres multi-GPU resource path
                    # (gres_multi_gpu = gpus_total>=2 -> mpi=True,
                    # tasks=N, tasks_per_gpu=0), so it carries an explicit --ntasks=N and
                    # SUPPRESSES --ntasks-per-gpu. Keyed on n_gpus (NOT node count) because
                    # that routing is node-count-agnostic: a single-node strict-subset
                    # multi-GPU sim (g2: n_gpus=2, n_nodes=1) hits the identical
                    # unset-SLURM_GPUS* + no-inherited-ntasks-per-gpu state, so an inner
                    # --ntasks-per-gpu=1 fails "_handle_ntasks_per_tres_step: ntasks_per_tres
                    # was specified, but there was ... no GPU specification". Because the
                    # parent carries NO --ntasks-per-gpu here, --gpus-per-task=1 does NOT
                    # conflict (unlike the single-node else below) -- mirror the Frontier
                    # gpus form: explicit --ntasks + explicit per-rank GPU binding.
                    # Surfaced on UVA gpu-a100/a6000 g2 by a cross-hardware run
                    # (2026-07-18); the multi-node case (2026-07-01, job 16708076) is the
                    # same root cause. Single-node 1-GPU gres, 1_job_many_srun_tasks, and
                    # the local in-allocation path keep the --ntasks-per-gpu=1 form below
                    # (the 2026-05-23 collision constraint is still binding there -- their
                    # parent carries --ntasks-per-gpu).
                    gpu_bind_flag = "--gpus-per-task=1 "
                    ntasks_flag = f"--ntasks={n_gpus} "
                    # NO --overlap on the MEASURED batch_job form of this branch. SLURM Ticket
                    # 24862 (present in 25.05.x, fixed 26.05.3): an --overlap step does not
                    # subtract Pass-1 GPU picks before Pass 2, so on a mixed-locality
                    # partial-node grant the step holds fewer GPUs than the job (member 40:
                    # 2 of 4). Measured on UVA gpu-a6000: --overlap -> 3/4 GPUs
                    # + "Not enough gres to bind"; no --overlap -> 4/4, rc=0 in seconds (no
                    # hang: under the executor's jobstep `mpi` branch the rule shell IS the
                    # batch step, nothing else holds the cores), and re-measured with the guard
                    # in place. The local-in-allocation form of this same branch
                    # (multi_sim_run_method == "local" inside a SLURM allocation, several sims
                    # as concurrent steps) is UNPROBED and keeps --overlap byte-identically:
                    # there a non-overlap step CAN block on a sibling step's resources.
                    overlap_flag = "" if multi_sim_run_method == "batch_job" else "--overlap "
                    # L1/L2 GPU-binding guard (hhemt.gpu_bind_guard): per-task wrapper between
                    # srun and the solver launch. Config via HHEMT_GB_* in `env` (exported below,
                    # inherited by the step's tasks). Records land under the scenario's _status/.
                    # The WHOLE block rides the SAME measured form as the --overlap drop: the
                    # local-in-allocation form of this branch stays byte-identical in launch
                    # string, filesystem AND env (no script write, no HHEMT_GB_* export).
                    # The record key is the DESCRIPTION's (DR-5): the adapter owns the name its
                    # records are keyed by, and an adapter with no GPU form declares none.
                    if launch_stage.gpu_guard_record_key is not None and multi_sim_run_method == "batch_job":
                        from hhemt.gpu_bind_guard import record_dir_for, write_guard_script

                        _gb_dir = record_dir_for(
                            self._scenario.scen_paths.sim_folder, launch_stage.gpu_guard_record_key
                        )
                        _gb_script = write_guard_script(_gb_dir.parent / f"{launch_stage.gpu_guard_record_key}.sh")
                        env["HHEMT_GB_EXPECTED_PER_NODE"] = str(math.ceil(n_gpus / max(1, n_nodes_per_sim)))
                        env["HHEMT_GB_NTASKS"] = str(n_gpus)
                        env["HHEMT_GB_RECORD_DIR"] = str(_gb_dir)
                        env["HHEMT_GB_BACKEND"] = "rocm" if (_row_backend or "").upper() == "HIP" else "cuda"
                        guard_prefix = f"bash {_gb_script} "
                else:
                    gpu_bind_flag = "--ntasks-per-gpu=1 "
                    # UVA gres mode, SINGLE-NODE (and 1_job_many_srun_tasks): the parent
                    # batch step holds exactly N requested GPUs and carries
                    # --ntasks-per-gpu=1. Dropping the explicit --ntasks lets the step
                    # inherit ntasks_per_tres=1 and expand to N (one task per inherited
                    # GPU). An explicit --ntasks=N collides with the 1-task batch step
                    # ("More processors requested than permitted"). Empirically confirmed
                    # on UVA gpu-a6000 (2026-05-23).
                    ntasks_flag = ""
                    overlap_flag = "--overlap "  # kept (parent carries --ntasks-per-gpu)
                launch_cmd_str = (
                    f"srun "
                    f"-N {n_nodes_per_sim} "
                    f"{ntasks_flag}"
                    f"--cpus-per-task={n_omp_threads} "
                    f"{gpu_bind_flag}"
                    "--cpu-bind=cores "
                    f"{overlap_flag}"  # branch-conditional; see the gres multi-GPU branch above.
                    "--kill-on-bad-exit=1 "  # See note above on --kill-on-bad-exit=1.
                    f"{_mpi_flag}"
                    f"{guard_prefix}{exe} {launch_args}"
                )
            else:
                launch_cmd_str = f"{exe} {launch_args}"
        else:
            raise ValueError(f"Unknown run_mode: {run_mode}")

        # ----------------------------
        # Build the full command
        # ----------------------------
        # Explicit environment variable exports, in `env` insertion order.
        env_exports = []
        for key, value in env.items():
            escaped_value = value.replace('"', '\\"')
            env_exports.append(f'export {key}="{escaped_value}"')
        env_export_str = "; ".join(env_exports)

        # Order LD_LIBRARY_PATH so the ACTIVE MPI module's lib dir precedes
        # ${CONDA_PREFIX}/lib, which precedes the prior LD_LIBRARY_PATH. Rationale:
        # triton.exe is compiled against the cluster MODULE OpenMPI (SLURM-PMI
        # integrated). Its baked RUNPATH lists ${CONDA_PREFIX}/lib FIRST, and the
        # prior conda-only re-prepend re-asserted conda first -- so under bare srun
        # triton.exe loaded conda's OpenMPI (libmpi.so.40/libopen-pal.so.80), which
        # cannot do SLURM PMI rank wireup -> multi-GPU rank 1 dies ~49s. Putting the
        # module MPI lib dir first makes libmpi/libopen-pal resolve to the module
        # (PMI works); ${CONDA_PREFIX}/lib stays present so libstdc++ still resolves
        # to conda (GLIBCXX_3.4.31 for libgdal/libmuparser; module MPI dirs carry no
        # libstdc++). The MPI lib dir is derived generically from the resolved mpicc
        # wrapper -- never hardcoded. The guard (mpicc resolves AND the derived dir holds
        # libmpi.so.40) makes this a byte-identical no-op on hosts with no MPI compiler
        # wrapper (Frontier cray-mpich without mpicc, SWMM serial, local), so those
        # paths keep the prior conda-first behavior. Empirically confirmed by a live
        # 2-GPU salloc test on UVA Rivanna (2026-05-24): ldd flipped libmpi->module,
        # libstdc++->conda; the 2-rank srun ran 9.5+ min vs the prior 49s crash.
        #
        # THIS IS THE ONE LIBRARY-PATH BLOCK (AC-1.2d): the standalone SWMM byte sequence and
        # the TRITON one were byte-identical copies, and a second copy is a second place for
        # the ordering to drift. Container mode emits nothing: the in-container loader ignores
        # host LD_LIBRARY_PATH.
        _mpi_derive = (
            "__MPI_LD=\"$(mpicc -showme:libdirs 2>/dev/null | awk '{print $1}')\"; "
            '__MPI_LIB="$(cd "$__MPI_LD" 2>/dev/null && '
            'dirname "$(readlink -f libmpi.so 2>/dev/null)" 2>/dev/null)"; '
            '[ -e "$__MPI_LIB/libmpi.so.40" ] || '
            '__MPI_LIB="$(dirname "$(dirname "$(command -v mpicc 2>/dev/null)")" 2>/dev/null)/lib"; '
        )
        _container_mode = container_wrapped
        if _container_mode:
            post_module_ld = ""
        elif module_load_cmd:
            # Module branch: the module MPI lib dir first, conda lib second.
            post_module_ld = (
                f"{_mpi_derive}"
                'if [ -n "$(command -v mpicc 2>/dev/null)" ] && [ -e "$__MPI_LIB/libmpi.so.40" ]; then '
                'export LD_LIBRARY_PATH="$__MPI_LIB:${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH}"; '
                'else export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH}"; fi; '
            )
        else:
            # Local / no-module path: a triton.exe built with the system mpic++
            # links the SYSTEM OpenMPI. The static ld_segments above prepend
            # ${CONDA_PREFIX}/lib (needed for libstdc++ on HPC); on a local dev box
            # that shadows the system libmpi while libmpi_cxx stays on system ->
            # ABI split (ompi_mpi_errors_throw_exceptions undefined). Mirror the
            # module branch's MPI-lib-first ordering so the system MPI dir precedes
            # ${CONDA_PREFIX}/lib whenever a system mpicc resolves AND its real
            # libmpi.so.40 dir is found; conda lib stays second so libstdc++ still
            # wins. No-op when no mpicc / no real MPI dir (falls back to conda-first).
            post_module_ld = (
                f"{_mpi_derive}"
                'if [ -n "$(command -v mpicc 2>/dev/null)" ] && [ -e "$__MPI_LIB/libmpi.so.40" ]; then '
                'export LD_LIBRARY_PATH="$__MPI_LIB:${LD_LIBRARY_PATH}"; fi; '
            )
        full_cmd = f"{env_export_str}; {module_load_cmd}{container_host_env_str}{post_module_ld}{launch_cmd_str}"
        cmd = [
            "bash",
            "-lc",
            full_cmd,
        ]

        # ----------------------------
        # Safety checks
        # ----------------------------
        # The standalone (serial-only) form returned above its allocation guards in the base, so
        # its compute-config safety checks never ran and must not start running now.
        if not serial_only:
            if run_mode in ("mpi", "hybrid") and n_mpi_procs < 1:  # type: ignore
                raise ValueError("n_mpi_procs must be >= 1")

            if run_mode in ("openmp", "hybrid") and n_omp_threads < 1:  # type: ignore
                raise ValueError("n_omp_threads must be >= 1")

            if run_mode == "gpu" and n_gpus < 1:  # type: ignore
                raise ValueError("n_gpus must be >= 1")
        return cmd, env, model_logfile, sim_start_reporting_tstep

    def _create_subprocess_sim_run_launcher(
        self,
        pickup_where_leftoff: bool = False,
        verbose: bool = False,
        model_type: str = "tritonswmm",
    ):
        """
        Create a launcher function that runs the simulation's launch-stage chain (non-blocking).

        The chain runs on a worker thread through :func:`run_launch_stages` -- the same stage loop the
        Snakemake runner uses (DR-2) -- while each stage's solver is its own process. The launcher
        returns a handle exposing the ``poll``/``wait`` surface the concurrent executors use.

        The launcher function:
        1. Opens ``sim_run_{event_iloc}.log`` beside the scenario log; a failed chain writes the failing
           stage's model log into it
        2. Starts ``run_launch_stages`` for this scenario and model on a worker thread
        3. Returns without waiting for completion
        4. Leaves waiting to the caller, through ``finalize_sim``

        This non-blocking pattern allows multiple simulations to run concurrently
        when used with process polling in the concurrent execution methods.

        Parameters
        ----------
        pickup_where_leftoff : bool
            If True, resume simulation from last checkpoint if available
        verbose : bool
            If True, print progress messages
        model_type : str
            One of: "triton", "tritonswmm", "swmm" (default: "tritonswmm")

        Returns
        -------
        tuple
            (launcher, finalize_sim) where:
            - launcher: callable that returns (proc, start_time, sim_logfile, lf)
            - finalize_sim: callable taking those four values; it waits for the
              subprocess, closes the log handle and, when verbose, prints the outcome
        """
        import threading
        import traceback

        event_iloc = self._scenario.event_iloc
        sim_logfile = self._scenario.log.logfile.parent / f"sim_run_{event_iloc}.log"

        class _StageChainHandle:
            """The ``Popen`` surface the executors use (``poll``, ``wait``), over a thread running the chain."""

            def __init__(self, target, lf):
                self.returncode: int | None = None
                self._target = target
                self._lf = lf
                self._thread = threading.Thread(target=self._run, name=f"launch-stages-{event_iloc}", daemon=True)
                self._thread.start()

            def _run(self):
                try:
                    self.returncode = self._target()
                except Exception:
                    self._lf.write(traceback.format_exc())
                    self._lf.flush()
                    self.returncode = 1

            def poll(self):
                return None if self._thread.is_alive() else self.returncode

            def wait(self):
                self._thread.join()
                return self.returncode

        def launcher():
            """
            Run the launch-stage chain on a worker thread (non-blocking).

            Returns
            -------
            tuple
                (proc, start_time, sim_logfile, lf) where proc is the chain handle
                and lf the open log handle finalize_sim closes
            """
            if verbose:
                print(f"[Scenario {event_iloc}] Launching {model_type} launch stages", flush=True)

            start_time = time.time()
            lf = open(sim_logfile, "w")

            def run_chain() -> int:
                chain = run_launch_stages(
                    self,
                    model_type,
                    wait=lambda proc, _logfile, _stage_index: (proc.wait(), False),
                    pickup_where_leftoff=pickup_where_leftoff,
                    verbose=verbose,
                )
                if chain is None:
                    return 0
                # The completion the runner records after a launch: the adapter's verdict over every stage.
                completed = self.model_run_completed(model_type)
                model_log = self._scenario.get_log(model_type)
                with model_log.deferred_writes():
                    model_log.simulation_completed.set(completed)
                    model_log.sim_run_time_minutes.set((time.time() - start_time) / 60.0)
                if not completed:
                    lf.write(chain.last.logfile.read_text(errors="replace"))
                    lf.flush()
                return 0 if completed else 1

            # Return process handle and metadata (do NOT wait)
            return _StageChainHandle(run_chain, lf), start_time, sim_logfile, lf

        def finalize_sim(proc, start_time, sim_logfile, lf):
            """
            Wait for the simulation subprocess, close its log handle, and report.

            Writes no log field: when verbose it prints the return code, the captured
            output on failure, and whether ``model_run_completed`` reports the sim complete.

            Parameters
            ----------
            proc : subprocess.Popen
                The process object
            start_time : float
                Time when process was started
            sim_logfile : Path
                Path to simulation log file
            lf : file object
                Open log file handle
            """
            # Wait for subprocess to complete
            rc = proc.wait()
            lf.close()

            if verbose:
                if rc == 0:
                    print(
                        f"[Scenario {event_iloc}] Subprocess completed successfully",
                        flush=True,
                    )
                else:
                    print(
                        f"[Scenario {event_iloc}] Subprocess failed with return code {rc}",
                        flush=True,
                    )

            if rc != 0:
                # Log the error
                if sim_logfile.exists():
                    with open(sim_logfile) as f:
                        error_output = f.read()
                    if verbose:
                        print(
                            f"[Scenario {event_iloc}] Subprocess output:\n{error_output}",
                            flush=True,
                        )

            end_time = time.time()
            elapsed = end_time - start_time

            if verbose:
                completed = self.model_run_completed(model_type)
                status = "completed" if completed else "did not finish"
                print(
                    f"[Scenario {event_iloc}] Simulation {status}, elapsed={elapsed:.1f}s",
                    flush=True,
                )

            # After the verbose report, so the raw output is still shown before the error
            # replaces a bare nonzero return code with the PMIx cause and its remedy.
            raise_if_failed_solver_exit_names_pmix(rc, sim_logfile, event_iloc=event_iloc, model_type=model_type)

        return launcher, finalize_sim


def launch_stage_count(adapter, run: TRITONSWMM_run) -> int:
    """How many launch stages ``adapter``'s chain has for ``run``, read without composing the chain.

    ``compose_launch`` is not a read: the real adapters prune checkpoints, pick a resume point, count
    the resume and write the launch settings. The completion read every consumer makes
    (``model_run_completed``) therefore cannot ask it for the chain's length, so an adapter whose chain
    has more than one stage states the length in an optional ``stage_count(run)`` act, and an adapter
    without one has a one-stage chain, which is what the four registered adapters return.
    """
    counter = getattr(adapter, "stage_count", None)
    return 1 if counter is None else int(counter(run))


def _first_incomplete_stage(adapter, run: TRITONSWMM_run, stage_total: int) -> int:
    """Position of the first stage ``adapter`` does not judge COMPLETE; the last stage when all are."""
    for stage in range(stage_total):
        if adapter.judge_completion(run, stage) is not base.CompletionVerdict.COMPLETE:
            return stage
    return stage_total - 1


@dataclass(frozen=True)
class StageRun:
    """One launch stage ``run_launch_stages`` started: what it ran, how it exited and how it was judged.

    ``reason`` is what the adapter says of an INCOMPLETE stage (:func:`hhemt.adapters.base.incomplete_reason_of`).
    """

    index: int
    name: str
    cmd: list[str]
    env: dict[str, str]
    logfile: Path
    sim_start_reporting_tstep: int
    returncode: int
    watchdog_fired: bool
    verdict: base.CompletionVerdict
    reason: base.IncompleteReason | None = None


@dataclass(frozen=True)
class StageChainResult:
    """The stages one ``run_launch_stages`` call started, in order, out of ``stage_count`` in the chain."""

    stages: tuple[StageRun, ...]
    stage_count: int

    @property
    def last(self) -> StageRun:
        """The last stage started: the one that failed when the chain stopped early."""
        return self.stages[-1]

    @property
    def completed(self) -> bool:
        """True when the chain ran to its last stage and every stage started was judged COMPLETE."""
        return self.last.index == self.stage_count - 1 and all(
            s.verdict is base.CompletionVerdict.COMPLETE for s in self.stages
        )


#: The record the launch gate of ``require_launch_provenance`` writes into a scenario's log directory.
LAUNCH_RECORD_NAME = "launch_record.json"


def _resolve_commit(clone: Path | None, ref: str) -> str | None:
    """The full commit ``ref`` resolves to in the git checkout ``clone``, or None when it does not resolve."""
    if clone is None or not (Path(clone) / ".git").exists():
        return None
    done = subprocess.run(
        ["git", "-C", str(clone), "rev-parse", "--verify", f"{ref}^{{commit}}"], capture_output=True, text=True
    )
    return done.stdout.strip() if done.returncode == 0 else None


def attest_launch(run: TRITONSWMM_run, model_type: str, stage_index: int) -> None:
    """Write ``launch_record.json`` for the coupled solver about to be spawned and refuse a launch it cannot attest.

    Called by :func:`run_launch_stages` only when ``require_launch_provenance`` is True, after the completed-run
    reuse check (a reused run reaches no spawn) and immediately before the stage process is started. The record
    holds the resolved real path and sha256 of the executable and the ``build_receipt.json`` the compile step wrote
    beside it. A host launch is refused, with the refusal written into the record, when the receipt is absent, when
    its executable sha256 differs from the executable's, or when its commit differs from the commit
    ``TRITONSWMM_branch_key`` resolves to. A container launch runs the executable inside the image, which the host
    build receipt does not describe, so it records the image's real path and sha256 and the executable path inside
    it and is not compared to the receipt.

    Raises
    ------
    ConfigurationError
        When the launch is refused; the record carries the same reasons.
    """
    from hhemt.exceptions import ConfigurationError
    from hhemt.system import BUILD_RECEIPT_NAME, file_sha256

    adapter = registry.get(model_type)
    cfg_analysis = run._analysis.cfg_analysis
    cfg_system = run._analysis._system.cfg_system
    pin = cfg_system.TRITONSWMM_branch_key
    clone = cfg_system.TRITONSWMM_software_directory
    pin_commit = _resolve_commit(clone, str(pin)) if pin else None
    refusals: list[str] = []
    record: dict = {
        "model_type": model_type,
        "stage_index": stage_index,
        "pinned_branch_key": str(pin) if pin else None,
        "pinned_commit": pin_commit,
        "execution_environment": cfg_analysis.execution_environment,
    }
    if not pin:
        refusals.append("the system config sets no TRITONSWMM_branch_key")
    elif pin_commit is None:
        refusals.append(f"TRITONSWMM_branch_key {pin!r} does not resolve to a commit in the clone at {clone}")

    cspec = resolve_container_spec(run._analysis.cfg_hpc_system)
    if cfg_analysis.execution_environment == "container" and cspec is not None:
        from hhemt.sif.identity import resolve_sif

        descriptor = adapter.declare()
        sif = Path(resolve_sif(cspec.sif_root, run._analysis._sif_identity_for(cfg_analysis.hpc_ensemble_partition)))
        record["image_path"] = str(sif.resolve())
        record["image_sha256"] = file_sha256(sif) if sif.is_file() else None
        record["executable_in_image"] = (
            cspec.exe_in_sif.get(model_type) or f"/opt/hhemt/bin/{descriptor.in_sif_executable}"
        )
        if record["image_sha256"] is None:
            refusals.append(f"the container image {sif} is not a file")
    else:
        host_exe = adapter.host_executable(run)
        record["executable_path"] = None if host_exe is None else str(Path(host_exe).resolve())
        record["executable_sha256"] = None
        record["build_receipt"] = None
        if host_exe is None or not Path(host_exe).is_file():
            refusals.append(f"the executable {host_exe} is not a file")
        else:
            exe_sha = file_sha256(Path(host_exe))
            record["executable_sha256"] = exe_sha
            receipt_path = Path(host_exe).parent / BUILD_RECEIPT_NAME
            record["build_receipt_path"] = str(receipt_path.resolve())
            if not receipt_path.is_file():
                refusals.append(f"no {BUILD_RECEIPT_NAME} beside the executable at {receipt_path}")
            else:
                receipt = json.loads(receipt_path.read_text())
                record["build_receipt"] = receipt
                if receipt.get("executable_sha256") != exe_sha:
                    refusals.append(
                        f"the executable's sha256 {exe_sha} differs from the receipt's "
                        f"{receipt.get('executable_sha256')}"
                    )
                if pin_commit is not None and receipt.get("commit") != pin_commit:
                    refusals.append(
                        f"the receipt's commit {receipt.get('commit')} differs from the pinned commit {pin_commit}"
                    )
    record["refused"] = bool(refusals)
    record["refusals"] = refusals
    logs_dir = run._scenario.scen_paths.logs_dir
    logs_dir.mkdir(parents=True, exist_ok=True)
    (logs_dir / LAUNCH_RECORD_NAME).write_text(json.dumps(record, indent=2) + "\n")
    if refusals:
        raise ConfigurationError(
            field="require_launch_provenance",
            message=f"{model_type} launch refused before the solver started: " + "; ".join(refusals),
            fix_hint=(
                "Rebuild the solver with the compile step at the pinned commit so it writes a matching "
                f"{BUILD_RECEIPT_NAME}, or set require_launch_provenance=False"
            ),
        )


def _spawn_stage_process(cmd: list[str], env: dict[str, str], log_handle: IO) -> subprocess.Popen:
    """Start one stage's wrapper in its own process group, inheriting ``os.environ`` plus the stage's ``env``.

    Its own group lets a watcher signal the whole `bash -lc "... srun ..."` wrapper (the deterministic-kill path).
    """
    return subprocess.Popen(
        cmd,
        env={**os.environ, **env},
        stdout=log_handle,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )


def _set_aside_earlier_attempt_log(logfile: Path, stage_index: int) -> None:
    """Keep an earlier attempt's model log before the launch of stage ``stage_index`` writes to ``logfile``.

    The model log holds one attempt. A launch starts a new attempt when it is a stage-0 launch, or when the
    log already holds a launch of this stage (a retry that starts past stage 0). The new attempt's log then
    starts empty and the earlier one moves to ``{name}.attempt{N}``, the next unused number. Any other
    launch is a later stage of the same attempt, such as the first solve after a prepare-only call, and
    appends.

    Which stages the log holds is recorded beside it in ``{name}.stages``, because a retry runs in a new
    process. A log with no such record was written before attempts were recorded, so it is set aside too.
    """
    record = stage_record_for(logfile)
    launched: list[int] = []
    if logfile.exists():
        held = [int(s) for s in record.read_text().split()] if record.exists() else None
        if stage_index == 0 or held is None or stage_index in held:
            logfile.rename(attempt_log_for(logfile, max(_attempt_numbers(logfile), default=0) + 1))
        else:
            launched = held
    record.write_text(" ".join(str(s) for s in (*launched, stage_index)) + "\n")


def run_launch_stages(
    run: TRITONSWMM_run,
    model_type: str,
    *,
    wait: Callable[[subprocess.Popen, Path, int], tuple[int, bool]],
    pickup_where_leftoff: bool = False,
    verbose: bool = True,
    execution_locus: str | None = None,
    debug: bool = False,
    before_launch: Callable[[int, list[str], Path], None] | None = None,
    spawn: Callable[[list[str], dict[str, str], IO], subprocess.Popen] | None = None,
    stop_after_stage: int | None = None,
) -> StageChainResult | None:
    """Start the launch stages of ``model_type``'s chain, in order, and stop at the first stage that fails (DR-2).

    The only code that starts a solver stage process. The chain begins at the first stage the adapter
    does not judge COMPLETE (stage 0 under a pending forced rerun), so a resume after a later stage's
    failure starts at that stage. Each stage is assembled by ``prepare_simulation_command`` -- which
    applies the core wrapping (container, srun/mpirun, GPU guard, library path) to that stage alone --
    started, waited for through ``wait``, and judged by the adapter's judge-completion act; a stage
    judged FAILED or INCOMPLETE ends the chain with an error line naming it.

    Parameters
    ----------
    wait
        ``wait(proc, logfile, stage_index) -> (returncode, watchdog_fired)``: the caller's wait policy
        for the stage just started (the plain wait, the GPU-bind watchdog, the deterministic
        checkpoint kill). It also owns anything the caller does once a stage is running.
    before_launch
        ``before_launch(stage_index, cmd, logfile)``, called after the stage is assembled and before it
        starts.
    spawn
        ``spawn(cmd, env, log_handle) -> Popen``: how the stage process is started; the default is
        :func:`_spawn_stage_process`. Either way the child's environment is ``os.environ`` plus ``env``.
    stop_after_stage
        The position of the last launch stage this call may run, or ``None`` (the default) to run the
        whole chain. A chain whose first incomplete stage lies past this position starts no stage and
        returns ``None``, so an already prepared scenario is never rewritten by a stage-0-only caller.

    Returns
    -------
    StageChainResult or None
        ``None`` when the run is already complete and no stage was started.
    """
    adapter = registry.get(model_type)
    run._launch_prepare_only = stop_after_stage is not None
    if stop_after_stage is not None:
        chain_total = launch_stage_count(adapter, run)
        force_pending = run._scenario.get_log(model_type).force_rerun_pending.get() is True
        start = 0 if force_pending or chain_total == 1 else _first_incomplete_stage(adapter, run, chain_total)
        if start > stop_after_stage:
            return None
    started: list[StageRun] = []
    stage: int | None = None
    stage_total = 1
    while True:
        prepared = run.prepare_simulation_command(
            pickup_where_leftoff=pickup_where_leftoff,
            verbose=verbose,
            model_type=model_type,
            execution_locus=execution_locus,
            debug=debug,
            stage=stage,
        )
        if prepared is None:
            break
        cmd, env, logfile, sim_start_reporting_tstep = prepared
        if logfile is None:
            raise SimulationError(event_iloc=run._scenario.event_iloc, model_type=model_type)
        index, names = run.launch_stage_index, run.launch_stage_names
        stage_total = len(names)
        logger.info(
            "%s launch stage %d of %d (%s) starting: %s",
            model_type,
            index + 1,
            stage_total,
            names[index],
            " ".join(cmd),
        )
        if before_launch is not None:
            before_launch(index, cmd, logfile)
        # The attested solver is the coupled one built from a source clone, which the build receipt describes.
        if (
            registry.is_registered(model_type)
            and registry.descriptor(model_type).is_coupled
            and registry.descriptor(model_type).software_source is not None
            and getattr(run._analysis.cfg_analysis, "require_launch_provenance", False) is True
        ):
            attest_launch(run, model_type, index)
        logfile.parent.mkdir(parents=True, exist_ok=True)
        # The log keeps every stage of this attempt, so each stage appends; an earlier attempt's log is moved first.
        _set_aside_earlier_attempt_log(logfile, index)
        with open(logfile, "a") as lf:
            proc = (spawn or _spawn_stage_process)(cmd, env, lf)
            returncode, watchdog_fired = wait(proc, logfile, index)
        verdict = adapter.judge_completion(run, index)
        reason = (
            base.incomplete_reason_of(adapter, run, index) if verdict is base.CompletionVerdict.INCOMPLETE else None
        )
        started.append(
            StageRun(
                index=index,
                name=names[index],
                cmd=cmd,
                env=env,
                logfile=logfile,
                sim_start_reporting_tstep=sim_start_reporting_tstep,
                returncode=int(returncode),
                watchdog_fired=bool(watchdog_fired),
                verdict=verdict,
                reason=reason,
            )
        )
        if verdict is not base.CompletionVerdict.COMPLETE:
            logger.error(
                "%s launch stage %d of %d (%s) judged %s (exit code %s)%s; %d later stage(s) not started",
                model_type,
                index + 1,
                stage_total,
                names[index],
                verdict.name,
                returncode,
                f": {reason.text}" if reason is not None else "",
                stage_total - index - 1,
            )
            break
        if stop_after_stage is not None and index >= stop_after_stage:
            break
        if index + 1 >= stage_total:
            break
        stage = index + 1
    if not started:
        return None
    return StageChainResult(stages=tuple(started), stage_count=stage_total)


def return_the_reporting_step_from_a_cfg(f_cfg: Path):
    """Reporting step encoded in a hotstart checkpoint filename: ``config_N.cfg`` -> N.

    Reads the integer after the last underscore and before the first dot, and raises
    ValueError when that segment is not an integer.
    """
    step = int(f_cfg.name.split("_")[-1].split(".")[0])
    return step
