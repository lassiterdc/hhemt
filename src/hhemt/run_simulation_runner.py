# %%
"""
Standalone script for running a single simulation in a subprocess.

This script is designed to be executed as a subprocess (with or without srun)
to run a single simulation identified by event_iloc.

Supports three model types:
- triton: TRITON-only (2D hydrodynamic, no SWMM coupling)
- tritonswmm: Coupled TRITON-SWMM model (default)
- swmm: SWMM-only (standalone EPA SWMM)

Usage:
    python -m hhemt.run_simulation_runner \
        --event-iloc 0 \
        --system-config /path/to/system.yaml \
        --analysis-config /path/to/analysis.yaml \
        [--model-type tritonswmm] \
        [--pickup-where-leftoff]


Exit codes:
    0: Success
    1: Failure (exception occurred)
    2: Invalid arguments
"""

import argparse
import dataclasses
import datetime
import json
import logging
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

from hhemt import resume_events
from hhemt.adapters import base as adapters_base
from hhemt.adapters import registry
from hhemt.gpu_bind_guard import (
    FAILING_VERDICTS,
    artifact_path_for,
    consolidate_records,
    record_dir_for,
    reset_record_dir,
    wait_with_bind_watchdog,
)
from hhemt.log_utils import log_workflow_context
from hhemt.status_flags import emit_runner_flag as _emit_runner_flag

# Configure logging to stderr
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    stream=sys.stderr,
)
logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True)
class _MarkerCtx:
    """Per-runner-invocation context for v2 sentinel state-machine marker writes."""

    jobid: str | None
    rule_token: str
    payload_base: dict
    failed_dir: Path
    completed_dir: Path


def _write_failed_marker(ctx: _MarkerCtx | None) -> None:
    """Write _status/_failed/{rule_token}.json before an early-exit return 1.

    No-op when ctx is None or ctx.jobid is falsy (non-SLURM execution).
    The companion finally block in main() checks marker presence and
    skips the _completed/ write when this helper has already fired.
    """
    if ctx is None or not ctx.jobid:
        return
    payload = {
        **ctx.payload_base,
        "status": "failed",
        "finished_at": datetime.datetime.now().isoformat(),
    }
    failed_marker = ctx.failed_dir / f"{ctx.rule_token}.json"
    failed_tmp = failed_marker.with_suffix(".json.tmp")
    failed_tmp.write_text(json.dumps(payload))
    os.replace(failed_tmp, failed_marker)


def _bump_terminal_failures(scenario, model_type: str, *, floor: int = 0) -> int | None:
    """Increment the durable consecutive-TERMINAL-failure counter; return the new value.

    ``floor`` raises the new value to at least that number; a failure a retry would repeat passes
    the whole budget, so the next launch is refused.

    Called at every runner path that concludes THIS attempt failed -- i.e. beside every
    ``_write_failed_marker`` call. A walltime kill is SIGKILLed and reaches none of those
    paths, which is exactly why this counter does not grow on a healthy resume sweep.

    A FRESH ``scenario.get_log`` is taken because ``LogField.set()`` auto-writes the WHOLE
    log, so writing through a stale object clobbers fields another instance set (the
    lost-update discipline the terminal write in ``main`` documents). Best-effort and
    non-fatal: a counter that cannot be persisted must not convert a diagnosable
    simulation failure into an exception that hides it.
    """
    try:
        _ml = scenario.get_log(model_type)
        _new = max(int(_ml.consecutive_terminal_failures.get() or 0) + 1, floor)
        _ml.consecutive_terminal_failures.set(_new)
        return _new
    except Exception as exc:  # pragma: no cover - best-effort bookkeeping
        logger.warning(f"consecutive-failure counter increment failed (non-fatal): {exc}")
        return None


def _consecutive_failure_budget_refusal(scenario, model_type: str, budget: int, event_iloc) -> str | None:
    """Return a refusal message when the durable budget is spent, else None.

    Reads the counter and applies the ERA RESET in one place, BEFORE the solver launch.
    The era reset must live HERE and not at the post-``Popen`` ``force_rerun_pending``
    consume site: a forced re-run exists to escape a budget, so a gate that evaluated the
    previous era's count before that marker was honoured would refuse the very attempt the
    force was issued to permit.

    ``budget <= 0`` DISABLES the gate and returns None without reading the log, so an
    operator who sets 0 gets byte-identical pre-gate behaviour.
    """
    if budget <= 0:
        return None
    _ml = scenario.get_log(model_type)
    if _ml.force_rerun_pending.get():
        if int(_ml.consecutive_terminal_failures.get() or 0) != 0:
            logger.info(
                f"[{event_iloc}] force_rerun_pending is set — resetting the consecutive-failure "
                "counter to 0 (new era) before the budget gate."
            )
            _ml.consecutive_terminal_failures.set(0)
        return None
    _prior = int(_ml.consecutive_terminal_failures.get() or 0)
    if _prior >= budget:
        return (
            f"consecutive-failure budget SPENT: the consecutive terminal-failure counter for this "
            f"(member, event, model_type) reads {_prior} against a budget of {budget} "
            f"(hpc_consecutive_failure_budget_simulate). A failure that a retry would repeat sets the counter "
            "to the budget at once, so the counter is not a count of attempts. REFUSING to launch the solver. "
            "This is a terminal state: the failure is deterministic across attempts, so "
            "re-dispatching would reproduce it. Diagnose the failure, then clear it with a "
            "forced re-run (override_force_rerun) or raise the budget."
        )
    return None


def _record_queue_time(
    *,
    model_logfile: Path,
    jobid: str,
    run_method: str,
    event_iloc: int,
) -> str:
    """Append this allocation's SLURM queue time to the append-only per-attempt ledger.

    Returns a short outcome token -- one of `"recorded"`, `"not-applicable"`,
    `"unavailable"`, `"write-failed"` -- so the caller can log it and a test can assert
    WHICH arm ran without reading the filesystem twice. The return value is the seam that
    makes every branch below observable; an inline version of this code has the same
    behaviour and no way to check it.

    Takes primitives rather than an `analysis` object deliberately: the caller has all four
    in hand at the SLURM-guarded start block, and a helper that needs no TRITONSWMM_analysis
    can be exercised with a tmp_path and two strings.

    NEVER raises. A reporting nicety must not be able to fail a simulation, so the write
    path is wrapped and a failure degrades to the same not-captured representation the
    report already renders as an em-dash.
    """
    import json as _json_q

    from hhemt.run_simulation import probe_slurm_planned_seconds

    # batch_job ONLY. Under 1_job_many_srun_tasks the whole ensemble shares ONE allocation,
    # so $SLURM_JOB_ID here is the ALLOCATION's id and its Planned would be stamped
    # identically on every sim -- a per-sim figure no sim experienced. Absence is the
    # correct representation; the renderer shows an em-dash, never a zero.
    if run_method != "batch_job":
        return "not-applicable"

    queue_s = probe_slurm_planned_seconds(jobid)
    if queue_s is None:
        return "unavailable"

    try:
        from hhemt.run_simulation import walltime_ledger_for

        ledger = walltime_ledger_for(model_logfile)
        ledger.parent.mkdir(parents=True, exist_ok=True)
        with open(ledger, "a") as handle:
            handle.write(_json_q.dumps({"slurm_jobid": jobid, "queue_s": float(queue_s)}) + "\n")
    except OSError:
        return "write-failed"
    return "recorded"


def _attempt_lock_path(sim_folder: Path, model_type: str) -> Path:
    """Path of the lock record for one (simulation folder, model type).

    The coupled model and the TRITON-only model of one event share a simulation folder, so one
    record per folder made a new attempt of either read the other model's live job as the holder
    and `scancel` it. The model type in the name gives each model its own record.
    """
    return sim_folder / f"attempt_lock_{model_type}.json"


#: SLURM job states from which a job can no longer write. Anything else (RUNNING, PENDING,
#: COMPLETING, SUSPENDED, REQUEUED, an unreadable state ...) counts as the holder still
#: being there. COMPLETING is deliberately non-terminal: the job's processes are still
#: being torn down.
_SLURM_TERMINAL_STATES = frozenset(
    {
        "BOOT_FAIL",
        "CANCELLED",
        "COMPLETED",
        "DEADLINE",
        "FAILED",
        # NODE_FAIL is absent on purpose: the job is listed so while its process can still run.
        "OUT_OF_MEMORY",
        "PREEMPTED",
        "REVOKED",
        "TIMEOUT",
    }
)

#: Bound, in seconds, on how long a new attempt waits for a cancelled previous holder to
#: leave the non-terminal states, and the pause between polls.
_ATTEMPT_GUARD_WAIT_S = 180.0
_ATTEMPT_GUARD_POLL_S = 5.0


def _run_slurm_command(cmd: list[str]) -> tuple[int, str]:
    """Run a short Slurm client command; return (returncode, stdout). Never raises."""
    try:
        done = subprocess.run(cmd, capture_output=True, text=True, timeout=30, check=False)
    except (OSError, subprocess.SubprocessError):
        return 127, ""
    return done.returncode, done.stdout


def _full_state_name(token: str) -> str:
    """Normalise a `sacct` State token: upper-case, and undo the `+` it appends to a name cut
    at the column width (`CANCELLED+` is Slurm's own marker for a cancelled job; `OUT_OF_ME+`
    is a cut name). A cut name resolves to the one terminal state it starts with, else to the stem."""
    token = token.upper()
    if not token.endswith("+"):
        return token
    stem = token.rstrip("+")
    matches = [s for s in _SLURM_TERMINAL_STATES if s.startswith(stem)]
    return matches[0] if len(matches) == 1 else stem


def _slurm_job_state(jobid: str, run_cmd=_run_slurm_command) -> str | None:
    """Slurm state of `jobid`: an upper-case state token, None when Slurm no longer knows
    the job, or "UNKNOWN" when neither query could answer.

    `squeue` answers for jobs still in the controller's memory; `sacct` covers the ones
    that have aged out of it. `run_cmd(cmd) -> (returncode, stdout)` is the seam a test
    replaces with recorded command output.
    """
    rc, out = run_cmd(["squeue", "-h", "-j", jobid, "-o", "%T"])
    if rc == 0 and out.strip():
        return out.split()[0].rstrip("+").upper()
    rc, out = run_cmd(["sacct", "-X", "-n", "-j", jobid, "-o", "State%20"])
    if rc != 0:
        return "UNKNOWN"
    for line in out.splitlines():
        if line.strip():
            return _full_state_name(line.split()[0])
    return None


def _read_attempt_lock(lock: Path) -> dict | None:
    """The lock record, or None when absent or unreadable (an unreadable record names no holder)."""
    try:
        record = json.loads(lock.read_text())
    except (OSError, ValueError):
        return None
    return record if isinstance(record, dict) else None


def _acquire_scenario_attempt(
    sim_folder: Path,
    jobid: str | None,
    node: str | None,
    *,
    model_type: str,
    scenario_label: str,
    run_cmd=_run_slurm_command,
    sleep=time.sleep,
    clock=time.monotonic,
    wait_s: float = _ATTEMPT_GUARD_WAIT_S,
    poll_s: float = _ATTEMPT_GUARD_POLL_S,
) -> str | None:
    """Take the per-scenario-and-model attempt lock for SLURM job `jobid`; return a refusal message or None.

    Why: Snakemake's Slurm executor resubmits a job it saw end as NODE_FAIL while that job's
    process can still be alive on the failed node, so two jobs wrote one scenario's output
    directory at once (measured: interleaved steps in outfall_stage.bin). The record in the
    simulation directory names the job holding the scenario. A record naming a DIFFERENT job
    in any state but a final one gets that job `scancel`led and polled until it reaches a final
    state, for at most `wait_s`; a holder that never does yields a refusal and the directory is
    left untouched (the lock is NOT written). NODE_FAIL is deliberately NOT final: Slurm lists
    the incident's holder that way while its process kept writing on the lost node, so it is
    shown gone only once the node is back and the job reports a final state. A record naming a
    job in a final state never blocks.
    """
    if not jobid:
        return None  # local / serial run: no Slurm, no second job to guard against
    lock = _attempt_lock_path(sim_folder, model_type)
    record = _read_attempt_lock(lock)
    holder = str(record.get("slurm_jobid")) if record and record.get("slurm_jobid") else None
    if holder is not None and holder != jobid:
        state = _slurm_job_state(holder, run_cmd)
        if state is not None and state not in _SLURM_TERMINAL_STATES:
            logger.warning(
                f"Scenario {scenario_label} is held by job {holder} (state {state}); cancelling it before this attempt."
            )
            run_cmd(["scancel", holder])
            deadline = clock() + wait_s
            while True:
                sleep(poll_s)
                state = _slurm_job_state(holder, run_cmd)
                if state is None or state in _SLURM_TERMINAL_STATES:
                    break
                if clock() >= deadline:
                    return (
                        f"Refusing to run scenario {scenario_label}: job {holder} (node "
                        f"{record.get('node')}) still holds it in state {state} after scancel and "
                        f"{wait_s:.0f} s of waiting, so a second writer could corrupt its output. "
                        f"Nothing was written. The holder's record is {lock}. A node that is down or "
                        f"lost keeps its job in NODE_FAIL or COMPLETING while the process may still "
                        f"write: the node must be back (the job then reports a final state) before the "
                        f"record can be cleared or the attempt rerun. Check `squeue -j {holder}` and "
                        f"`scontrol show job {holder}`."
                    )
    sim_folder.mkdir(parents=True, exist_ok=True)
    tmp = lock.with_suffix(".json.tmp")
    tmp.write_text(
        json.dumps(
            {
                "slurm_jobid": jobid,
                "node": node,
                "acquired_at": datetime.datetime.now().isoformat(),
            }
        )
    )
    os.replace(tmp, lock)
    return None


def _release_scenario_attempt(sim_folder: Path, jobid: str | None, model_type: str) -> None:
    """Remove the lock record of `model_type` if it still names `jobid`. Never raises: release is bookkeeping."""
    lock = _attempt_lock_path(sim_folder, model_type)
    record = _read_attempt_lock(lock)
    if record is None or str(record.get("slurm_jobid")) != str(jobid):
        return
    try:
        lock.unlink(missing_ok=True)  # EXEMPT-DU: status-flag
    except OSError as err:
        logger.warning(f"Could not release attempt lock {lock}: {err}")


#: SLURM step names that are never the solver. `.batch` and `.extern` are SLURM's own
#: bookkeeping steps; `python` is this runner itself, launched by the jobstep plugin's srun
#: (the `.0` whose id this whole mechanism exists to stop recording). Anything else under
#: our allocation is the binary we launched.
_NON_SOLVER_STEP_NAMES = frozenset({"batch", "extern", "python"})


def _parse_step_ids(text: str) -> list[str]:
    """Solver step SUFFIXES from `sacct -n -P -o JobID,JobName` output.

    Rows are `{jobid}.{step}|{name}`. The allocation row (no `.`) and every
    `_NON_SOLVER_STEP_NAMES` row are dropped; what remains is the launched binary.
    """
    found: list[str] = []
    for line in (text or "").splitlines():
        parts = line.strip().split("|")
        if len(parts) < 2 or "." not in parts[0]:
            continue
        suffix = parts[0].rsplit(".", 1)[1].strip()
        name = parts[1].strip().lower()
        if suffix.isdigit() and name and name not in _NON_SOLVER_STEP_NAMES:
            found.append(suffix)
    return found


def _read_launched_step_id(analysis, model_type: str) -> str | None:
    """The SLURM step id of the srun THIS runner launched, or None.

    The runner's own ``SLURM_STEP_ID`` is the jobstep plugin's srun -- always ``.0`` -- so
    recording it collapses every attempt of a resumed sim onto one ledger key. The solver
    runs as a CHILD srun with its own id, and SLURM's own record is the only authority for
    it: the child cannot report it (``srun`` execs the binary directly, with no shell in
    the step to write from) and the parent cannot read the child's environment.

    Queried, never inferred, and NEVER fatal -- this is diagnostic metadata, so every
    failure path returns None and the caller falls back to today's value. A None is
    strictly better than a wrong id: ``read_attempt_index_by_jobstep`` SKIPS a null-step
    row, whereas a wrong id silently mislabels an attempt.

    Three refusals, each measured rather than defensive:

    1. No ``$SLURM_JOB_ID`` -- local and serial runs have no step to name, so the whole
       path no-ops and those runs stay byte-identical to before this existed.
    2. ``multi_sim_run_method == "1_job_many_srun_tasks"`` -- N concurrent sims SHARE one
       allocation there, so a solver-named step under this ``$SLURM_JOB_ID`` may belong to
       a different event entirely. This is the same srun-step aliasing that makes
       ``workflow.py``'s ``_aliased_jids`` guard refuse to classify a shared jobid, and it
       is refused here for the same reason.
    3. Anything other than exactly ONE solver step -- zero means the query missed, and two
       or more means the allocation cannot attribute a step to this attempt. Under
       ``batch_job`` each attempt is its own sbatch job with one solver step, so a
       multi-match is a signal that the assumption no longer holds; picking the highest id
       would be plausible rather than defensible, and a wrong pick is the one outcome worse
       than no pick.

    SOURCE: ``sacct`` only, deliberately. A ``scontrol show step`` probe first would avoid
    slurmdbd lag, but its output format is not the pipe-delimited ``JobID|JobName`` this
    parses and no live cluster was reachable to confirm the real field names -- shipping a
    parser for an unverified format would violate the same never-propose-an-unconfirmed-HPC-
    change norm that ruled out wrapping the srun payload. The lag is instead absorbed by a
    bounded retry, and adding the ``scontrol`` tier is a one-probe follow-up.
    """
    try:
        import subprocess as _sp
        import time as _t

        job_id = os.environ.get("SLURM_JOB_ID")
        if not job_id:
            return None
        if getattr(analysis.cfg_analysis, "multi_sim_run_method", None) == "1_job_many_srun_tasks":
            return None

        argv = ["sacct", "-j", job_id, "-n", "-P", "-o", "JobID,JobName"]
        for attempt in range(3):
            # Exit status read from the actuator, never through a pipe: a piped status is
            # the pipe's, so a failed query would read as success and a missing id as real.
            proc = _sp.run(argv, capture_output=True, text=True, timeout=30)
            if proc.returncode == 0:
                steps = _parse_step_ids(proc.stdout)
                if len(steps) == 1:
                    return steps[0]
                if len(steps) > 1:
                    logger.debug(f"{len(steps)} solver steps under job {job_id}; refusing to guess")
                    return None
            # Zero rows is the slurmdbd-lag signature -- the step ended microseconds ago.
            if attempt < 2:
                _t.sleep(2)
        return None
    except Exception:  # noqa: BLE001 -- diagnostic metadata must never fail a finished sim
        return None


def _native_compile_error_or_skip_in_container(analysis, system, model_type: str) -> str | None:
    """Native mode: return an error message if the model's backend is not compiled,
    else None. Container mode: always None (no-op).

    Mirrors setup_workflow.py's container compile-skip (_native_compile). In container
    mode the on-cluster compile is skipped (compilation_*_successful is legitimately
    False) and the sim runs `apptainer exec {sif} {exe_in_sif}` (run_simulation.py),
    so demanding a native build here would wrongly fail a valid container run.

    The per-model check is the adapter's ``provision`` act (ADR-2): it owns the build each
    solver needs and raises with the message this caller reports, so no key is compared here.
    """
    if analysis.cfg_analysis.execution_environment == "container":
        return None
    try:
        registry.get(model_type).provision(system)
    except ValueError as exc:
        # The base spelled these messages HERE, and the analysis path spells the coupled one
        # without the hyphen ("TRITONSWMM has not been compiled", pinned by
        # tests/test_synth_container_mode.py). Both spellings are behaviour, so the runner asks
        # the adapter for its own: the refusal text is a descriptor field (DR-4), which keeps
        # this site free of an adapter table (DR-3) and of an adapter-key literal (T7).
        return registry.descriptor(model_type).compile_refusal or str(exc)
    return None


def _account_for_incomplete_run(
    scenario,
    run,
    analysis,
    model_logfile,
    *,
    event_iloc,
    model_type,
    resumed_step,
    marker_ctx,
    reason: adapters_base.IncompleteReason | None = None,
) -> int:
    """Account for a solver attempt that ended without completing, and return the runner's exit code 1.

    ``reason`` is what the adapter says of the last launch stage. When a retry would repeat it and the
    consecutive-failure budget is enabled, the whole budget is spent at once.

    Raises ``PMIxSharedMemoryError`` when the model log carries the PMIx ``gds/shmem2`` text; the caller's
    ``except`` arm then logs the cause and its remedy and records the terminal failure once.
    """
    logger.error(f"[{event_iloc}] Simulation did not complete successfully")
    # A resume the solver refused because the exchange-replay side-file stops short of the
    # checkpoint it was handed would be refused again by every retry: the picker returns the
    # same newest cfg. Set aside the checkpoints the side-file does not cover HERE, while this
    # attempt's model log still holds the refusal (the next attempt's launch sets this log aside), so the
    # next attempt resumes from one it does cover. Sited before the failure is counted and
    # caught on its own: the attempt still fails and is counted exactly as before, so the
    # budget is unchanged, and a defect in the repair must not turn into a second failure.
    try:
        _fallback = run.fall_back_from_exchange_replay_refusal(
            model_logfile, resumed_step=resumed_step, model_type=model_type
        )
        if _fallback is not None:
            logger.warning(f"[{event_iloc}] {_fallback.message}")
    except Exception as _fb_err:
        logger.warning(f"[{event_iloc}] exchange-replay resume fallback failed (non-fatal): {_fb_err}")
    # Raised inside the caller's try so its except arm logs the PMIx cause and its remedy
    # and records the terminal failure once. Without this call a SLURM run, the only
    # path that runs MPI under PMIx, ends as a bare "did not complete" and a _failed_
    # marker, because this runner never goes through finalize_sim.
    from hhemt.run_simulation import raise_if_pmix_gds_failure

    raise_if_pmix_gds_failure(model_logfile, event_iloc=event_iloc, model_type=model_type)
    if (
        reason is not None
        and reason.retry_repeats
        and (budget := analysis.cfg_analysis.hpc_consecutive_failure_budget_simulate) > 0
    ):
        _n_fail = _bump_terminal_failures(scenario, model_type, floor=budget)
        if _n_fail is not None:
            logger.error(
                f"[{event_iloc}] A retry would repeat this failure: {reason.text}. Consecutive terminal failures "
                f"for this (member, event, model_type) set to {_n_fail} of {budget} budgeted; it is not "
                "launched again until a forced re-run."
            )
    else:
        _n_fail = _bump_terminal_failures(scenario, model_type)
        if _n_fail is not None:
            logger.error(
                f"[{event_iloc}] Consecutive terminal failures for this "
                f"(member, event, model_type): {_n_fail} of "
                f"{analysis.cfg_analysis.hpc_consecutive_failure_budget_simulate} budgeted."
            )
    _write_failed_marker(marker_ctx)
    return 1


def main():
    """Main entry point for simulation execution subprocess."""
    parser = argparse.ArgumentParser(description="Run a single simulation in a subprocess")
    parser.add_argument(
        "--event-iloc",
        type=int,
        required=True,
        help="Integer index of the weather event to simulate",
    )
    parser.add_argument(
        "--system-config",
        type=Path,
        required=True,
        help="Path to system configuration YAML file",
    )
    parser.add_argument(
        "--analysis-config",
        type=Path,
        required=True,
        help="Path to analysis configuration YAML file",
    )
    parser.add_argument(
        "--hpc-system-config",
        type=Path,
        required=False,
        default=None,
        help="Optional path to the per-HPC-system configuration YAML file",
    )
    parser.add_argument(
        "--target-partition",
        type=str,
        required=False,
        default=None,
        help=(
            "Phase-4 (4c): partition whose PartitionSpec GPU hardware/backend is "
            "resolved + injected into TRITONSWMM_system (the ensemble/sim partition "
            "this sim runs on). Optional; absent => CPU/no-GPU."
        ),
    )
    parser.add_argument(
        "--model-type",
        type=str,
        choices=list(registry.keys()),
        default="tritonswmm",
        help="Model type to run (default: tritonswmm)",
    )
    parser.add_argument(
        "--member-id",
        type=str,
        default=None,
        help=(
            "Sensitivity member id (omitted for multisim runs). When set, "
            "the at-most-once submission sentinel is keyed on simulation_{model_type}_member_{member_id}; "
            "otherwise it is keyed on run_{model_type}."
        ),
    )
    parser.add_argument(
        "--pickup-where-leftoff",
        action="store_true",
        default=False,
        help="Resume simulation from last checkpoint if available",
    )
    parser.add_argument(
        "--flag-output",
        type=Path,
        default=None,
        help="Path to the _status/*.flag marker to write on success (toolkit-managed; optional for legacy CLI use)",
    )
    parser.add_argument(
        "--rule-name",
        type=str,
        default=None,
        help="Snakemake rule name for the flag sidecar payload",
    )
    parser.add_argument(
        "--event-id",
        type=str,
        default=None,
        help="Event id slug for the flag sidecar payload",
    )
    parser.add_argument(
        "--defer-terminal-markers",
        action="store_true",
        default=False,
        help=(
            "Option A (in-rule processing): write NO _status/_completed/ marker and do NOT "
            "unlink _status/_submitted/ at sim end -- the process runner that follows in the "
            "same shell owns both (process_timeseries_runner --write-terminal-markers). "
            "_failed/ on a SIM failure and _submitted/ at start are written as before."
        ),
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        default=False,
        help=(
            "The run's debug flag. Today it does one thing: a coupled clean start keeps the "
            "previous run's snapshot files (the base cfg carries swmm_snapshot_keep_previous=1) "
            "instead of removing them."
        ),
    )
    parser.add_argument(
        "--execution-locus",
        type=str,
        choices=["local", "slurm"],
        default=None,
        help=(
            "Resolved execution LOCUS of the emitted workflow, supplied by the driver "
            "at Snakefile-generation time. Governs srun-wrapping. Absent => fall back "
            "to the multi_sim_run_method dispatch-family label."
        ),
    )
    try:
        args = parser.parse_args()
    except SystemExit as e:
        if e.code != 0:
            logger.error("Failed to parse command-line arguments")
            return 2
        return 2

    # Validate paths
    if not args.analysis_config.exists():
        logger.error(f"Analysis config not found: {args.analysis_config}")
        return 2
    if not args.system_config.exists():
        logger.error(f"System config not found: {args.system_config}")
        return 2
    if args.hpc_system_config is not None and not args.hpc_system_config.exists():
        logger.error(f"HPC system config not found: {args.hpc_system_config}")
        return 2

    # At-most-once-execution sentinel handle. Initialized to None so the
    # finally cleanup below is safe even if an exception fires before the
    # sentinel write (e.g., scenario instantiation failure). Charset note:
    # event_id (and member_id for sensitivity) flow into the sentinel filename
    # but have already been validated at config load against
    # ^[A-Za-z0-9_.]+$, so no re-validation is needed here.
    _sentinel: Path | None = None
    _marker_ctx: _MarkerCtx | None = None
    # Bound AFTER scenario construction and read only by the exception handler's
    # consecutive-failure increment. Declared out here, beside the two sentinels above and
    # for the same reason: the try opens before the scenario exists, so an exception raised
    # during setup reaches the handler with the in-block name unbound, and `locals()`
    # probing for it is a reflection trick where a declared None is a plain read.
    _scenario_for_budget = None
    # Set only once THIS job holds the per-scenario-and-model attempt lock; the finally releases it.
    # Declared here for the same reason as the names above.
    _attempt_lock_sim_folder: Path | None = None
    _attempt_lock_jobid: str | None = None
    _attempt_lock_model_type: str | None = None
    # Set when the attempt guard refuses this job; the finally then writes no terminal marker.
    _attempt_refused = False

    try:
        # Import here to avoid import errors if dependencies are missing
        from hhemt.analysis import TRITONSWMM_analysis
        from hhemt.config.hpc_system import resolve_additional_modules, resolve_gpu_target
        from hhemt.config.loaders import load_hpc_system_config
        from hhemt.run_simulation import model_logfile_for, run_launch_stages, walltime_ledger_for
        from hhemt.scenario import TRITONSWMM_scenario
        from hhemt.system import TRITONSWMM_system

        # Log workflow context for traceability
        log_workflow_context(logger)

        logger.info(f"Loading system configuration from {args.system_config}")
        # Phase-4 (4c): resolve + inject GPU hardware/backend + modules from the
        # per-HPC-system config + the target (sim) partition (retired off system_config).
        cfg_hpc = load_hpc_system_config(args.hpc_system_config) if args.hpc_system_config else None
        gpu_hardware, gpu_compilation_backend = resolve_gpu_target(cfg_hpc, args.target_partition)
        additional_modules = resolve_additional_modules(cfg_hpc)
        system = TRITONSWMM_system(
            args.system_config,
            gpu_hardware=gpu_hardware,
            gpu_compilation_backend=gpu_compilation_backend,
            additional_modules=additional_modules,
            # OBSERVER: this process only reads compile state. Writing the SHARED
            # system_log.json here is the measured `log write (open failed)` failure
            # under ~30 concurrent runners on WekaFS (change 1028-1828); the analysis
            # construction below already passes the same flag for the same reason.
            skip_log_update=True,
        )

        logger.info(f"Loading analysis configuration from {args.analysis_config}")
        analysis = TRITONSWMM_analysis(
            analysis_config_yaml=args.analysis_config,
            system=system,
            skip_log_update=True,
            is_main_orchestrator=False,
            hpc_system_config_yaml=args.hpc_system_config,
        )

        event_iloc = args.event_iloc
        model_type = args.model_type
        # The adapter whose launch this attempt runs: the checkpoint acts and the launch
        # description are its (DR-5), so the runner asks it rather than testing the key.
        _adapter = registry.get(model_type)
        _descriptor = _adapter.declare()
        logger.info(f"Running {model_type} simulation for event_iloc={event_iloc}")

        scenario = TRITONSWMM_scenario(event_iloc, analysis)
        _scenario_for_budget = scenario

        # At-most-once-execution submission sentinel. Written atomically via
        # temp + os.replace; guarded on $SLURM_JOB_ID so the path is a no-op
        # for local runs. Filename pattern matches what
        # SnakemakeWorkflowBuilder._reconcile_inflight_submissions() looks
        # for. R2 reconciliation: Python-side failures (exceptions, non-zero
        # returns) MUST delete the sentinel via the finally clause below so
        # the next driver does not block on a zombie sim; the sentinel only
        # legitimately survives when the OS-level worker process dies
        # without running its finally (SLURM-killed worker, hardware fault).
        _jobid = os.environ.get("SLURM_JOB_ID")
        if _jobid:
            event_id = scenario.event_id
            analysis_dir = analysis.analysis_paths.analysis_dir
            _subdir = Path(analysis_dir) / "_status" / "_submitted"
            _subdir.mkdir(parents=True, exist_ok=True)
            if args.member_id:
                _sentinel = _subdir / f"simulation_{model_type}_member_{args.member_id}_evt-{event_id}.json"
                _rule_token = f"simulation_{model_type}_member_{args.member_id}_evt-{event_id}"
            else:
                _sentinel = _subdir / f"run_{model_type}_evt-{event_id}.json"
                _rule_token = f"run_{model_type}_evt-{event_id}"
            _tmp = _sentinel.with_suffix(".json.tmp")
            _tmp.write_text(
                json.dumps(
                    {
                        "slurm_jobid": _jobid,
                        "run_uuid": os.environ.get("SLURM_JOB_NAME"),
                        "sa_id": args.member_id,
                        "model_type": model_type,
                        "event_id": event_id,
                        "submitted_at": datetime.datetime.now().isoformat(),
                    }
                )
            )
            os.replace(_tmp, _sentinel)
            # O21: per-allocation SLURM QUEUE time. Captured HERE, at process start, and
            # NOT at sim-finalize like wall_s: a walltime-killed runner never reaches
            # finalize, and a killed allocation's queue wait is exactly the one a modeler
            # most wants counted. `Planned` is final the moment the worker runs (a job that
            # has STARTED necessarily has a Start), so there is no accounting-lag window.
            # All branching lives in _record_queue_time so it is unit-testable; the outcome
            # token is logged rather than discarded so an operator can tell a
            # not-applicable run from a probe failure without reading the ledger.
            _q_outcome = _record_queue_time(
                model_logfile=model_logfile_for(analysis, event_iloc, model_type),
                jobid=_jobid,
                run_method=analysis.cfg_analysis.multi_sim_run_method,
                event_iloc=event_iloc,
            )
            logger.info(f"[{event_iloc}] SLURM queue-time capture: {_q_outcome}")
            # mechanism (b): the worker has started → the submitter-side _queued/
            # sentinel for this token is superseded by _submitted/. Unlink it so the
            # two artifact classes stay mutually exclusive. (A worker hard-killed
            # before this line leaves an orphan _queued/ that the reconcile ages out
            # via the mtime fail-safe / treats as non-authoritative — never acted on.)
            # EXEMPT-DU: status-dir-cleanup
            (Path(analysis_dir) / "_status" / "_queued" / f"{_rule_token}.json").unlink(missing_ok=True)
            _completed_dir = Path(analysis_dir) / "_status" / "_completed"
            _failed_dir = Path(analysis_dir) / "_status" / "_failed"
            _completed_dir.mkdir(parents=True, exist_ok=True)
            _failed_dir.mkdir(parents=True, exist_ok=True)
            _marker_payload_base = {
                "slurm_jobid": _jobid,
                "run_uuid": os.environ.get("SLURM_JOB_NAME"),
                "sa_id": args.member_id,
                "model_type": model_type,
                "event_id": event_id,
            }
            _marker_ctx = _MarkerCtx(
                jobid=_jobid,
                rule_token=_rule_token,
                payload_base=_marker_payload_base,
                failed_dir=_failed_dir,
                completed_dir=_completed_dir,
            )
            # A killed attempt writes _failed/{rule_token}.json and nothing ever
            # unlinks it, so the NEXT attempt's finally-guard
            # (`not _completed.exists() and not _failed.exists()`) short-circuits
            # False and a SUCCESSFUL attempt can never write _completed/ — the token
            # stays latched failed. Clear the PRIOR attempt's marker here, at runner
            # start, where the only marker that can exist is a stale one. Doing this
            # in the finally instead would delete the marker THIS attempt's own
            # failure paths just wrote and stamp a failed sim completed.
            (_failed_dir / f"{_marker_ctx.rule_token}.json").unlink(missing_ok=True)  # EXEMPT-DU: status-flag

        # Verify scenario is prepared (check scenario prep log)
        scenario.log.refresh()
        if not scenario.log.scenario_creation_complete.get():
            logger.error(f"[{event_iloc}] Scenario not prepared. Cannot run simulation.")
            _bump_terminal_failures(scenario, model_type)
            _write_failed_marker(_marker_ctx)
            return 1

        # Get model-specific log for this simulation
        model_log = scenario.get_log(model_type)

        # Verify model-specific compilation (native mode only). In container mode
        # the SIF carries the pre-built binary, setup skipped the on-cluster compile
        # (setup_workflow.py _native_compile), so compilation_*_successful is
        # legitimately False and the sim runs `apptainer exec {sif} {exe_in_sif}`
        # (run_simulation.py) — no native build is needed.
        _compile_error = _native_compile_error_or_skip_in_container(analysis, system, model_type)
        if _compile_error is not None:
            logger.error(f"[{event_iloc}] {_compile_error}")
            _bump_terminal_failures(scenario, model_type)
            _write_failed_marker(_marker_ctx)
            return 1

        # DURABLE CONSECUTIVE-FAILURE BUDGET GATE. Sited HERE -- after the cheap
        # deterministic preconditions above and BEFORE prepare_simulation_command -- because
        # the runner is the only party that both persists state across Snakemake processes
        # and sits upstream of the solver launch, which is what makes an additive bound
        # possible at all. The refusal does NOT increment the counter: nothing was launched,
        # and a refusal that counted itself would inflate the record of what the solver
        # actually attempted.
        _budget_refusal = _consecutive_failure_budget_refusal(
            scenario, model_type, analysis.cfg_analysis.hpc_consecutive_failure_budget_simulate, event_iloc
        )
        if _budget_refusal is not None:
            logger.error(f"[{event_iloc}] {_budget_refusal}")
            _write_failed_marker(_marker_ctx)
            return 1

        # PER-SCENARIO ATTEMPT GUARD. Sited after the budget gate and BEFORE the deterministic
        # prune and prepare_simulation_command, which both mutate the scenario's output
        # directory: a second job on the same scenario (Snakemake resubmits a job it saw end
        # as NODE_FAIL while the first process is still alive on the failed node) must be
        # cancelled, or refused, before this attempt touches anything. Like the budget
        # refusal, a guard refusal does not count as a solver failure: nothing was launched.
        _guard_refusal = _acquire_scenario_attempt(
            scenario.scen_paths.sim_folder,
            _jobid,
            os.environ.get("SLURMD_NODENAME") or os.environ.get("SLURM_NODELIST"),
            model_type=model_type,
            scenario_label=f"{scenario.event_id}/{model_type} (event_iloc={event_iloc})",
        )
        if _guard_refusal is not None:
            logger.error(f"[{event_iloc}] {_guard_refusal}")
            # Another attempt still holds this scenario, so this job concludes nothing about
            # the scenario: no failed marker (it would latch the scenario failed under the
            # live attempt, whose own completed marker the finally then skips) and no
            # completed marker either; `_attempt_refused` suppresses the finally's.
            _attempt_refused = True
            return 1
        if _jobid:
            _attempt_lock_sim_folder = scenario.scen_paths.sim_folder
            _attempt_lock_jobid = _jobid
            _attempt_lock_model_type = model_type

        # Get the run object and prepare the simulation command
        run = scenario.run
        logger.info(f"[{event_iloc}] Preparing {model_type} simulation...")

        # KR-a: deterministic same-timestep interruption. The kill watcher fires on a 2 s
        # POLL, so a fast config overshoots the scheduled checkpoint by however many
        # reporting steps it wrote between the threshold being met and the SIGTERM landing;
        # the picker then resumes from that overshoot and the realized resume boundary
        # VARIES PER CONFIG. Prune the overshoot HERE, before prepare_simulation_command —
        # the picker runs INSIDE it (run_simulation.py's hotstart branch), so a prune sited
        # after this call is a silent no-fix: the cfg is already chosen and the command
        # already built.
        #
        # Index: n_resumes is read PRE-prepare, so it is the count of resumes ALREADY done
        # (prepare's own increment has not fired). After k resumes, the interruption that
        # produced the cfgs on disk was armed at schedule[k], so the resume must come from
        # schedule[k] — no offset. Attempt 0 and attempt 1 both read k == 0; the EMPTY cfg
        # dir on attempt 0 is what disambiguates them, which is why the helper's
        # empty-dir no-op is load-bearing rather than defensive.
        _sched_pre = getattr(analysis.cfg_analysis, "resume_interruption_schedule", None)
        if _sched_pre and _descriptor.writes_checkpoints:
            _k_pre = scenario.get_log(model_type).n_resumes.get() or 0
            if _k_pre >= len(_sched_pre):
                # Schedule spent: this is a genuine transient retry of the final attempt,
                # not a harness-ordered resume. Resume from wherever the sim actually got
                # to; pruning here would rewind real progress.
                logger.info(
                    f"[{event_iloc}] Resume schedule spent (n_resumes={_k_pre} >= "
                    f"{len(_sched_pre)}); no interruption prune applied."
                )
            else:
                _target_step = _sched_pre[_k_pre]
                _n_pruned = _adapter.prune_hotstart_cfgs_above_step(run, target_step=_target_step)
                if _n_pruned:
                    logger.info(
                        f"[{event_iloc}] Deterministic-resume prune: removed {_n_pruned} "
                        f"hotstart cfg(s) above reporting step {_target_step}; this attempt "
                        f"will resume from exactly step {_target_step}."
                    )
                elif _k_pre > 0:
                    # k > 0 means a resume DID happen, so cfgs must exist; zero removed means
                    # the sim stopped exactly on the boundary (fine) — logged for the record.
                    logger.info(
                        f"[{event_iloc}] Deterministic-resume prune: no overshoot above "
                        f"reporting step {_target_step} (already exact)."
                    )
                else:
                    # k == 0 with cfgs present is ambiguous: attempt 1 (correct, handled
                    # above by a non-zero prune) OR a re-dispatched attempt 0 after a
                    # non-harness failure, whose resume will consume a schedule slot the
                    # harness never ordered. WARN rather than raise: a raise would break
                    # legitimate transient retries, and the mis-indexing predates KR-a.
                    _cfg_dir_pre = _adapter.hotstart_cfg_dir(run)
                    if _cfg_dir_pre is not None and _cfg_dir_pre.exists() and any(_cfg_dir_pre.glob("*.cfg")):
                        logger.warning(
                            f"[{event_iloc}] Hotstart cfgs present with n_resumes=0 — this attempt "
                            "may be a transient retry of the FRESH attempt, in which case the resume "
                            "it is about to perform will consume a schedule slot the harness did not "
                            "order and every later boundary shifts by one entry. Inspect the sim log."
                        )

        # Multi-resume deterministic interruption harness (synthetic resume arm
        # ONLY). Armed iff the analysis config opts in via
        # resume_interruption_schedule (a non-empty tuple of absolute cumulative
        # checkpoint indices) AND the persisted n_resumes count is still
        # < len(schedule), so K entries yield exactly K resumes across K+1 attempts
        # and the final attempt runs to completion. Production / clean-arm /
        # non-synthetic configs never set the field (default None), so this path is
        # byte-identical to a plain proc.wait() there (no Snakemake-emitter or
        # CLI-flag change). NOTE: the retries: cap (hpc_restart_times_simulate) MUST
        # be >= len(schedule) + 1. Applied per launch stage: each stage's wait is armed
        # by the same rule, with n_resumes read at that stage's own launch.
        _schedule = getattr(analysis.cfg_analysis, "resume_interruption_schedule", None)
        _gb_dir = record_dir_for(scenario.scen_paths.sim_folder, model_type)
        # n_done is the CUMULATIVE resume count read AFTER the first stage's command was prepared, so it
        # reflects this attempt's baseline (n_resumes is never reset; run_simulation's increment is its only
        # writer), and start_time is taken at that stage's launch.
        _chain_state: dict = {"n_done": None, "start_time": time.time()}

        def _before_launch(stage_index: int, stage_cmd: list[str], stage_logfile) -> None:
            # Launch the executable (not the runner!)
            logger.info(f"[{event_iloc}] Running {model_type} simulation (launch stage {stage_index})...")
            logger.info(f"[{event_iloc}] Command: {' '.join(stage_cmd)}")
            logger.info(f"[{event_iloc}] Log file: {stage_logfile}")
            if _chain_state["n_done"] is None:
                _chain_state["start_time"] = time.time()
                reset_record_dir(_gb_dir)  # stale per-task records from a prior attempt must not fold in
                _chain_state["n_done"] = scenario.get_log(model_type).n_resumes.get() or 0

        def _wait_for_stage(proc, stage_logfile, stage_index: int) -> tuple[int, bool]:
            # B-iii CONSUME. Clear the force marker NOW -- after Popen returned (the solver is
            # launched) and BEFORE the wait. Not before prepare_simulation_command (the gate
            # would then short-circuit and no solver would run) and NOT at the terminal
            # write below: a walltime kill between launch and that write would leave the
            # marker set, the retry would re-prune the fresh run's own checkpoints and restart
            # from zero on every kill -- an infinite zero-restart. Cleared here, the forced run
            # IS an ordinary run and a later kill takes today's retry path (truncated run log
            # defeats the triton gate; swmm_open reopens hydraulics.rpt at every coupled init
            # so an unfinalized rpt defeats the tritonswmm gate) and RESUMES from the fresh
            # checkpoints. Residual, stated: a kill in the window between Popen returning and
            # this write landing leaves the marker set with ~zero fresh checkpoints, so the
            # retry re-prunes nothing of value and restarts from zero once -- bounded, never a
            # strand. Fresh get_log() so the write overlays only this field (lost-update
            # discipline, see the terminal-write comment below).
            _ml_consume = scenario.get_log(model_type)
            if _ml_consume.force_rerun_pending.get():
                _ml_consume.force_rerun_pending.set(False)
            _n_now = scenario.get_log(model_type).n_resumes.get() or 0
            if _schedule is not None and _descriptor.writes_checkpoints and _n_now < len(_schedule):
                logger.info(
                    f"[{event_iloc}] Multi-resume interruption kill ARMED: "
                    f"SIGKILL at checkpoint index {_schedule[_n_now]} "
                    f"(resume {_n_now + 1} of {len(_schedule)})."
                )
                return (
                    run.wait_with_deterministic_checkpoint_kill(
                        proc, model_type=model_type, n_checkpoints=_schedule[_n_now]
                    ),
                    False,
                )
            # L3 GPU-binding watchdog (hhemt.gpu_bind_guard): a plain wait outside the
            # first window; inside it, a SLURM "Not enough gres to bind" line in the model
            # log SIGTERMs the group (same path as the deterministic kill) and fails the
            # attempt. Inert on CPU rows (the signature cannot appear) and a no-op when the
            # L1 wrapper already refused the launch. Return code checked via status below.
            return wait_with_bind_watchdog(proc, stage_logfile, window_s=120.0)

        def _spawn_stage(stage_cmd: list[str], stage_env: dict[str, str], stage_lf):
            # start_new_session: give the `bash -lc "... srun ... triton.exe"` wrapper its OWN process group so
            # the deterministic-kill watcher can signal the WHOLE group (bash + the srun client) via os.killpg;
            # a plain proc.kill() would orphan the solver step (see wait_with_deterministic_checkpoint_kill).
            return subprocess.Popen(
                stage_cmd,
                env={**os.environ, **stage_env},
                stdout=stage_lf,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )

        # The core's one stage loop assembles (prepare_simulation_command, NOT the recursive runner
        # command), starts, waits for and judges each launch stage, from the first one not yet
        # COMPLETE, and stops the chain at a failed stage (DR-2).
        _chain = run_launch_stages(
            run,
            model_type,
            wait=_wait_for_stage,
            pickup_where_leftoff=args.pickup_where_leftoff,
            verbose=True,
            execution_locus=args.execution_locus,
            debug=args.debug,
            before_launch=_before_launch,
            spawn=_spawn_stage,
        )

        # Check if simulation already completed
        if _chain is None:
            logger.info(f"[{event_iloc}] {model_type} simulation already completed, skipping execution")
            logger.info(f"{model_type} simulation completed successfully")
            _emit_runner_flag(args)
            return 0

        # The last stage started carries the attempt's outcome: the failed stage when the chain stopped
        # early, the final stage otherwise. A one-stage chain is that stage.
        _last_stage = _chain.last
        cmd, env, model_logfile = _last_stage.cmd, _last_stage.env, _last_stage.logfile
        sim_start_reporting_tstep = _last_stage.sim_start_reporting_tstep
        _rc = _last_stage.returncode
        _watchdog_fired = any(s.watchdog_fired for s in _chain.stages)
        _n_done = _chain_state["n_done"]
        start_time = _chain_state["start_time"]

        # Update simulation log with results
        end_time = time.time()
        elapsed = end_time - start_time

        # F11: durable per-attempt wall-time ledger. The perf files (out_*/performance/
        # performanceN.txt) and the model log's sim_run_time_minutes are OVERWRITE-PRONE — a
        # resume re-runs from the checkpoint and overwrites the perf files for the re-run
        # steps, and sim_run_time_minutes is last-exec-only — so a resumed sim's total
        # UNDER-counts (empirically 372.3 s reported vs 489 s actual on member_serial_6_r1, 3
        # resumes). This ledger appends THIS attempt's wall (completed OR harness-killed) BEFORE
        # the next resume can overwrite anything; df_status sums it (fallback to the perf path
        # when absent, so non-resumed + legacy trees are byte-unchanged). Best-effort / non-fatal.
        try:
            import json as _json_wl

            _wl_path = walltime_ledger_for(model_logfile)
            _wl_path.parent.mkdir(parents=True, exist_ok=True)
            with open(_wl_path, "a") as _wl:
                _wl.write(
                    _json_wl.dumps(
                        {
                            "attempt": int(_n_done),
                            "wall_s": float(elapsed),
                            "completed": bool(run.model_run_completed(model_type)),
                            "slurm_jobid": os.environ.get("SLURM_JOB_ID"),
                            # The step id of the srun this runner LAUNCHED, not the one
                            # this runner IS. SLURM_STEP_ID here is the jobstep plugin's
                            # own srun -- always `.0` -- so every attempt of a resumed sim
                            # wrote the same key `{jobid}.0` and read_attempt_index_by_
                            # jobstep's last-wins dict kept only the highest attempt.
                            # Measured on 18396677: `.0` is the python wrapper and `.1`-`.4`
                            # are the four triton.exe solver steps, but the wrapper carried
                            # the `(resume 3)` label while the real steps carried none.
                            # Under job grain this also collapses the Attempts column, which
                            # counts KEYS in this map (metadata.py) and therefore reads
                            # 1 for every resumed sim. The child srun writes its own
                            # SLURM's own record, queried after the step ended -- see
                            # _read_launched_step_id. The env var here is the RUNNER's own
                            # step (the jobstep plugin's `.0`), so recording it collapses
                            # every attempt of a resumed sim onto one ledger key and
                            # under-reports the Attempts column to 1. The query refuses
                            # rather than guesses; None falls back to today's value, which
                            # read_attempt_index_by_jobstep already SKIPS rather than
                            # mislabels.
                            "slurm_step_id": _read_launched_step_id(analysis, model_type)
                            or os.environ.get("SLURM_STEP_ID"),
                            # The reporting step THIS attempt resumed from (0 = fresh).
                            # Additive: makes this append-only, kill-survivable record
                            # carry both the boundary index and the duration, so the
                            # perf-aggregation test can cross-assert it against
                            # log_{model}.json's resume_reporting_tsteps. Purely a
                            # cross-check -- the aggregator joins on the model log, not
                            # on this file.
                            "resume_from_tstep": int(sim_start_reporting_tstep),
                        }
                    )
                    + "\n"
                )
        except OSError as _wl_err:
            logger.warning(f"[{event_iloc}] wall-time ledger append failed (non-fatal): {_wl_err}")

        # WP-2D: durable resume-event record. The next attempt's launch sets the model log this
        # exec just wrote aside, and the log's path then holds only that attempt -- measured at 60
        # of 90 events (67%) on the solver-replay-precision-accounting experiment. Harvest
        # the four-field line NOW, while it still exists, and append it to the per-sim
        # _resume_events ledger, which nothing re-creates per exec. Sibling of the
        # _walltime append above in path, shape and failure posture; the harvest and append
        # live in hhemt.resume_events so a reader can import them without importing this
        # runner (whose module body calls logging.basicConfig).
        try:
            _re_ledger = resume_events.ledger_path_for(model_logfile)
            _re_events = resume_events.harvest_from_logfile(model_logfile)
            # The coupled snapshot step-back the picker took for THIS launch, if any, goes into
            # this exec's snapshot row -- here, immediately after the harvest, because the
            # picker ran in this same process and its record is the decision's own input.
            # The solver's Row-5 line, when present, is read only to corroborate it.
            _re_events = resume_events.annotate_stepback(
                _re_events,
                getattr(run, "stepback_record", None),
                resume_events.stepback_confirmations_from_logfile(model_logfile),
            )
            _re_outcome = resume_events.append_resume_events(
                _re_ledger,
                _re_events,
                attempt=int(_n_done),
                slurm_jobid=os.environ.get("SLURM_JOB_ID"),
            )
            logger.info(f"[{event_iloc}] resume-event ledger: {_re_outcome} ({len(_re_events)} event(s))")

            # WP-2D chunk (3) -- THE READER, and it is a CROSS-EXEC read rather than a
            # read-back of what was just written: read_resume_events returns every row
            # this sim has ever durably recorded, which is the one question no per-exec
            # artifact can answer and the whole reason this ledger exists. Comparing that
            # count against hhemt's own cumulative n_resumes is a marker-drift detector
            # that needs no solver checkout and no second copy of the solver's literal: a
            # reword makes both in-tree copies agree and both wrong, the harvest silently
            # returns nothing, and this arithmetic is what still notices.
            #
            # WARNING and not a raise, and not a failed marker. The simulation finished;
            # resume_events' standing contract is that an observability ledger cannot
            # fail one, and this read is inside the same total handler for the same
            # reason. The operator reads a WARNING in the sim log; nothing downstream
            # keys on it.
            _re_audit = resume_events.audit_resume_evidence(
                resume_events.read_resume_events(_re_ledger), n_resumes=int(_n_done)
            )
            if _re_audit["verdict"] in ("evidence-shortfall", "evidence-absent") or _re_audit.get("alarms"):
                logger.warning(f"[{event_iloc}] resume-event ledger: {_re_audit['summary']}")
            else:
                logger.info(f"[{event_iloc}] resume-event ledger audit: {_re_audit['summary']}")
        except Exception as _re_err:
            # TOTAL, and the widening IS a fix rather than defensiveness. The clause read
            # `except OSError` while the read above was `model_logfile.read_text()`, which
            # raises UnicodeDecodeError -- a ValueError, not an OSError -- on any byte the
            # ambient encoding cannot decode. It escaped to main()'s outer `except
            # Exception` at the bottom of this function, which writes
            # _status/_failed/{rule_token}.json and returns 1, so a simulation that had
            # already finished was recorded FAILED and re-dispatched under
            # hpc_restart_times_simulate.
            #
            # That decode path is now closed one level down by harvest_from_logfile, which
            # reads with errors="replace" and never raises. This clause covers the
            # REMAINDER -- the path construction, the append, the audit, the logging -- and
            # the two are a partition rather than the same guard twice: the inner one
            # preserves the exec's resume evidence through a corrupt byte, which a handler
            # here could only discard.
            logger.warning(f"[{event_iloc}] resume-event ledger step failed (non-fatal): {_re_err}")

        # Check simulation status via log file
        status = (
            "simulation completed" if run.model_run_completed(model_type) else "simulation started but did not finish"
        )

        logger.info(f"[{event_iloc}] Simulation status: {status}")
        logger.info(f"[{event_iloc}] Elapsed time: {elapsed:.2f}s")

        # Re-read the model log before the terminal write (LOST-UPDATE FIX).
        # scenario.get_log() returns a FRESH TRITONSWMM_model_log.from_json(...)
        # object on every call, and LogField.set() auto-writes the WHOLE log. The
        # `model_log` bound above was loaded BEFORE prepare_simulation_command's
        # hotstart branch did `_ml.n_resumes.set(...)` on its own (also fresh)
        # instance — so writing the stale object here CLOBBERED n_resumes straight
        # back to None. Empirically: all 28 sims of the synth_cc_resume arm carried
        # n_resumes=None despite ~19 resumes each, which would have handed the
        # resume-sensitivity EDA member (which MUST read n_resumes from df_status)
        # a silently-empty panel.
        model_log = scenario.get_log(model_type)

        # Update model log with the ACTUAL completion outcome of this run (NOT an
        # unconditional True). model_run_completed re-derives completion from the
        # log markers this subprocess just wrote plus, for coupled tritonswmm, the
        # finalized-rpt gate — so a coupled sim that exited over a 0-byte/truncated
        # hydraulics.rpt records False and the SLURM retry resumes instead of the
        # completion gate falsely marking it done (poisoning the field it reads).
        # M4: two sets and a redundant explicit write() were three read-modify-write
        # cycles -- three renames of one name -- where one suffices.
        with model_log.deferred_writes():
            model_log.simulation_completed.set(scenario.run.model_run_completed(model_type))
            model_log.sim_run_time_minutes.set(elapsed / 60.0)

        # GPU-binding verdict (L1/L2 records + L3 flag) -> per-scenario artifact read by df_status.
        # A FAILING verdict is the Shape 2.2 "retry FRESH" trigger: set the B-iii force marker so
        # the next attempt's prepare_simulation_command prunes config_NNNN.cfg to step 0 and the
        # existing consume (right after Popen) clears it. Second and only other writer of that
        # marker besides _apply_force_rerun (analysis.py). ONLY when a guard was emitted for this
        # launch (HHEMT_GB_RECORD_DIR in the env prepare_simulation_command returned -- the UVA gres
        # multi-GPU batch_job form), or the L3 watchdog fired (form-agnostic: the SLURM short-step
        # signature is decisive whatever the launch form): every other form (CPU/swmm, single-GPU,
        # Frontier gpus-mode, 1_job_many_srun_tasks, local-in-allocation) writes no artifact, so
        # df_status reads None -> "not measured", never a spurious not_evaluated.
        if ("HHEMT_GB_RECORD_DIR" in env or _watchdog_fired) and _descriptor.launch_capabilities.accepts(
            adapters_base.ParallelForm.GPU
        ):
            _gb = consolidate_records(
                _gb_dir,
                expected_per_node=int(
                    os.environ.get("HHEMT_GB_EXPECTED_PER_NODE", 0) or env.get("HHEMT_GB_EXPECTED_PER_NODE", 0)
                ),
                ntasks=int(env.get("HHEMT_GB_NTASKS", analysis.cfg_analysis.n_gpus or 0)),
                artifact_path=artifact_path_for(scenario.scen_paths.sim_folder, model_type),
                attempt_rc=int(_rc),
                watchdog_fired=bool(_watchdog_fired),
                launch_form="per_task" if "--gpus-per-task=1" in " ".join(cmd) else "single",
            )
            if _gb["verdict"] in FAILING_VERDICTS:
                logger.error(
                    f"[{event_iloc}] GPU-binding guard verdict={_gb['verdict']} "
                    f"(step_gpus_on_node={_gb['step_gpus_on_node']}, distinct={_gb['distinct_devices']}, "
                    f"expected={_gb['expected_gpus_per_node']}); this attempt is INVALID and the next "
                    "attempt will start FRESH (force_rerun_pending set)."
                )
                scenario.get_log(model_type).force_rerun_pending.set(True)
        # Verify completion via log file check (no refresh needed - we'll check the log file directly)
        if not scenario.run.model_run_completed(model_type):
            return _account_for_incomplete_run(
                scenario,
                run,
                analysis,
                model_logfile,
                event_iloc=event_iloc,
                model_type=model_type,
                resumed_step=sim_start_reporting_tstep,
                marker_ctx=_marker_ctx,
                reason=_last_stage.reason,
            )

        logger.info(f"[{event_iloc}] Simulation completed successfully")
        # A COMPLETING attempt resets the consecutive-failure budget: the counter is
        # CONSECUTIVE, so progress to completion discharges every failure before it.
        # Fresh get_log for the same lost-update reason _bump_terminal_failures states.
        try:
            scenario.get_log(model_type).consecutive_terminal_failures.set(0)
        except Exception as _cf_err:  # pragma: no cover - best-effort bookkeeping
            logger.warning(f"[{event_iloc}] consecutive-failure counter reset failed (non-fatal): {_cf_err}")
        _emit_runner_flag(args)
        return 0

    except Exception as e:
        logger.error(f"Exception occurred during simulation execution: {e}")
        logger.error(traceback.format_exc())
        # An exception path is a TERMINAL failure for budget purposes. `_scenario_for_budget`
        # is None when the exception preceded scenario construction, in which case there is
        # no per-model log to count against and nothing is recorded.
        if _scenario_for_budget is not None:
            _bump_terminal_failures(_scenario_for_budget, args.model_type)
        _write_failed_marker(_marker_ctx)
        return 1
    finally:
        # Per the R2 reconciliation refinement: any Python-side termination
        # path (clean return, exception, early-exit) deletes the sentinel so
        # the next driver does not block on a zombie. The sentinel only
        # legitimately survives when the OS-level worker process dies
        # without running this finally (SLURM kill, hardware fault).
        # If neither completed nor failed marker has been written yet, this
        # is a clean return path — write the completed marker. The explicit-
        # failure path above writes _failed_ before returning so this branch
        # is a no-op there.
        _defer = bool(getattr(args, "defer_terminal_markers", False))
        if _marker_ctx is not None and _marker_ctx.jobid and not _defer and not _attempt_refused:
            _completed_marker = _marker_ctx.completed_dir / f"{_marker_ctx.rule_token}.json"
            _failed_marker = _marker_ctx.failed_dir / f"{_marker_ctx.rule_token}.json"
            if not _completed_marker.exists() and not _failed_marker.exists():
                _payload = {
                    **_marker_ctx.payload_base,
                    "status": "completed",
                    "finished_at": datetime.datetime.now().isoformat(),
                }
                _completed_tmp = _completed_marker.with_suffix(".json.tmp")
                _completed_tmp.write_text(json.dumps(_payload))
                os.replace(_completed_tmp, _completed_marker)
        if _sentinel is not None and not _defer:
            # EXEMPT-DU: status-flag
            _sentinel.unlink(missing_ok=True)
        if _attempt_lock_sim_folder is not None and _attempt_lock_model_type is not None:
            _release_scenario_attempt(_attempt_lock_sim_folder, _attempt_lock_jobid, _attempt_lock_model_type)


if __name__ == "__main__":
    sys.exit(main())
