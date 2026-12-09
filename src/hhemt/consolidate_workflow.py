# %%
"""
Standalone script for consolidating TRITON-SWMM simulation outputs.

This script handles Phase 3 of the consolidated SLURM workflow:
1. Verify all simulations completed successfully
2. Consolidate TRITON and SWMM simulation summaries

This script is designed to run as a single task in a heterogeneous SLURM job,
after all array simulation tasks have completed.

Usage:
    python -m hhemt.consolidate_workflow \
        --system-config /path/to/system.yaml \
        --analysis-config /path/to/analysis.yaml \
        [--consolidate-outputs] \
        [--compression-level 5]

Exit codes:
    0: Success
    1: Failure (exception occurred, validation failed, or simulations failed)
    2: Invalid arguments
"""

import argparse
import logging
import sys
import traceback
from pathlib import Path

from hhemt.adapters import registry as _registry
from hhemt.log import read_swmm_threads_written
from hhemt.log_utils import log_workflow_context
from hhemt.status_flags import emit_runner_flag as _emit_runner_flag

# Configure logging to stderr
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    stream=sys.stderr,
)
logger = logging.getLogger(__name__)


def _has_measured_actuals(df_status) -> bool:
    """Whether the status table holds any measured ``actual_nTasks`` value.

    The table carries the ``actual_*`` columns only when a per-scenario ``log.out`` was read. An
    experiment whose members have consolidated (which deletes each member's per-scenario
    directories after the verified read-back) builds its table with no ``log.out`` left, and
    then the columns are absent, not empty. Absent and all-empty are the same condition for the
    callers: nothing was measured, so resource validation is skipped.
    """
    return "actual_nTasks" in df_status.columns and not df_status["actual_nTasks"].isna().all()


def validate_resource_usage(analysis, logger=None, *, df_status=None):
    """
    Validate that actual resource usage matches expected configuration.

    Logs warnings if mismatches are detected between expected and actual
    compute resources (MPI tasks, OMP threads, GPUs, backend).

    Parameters
    ----------
    analysis : TRITONSWMM_analysis
        The analysis object containing scenario status
    logger : logging.Logger, optional
        Logger for writing warnings. If None, uses print statements.

    Returns
    -------
    tuple[bool, list[dict]]
        ``(passed, issues)`` where ``passed`` is True if all resources match
        expected values, False if any mismatches found. ``issues`` is the
        per-scenario flat list of mismatch records (each row carries
        ``scenario_dir``, ``resource``, ``expected``, ``actual``) so callers
        that want to render or aggregate the failures don't need to re-parse
        the log/print stream.
    """
    import pandas as pd

    if logger:
        logger.info("Validating actual vs expected resource usage...")
    else:
        print("Validating actual vs expected resource usage...")

    if df_status is None:
        df_status = analysis.df_status

    # Skip validation if no log.out files were found (all actual values are None)
    if not _has_measured_actuals(df_status):
        msg = (
            "No log.out files found - skipping resource validation. "
            "This is normal for simulations that haven't run yet or older TRITON versions."
        )
        if logger:
            logger.warning(msg)
        else:
            print(f"WARNING: {msg}")
        return True, []  # Return True since this is not a validation failure

    # Check for mismatches
    # For sensitivity analysis, each row has its own config values (run_mode, n_mpi_procs, etc.)
    # For regular analysis, use the analysis config
    mismatches = []
    issues_flat: list[dict] = []  # structured per-mismatch records for downstream renderers
    unmeasured_gpu_rows = 0  # GPU rows with no binding measurement (disclosed in the summary; never a pass)
    examined_gpu_rows = 0

    for _idx, row in df_status.iterrows():
        if not row["run_completed"]:
            continue  # Skip scenarios that didn't complete

        scenario_dir = row["scenario_directory"]
        issues = []

        # Get expected values from the row when it carries them, otherwise from the analysis
        # config. A row built by `df_status` carries bare `run_mode`, `n_mpi_procs`,
        # `n_omp_threads` and `n_gpus` columns holding the model-specific expectation (a SWMM
        # row says serial or openmp, never the table's MPI width), so those win. A frame that
        # carries only the sensitivity table's `analysis.`-prefixed columns, the one spelling
        # `_retrieve_df_setup` accepts, takes each row's expectation from them.
        _prefix = (
            "analysis." if "run_mode" not in df_status.columns and "analysis.run_mode" in df_status.columns else ""
        )
        if "run_mode" in df_status.columns or _prefix:
            run_mode = row[f"{_prefix}run_mode"]
            expected_nTasks = row.get(f"{_prefix}n_mpi_procs", 1) or 1
            expected_omp_threads = row.get(f"{_prefix}n_omp_threads", 1) or 1
            expected_gpus = row.get(f"{_prefix}n_gpus", 0) or 0
        else:
            # Regular analysis: use analysis config
            cfg = analysis.cfg_analysis
            run_mode = cfg.run_mode
            expected_nTasks = cfg.n_mpi_procs or 1
            expected_omp_threads = cfg.n_omp_threads or 1
            expected_gpus = cfg.n_gpus or 0

        # A SWMM row measures the `Number of Threads` of its report. The writer wrote the EFFECTIVE count of the full
        # role (the request, clamped to 1 below four links per thread) into the scenario's log, and that is the count
        # SWMM reports, so a SWMM row expects the logged count; a scenario with no record is reported as not measured
        # and never passes. The row's `n_omp_threads` is the OpenMP count itself and is what a TRITON row measures.
        # "A SWMM row" is the descriptor's answer (the adapter that translates the FULL SWMM role reports those
        # threads), not a comparison with a model name (DR-3).
        _row_model = row.get("model_type")
        _reads_full_role = _registry.is_registered(_row_model) and (
            "full" in _registry.descriptor(_row_model).translated_swmm_sections
        )
        if _reads_full_role:
            expected_omp_threads = (read_swmm_threads_written(scenario_dir) or {}).get("full")
            if expected_omp_threads is None:
                issues_flat.append(
                    {
                        "scenario_dir": str(scenario_dir),
                        "scenario": Path(str(scenario_dir)).name,
                        "resource": "SWMM threads",
                        "expected": "the thread count the writer logged",
                        "actual": "not measured: the scenario log records no standalone SWMM thread count",
                        "detail": (
                            "The standalone SWMM thread count is not checked for this row (no swmm_threads_written "
                            "record for the full role); not a pass."
                        ),
                        "severity": "info",
                    }
                )

        # Determine expected GPU backend (Phase-4 4c, D2): gpu_compilation_backend
        # was retired off system_config. The downstream guard is binary
        # none-vs-non-none (the precise "HIP"/"CUDA" string is message-only and
        # never compared), so a backend-agnostic sentinel is behavior-preserving and
        # needs no cfg_hpc_system/partition dependency.
        expected_gpu_backend = "gpu" if run_mode == "gpu" else "none"
        if run_mode == "gpu":
            examined_gpu_rows += 1

        # Check nTasks
        if pd.notna(row["actual_nTasks"]) and row["actual_nTasks"] != expected_nTasks:
            issues.append(f"  - MPI tasks: expected {expected_nTasks}, actual {row['actual_nTasks']}")
            issues_flat.append(
                {
                    "scenario_dir": str(scenario_dir),
                    "scenario": Path(str(scenario_dir)).name,
                    "resource": "MPI tasks",
                    "expected": int(expected_nTasks),
                    "actual": int(row["actual_nTasks"]),
                    "detail": f"MPI tasks: expected {expected_nTasks}, actual {row['actual_nTasks']}",
                }
            )

        # Check OMP threads
        if (
            expected_omp_threads is not None
            and pd.notna(row["actual_omp_threads"])
            and row["actual_omp_threads"] != expected_omp_threads
        ):
            issues.append(f"  - OMP threads: expected {expected_omp_threads}, actual {row['actual_omp_threads']}")
            issues_flat.append(
                {
                    "scenario_dir": str(scenario_dir),
                    "scenario": Path(str(scenario_dir)).name,
                    "resource": "OMP threads",
                    "expected": int(expected_omp_threads),
                    "actual": int(row["actual_omp_threads"]),
                    "detail": f"OMP threads: expected {expected_omp_threads}, actual {row['actual_omp_threads']}",
                }
            )

        # Check GPUs (for GPU mode)
        if run_mode == "gpu":
            # MEASURED binding (hhemt.gpu_bind_guard), NOT TRITON's "Total GPUs" (== MPI size,
            # tautological against nTasks -- it PASSED the 2026-09-21 member-40 3+1 mis-bind).
            _verdict = row.get("gpu_binding_verdict")
            _distinct = row.get("actual_distinct_gpus")
            _failing = {"short_step", "shared_device", "watchdog_bind_error", "short_step_by_signature"}
            if _verdict in _failing or (pd.notna(_distinct) and int(_distinct) < expected_gpus):
                _actual = f"{_verdict}" + (f" (distinct={int(_distinct)})" if pd.notna(_distinct) else "")
                issues.append(f"  - GPU binding: expected {expected_gpus} distinct GPUs, actual {_actual}")
                issues_flat.append(
                    {
                        "scenario_dir": str(scenario_dir),
                        "scenario": Path(str(scenario_dir)).name,
                        "resource": "GPU binding",
                        "expected": f"{int(expected_gpus)} distinct GPUs",
                        "actual": _actual,
                        "detail": f"GPU binding: expected {expected_gpus} distinct GPUs, actual {_actual}",
                    }
                )
            elif (pd.isna(_verdict) or _verdict == "not_evaluated") and expected_gpus >= 2:
                # Absence is NOT a pass: surface as an informational row and count it.
                unmeasured_gpu_rows += 1
                issues_flat.append(
                    {
                        "scenario_dir": str(scenario_dir),
                        "scenario": Path(str(scenario_dir)).name,
                        "resource": "GPU binding",
                        "expected": f"{int(expected_gpus)} distinct GPUs",
                        "actual": "not measured" if pd.isna(_verdict) else "not_evaluated (L2 wait expired)",
                        "detail": (
                            "GPU binding not measured for this row (attempt predates the binding guard, "
                            "or L2 could not evaluate); not a pass."
                        ),
                        "severity": "info",
                    }
                )
            elif _verdict == "pass_by_negative_signature":
                # Inferred, not measured (Diagnosis claim 17): disclose it so the summary can
                # separate measured passes from signature-classified ones (C-S10 iii).
                issues_flat.append(
                    {
                        "scenario_dir": str(scenario_dir),
                        "scenario": Path(str(scenario_dir)).name,
                        "resource": "GPU binding",
                        "expected": f"{int(expected_gpus)} distinct GPUs",
                        "actual": "pass_by_negative_signature (last exec; pre-guard row)",
                        "detail": (
                            "GPU binding classified from the absence of the SLURM short-step signature in the "
                            "last execution's model log; not an in-step measurement."
                        ),
                        "severity": "info",
                    }
                )

        # Check GPU backend
        if pd.notna(row["actual_gpu_backend"]):
            if run_mode == "gpu" and row["actual_gpu_backend"] == "none":
                issues.append(
                    f"  - GPU backend: expected {expected_gpu_backend}, actual {row['actual_gpu_backend']} (GPU not used!)"  # noqa: E501
                )
                issues_flat.append(
                    {
                        "scenario_dir": str(scenario_dir),
                        "scenario": Path(str(scenario_dir)).name,
                        "resource": "GPU backend",
                        "expected": str(expected_gpu_backend),
                        "actual": str(row["actual_gpu_backend"]),
                        "detail": f"GPU backend: expected {expected_gpu_backend}, actual {row['actual_gpu_backend']} (GPU not used!)",  # noqa: E501
                    }
                )
            elif run_mode != "gpu" and row["actual_gpu_backend"] != "none":
                issues.append(
                    f"  - GPU backend: expected 'none', actual {row['actual_gpu_backend']} (unexpected GPU usage)"
                )
                issues_flat.append(
                    {
                        "scenario_dir": str(scenario_dir),
                        "scenario": Path(str(scenario_dir)).name,
                        "resource": "GPU backend",
                        "expected": "none",
                        "actual": str(row["actual_gpu_backend"]),
                        "detail": f"GPU backend: expected 'none', actual {row['actual_gpu_backend']} (unexpected GPU usage)",  # noqa: E501
                    }
                )

        if issues:
            mismatch_msg = f"\n⚠ Resource mismatch in scenario: {scenario_dir}\n" + "\n".join(issues)
            mismatches.append(mismatch_msg)
            if logger:
                logger.warning(mismatch_msg)
            else:
                print(f"WARNING: {mismatch_msg}")

    if mismatches:
        summary = (
            f"\n{'=' * 70}\n"
            f"⚠ RESOURCE VALIDATION SUMMARY: {len(mismatches)} scenario(s) with mismatches\n"
            f"{'=' * 70}\n"
            "Possible causes:\n"
            "  1. SLURM/HPC scheduler allocated different resources than requested\n"
            "  2. Machine files overrode configuration (use TRITON_IGNORE_MACHINE_FILES)\n"
            "  3. Compilation used different backend than runtime configuration\n"
            "  4. Environment variables affected runtime behavior\n"
            "  5. SLURM Ticket 24862 (25.05.x): an --overlap GPU step received fewer GPUs than the job\n"
            f"GPU rows examined: {examined_gpu_rows}; without a binding measurement: {unmeasured_gpu_rows}\n"
            f"{'=' * 70}"
        )
        if logger:
            logger.warning(summary)
        else:
            print(f"WARNING: {summary}")
        return False, issues_flat  # Validation failed
    else:
        msg = (
            f"✓ All scenarios used expected compute resources (GPU rows examined: {examined_gpu_rows}; "
            f"without a binding measurement: {unmeasured_gpu_rows})"
        )
        if logger:
            logger.info(msg)
        else:
            print(msg)
        # Validation passed. issues_flat carries ONLY severity="info" rows here (every FAIL append is
        # paired with a `mismatches` append, and non-empty `mismatches` takes the branch above), so the
        # caller (analysis_validation.check_resource_usage) can disclose the unmeasured / by-signature
        # counts in its summary without reading `passed` off the list length.
        return True, issues_flat


def count_examined_gpu_rows(analysis, *, df_status=None) -> int | None:
    """Number of completed scenario rows run in GPU mode, as `validate_resource_usage` counts them.

    `validate_resource_usage` returns no issue row for a GPU run that passes, so an empty
    issue list cannot tell a CPU-only analysis from a clean GPU one. This count can. It
    applies the same two conditions the validator applies before it counts a row (the row
    completed, and its run mode is "gpu", read from the row for a sweep and from the
    analysis configuration otherwise). Returns None when the validator would skip
    validation because no log.out was found: the count is then unknown, not zero.
    """
    if df_status is None:
        df_status = analysis.df_status
    if not _has_measured_actuals(df_status):
        return None
    n = 0
    for _idx, row in df_status.iterrows():
        if not row["run_completed"]:
            continue
        run_mode = row["run_mode"] if "run_mode" in df_status.columns else analysis.cfg_analysis.run_mode
        if run_mode == "gpu":
            n += 1
    return n


def reclaim_unconsolidated_scenarios(analysis, enabled_models, scoped, analysis_dir) -> dict[str, dict[str, bool]]:
    """Run the scenario-scoped reclaim for events the per-scenario barrier did not cover.

    TWO SKIPS, AND THEY ARE ASYMMETRIC -- do not simplify one away.

    SKIP 1 (the flag) is an INTERLOCK, not a convention: `rule consolidate_scenario`'s
    shell runs the reclaim, then the DU sentinel, then writes
    `f_consolidate_scenario_evt-{id}_complete.flag` LAST, so flag presence entails the
    reclaim completed and a reclaim FAILURE leaves no flag to skip on.

    SKIP 2 (the summaries) is the one whose absence made this loop unsafe. This walks
    `df_sims` -- the FULL event set -- while `rule consolidate` fans in on SIM_IDS, which
    on the reprocess path `_available_event_ids` has FILTERED to events whose
    per-enabled-model summaries all exist. So an event this run deliberately EXCLUDED has
    no flag, and SKIP 1 alone would let it fall through and reclaim -- for a scenario
    whose summaries are absent, which is the Gotcha-34 c_run-present/summary-absent
    divergence an operator is mid-recovery on. That inverts the mechanism's own
    precondition: `remove_after_processing` fires "ONLY after the per-model summary
    outputs are verified present AND openable on disk". `scenario_summaries_present` is
    that precondition restated as a path-only probe -- the SAME function object
    `_available_event_ids` filters SIM_IDS with, so the predicate cannot drift between
    the two sites.

    An interlock's coverage is the PRODUCING RULE'S INSTANTIATION SET, never the
    consumer's iteration set. That is the general form of why SKIP 1 alone is not enough
    here, and it is the sentence to keep if this docstring is ever compressed.

    Returns a per-event outcome map so the caller can summarise and a test can assert on
    which events were acted upon.
    """
    from hhemt.process_simulation import reclaim_scenario_scoped_classes
    from hhemt.scenario import TRITONSWMM_scenario, compute_event_id_slug
    from hhemt.summary_paths import scenario_summaries_present

    outcomes: dict[str, dict[str, bool]] = {}
    status_dir = Path(analysis_dir) / "_status"
    for _iloc in analysis.df_sims.index:
        _eid = compute_event_id_slug(analysis._retrieve_weather_indexer_using_integer_index(_iloc))
        if (status_dir / f"f_consolidate_scenario_evt-{_eid}_complete.flag").exists():
            continue  # SKIP 1 -- the per-scenario barrier already reclaimed this event
        if not scenario_summaries_present(analysis, _eid, enabled_models):
            continue  # SKIP 2 -- precondition unmet; this event is mid-recovery
        _scen = TRITONSWMM_scenario(_iloc, analysis)
        _outcome = reclaim_scenario_scoped_classes(_scen, scoped, verbose=True)
        # Disclosure printed UNCONDITIONALLY; the log write is the seam to the deferred
        # log-schema migration and skips while the fields are absent. Mirrors the
        # --event-id arm's block so there is ONE disclosure shape.
        logger.info(f"Scenario-scoped reclaim fallback for {_eid}: {_outcome}")
        for _klass, _did in _outcome.items():
            _field = getattr(_scen.log, f"{_klass}_reclaimed", None)
            if _did and _field:
                _field.set(True)
        outcomes[_eid] = _outcome
    return outcomes


def main() -> int:
    """Main entry point for workflow consolidation."""
    parser = argparse.ArgumentParser(description="Consolidate TRITON-SWMM simulation outputs after ensemble run")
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
        "--which",
        type=str,
        default="both",
        choices=["TRITON", "SWMM", "both"],
        help="Which outputs to process: TRITON, SWMM, or both (only used if --process-timeseries)",
    )
    parser.add_argument(
        "--compression-level",
        type=int,
        default=5,
        help="Compression level for output files (0-9)",
    )
    parser.add_argument(
        "--consolidate-sensitivity-analysis-outputs",
        action="store_true",
        default=False,
        help="If True, consolidate member-level outputs into master analysis outputs (for sensitivity analysis)",
    )
    parser.add_argument(
        "--allow-incomplete",
        action="store_true",
        default=False,
        help=(
            "If True, demote the 'all simulations completed' hard fail to a warning and consolidate only the "
            "completed scenarios. Set by the reprocess Snakefile generators when running against a partially-"
            "complete analysis dir. Canonical (non-reprocess) workflow invocations leave this False so missing "
            "sims still fail fast."
        ),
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
        "--member-id",
        type=str,
        default=None,
        help="Member id for the flag sidecar payload (sensitivity per-member consolidate)",
    )
    parser.add_argument(
        "--event-id",
        type=str,
        default=None,
        help="Event id for the flag sidecar payload AND the per-scenario consolidate dispatch arm (multisim per-scenario consolidate; writes {scenario_dir}/_status/_du.json via du_sentinels.compute_and_write_scope_sentinel).",  # noqa: E501
    )
    parser.add_argument(
        "--event-iloc",
        type=int,
        default=None,
        help=(
            "Integer scenario index for the --event-id arm. PASSED rather than reverse-resolved: "
            "no event_id -> event_iloc resolver exists (compute_event_id_slug runs iloc-to-id only), "
            "and enumerating ilocs inside a rule that runs once per scenario is O(n_sims^2) across a "
            "campaign. The emitter already holds ILOC_BY_EVENT_ID. Required for the scenario-scoped "
            "reclaim; when absent the arm writes the DU sentinel and declines the reclaim loudly."
        ),
    )
    parser.add_argument(
        "--allocate-timeseries",
        action="store_true",
        default=False,
        help=(
            "Allocate the series groups of the analysis store once, at their final shape over every event, and "
            "exit (rule allocate_timeseries). --event-iloc names the event whose source stores give a new group "
            "its dimensions and fixed labels; the variables come from the analysis configuration. A store or event "
            "set the allocation refuses fails the rule, naming toggle_timeseries_two_pass_fallback; with that "
            "transient setting on, no layout is written and the serial step consolidates the series by its two passes."
        ),
    )
    parser.add_argument(
        "--scheduled-ilocs",
        type=int,
        nargs="+",
        default=None,
        help=(
            "With --allocate-timeseries: the event_ilocs the workflow runs. Every other event of the analysis must "
            "already hold a final done record or have been removed, else the allocation refuses naming the first and "
            "the rule fails, naming toggle_timeseries_two_pass_fallback (with it on, no layout is written and the "
            "serial step consolidates the series by its two passes)."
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

    try:
        # Import here to avoid import errors if dependencies are missing
        from hhemt.analysis import TRITONSWMM_analysis
        from hhemt.system import TRITONSWMM_system

        # Log workflow context for traceability
        log_workflow_context(logger)

        logger.info(f"Loading system configuration from {args.system_config}")
        system = TRITONSWMM_system(args.system_config)

        logger.info(f"Loading analysis configuration from {args.analysis_config}")
        analysis = TRITONSWMM_analysis(
            analysis_config_yaml=args.analysis_config,
            system=system,
            skip_log_update=False,
            is_main_orchestrator=False,
            hpc_system_config_yaml=args.hpc_system_config,
        )

        # Write-through allocation (rule allocate_timeseries): the series groups of the analysis store are laid out
        # once, before any per-scenario job writes its own region of them. A refusal FAILS the rule, naming the
        # transient setting toggle_timeseries_two_pass_fallback; with that setting on the allocation writes no
        # layout, warns, and the serial consolidate step writes the series by its two passes.
        if args.allocate_timeseries:
            from hhemt.processing_analysis import WriteThroughRefused

            try:
                allocation = analysis.process.allocate_timeseries_store(args.event_iloc, args.scheduled_ilocs)
            except WriteThroughRefused as e:
                logger.error(
                    f"Write-through allocation refused: {e}. No two-pass fallback runs silently: set "
                    "toggle_timeseries_two_pass_fallback: true in the analysis config to consolidate the series by "
                    "the two passes (a transient setting, to be switched off once the write-through is fixed)"
                )
                return 1
            if allocation is not None:
                logger.info(f"Allocated the time-series groups {sorted(allocation['groups'].values())}")
            elif analysis.process.two_pass_fallback_active():
                logger.warning(
                    "toggle_timeseries_two_pass_fallback is on: no time-series layout was written, no event job "
                    "writes its series, and the serial step consolidates the series by the two passes"
                )
            else:
                logger.info(
                    "No time-series layout was written: the analysis is not configured for the write-through "
                    "(toggle_consolidate_timeseries off, observation points set, or no series mode), so the serial "
                    "step consolidates the series by its configuration"
                )
            _emit_runner_flag(args)
            return 0

        # Per-scenario dispatch — writes {scenario_dir}/_status/_du.json via the DU sentinel
        # helper. Skips the analysis-level all_sims_run / all_timeseries_processed checks
        # below because those are analysis-scope invariants that would spuriously fail
        # for a per-scenario invocation while sibling scenarios are still in flight.
        if args.event_id is not None:
            from hhemt.du_sentinels import compute_and_write_scope_sentinel

            scenario_dir = analysis.analysis_paths.analysis_dir / "sims" / args.event_id
            if not scenario_dir.exists():
                logger.error(f"Per-scenario consolidate target does not exist: {scenario_dir}")
                return 1
            # WRITE-THROUGH: this scenario's own region of every series group of the allocated analysis store. It
            # PRECEDES the reclaim and the DU sentinel below because it reads the scenario's processed series stores
            # and, with the clearing toggle on, deletes them, which moves the scenario's disk use. A store the
            # allocation did not create returns False and leaves the series to the serial consolidate step.
            if args.event_iloc is not None:
                try:
                    written = analysis.process.write_event_series(args.event_iloc)
                except Exception as e:
                    logger.error(f"Failed to write the time series of {args.event_id} into the analysis store: {e}")
                    logger.error(traceback.format_exc())
                    return 1
                logger.info(
                    f"Write-through of the time series of {args.event_id}: "
                    f"{'written' if written else 'not written (the serial step consolidates the series)'}"
                )

            # SCENARIO-SCOPED RECLAIM, and it MUST precede the DU sentinel write below:
            # the sentinel records this scenario's on-disk total, so reclaiming after it
            # publishes a total stale by exactly the reclaimed bytes. That ordering used to
            # be an unstated cross-rule invariant (reclaim in process_tritonswmm, sentinel
            # here) held only by the DAG; co-locating them makes it local and checkable.
            #
            # This rule fans in on d_process_{m} for EVERY enabled model, and both that flag
            # and the c_run_{m} it depends on are SUCCESS markers -- each runner refuses to
            # write its flag and returns 1 on failure -- so arrival here entails that every
            # enabled model both RAN and PROCESSED. That is what retired the _unrun guard.
            from hhemt.process_simulation import (
                TRITONSWMM_sim_post_processing,
                reclaim_scenario_scoped_classes,
            )
            from hhemt.scenario import TRITONSWMM_scenario

            _classes = TRITONSWMM_sim_post_processing._reclaim_classes(
                getattr(analysis.cfg_analysis, "remove_after_processing", "none")
            )
            _scoped = tuple(c for c in _classes if c in ("hydro_out", "prep_inputs", "hydrographs", "standalone_rpt"))
            if _scoped and args.event_iloc is None:
                logger.error(
                    f"Scenario-scoped reclaim classes {list(_scoped)} are elected but --event-iloc was not "
                    "passed; declining the reclaim rather than reverse-resolving the index. Re-emit the "
                    "Snakefile so rule consolidate_scenario passes --event-iloc."
                )
                return 1
            if _scoped:
                _scen = TRITONSWMM_scenario(args.event_iloc, analysis)
                _outcome = reclaim_scenario_scoped_classes(
                    _scen,
                    _scoped,
                    verbose=True,
                )
                # Disclosure, printed UNCONDITIONALLY and written to the scenario log when the
                # fields exist. The getattr guard is the seam to the log-schema migration: while
                # the four LogFields are absent it skips, so this set is correct without that
                # round; the print is what keeps the record honest in the interval.
                logger.info(f"Scenario-scoped reclaim for {args.event_id}: {_outcome}")
                for _klass, _did in _outcome.items():
                    _field = getattr(_scen.log, f"{_klass}_reclaimed", None)
                    if _did and _field:
                        _field.set(True)
            if not scenario_dir.exists():
                logger.error(f"Per-scenario consolidate target does not exist: {scenario_dir}")
                return 1
            try:
                # CLAUSE 10 -- THE RECONCILIATION POINT. This is the ONE place a scenario's
                # DU is re-derived from scratch (a bounded own-walk of this scenario only),
                # once per scenario per campaign. The delta chain that
                # du_sentinels.delete_and_account maintains between consolidations is
                # corrected here; nothing else in the toolkit walks a scenario.
                compute_and_write_scope_sentinel(
                    scenario_dir,
                    scope="scenario",
                    include_breakdown=True,
                )
                logger.info(f"Per-scenario DU sentinel written at {scenario_dir}/_status/_du.json")
            except Exception as e:
                logger.error(f"Failed to write per-scenario DU sentinel: {e}")
                logger.error(traceback.format_exc())
                return 1
            _emit_runner_flag(args)
            return 0

        # Phase 3a: Verify all simulations completed successfully
        logger.info("Verifying simulation completion status...")
        analysis._refresh_log()  # load owner primitives; rollups are computed on read

        # Check if all simulations ran. Under --allow-incomplete (set by the reprocess Snakefile
        # generators), demote to a warning and continue — the reprocess Snakefile's `input:` directive
        # has already scope-limited the rule to completed sim flags, so the runner consolidates only
        # those completed scenarios and the un-run ones are surfaced via the operator-facing log
        # below (and the rendered report's Errors-and-Warnings sidebar).
        if not analysis._all_sims_run:
            if args.allow_incomplete:
                logger.warning(
                    "Not all simulations completed successfully; --allow-incomplete is set, proceeding with completed scenarios only"  # noqa: E501
                )
                logger.warning(f"Scenarios not run: {analysis._scenarios_not_run}")
            else:
                logger.error("Not all simulations completed successfully")
                logger.error(f"Scenarios not run: {analysis._scenarios_not_run}")
                return 1
        else:
            logger.info("All simulations completed successfully")

        # Validate resource usage (skipped for member)
        # ONE snapshot, built here and threaded to both consumers. It is built INSIDE
        # this branch rather than above it so the member path -- which skips resource
        # validation -- gains no build it did not already have; on that path the value
        # stays None and the assembly resolves its own, exactly as before.
        #
        # The log line below is LOAD-BEARING, not decoration. validate_resource_usage
        # logs its own phase banner and THEN builds, so moving the build to this caller
        # would otherwise collapse the only timed phase this rule has ever had to ~0 and
        # bury the walk in an unlogged gap -- in the change that exists to make the rule
        # finish. Bounding the build here keeps it measurable and in fact separates it
        # from the comparison loop, which the single banner never did.
        _df_status = None
        if not analysis.cfg_analysis.is_experiment_member:
            logger.info("Building analysis status table (whole-population walk)...")
            _df_status = analysis.df_status
            validate_resource_usage(analysis, logger, df_status=_df_status)

        # Check if all timeseries were processed. The all_*_timeseries_processed log fields are computed
        # over the full sensitivity definition just like all_sims_run, so under --allow-incomplete the
        # warnings would otherwise fire spuriously for the out-of-scope (un-run) scenarios. Demote to
        # an info-level note in that case; the canonical workflow path (flag absent) keeps the warnings.
        if args.which in ["both", "TRITON"]:
            if not analysis._all_TRITON_timeseries_processed:
                if args.allow_incomplete:
                    logger.info(
                        "Skipping all-TRITON-timeseries-processed warning under --allow-incomplete (expected for reprocess against partial completion)"  # noqa: E501
                    )
                else:
                    logger.warning("Not all TRITON timeseries were processed")
                    logger.warning(
                        f"Scenarios with unprocessed TRITON timeseries: {analysis._TRITON_time_series_not_processed}"
                    )
        if args.which in ["both", "SWMM"]:
            if not analysis._all_SWMM_timeseries_processed:
                if args.allow_incomplete:
                    logger.info(
                        "Skipping all-SWMM-timeseries-processed warning under --allow-incomplete (expected for reprocess against partial completion)"  # noqa: E501
                    )
                else:
                    logger.warning("Not all SWMM timeseries were processed")
                    logger.warning(
                        f"Scenarios with unprocessed SWMM timeseries: {analysis._SWMM_time_series_not_processed}"
                    )

        # Phase 3b: Consolidate outputs
        if args.consolidate_sensitivity_analysis_outputs:
            logger.info("Consolidating member-level outputs into master sensitivity DataTree...")
            try:
                analysis.sensitivity.consolidate_sensitivity_datatree(
                    verbose=True,
                    compression_level=args.compression_level,
                )
                logger.info("Sensitivity analysis consolidation completed successfully")
            except Exception as e:
                logger.error(f"Failed to consolidate sensitivity analysis outputs: {e}")
                logger.error(traceback.format_exc())
                return 1
        else:
            # SCENARIO-SCOPED RECLAIM FALLBACK -- companion to the per-scenario call in
            # the --event-id arm above. `rule consolidate_scenario` is emitted by exactly
            # ONE generator (the multisim PRODUCTION path, workflow.py:3232). The multisim
            # REPROCESS generator, the sensitivity PRODUCTION master and the sensitivity
            # REPROCESS master emit no such rule, so without this block the four
            # scenario-scoped classes reclaim on one path and silently stop reclaiming on
            # three -- including the paths an operator reaches for when disk is short.
            #
            # WHY HERE AND NOT IN A NEW RULE. All three orphaned seams reach this branch:
            # the multisim `rule consolidate` (no --event-id, no --member-id) and the
            # sensitivity per-member `consolidate_member_*` (--member-id, no --event-id)
            # both fall through to it. One call site covers all three, edits no Snakefile
            # generator, and therefore cannot perturb the sensitivity generators'
            # `subanalysis_flags == _expected_subanalysis_flags` equality assertion or
            # change any existing rule's `input:` set.
            #
            # WHY THE BARRIER HOLDS ON EVERY ARM THAT REACHES HERE. start_with='process':
            # this rule's input: is d_process_{m} for every enabled model over SIM_IDS, and
            # both d_process and the c_run it depends on are SUCCESS markers, so arrival
            # entails every model ran AND processed. start_with='consolidate': the input: is
            # c_run_{m} (run-completion only), but SIM_IDS is itself filtered to events whose
            # per-enabled-model SUMMARIES exist, and summary existence entails a completed
            # process -- the enumeration supplies what the flag does not. start_with='render':
            # no consolidate rule is emitted at all, so this block is unreachable, which is
            # correct because nothing being reclaimed was regenerated. No start_with
            # conditional is added here; the generators' rule-emission gate already is one.
            #
            # TWO SKIPS, AND BOTH ARE ON-DISK FACTS RATHER THAN MODE INFERENCES.
            #
            # SKIP 1 -- the flag. f_consolidate_scenario_evt-{id}_complete.flag is the record
            # that the tighter per-scenario barrier already ran for that event, and it is an
            # INTERLOCK rather than a convention: that rule's shell runs the reclaim, then the
            # DU sentinel, then writes this flag LAST, so flag presence entails the reclaim
            # completed and a reclaim FAILURE leaves no flag to skip on.
            #
            # SKIP 2 -- the summaries, and it is the one whose absence made this loop UNSAFE.
            # This loop walks df_sims (the FULL event set) while `rule consolidate` fans in on
            # SIM_IDS, which on the reprocess path _available_event_ids has FILTERED to events
            # whose per-enabled-model summaries all exist. So an event this run deliberately
            # EXCLUDED has no flag, and skip 1 alone would let it fall through and reclaim --
            # for a scenario whose summaries are absent, which is precisely the Gotcha-34
            # c_run-present/summary-absent divergence an operator is mid-recovery on. That
            # inverts the mechanism's own precondition: remove_after_processing fires "ONLY
            # after the per-model summary outputs are verified present AND openable on disk",
            # and for these events they are verifiably absent. scenario_summaries_present is
            # that precondition restated as a path-only probe, so this is the reclaim's
            # existing contract enforced at a site that had lost it, not a new rule.
            #
            # TOGETHER they make this block a provable no-op on EVERY multisim path: in
            # SIM_IDS -> flag present -> skip 1; not in SIM_IDS -> summaries absent -> skip 2.
            # Neither skip subsumes the other and removing either re-opens a live case.
            #
            # The skips are load-bearing rather than tidy because of what construction costs:
            # TRITONSWMM_scenario.__init__ runs _create_directories(), which re-creates the
            # dats/ and extbc/ directories prep_inputs empties, so constructing one per event
            # unconditionally would undo part of the reclaim it just performed.
            # KNOWN GAP, with an existing remedy: a tree consolidated BEFORE the operator
            # enabled a scenario-scoped class carries the flag and is skipped here. The
            # remedy already exists -- a force-rerun at stage `consolidate` deletes those
            # flags (analysis.py::_delete_flags_for_force_rerun), after which this fires.
            from hhemt.process_simulation import TRITONSWMM_sim_post_processing as _P

            _scoped = tuple(
                c
                for c in _P._reclaim_classes(getattr(analysis.cfg_analysis, "remove_after_processing", "none"))
                if c in ("hydro_out", "prep_inputs", "hydrographs", "standalone_rpt")
            )
            if _scoped:
                # ONE enumeration (ADR-4, DR-12): the run plan's adapter keys, so the
                # consolidation reader and the Snakefile generator cannot drift. It filters
                # SIM_IDS via scenario_summaries_present, and the list below is what SKIP 2
                # passes to that SAME function object (summary_paths:44, aliased into
                # workflow.py:68 and re-imported at reprocess_snakefile_generator.py:58).
                from hhemt.run_plan import run_plan

                _enabled = list(run_plan(analysis).adapter_keys)
                reclaim_unconsolidated_scenarios(analysis, _enabled, _scoped, analysis.analysis_paths.analysis_dir)

            logger.info("Assembling per-scenario summaries into master DataTree...")
            try:
                analysis.process.consolidate_to_datatree(
                    verbose=True,
                    compression_level=args.compression_level,
                    df_status=_df_status,
                )
                logger.info("DataTree consolidation completed successfully")
                # D6 — when this is a per-member consolidate (--member-id is passed
                # by the sensitivity-master `consolidate_{prefix}{member_id}` rule, which
                # relies on fall-through to this branch), write a correctly-labeled
                # scope="member" DU sentinel at the member root. The
                # runner's `analysis` is built from the sub's config, so
                # `analysis.analysis_paths.analysis_dir` IS the member dir.
                # Without this, the sub root carries a mislabeled scope="analysis"
                # sentinel written by consolidate_to_datatree
                # (processing_analysis.py:184). No separate `rule consolidate_member`
                # is needed — folding the write into the existing per-sub rule's
                # invocation avoids the NEW_RULE first-run rerun cost.
                if args.member_id is not None:
                    from hhemt.du_sentinels import (
                        compute_and_write_scope_sentinel,
                        sum_child_sentinels,
                    )

                    analysis_dir = analysis.analysis_paths.analysis_dir
                    # CLAUSE 10 on the sensitivity path: no `rule consolidate_scenario` is
                    # emitted for a members tree (workflow.py:3531 is multisim-only), so this
                    # arm is the ONE place a member's scenarios are re-derived from scratch --
                    # one bounded own-walk per scenario per member-consolidate, the same files
                    # the retired member full-walk visited. Without it a scenario sentinel on a
                    # members tree is only ever seeded (near-empty) and decremented.
                    for _scen_dir in sorted(p for p in (analysis_dir / "sims").iterdir() if p.is_dir()):
                        compute_and_write_scope_sentinel(_scen_dir, scope="scenario")
                    # Clause 7: a member's total is the SUM of its scenarios' sentinels,
                    # never a walk of the member tree (which contains sims/). Same rule as
                    # sensitivity_analysis.py:941. Scenario sentinels exist because clause 3
                    # (scenario.py::_create_directories) seeds them at creation -- this hunk
                    # is applied in the SAME commit as that one, never before it.
                    sum_child_sentinels(analysis_dir, scope="member", child_scope_dirs=["sims"])
                    logger.info(f"Member DU sentinel written at {analysis_dir}/_status/_du.json")
            except Exception as e:
                logger.error(f"Failed to consolidate to DataTree: {e}")
                logger.error(traceback.format_exc())
                return 1

        logger.info("Consolidation workflow completed successfully")
        # The whole-tree ValidationReport read-model ({analysis_dir}/validation_report.json)
        # is NOT persisted here. It was, and the artifact that produced was KNOWN-WRONG at
        # the moment it was written: `check_scenario_status_csv` looks for
        # scenario_status.csv, which `rule export_scenario_status` has not yet produced, so
        # the report baked a false "missing" failure on every fresh run -- which is why that
        # rule re-persists, and says so at its own call site. That rule DECLARES the artifact
        # as an output and is the only reader's producer, so writing it here bought four
        # uncached whole-population df_status builds inside a walltime-capped rule for a file
        # nothing read before it was overwritten.
        _emit_runner_flag(args)
        return 0

    except Exception as e:
        logger.error(f"Exception occurred during consolidation workflow: {e}")
        logger.error(traceback.format_exc())
        return 1


if __name__ == "__main__":
    sys.exit(main())
