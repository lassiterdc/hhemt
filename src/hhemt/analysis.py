# %%
"""The analysis orchestrator for one ensemble of coupled TRITON-SWMM simulations, end to end.

An *analysis* is a set of weather events simulated against one modelled system. The module
owns everything between the config files and a rendered report for that set. The scope covers scenario
construction, execution-strategy selection, Snakemake workflow submission, output processing,
consolidation, the report render, and the operations that act on a finished or partly
finished analysis. The operations are reprocess, delete, cancel, the ``_test/`` smoke run, the
exploratory-analysis loop, bundling, and publishing.

The public surface is :class:`TRITONSWMM_analysis`. The module-level helpers and the
``Test*`` dataclasses exist to support that class. System-level inputs and compiled solvers belong to
:mod:`hhemt.system`, and the members of a sensitivity sweep to
:mod:`hhemt.sensitivity_analysis`.
"""

import math
import os
import re
import select
import signal
import sys
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import pandas as pd
import yaml

from hhemt import constants as cnst
from hhemt import du_sentinels
from hhemt import orchestrator_sentinels as _osent
from hhemt.adapters import _swmm_family, _triton_family, registry
from hhemt.adapters import base as adapter_base
from hhemt.config.analysis import (
    ClearRawValue,
    ForceRerunValue,
    analysis_config,
    enabled_keys,
    model_enabled,
    ordered_adapter_keys,
)
from hhemt.config.hpc_system import resolve_gpu_target
from hhemt.config.loaders import load_analysis_config, load_hpc_system_config
from hhemt.config.report import REPORT_FORMAT_MARKER
from hhemt.exceptions import ConfigurationError
from hhemt.execution import (
    LocalConcurrentExecutor,
    SerialExecutor,
    SlurmExecutor,
)
from hhemt.log import TRITONSWMM_analysis_log
from hhemt.orchestration import RunMode, resolve_execution_locus
from hhemt.paths import AnalysisPaths
from hhemt.plot_utils import print_json_file_tree
from hhemt.process_simulation import (
    PERF_COLUMN_SET_COORD,
    TRITONSWMM_sim_post_processing,
    column_set_verdict,
)
from hhemt.processing_analysis import TRITONSWMM_analysis_post_processing
from hhemt.resource_management import ResourceManager
from hhemt.run_plan import run_plan
from hhemt.scenario import TRITONSWMM_scenario
from hhemt.snakemake_dry_run_report import (
    generate_dry_run_report_markdown,
)
from hhemt.snakemake_snakefile_parsing import (
    SnakefileParsingError,
    parse_regular_workflow_model_allocations,
    parse_sensitivity_analysis_workflow_model_allocations,
)
from hhemt.utils import (
    clear_raw_for_next_snakefile,
    fast_rmtree,
    select_regenerable_figures,
)
from hhemt.validation import (
    ValidationResult,
    assert_configs_visible_cross_node,
    preflight_validate,
    report_adapter_list_change,
    running_identity,
)
from hhemt.wipe_guard import assert_wipe_is_deliberate
from hhemt.workflow import (
    SnakemakeDiagnostics,
    SnakemakeWorkflowBuilder,
    _emit_report_artifacts,
)

if TYPE_CHECKING:
    from .config.case_manifest import CaseManifest
    from .config.globus import PostRunTransferConfig
    from .eda import EdaReportResult
    from .orchestration import WorkflowResult, WorkflowStatus
    from .system import TRITONSWMM_system
    from .workflow import ResolvedForceRerunSpec  # noqa: F401

# Every variable name TRITON's performance.txt header CAN carry, in emitted order.
# Used to build all-None dicts for model types with no performance dataset (SWMM).
#
# MEMBERSHIP IS *PRESENT-IF-EMITTED*, NEVER *REQUIRED-ON-EVERY-MEMBER*. The list is a
# versioned contract with the solver's header literal, and hhemt reads trees written by
# more than one solver version, so a name here may be absent from any given member's
# summary. `_perf_row_from_dataset` below is what makes that absence a `None` rather than
# a `KeyError`; do not index a summary dataset by this list without it.
#
# The four `SWMM_*` names are the decomposition of the `SWMM` parent added by the solver's
# SWMM-timer split. `SWMM_XFER` / `SWMM_MPI` / `SWMM_STEP` are measured brackets nested
# inside the (unchanged) `SWMM` bracket; `SWMM_OTHER` is the derived residual that closes
# the level, exactly as `Other` closes Simulation and `Init` closes Total. The solver
# enforces `XFER + MPI + STEP + OTHER == SWMM` on every emitted PER-RANK row -- the
# Average row is outside that identity, and hhemt's summary drops it.
#
# `SWMM_SOLVE` and `SWMM_LOG` are two more measured children, nested inside `SWMM_STEP` rather
# than beside it: `SWMM_SOLVE` brackets the `swmm_step(...)` call alone and `SWMM_LOG` the
# exchange-log append, so `SWMM_SOLVE + SWMM_LOG <= SWMM_STEP` per rank and the four-child
# identity above is unchanged. `DIAG` is the solver's capture-work timer, a top-level category
# that is never open while another category is and is subtracted in the `Other` residual. It
# is nonzero on rank 0 only for the SWMM-side captures, so under the per-column `max(Rank)` it
# reports the slowest rank's capture cost beside its parent `Simulation`, never summed with
# the other categories' maxima. All three are present-if-emitted like every name here: a solver
# built without the diagnostic timers writes none of them.
PERF_VARS: list[str] = [
    "Compute",
    "MPI",
    "IO",
    "Resize",
    "DIAG",
    "SWMM",
    "SWMM_XFER",
    "SWMM_MPI",
    "SWMM_STEP",
    "SWMM_OTHER",
    "SWMM_SOLVE",
    "SWMM_LOG",
    "Other",
    "Simulation",
    "Init",
    "Total",
]

# Display order for perf_* columns in df_status / scenario_status.csv.
# Total is first for quick scanning; breakdown follows in descending importance.
#
# The four SWMM children sit immediately after their `SWMM` parent rather than beside the
# similarly-named top-level columns. That placement carries a claim a reader otherwise has
# to guess: `SWMM_MPI` is the COUPLING's own MPI_Gatherv/MPI_Scatterv cost and is part of
# `SWMM`, not part of the top-level `MPI` column, and the two must not be summed.
PERF_VARS_ORDERED: list[str] = [
    "Total",
    "Compute",
    "SWMM",
    "SWMM_XFER",
    "SWMM_MPI",
    "SWMM_STEP",
    "SWMM_OTHER",
    "SWMM_SOLVE",
    "SWMM_LOG",
    "MPI",
    "Simulation",
    "IO",
    "Resize",
    "DIAG",
    "Other",
    "Init",
]


def _perf_row_from_dataset(ds) -> dict[str, float | None]:
    """Build the ``perf_*`` row for one member from its performance summary dataset.

    GUARDED READ, and the guard is the whole point of this helper. ``PERF_VARS`` is a
    hardcoded list, not a read of ``ds.data_vars``, so any name it carries that the
    producing solver did not emit is a missing key. The guard maps that case to ``None``
    -- the same value ``_get_performance_summary_row``'s ``null_row`` already uses for a
    SWMM member and for a not-yet-written summary -- instead of raising ``KeyError``
    inside the unguarded ``df_status`` row loop, which would fail the whole status frame
    for the analysis rather than blanking one cell.

    The case this exists for is a MIXED CORPUS: a member produced before a solver-side
    column addition carries the older, shorter column set, and the toolkit is a library
    pointed at arbitrary trees, so "every member is post-change" is not a property any
    hhemt version can check. ``analysis_validation.py``'s ``scenario_status.csv`` check
    is a column-PRESENCE check over a ``required`` list, so a ``None`` value passes it
    and nothing downstream needs a paired edit.

    Membership in ``PERF_VARS`` is therefore *present-if-emitted*, never
    *required-on-every-member*. A future edit that replaces this with a bare
    ``{f"perf_{v}": float(ds[v].values.item()) for v in PERF_VARS}`` re-opens the
    ``KeyError`` on every older member and does so silently on a homogeneous test corpus.

    The sibling ``_column_set_cell`` carries the column-set verdict and is deliberately
    NOT folded in here -- this row is exactly the ``PERF_VARS`` float set, and that is a
    pinned contract rather than an accident.
    """
    return {f"perf_{v}": (float(ds[v].values.item()) if v in ds.data_vars else None) for v in PERF_VARS}


def _column_set_cell(ds) -> dict[str, str | None]:
    """Build the column-set verdict cell for one member from its summary dataset.

    DELIBERATELY NOT FOLDED INTO ``_perf_row_from_dataset``, and the separation is a
    contract rather than a style choice. That helper's rows are pinned by
    ``tests/test_perf_column_split.py`` as EXACTLY the ``PERF_VARS`` key set with float or
    ``None`` values (``set(row) == {f"perf_{v}" for v in PERF_VARS}`` and
    ``all(isinstance(v, float) ...)``). Those assertions are correct about what that helper
    is for -- it converts emitted TIMINGS -- and this cell is neither a timing nor keyed on
    ``PERF_VARS``. Widening the helper would have required weakening three passing
    assertions to admit a value they are right to reject.

    GUARDED READ, same shape and same reason as the ``PERF_VARS`` guard one function up. The
    coordinate rides the summary reduction (which reduces over ``timestep`` and
    ``Rank``, leaving the ``event_iloc`` coord intact), but a member consolidated before the
    coordinate shipped does not carry it, and the toolkit is a library pointed at arbitrary
    trees. Membership is tested before the subscript; an absent coord yields ``None``.
    ``NAME_SET_UNKNOWN`` is NOT substituted -- nothing backfills a per-scenario summary store
    written before the guard, so this read meets a genuinely absent coord and must say so
    rather than assert a stamp no artifact holds.

    The value is routed through ``column_set_verdict`` rather than taken raw, and that is
    load-bearing rather than cosmetic: the raw uniform string embeds the member's CHECKPOINT
    count, so two members agreeing perfectly on their column set carry different strings, and
    ``scenario_status_appendix._keep_column``'s semantic branch -- which recognizes this
    column's two QUIET verdicts BY NAME -- then recognizes neither of them, so the appendix
    stops hiding the column on a homogeneous analysis. The full rationale is on
    ``column_set_verdict`` itself and is not restated here so the two cannot drift as prose.
    """
    raw = str(ds[PERF_COLUMN_SET_COORD].values.item()) if PERF_COLUMN_SET_COORD in ds.coords else None
    return {PERF_COLUMN_SET_COORD: column_set_verdict(raw)}


__all__ = ["TRITONSWMM_analysis"]


@dataclass
class TestRepresentative:
    """One minimum-device representative of a unique
    group of adapter selection x compilation-backend x partition x compute-config,
    selected by ``TRITONSWMM_analysis._select_test_representatives``.
    Compute-config is a group KEY, so every unique config is represented,
    and device count only breaks ties. ``source_analysis`` is the
    already-built, already-validated candidate analysis the representative was
    chosen from, either the primary itself or a member in ``self.sensitivity.members``."""

    key: tuple
    source_analysis: "TRITONSWMM_analysis"
    partition: str | None

    @property
    def axes(self) -> dict:
        """Name the declared axes this representative is SELECTED to exercise,
        unpacked from ``key``, a tuple of the enabled adapter keys, backend, partition, and
        compute_config. ``compilation_backend`` is "CUDA", "HIP", or None. A None
        backend on an ``n_gpus>=1`` rep is the diagnostic that the GPU-compile
        axis will not resolve, with ``hpc_system_config`` not threaded."""
        model_selection, backend, partition, compute_config = self.key
        run_mode, n_mpi_procs, n_omp_threads, n_gpus, n_nodes = compute_config
        return {
            "model_selection": model_selection,
            "compilation_backend": backend,
            "partition": partition,
            "run_mode": run_mode,
            "n_mpi_procs": n_mpi_procs,
            "n_omp_threads": n_omp_threads,
            "n_gpus": n_gpus,
            "n_nodes": n_nodes,
        }


@dataclass
class TestSubResult:
    """One representative's REALIZED ``_test`` run, with declared axes via
    ``representative.axes`` plus the RESOLVED execution that the old
    ``(analysis_id, sub)`` tuple discarded, plus informational binary
    provenance. ``workflow_result.mode`` is "slurm" for a real allocation and
    "local" for a login-node ThreadPool with NO allocation. ``.job_id`` is the real SLURM
    job id, and ``.success`` is the per-rep pass/fail. ``binary_provenance`` is
    captured-not-asserted, holding ldd/readelf text of the compiled triton.exe, and None
    when absent. The engine NEVER parses or gates on ``binary_provenance``, so the field serves
    empirical judgment only."""

    representative: "TestRepresentative"
    analysis_id: str
    analysis: "TRITONSWMM_analysis"
    workflow_result: "WorkflowResult"
    binary_provenance: dict | None = None


@dataclass
class TestResult:
    """Result of ``TRITONSWMM_analysis.test()`` -- the selected representatives,
    the materialized ``_test/`` members as ``TestSubResult`` records, each
    carrying the declared ``axes`` of the representative, the resolved
    ``workflow_result``, and informational ``binary_provenance``, and the
    ``{analysis_dir}/_test`` root directory."""

    representatives: list
    members: list
    root: Path


def _capture_binary_provenance(sub: "TRITONSWMM_analysis") -> dict | None:
    """ldd + readelf -d of the compiled triton.exe under the sub's _test tree.
    Informational only — stored verbatim, never parsed/asserted, because
    library sonames differ from cluster to cluster, so an assertion on them would
    fail correct builds; which libraries load at run time is enforced by the
    ``LD_LIBRARY_PATH`` ordering run_simulation.py sets, not here.
    Returns None when no triton.exe exists (e.g. a SWMM-only representative)."""
    import shutil
    import subprocess

    matches = sorted(sub.analysis_paths.analysis_dir.glob("**/build/triton.exe"))
    if not matches:
        return None
    exe = str(matches[0])
    prov: dict = {}
    for key, argv in (
        ("ldd_libs", ["ldd", exe]),
        ("dynamic_tags", ["readelf", "-d", exe]),
    ):
        tool = shutil.which(argv[0])
        if tool is None:
            continue
        try:
            prov[key] = subprocess.run(argv, capture_output=True, text=True, timeout=60).stdout
        except (subprocess.SubprocessError, OSError) as exc:
            prov[key] = f"<capture failed: {exc}>"
    return prov or None


def _systems_run_by(analysis) -> list:
    """Every system a run of ``analysis`` executes: the primary's, or each sensitivity target's and its members'.

    A sensitivity analysis runs the systems of ``sensitivity.unique_system_targets`` rather
    than the primary's alone, because a ``system.*`` overlay column can switch a model on, or
    name another template, for one row. A member whose own row config differs from its target's
    runs on its own system (``member_systems``), so those are enumerated too, each system once.
    The run-entry checks share this one enumeration so they cannot disagree about which systems
    a run reads. A module function rather than a method so the checks can be exercised on a
    stand-in analysis object.
    """
    if analysis.cfg_analysis.toggle_sensitivity_analysis:
        systems: list = []
        for target in analysis.sensitivity.unique_system_targets:
            for system in (target.system, *getattr(target, "member_systems", {}).values()):
                if not any(system is seen for seen in systems):
                    systems.append(system)
        return systems
    return [analysis._system]


def _analysis_system_pairs_run_by(analysis) -> list:
    """Every ``(cfg_analysis, system)`` pair a run of ``analysis`` executes.

    The primary's pair, or, under ``toggle_sensitivity_analysis``, each member's own analysis config and
    system: a matrix overlay such as ``analysis.manhole_table`` sets a field on a member while the master's
    ``cfg_analysis`` carries none, so a check that reads an analysis field judges the members and never the
    master. A module function so the checks can be exercised on a stand-in analysis object.
    """
    if analysis.cfg_analysis.toggle_sensitivity_analysis:
        return [(member.cfg_analysis, member._system) for member in analysis.sensitivity.members.values()]
    return [(analysis.cfg_analysis, analysis._system)]


def _coupled_system_configs(analysis) -> list:
    """The ``cfg_system`` of every system of ``analysis`` that runs the coupled model on a template."""
    return [
        system.cfg_system
        for system in _systems_run_by(analysis)
        if any(model_enabled(system, key) and registry.descriptor(key).is_coupled for key in registry.keys())
    ]


#: How many incomplete sim names the resume banner prints before it collapses the rest into a count.
_RESUME_BANNER_MAX_NAMED_SIMS = 20

#: First sentence of the message ``snakemake --cleanup-metadata`` prints, with exit 1, when a requested
#: record has no metadata. The wording is Snakemake's; it is matched as a substring of the output.
_CLEANUP_METADATA_ABSENT_MESSAGE = (
    "Failed to clean up metadata for the following files because the metadata was not present."
)
#: A traceback or an ``...Error`` line marks a real failure, except the bare ``WorkflowError:`` header line
#: that Snakemake prints immediately before this very message.
_CLEANUP_METADATA_REAL_FAILURE = re.compile(
    r"^(Traceback \(most recent call last\)|(?!WorkflowError:\s*$)\w*Error\b)", re.MULTILINE
)


def _files_with_absent_cleanup_metadata(output: str) -> list[str] | None:
    """Return the files Snakemake reported as having no metadata, or ``None`` if the output is anything else.

    ``snakemake --cleanup-metadata`` exits 1 when a requested record was never written, and that is the
    state the cleanup wants, so the message is a success. The output is forgiven only when it holds that
    message and no traceback or ``...Error`` line (the bare ``WorkflowError:`` header Snakemake prints
    before the message is not one); a different failure, or this message beside one, returns ``None`` and
    the caller raises. Snakemake prints the message, two prose sentences, a ``Files:`` label and then one
    path per line, so the files are the non-empty lines after the ``Files:`` line.
    """
    if _CLEANUP_METADATA_ABSENT_MESSAGE not in output or _CLEANUP_METADATA_REAL_FAILURE.search(output):
        return None
    after = output.split(_CLEANUP_METADATA_ABSENT_MESSAGE, 1)[1].splitlines()
    labels = [i for i, line in enumerate(after) if line.strip() == "Files:"]
    if not labels:
        return []
    return [line.strip() for line in after[labels[0] + 1 :] if line.strip()]


class TRITONSWMM_analysis:
    """Orchestrates one ensemble of coupled TRITON-SWMM simulations.

    The class is the central object of the toolkit and owns the lifecycle of an
    *analysis*, a set of weather events simulated against one modelled system,
    from scenario construction through execution, post-processing,
    consolidation, and reporting.

    An analysis belongs to a :class:`~hhemt.system.TRITONSWMM_system`. The system
    owns the system-level inputs, namely the DEM, Manning's raster, and compiled solver
    binaries, that every analysis under the system shares. One system may have many
    analyses, and each gets a separate directory under the system directory.

    Construction
    ------------
    Prefer :meth:`hhemt.toolkit.Toolkit.from_configs`, or load a packaged case
    study via :mod:`hhemt.experiments`, and avoid constructing the class directly.

    The main entry points
    ---------------------
    ``run()``
        Execute the whole workflow of setup, scenario preparation, simulation,
        processing, consolidation, and report render.
    ``test()``
        Run a strict, least-demanding subset of *this* analysis under
        ``{analysis_dir}/_test/``, exercising the real
        run-process-consolidate-report path for one minimum-device
        representative per unique compute configuration. In native mode the
        solver must already be built, because the run checks for the build and never
        performs the build. Run the smoke test before committing an
        allocation to a full run.
    ``validate()``
        Preflight the configuration without executing anything.
    ``get_workflow_status()``
        Report per-phase completion state.
    ``reprocess()``
        Re-run processing, consolidation, and reporting against simulation
        outputs that already exist, without re-running the simulations.
    ``render_report()``
        Re-render ``analysis_report.html`` from completed outputs. Idempotent.

    Sensitivity analyses
    --------------------
    When ``toggle_sensitivity_analysis`` is set, this object coordinates a set
    of members, each itself a full ``TRITONSWMM_analysis``, defined by
    the rows of a sensitivity spreadsheet. The ``sensitivity`` attribute
    EXISTS ONLY in that case. Guard on the toggle, or use
    ``getattr(analysis, "sensitivity", None)``, and avoid assuming the attribute.

    Notes
    -----
    Besides the entry points above, the non-underscore methods fall into the groups below.

    - ``submit_workflow``, ``delete``, ``cancel``, and ``static_plots`` are the lower-level
      submission and maintenance methods.
    - ``bundle_report_data``, ``reprex_bundle``, ``publish``, ``publish_reprex_bundle``,
      ``eda``, and ``promote_eda_plot`` are the output methods.
    - ``globus_to_local``, ``globus_to_hpc``, and ``transfer_results`` are the Globus
      transfer methods.
    - The ``retrieve_*_launchers`` and ``run_*`` methods, ``process_sim_timeseries``,
      ``print_cfg``, and ``print_logfile_for_scenario`` are the in-process execution helpers.
    - ``log``, ``df_status``, ``n_sims``, ``n_scenarios``, and ``disk_utilization_bytes``
      are the informational accessors.

    Anything underscore-prefixed is backend machinery and is not part of the supported API.
    """

    @staticmethod
    def _project_events_table(events_df, weather_event_indices, label_column):
        """Project the events table to the indexers plus an optional display label.

        Pure and side-effect-free so it is unit-testable without an analysis
        instance. When `label_column` is falsy or absent from the frame the
        result is byte-identical to the historical `.loc[:, weather_event_indices]`
        projection, which is what makes the None default a true no-op.

        The label column is RENAMED to EVENT_LABEL_COLUMN so every downstream
        consumer keys on one toolkit-canonical literal rather than on the user's
        chosen column name.
        """
        from hhemt.report_plot_ids import EVENT_LABEL_COLUMN

        projection = list(weather_event_indices)
        if label_column and label_column in events_df.columns and label_column not in projection:
            out = events_df.loc[:, [*projection, label_column]]
            return out.rename(columns={label_column: EVENT_LABEL_COLUMN})
        return events_df.loc[:, projection]

    def __init__(
        self,
        analysis_config_yaml: Path,
        system: "TRITONSWMM_system",
        skip_log_update: bool = False,
        verbose: bool = True,
        is_main_orchestrator: bool = True,
        hpc_system_config_yaml: Path | None = None,
        case_manifest_yaml: Path | None = None,
        skip_layout_state: bool = False,
    ) -> None:
        """
        Initialize a TRITON-SWMM analysis orchestrator.

        This class manages the complete lifecycle of a TRITON-SWMM analysis including
        scenario preparation, simulation execution, output processing, and result
        consolidation. It supports multiple execution strategies (serial, local
        concurrent, SLURM) and workflow management via Snakemake.

        Parameters
        ----------
        analysis_config_yaml : Path
            Path to the analysis configuration YAML file
        system : TRITONSWMM_system
            The TRITON-SWMM system object containing system configuration
        skip_log_update : bool, optional
            If True, skip initial log update (default: False)
        verbose : bool, optional
            If True, print a resume status summary when prior ``_status/`` flags
            are detected (default: True)
        hpc_system_config_yaml : Path, optional
            Path to the per-HPC-system configuration YAML
            (``hpc_system_config.yaml``). Loaded ONCE here into
            ``self.cfg_hpc_system`` (None when the path is absent). It supplies
            the per-partition caps that ``validate()`` checks, the per-partition
            GPU hardware and topology the SLURM emitters and ``test()`` resolve,
            the account the SBATCH headers carry, and the inputs of the container
            image identity (default: None).
        is_main_orchestrator : bool, optional
            True only on the driver process. Forwarded to
            ``TRITONSWMM_sensitivity_analysis``, where only the driver rewrites the
            per-target and member config YAMLs; runner and renderer subprocesses
            pass False and read what the driver wrote (default: True).
        case_manifest_yaml : Path, optional
            Path to the case study's ``case.yaml`` (validated as ``CaseManifest``). When
            provided and loadable, populates ``self.case_manifest_yaml`` (copied
            into the render bundle by ``_emit._copy_supporting_files`` so ``case_name``
            becomes a BLOCKING combine-compatibility field) AND ``self._case_manifest``
            (so the RO-Crate root ``name`` resolves from the real manifest instead of
            the analysis_id stand-in). A load/parse failure degrades gracefully to
            None (default: None).
        skip_layout_state : bool, optional
            If True, THIS construction materialises no layout state: the per-analysis
            ``sims/`` directory is not created here. It does NOT reach the system tree --
            this class receives an already-constructed ``TRITONSWMM_system`` and never
            builds one, so a ``_version.json`` stamp is governed only by the
            ``skip_layout_state`` passed to that system's OWN construction. A caller that
            passes this flag here and expects a clean system tree gets a stamped one.
            Reserved for a caller that declares it will not mutate the tree it is
            inspecting -- the migration dry run passes ``self.dry_run``, which
            ``runner._construct_context`` sets True exactly on the planning path
            (``dry_run=not apply``). Distinct from ``skip_log_update``, which governs the
            shared ``system_log.json`` and ``log.json`` writes and is unchanged by this
            flag (default: False).
        """
        self._system = system
        self.analysis_config_yaml = analysis_config_yaml
        cfg_analysis = load_analysis_config(analysis_config_yaml)
        self.cfg_analysis = cfg_analysis
        # MODEL SELECTION (ADR-3, ADR-4): the one derivation, handed to the system so every
        # system-level read (compile gating, the SWMM executable probe, the build dirs, the
        # provision loop) sees the same list. A sensitivity member's analysis writes ITS member
        # config's list, which is the list that member runs.
        system.enabled_adapter_keys = enabled_keys(cfg_analysis)
        # A system-level read of the analysis (a HEC-RAS terrain's footprint treatment) needs the link in every
        # process, the runners included. The first analysis keeps it, so a sensitivity master is not displaced by a
        # member built on the same system object.
        if getattr(system, "_analysis", None) is None:
            system._analysis = self
        # Read by the simulation_directory mkdir below; separate from skip_log_update,
        # which governs the log writes and nothing else.
        self._skip_layout_state = skip_layout_state
        # Settable CaseManifest accessor. Populated from the
        # case_manifest_yaml constructor arg (case.yaml) when provided-and-loadable, so the
        # RO-Crate root `name` resolves from the real manifest (provenance._resolve_case_manifest)
        # instead of degrading to the analysis_id stand-in; None keeps the graceful-absent
        # stand-in. A load/validation failure degrades to None (never raises). Quotes are required
        # (no `from __future__ import annotations` in this module — the instance-attr annotation is
        # runtime-evaluated; CaseManifest is TYPE_CHECKING-only).
        self.case_manifest_yaml = case_manifest_yaml
        self._case_manifest: "CaseManifest | None" = None  # noqa: UP037
        if case_manifest_yaml is not None and Path(case_manifest_yaml).exists():
            try:
                import yaml as _yaml

                from .config.case_manifest import CaseManifest as _CaseManifest

                self._case_manifest = _CaseManifest(**_yaml.safe_load(Path(case_manifest_yaml).read_text()))
            except Exception:  # noqa: BLE001 -- graceful-absent: any load/validation failure degrades to the stand-in
                self._case_manifest = None
        # Load the per-HPC-system config ONCE. Store BEFORE any
        # _get_config_args read so the direct attribute read is always safe.
        self.hpc_system_config_yaml = hpc_system_config_yaml
        self.cfg_hpc_system = (
            load_hpc_system_config(hpc_system_config_yaml) if hpc_system_config_yaml is not None else None
        )
        if cfg_analysis.analysis_dir:
            analysis_dir = cfg_analysis.analysis_dir
        else:
            analysis_dir = self._system.cfg_system.system_directory / self.cfg_analysis.analysis_id

        analysis_log_directory = analysis_dir / "logs"
        simlog_directory = analysis_log_directory / "sims"

        analysis_paths_kwargs = dict(
            f_log=analysis_dir / "log.json",
            analysis_dir=analysis_dir,
            simulation_directory=analysis_dir / "sims",
            simlog_directory=simlog_directory,
            analysis_log_directory=analysis_log_directory,
        )

        # Hierarchical DataTree consolidation: the REGULAR (non-sensitivity) arm's root store,
        # and bound on that arm ONLY. A sensitivity PRIMARY never writes this store (its root is
        # experiment_datatree.zarr, bound below), so leaving the name UNBOUND there makes "a
        # primary has no analysis_datatree.zarr" a property of the binding rather than of the
        # call graph. The ValueError guards in processing_analysis.py's consolidate_to_datatree
        # (the writer) and open_datatree (the reader) refuse an unbound name. The regular arm's
        # path is unchanged. Deliberately NOT repointed at the primary's root store: every
        # renderer that reads the root group would then raise AssertionError.
        if not cfg_analysis.toggle_sensitivity_analysis:
            analysis_paths_kwargs["analysis_datatree_zarr"] = analysis_dir / "analysis_datatree.zarr"

        # Sensitivity-level DataTree zarr: the experiment root store that aggregates the members.
        if cfg_analysis.toggle_sensitivity_analysis:
            analysis_paths_kwargs["experiment_datatree_zarr"] = analysis_dir / "experiment_datatree.zarr"

        self.analysis_paths = AnalysisPaths(**analysis_paths_kwargs)
        # Running identity: this process runs the hhemt commit the config names, or it
        # stops HERE — before this constructor WRITES anything (above the sims/ mkdir
        # below), above the events read, and before the workflow builder whose container
        # branch derives the SIF identity. Every process that constructs an analysis (the
        # driver, the sim runner, the in-image process runner, the consolidator, the plot
        # CLI) passes through this line. A dirty checkout is an unspecified version, so it
        # is refused too.
        # WHY IT SITS HERE AND NOT WITH THE OTHER POST-CONSTRUCTION BINDINGS: a gate placed
        # after the first mkdir has already created part of an analysis tree under a
        # refused identity, and the hhemt_sha field description tells the user a refused
        # construction touches nothing.
        _running = running_identity()
        if _running.sha != self.cfg_analysis.hhemt_sha:
            raise ConfigurationError(
                field="hhemt_sha",
                message=(
                    f"analysis_config.hhemt_sha {self.cfg_analysis.hhemt_sha[:12]} != running toolkit "
                    f"{_running.sha[:12]} ({_running.shape}); check out / rebake at the configured commit, "
                    "or set hhemt_sha to the commit you mean to run"
                ),
                config_path=str(analysis_config_yaml),
            )
        if _running.dirty:
            raise ConfigurationError(
                field="hhemt_sha",
                message=(
                    f"the running toolkit checkout is at {_running.sha[:12]} but has modified tracked files "
                    "(git status --porcelain --untracked-files=no): a dirty tree is an unspecified version; "
                    "commit or discard the changes (a launcher that runs `uv sync --frozen` cannot dirty the "
                    "tree by rewriting the lockfile)"
                ),
                config_path=str(analysis_config_yaml),
            )
        if _running.shape == "image" and self.cfg_hpc_system is not None:
            # Inside an image, the image itself must be the one THIS config derives — hhemt_sha equality proved
            # the toolkit, the identity label proves the family / base digest / TRITON / recipe.
            # cfg_hpc_system, cfg_system and hpc_ensemble_partition are all bound above, so this is
            # the first point every input of derive_identity exists.
            import json as _json

            from hhemt.sif.identity import derive_identity
            from hhemt.validation import _LABELS_PATH

            _expected = derive_identity(
                self.cfg_hpc_system, self._system.cfg_system, self.cfg_analysis.hpc_ensemble_partition, _running.sha
            ).key
            _labels = _json.loads(_LABELS_PATH.read_text()) or {}
            _found = _labels.get("org.hhemt.identity")
            if _found != _expected:
                raise ConfigurationError(
                    field="container",
                    message=(
                        f"this image's org.hhemt.identity={_found!r} is not the identity this config derives "
                        f"({_expected}): the image was built for a different family / base / TRITON / recipe"
                    ),
                    config_path=str(analysis_config_yaml),
                )
        # Ensure the per-analysis simulation directory exists at construction time.
        # Previously this was created incidentally during __init__ by the heavy
        # _update_log()'s per-scenario TRITONSWMM_scenario construction (whose
        # __init__ mkdir's sims/<sim_id>/...). _update_log is now a thin refresh,
        # so create the directory explicitly here to
        # preserve the construction-time contract relied on by callers/tests.
        # Gated by skip_layout_state: a caller that declares it will not mutate the tree
        # it is inspecting must not create this directory, which is the sibling of the
        # _version.json stamp the same flag suppresses on the system.
        if not self._skip_layout_state:
            self.analysis_paths.simulation_directory.mkdir(parents=True, exist_ok=True)

        # Read at CONSTRUCTION, deliberately: audit_renderer_io wraps only
        # module.render(...), so a construction-time read incurs no declared-source
        # obligation at any renderer. _retrieve_weather_indexer_using_integer_index
        # re-projects to weather_event_indices and is NOT widened, so
        # compute_event_id_slug and every sims/{event_id}/ path are unaffected.
        self.df_sims = self._project_events_table(
            pd.read_csv(self.cfg_analysis.weather_events_to_simulate),
            self.cfg_analysis.weather_event_indices,
            self.cfg_analysis.weather_event_label_column,
        )
        self._sim_run_objects: dict = {}
        self._sim_run_processing_objects: dict = {}
        self.backend = "gpu" if self.cfg_analysis.run_mode == "gpu" else "cpu"

        self.in_slurm = "SLURM_JOB_ID" in os.environ.copy() or (
            cfg_analysis.multi_sim_run_method == "1_job_many_srun_tasks"
        )
        self._execution_strategy = self._select_execution_strategy()
        # Rule shells invoke a bare "python", resolved by the conda-env activation the shell
        # prefix emits. No config field names a bespoke interpreter (analysis_config's former
        # python_path was retired and has no hpc_system_config equivalent); one can be added
        # back if a cluster needs it.
        self._python_executable = "python"
        self._workflow_builder = SnakemakeWorkflowBuilder(self)
        self.process = TRITONSWMM_analysis_post_processing(self)
        # `nsims` counts SCENARIOS (events, times members on a sensitivity primary), not
        # model runs, despite its name. `n_sims` (the property) is the model-run count:
        # it multiplies by the enabled model types as well.
        self.nsims = len(self.df_sims)

        if self.cfg_analysis.toggle_sensitivity_analysis is True:
            # Imported here, not at module level: hhemt.sensitivity_analysis imports this module, and a
            # module-level import back made that pair a cycle that fails as a first import.
            from hhemt.sensitivity_analysis import TRITONSWMM_sensitivity_analysis

            self.sensitivity = TRITONSWMM_sensitivity_analysis(
                self, is_main_orchestrator=is_main_orchestrator, skip_log_update=skip_log_update
            )
            self.nsims *= len(self.sensitivity.df_setup)
        # LOAD ON FIRST ACCESS, not here. `skip_log_update` already gates the
        # WRITE-back below; the READ had no gate, so every read-only consumer
        # opened the shared primary log at construction. On an ensemble that is
        # hundreds of concurrent workers opening one file none of them reads --
        # the sim/prepare/process runners all pass skip_log_update=True and use
        # scenario.log / scenario.get_log(model_type) instead.
        # THIS MOVES NO READ: a consumer that genuinely needs the log takes the
        # `not skip_log_update` branch below and touches self.log on the next
        # line, still at construction. Only the never-reads population changes.
        self._log = None
        if not skip_log_update:
            # Record available backends at analysis creation time.
            # COMPARE BEFORE SET. `LogField.set()` performs a full read-modify-write
            # of the SHARED primary log, so an unconditional set here made every
            # analysis construction two writes of two immutable booleans -- on an
            # ensemble, thousands of writers churning one file to restate what it
            # already says. Writing only on a real change is the compare-and-write
            # discipline this codebase already applies to DU sentinels, per-sa
            # fingerprints and status flags. A DEGRADED instance still writes,
            # because its fields read None: that is the case the write-side guard
            # in `log.write()` exists to refuse, and it must stay reachable.
            _cpu = self._system.compilation_cpu_successful
            _gpu = self._system.compilation_gpu_successful
            if self.log.cpu_backend_available.get() != _cpu:
                self.log.cpu_backend_available.set(_cpu)
            if self.log.gpu_backend_available.get() != _gpu:
                self.log.gpu_backend_available.set(_gpu)

            self._update_log()
        self._resource_manager = ResourceManager(self)
        if verbose:
            self._print_resume_status()

    def _print_resume_status(self) -> None:
        """Print a resume status summary if prior _status/ flags are detected.

        Fires at the end of ``__init__()`` when ``verbose=True``. Skips silently
        on first runs (no flags present). For ``1_job_many_srun_tasks`` analyses
        with incomplete sims, also prints a node recommendation.
        """
        status_dir = self.analysis_paths.analysis_dir / "_status"
        if not status_dir.exists() or not any(status_dir.glob("*.flag")):
            return  # first run — no flags yet

        # Determine primary model type for counting c_run_* flags
        enabled = self._get_enabled_model_types()
        primary_model_type = min(
            enabled,
            key=lambda key: (
                not registry.descriptor(key).is_coupled,
                not registry.descriptor(key).accepts_input(adapter_base.ScenarioInput.SURFACE_PRODUCTS),
            ),
        )

        # Count completed sims from the canonical c_run completion-flag set — the
        # same per-(event) flags ``_all_sim_flags_present`` attests and that the
        # Snakemake run rule emits gated on ``model_run_completed()`` / "Simulation
        # ends". Enumerating the canonical
        # ``c_run_{model}_evt-{event_id}_complete.flag`` names — rather than an
        # ad-hoc wildcard glob that could match non-canonical/stale flags — aligns
        # the printed N/M with the planner's authoritative completion signal while
        # staying O(flag-stat): no scenario instantiation. (c_run flags are durable
        # post-completion; ``_invalidate_downstream_flags`` never deletes them.)
        total_sims = self.nsims
        # Scenario labels with no completion flag, in enumeration order. They go into the
        # banner so a resume names WHICH sims are still owed, not only how many.
        incomplete_labels: list[str] = []
        if self.cfg_analysis.toggle_sensitivity_analysis:
            # The canonical per-(member_id, event_id) enumeration is owned by the
            # members; the member-flag glob is the existing sensitivity count
            # (``c_run_*_member-*`` flags are likewise post-completion + durable).
            sim_flags = list(status_dir.glob(f"c_run_{primary_model_type}_member-*_evt-*_complete.flag"))
            n_complete = len(sim_flags)
            # Naming is an addition to a count that must always print: where the member set is
            # not available the banner keeps the count alone rather than failing the constructor.
            members = getattr(getattr(self, "sensitivity", None), "members", None) or {}
            present = {flag.name for flag in sim_flags}
            from hhemt.scenario import compute_event_id_slug

            for member_id, member in members.items():
                for i in range(len(member.df_sims)):
                    slug = compute_event_id_slug(member._retrieve_weather_indexer_using_integer_index(i))
                    flag_name = f"c_run_{primary_model_type}_member-{member_id}_evt-{slug}_complete.flag"
                    if flag_name not in present:
                        incomplete_labels.append(f"member-{member_id}_evt-{slug}")
        else:
            from hhemt.scenario import compute_event_id_slug

            n_complete = 0
            for i in range(len(self.df_sims)):
                slug = compute_event_id_slug(self._retrieve_weather_indexer_using_integer_index(i))
                if (status_dir / f"c_run_{primary_model_type}_evt-{slug}_complete.flag").exists():
                    n_complete += 1
                else:
                    incomplete_labels.append(f"evt-{slug}")
        n_incomplete = total_sims - n_complete

        analysis_id = self.cfg_analysis.analysis_id
        print(f"[Analysis] Resuming {analysis_id} — {n_complete}/{total_sims} sims complete.", flush=True)
        if incomplete_labels:
            shown = incomplete_labels[:_RESUME_BANNER_MAX_NAMED_SIMS]
            more = len(incomplete_labels) - len(shown)
            tail = f" (+{more} more)" if more > 0 else ""
            print(f"[Analysis] Incomplete sims ({len(incomplete_labels)}): {', '.join(shown)}{tail}", flush=True)

        # Surface the effective per-sim retry budget so the operator sees the
        # cap before a silent post-cap non-completion. This prints the config value;
        # a runtime override (override_hpc_restart_times_simulate) passed to
        # run()/submit_workflow() can raise it for that invocation.
        _attempts = self.cfg_analysis.hpc_restart_times_simulate + 1
        print(
            f"[Analysis] Each sim gets {_attempts} attempt(s) "
            f"(hpc_restart_times_simulate={self.cfg_analysis.hpc_restart_times_simulate}) "
            "before silent non-completion.",
            flush=True,
        )

        if n_incomplete == 0:
            return

        # Node recommendation — only for 1_job_many_srun_tasks
        if self.cfg_analysis.multi_sim_run_method == "1_job_many_srun_tasks":
            # Compute per-sim node requirement for each incomplete member
            failures = self._classify_incomplete_sim_failures()
            if self.cfg_analysis.toggle_sensitivity_analysis:
                incomplete_nodes: list[int] = []
                incomplete_member_ids = {re.search(r"member-(.+?)_evt-", k).group(1) for k in failures}
                for member_id in incomplete_member_ids:
                    member = self.sensitivity.members[member_id]
                    n_gpus = member.cfg_analysis.n_gpus or 0
                    # Per-node GPU topology resolves from the member's ensemble partition's
                    # PartitionSpec in hpc_system_config; analysis_config does not carry it.
                    from hhemt.config.hpc_system import resolve_gpus_per_node

                    gpus_per_node = (
                        resolve_gpus_per_node(member.cfg_hpc_system, member.cfg_analysis.hpc_ensemble_partition) or 1
                    )
                    if n_gpus > 0:
                        nodes = math.ceil(n_gpus / gpus_per_node)
                    else:
                        nodes = member.cfg_analysis.n_nodes or 1
                    incomplete_nodes.append(nodes)
                max_per_sim_nodes = max(incomplete_nodes) if incomplete_nodes else 1
                recommended_nodes = max_per_sim_nodes
            else:
                n_nodes = self.cfg_analysis.n_nodes or 1
                max_per_sim_nodes = n_nodes
                recommended_nodes = n_incomplete * n_nodes

            current_nodes = self.cfg_analysis.hpc_total_nodes
            print(
                f"[Analysis] Node recommendation for re-run:\n"
                f"  Max per-sim nodes (across incomplete sims): {max_per_sim_nodes}\n"
                f"  Recommended override_hpc_total_nodes={recommended_nodes}\n"
                f"  (Current hpc_total_nodes={current_nodes})",
                flush=True,
            )

            if failures:
                if self._is_timeout_only_failure:
                    print("[Analysis] All failures are SLURM time limits — increase --time and re-run.", flush=True)
                else:
                    print(
                        "[Analysis] Some failures are not time limits — see debugging docs for root cause.",
                        flush=True,
                    )

    def _warn_resume_zero_progress(self, pickup_where_leftoff: bool) -> None:
        """Warn before launch when a hotstart-resume risks zero progress per round.

        Fires only when actually resuming (``pickup_where_leftoff``) in an HPC mode
        (``batch_job`` / ``1_job_many_srun_tasks``) with a per-sim walltime set: if
        that walltime is below the first-checkpoint latency, every resume round
        restarts from zero and the run never completes. Checkpoint cadence is
        model-dependent and is NOT a config field, so this is an ADVISORY (no
        numeric floor) rather than a threshold-gated error: a floor would need the
        cadence the config cannot state.
        """
        if not pickup_where_leftoff:
            return
        if self.cfg_analysis.multi_sim_run_method not in ("batch_job", "1_job_many_srun_tasks"):
            return
        walltime = self.cfg_analysis.hpc_time_min_per_sim
        if walltime is None:
            return
        print(
            f"[Analysis] WARNING: resuming (pickup_where_leftoff=True) with "
            f"hpc_time_min_per_sim={walltime} min. Each resume round makes ZERO "
            "progress unless the per-sim walltime exceeds the first-checkpoint "
            "latency (the sim never reaches a config_NNNN.cfg checkpoint to resume "
            "from). Checkpoint cadence is model-dependent and not a config field, so "
            "this is advisory — confirm the walltime clears your model's "
            "first-checkpoint time before launching a resume sweep.",
            flush=True,
        )

    def _enumerate_stale_metadata_paths(self) -> list[str]:
        """Return Snakemake-output-path strings whose ``.snakemake/metadata/``
        records are known stale due to past rule-output renames.

        Currently enumerates the four outputs orphaned when the report figures'
        rules were renamed from ``.png``/``.svg`` outputs to ``.html``:

        - ``plots/system_overview.png``
        - ``plots/per_sim/{event_id}/peak_flood_depth.png`` (one per event_iloc)
        - ``plots/per_sim/{event_id}/conduit_flow.png`` (one per event_iloc)
        - ``plots/sensitivity/benchmarking/{independent_var}_vs_total.svg``
          (one per ``sensitivity.independent_vars`` when sensitivity is enabled
          at the primary analysis level)

        The enumeration is deterministic — paths are constructed from
        ``self.df_sims.index`` (event_ilocs) plus the canonical event-id
        slug (``compute_event_id_slug``) and, when sensitivity is enabled,
        ``self.sensitivity.independent_vars``. No filesystem inspection;
        Snakemake's ``cleanup_metadata`` is idempotent on non-existent records.

        Returns paths as strings (relative to ``analysis_dir``).
        """
        from hhemt.scenario import compute_event_id_slug

        orphans: list[str] = ["plots/system_overview.png"]
        for event_iloc in self.df_sims.index:
            ev = self._retrieve_weather_indexer_using_integer_index(event_iloc)
            event_id = compute_event_id_slug(ev)
            orphans.append(f"plots/per_sim/{event_id}/peak_flood_depth.png")
            orphans.append(f"plots/per_sim/{event_id}/conduit_flow.png")
        if self.cfg_analysis.toggle_sensitivity_analysis and not self.cfg_analysis.is_experiment_member:
            for ind_var in self.sensitivity.independent_vars:
                orphans.append(f"plots/sensitivity/benchmarking/{ind_var}_vs_total.svg")
        return orphans

    def _unlock_stale_snakemake_locks_when_no_driver_is_live(
        self, *, dry_run: bool, verbose: bool, override_live_driver: str | None = None
    ) -> list[str]:
        """Remove stale Snakemake lock files when no live driver holds this analysis directory.

        A driver killed mid-run leaves ``.snakemake/locks/*.lock``, and the lock check inside the
        workflow builder refuses a batch submit over them ("stdin is not a TTY"). This asks the same
        orchestrator-liveness gate the driver claim uses, and unlocks only when it reports no live or
        indeterminate driver; otherwise the locks stay and the claim that follows refuses with its own
        message. Never touches a tree on ``dry_run``. ``override_live_driver`` is the operator's
        assertion that one named sentinel is dead, and it is passed to the gate so the assertion is
        honoured here as it is by the claim.

        Not established: a driver that claims the directory between this check and the claim is not
        seen here; its locks would be removed, and Snakemake's own lock then re-forms on its next start.

        Returns the names of the lock files removed (empty when nothing was unlocked).
        """
        if dry_run:
            return []
        locks_dir = self.analysis_paths.analysis_dir / ".snakemake" / "locks"
        lock_files = sorted(locks_dir.glob("*.lock")) if locks_dir.exists() else []
        if not lock_files:
            return []
        gate_err = self._workflow_builder._orchestrator_liveness_gate(
            analysis_dir=self.analysis_paths.analysis_dir,
            exclude_driver_id=override_live_driver,
            phase_label="submit",
        )
        if gate_err is not None:
            return []
        names = [f.name for f in lock_files]
        for lock_file in lock_files:
            # EXEMPT-DU: lock-file-cleanup
            lock_file.unlink(missing_ok=True)
        print(
            f"[Snakemake] No live driver holds {self.analysis_paths.analysis_dir}; unlocked {len(names)} stale "
            f"lock file(s) in {locks_dir}: {', '.join(names)}",
            flush=True,
        )
        return names

    def _invoke_snakemake_cleanup_metadata(self, orphan_paths: list[str]) -> None:
        """Subprocess-invoke ``snakemake --cleanup-metadata`` against orphan paths.

        Snakemake's ``cleanup_metadata`` is idempotent (no-op without error on
        non-existent records), so passing paths that have no record on disk is
        safe — the cost is one subprocess call per ``analysis.run()`` when the
        gate fires. Snakemake nevertheless exits 1 with "the metadata was not
        present" for such a record; that exact message is treated as success and
        a warning names the files. Any other output with a non-zero exit is a
        failure.

        Raises ``WorkflowError`` on non-zero subprocess exit that is not that
        message, capturing the last 50 lines of combined stdout+stderr in the
        ``stderr`` field.
        """
        import subprocess

        from hhemt.exceptions import WorkflowError

        cmd = [
            "snakemake",
            "--cleanup-metadata",
            *orphan_paths,
            "--directory",
            str(self.analysis_paths.analysis_dir),
            "--cores",
            "1",
        ]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            combined = result.stdout + "\n" + result.stderr
            tail = "\n".join(combined.splitlines()[-50:])
            # Best-effort hygiene: "No Snakefile found" is a benign no-op for
            # analyses whose Snakefile has been removed or never written —
            # there is no metadata to interpret without a Snakefile, but
            # there is also no harm in skipping cleanup in that case.
            if "No Snakefile found" in combined:
                return
            # Snakemake exits 1 when a requested record has no metadata, which is the
            # state this cleanup is trying to reach; it says so itself ("If this is
            # expected, there is nothing to do"). Only that message is forgiven: the
            # same text beside a traceback or an error line is still a failure.
            absent_files = _files_with_absent_cleanup_metadata(combined)
            if absent_files is not None:
                print(
                    "[cleanup-stale-metadata] WARNING: snakemake --cleanup-metadata found no metadata to "
                    f"clean for {len(absent_files)} file(s), which is expected for a record that was never "
                    "written; continuing. Files: " + ", ".join(absent_files),
                    flush=True,
                )
                return
            raise WorkflowError(
                phase="cleanup_stale_metadata",
                return_code=result.returncode,
                stderr=(f"snakemake --cleanup-metadata exit {result.returncode}; last 50 lines:\n{tail}"),
            )

    def _run_stale_metadata_cleanup_gate(
        self, *, cleanup_stale_metadata: bool, from_scratch: bool, dry_run: bool, verbose: bool
    ) -> None:
        """Stale-metadata cleanup gate of ``run()``; under ``dry_run`` it reports and deletes nothing.

        Precondition for the subprocess invocation: ``snakemake --cleanup-metadata`` requires BOTH a
        Snakefile in the working directory (to interpret path arguments) AND a ``.snakemake/metadata/``
        directory (the records to clean). The Snakefile is generated by ``submit_workflow()`` later in
        ``run()``, so at this gate it exists only on resumed analyses (the use case
        ``cleanup_stale_metadata`` targets; fresh analyses have no stale metadata to clean).

        Under ``dry_run`` the enumerated candidates are printed (regardless of ``verbose``, because the
        report IS the dry run's output) and ``_invoke_snakemake_cleanup_metadata`` is NOT called. The
        count is of enumerated candidate paths, not of records on disk: the enumeration inspects no files.
        """
        _snakefile = self.analysis_paths.analysis_dir / "Snakefile"
        _metadata_dir = self.analysis_paths.analysis_dir / ".snakemake" / "metadata"
        if not (cleanup_stale_metadata and not from_scratch and _snakefile.exists() and _metadata_dir.exists()):
            return
        orphan_paths = self._enumerate_stale_metadata_paths()
        if not orphan_paths:
            return
        if dry_run:
            print(
                f"[cleanup-stale-metadata] dry-run: would clean up to {len(orphan_paths)} "
                f"orphan metadata record(s) from "
                f"{self.analysis_paths.analysis_dir}/.snakemake/metadata/ (nothing deleted)",
                flush=True,
            )
            for p in orphan_paths:
                print(f"  orphan: {p}", flush=True)
            return
        if verbose:
            print(
                f"[cleanup-stale-metadata] Cleaning {len(orphan_paths)} "
                f"orphan metadata record(s) from "
                f"{self.analysis_paths.analysis_dir}/.snakemake/metadata/",
                flush=True,
            )
            for p in orphan_paths:
                print(f"  orphan: {p}", flush=True)
        self._invoke_snakemake_cleanup_metadata(orphan_paths)

    def _run_settled_marker_prune_gate(self, *, prune_settled_markers: bool, dry_run: bool, verbose: bool) -> None:
        """Settled-marker prune gate shared by ``run()`` and ``reprocess()``; under ``dry_run`` it only reports."""
        if not prune_settled_markers:
            return
        pruned = self._prune_settled_markers(dry_run=dry_run)
        if not pruned:
            return
        if dry_run:
            print(
                f"[prune-settled-markers] dry-run: would prune {len(pruned)} settled "
                f"marker(s) from {self.analysis_paths.analysis_dir}/_status/ (nothing deleted)",
                flush=True,
            )
        elif verbose:
            print(
                f"[prune-settled-markers] Pruned {len(pruned)} settled "
                f"marker(s) from {self.analysis_paths.analysis_dir}/_status/",
                flush=True,
            )

    def _prune_settled_markers(self, *, dry_run: bool = False) -> list[Path]:
        """Prune settled _status/_completed and _status/_failed markers.

        A marker is *settled* when its sibling _status/_submitted/{token}.json is
        absent — the runner's try/finally wrote the marker then deleted the
        submitted-sentinel, so the marker is pure accumulation that the reconcile
        will never re-read (the reconcile only reads markers for tokens that HAVE
        a submitted-sentinel; see _classify_via_state_markers). Returns the list of
        settled-marker paths (deleted when dry_run=False).
        """
        status_dir = self.analysis_paths.analysis_dir / "_status"
        submitted_dir = status_dir / "_submitted"
        submitted_tokens = {p.stem for p in submitted_dir.glob("*.json")} if submitted_dir.exists() else set()
        settled: list[Path] = []
        for marker_subdir in ("_completed", "_failed"):
            d = status_dir / marker_subdir
            if not d.exists():
                continue
            for marker in d.glob("*.json"):
                if marker.stem not in submitted_tokens:
                    settled.append(marker)
        settled = sorted(settled)
        if not dry_run:
            for m in settled:
                # EXEMPT-DU: status-flag
                m.unlink(missing_ok=True)
        return settled

    def validate(self, *, build_sifs: bool = False) -> ValidationResult:
        """Run preflight validation on system and analysis configurations.

        The method performs comprehensive validation of both system and analysis
        configurations before launching expensive simulation work. The method checks:

        - System config covers paths, toggle dependencies, and model selection
        - Analysis config covers weather data, run-mode consistency, and HPC settings
        - Data consistency covers event alignment, water-level boundary data, and units

        Returns
        -------
        ValidationResult
            Validation result with any errors and warnings. Use ``result.is_valid``
            to check if validation passed, or ``result.raise_if_invalid()`` to raise
            ConfigurationError if any errors exist.

        Examples
        --------
        ```python
        analysis = system.analysis
        result = analysis.validate()
        if not result.is_valid:
            print(result)  # Show all errors and warnings
            result.raise_if_invalid()  # Raise ConfigurationError

        # Or validate and raise in one step:
        analysis.validate().raise_if_invalid()
        ```

        Notes
        -----
        Validation is NOT automatically called in __init__ to avoid breaking
        existing workflows. Callers should explicitly call ``validate()`` before
        launching simulations, or CLI/API entry points can call ``validate()`` automatically.
        """
        return preflight_validate(
            cfg_system=self._system.cfg_system,
            cfg_analysis=self.cfg_analysis,
            cfg_hpc_system=self.cfg_hpc_system,
            build_sifs=build_sifs,
        )

    @property
    def log(self):
        """The analysis log, loaded from disk on FIRST ACCESS and not at
        construction. The setter is kept so `_refresh_log`'s `self.log = ...`
        assignments and any external assignment behave as before."""
        if self._log is None:
            self._refresh_log()
        return self._log

    @log.setter
    def log(self, value) -> None:
        """Replace the cached log; later reads return it without reloading from disk."""
        self._log = value

    def _refresh_log(self):
        if self.analysis_paths.f_log.exists():
            self.log = TRITONSWMM_analysis_log.from_json(self.analysis_paths.f_log)
        else:
            self.log = TRITONSWMM_analysis_log(logfile=self.analysis_paths.f_log)

    def _select_execution_strategy(self):
        """
        Select the appropriate execution strategy based on configuration.

        Returns
        -------
        ExecutionStrategy
            The appropriate executor (SerialExecutor, LocalConcurrentExecutor, or SlurmExecutor)
        """
        method = self.cfg_analysis.multi_sim_run_method
        if method == "1_job_many_srun_tasks":
            return SlurmExecutor(self)
        elif method == "local":
            return LocalConcurrentExecutor(self)
        else:
            # Default to serial execution for safety
            return SerialExecutor(self)

    def print_cfg(self, which: Literal["system", "analysis", "both"] = "both"):
        """
        Print configuration settings in tabular format.

        Parameters
        ----------
        which : Literal["system", "analysis", "both"], optional
            The configuration to print. The default is "both".
        """
        if which in ["system", "both"]:
            print("=== System Configuration ===", flush=True)
            self._system.cfg_system.display_tabulate_cfg()
        if which == "both":
            print("\n", flush=True)
        if which in ["analysis", "both"]:
            print("=== analysis Configuration ===", flush=True)
            self.cfg_analysis.display_tabulate_cfg()

    def globus_to_local(self, transfer_yaml: "Path") -> str:
        """Transfer HPC results to local machine via Globus.

        Parameters
        ----------
        transfer_yaml : Path
            Path to a transfer spec YAML in ``configs/transfers/``. See
            ``configs/transfers/template_transfer.yaml``.

        Returns
        -------
        str
            Globus task ID. Pass the ID to ``GlobusTransferManager().wait(task_id)`` to
            block until the transfer completes, or monitor the transfer at app.globus.org.

        Examples
        --------
        ```python
        task_id = analysis.globus_to_local(
            Path("configs/transfers/my_run.yaml")
        )
        ```
        """
        from pathlib import Path as _Path

        from hhemt.config.loaders import load_transfer_config
        from hhemt.globus_transfer import GlobusTransferManager

        spec = load_transfer_config(_Path(transfer_yaml))
        manager = GlobusTransferManager(collection_uuids=[spec.endpoints.source_uuid])
        return manager.transfer(spec)

    def globus_to_hpc(self, transfer_yaml: "Path") -> str:
        """Transfer local inputs to HPC via Globus.

        Parameters
        ----------
        transfer_yaml : Path
            Path to a transfer spec YAML in ``configs/transfers/``.

        Returns
        -------
        str
            Globus task ID.
        """
        from pathlib import Path as _Path

        from hhemt.config.loaders import load_transfer_config
        from hhemt.globus_transfer import GlobusTransferManager

        spec = load_transfer_config(_Path(transfer_yaml))
        manager = GlobusTransferManager(collection_uuids=[spec.endpoints.destination_uuid])
        return manager.transfer(spec)

    def transfer_results(
        self,
        config: "PostRunTransferConfig",
    ) -> str:
        """Transfer analysis results to local machine via Globus.

        The method is standalone and requires no prior ``run()`` call.
        Use the method for the "submit on HPC, poll squeue, transfer when done"
        workflow.

        Parameters
        ----------
        config : PostRunTransferConfig
            Post-run transfer configuration. See
            :class:`~hhemt.config.globus.PostRunTransferConfig`.

        Returns
        -------
        str
            Globus task ID.

        Raises
        ------
        GlobusTransferError
            If the transfer fails or is cancelled, and only when
            ``config.wait_for_transfer`` is True.

        Examples
        --------
        ```python
        from hhemt.config.globus import PostRunTransferConfig

        config = PostRunTransferConfig(
            destination_root=r"D:\\results\\run_01",
            system="frontier",
        )
        task_id = analysis.transfer_results(config)
        ```
        """
        from hhemt.config.globus import (
            _get_endpoint_uuids,
            _normalize_wsl_path,
        )
        from hhemt.globus_transfer import GlobusTransferManager

        spec = config.to_transfer_spec(
            analysis_dir=self.analysis_paths.analysis_dir,
            analysis_id=self.cfg_analysis.analysis_id,
        )

        # Handle destination conflict
        dest_path = _normalize_wsl_path(config.destination_root).rstrip("/")
        dest_dir = Path(f"{dest_path}/{self.cfg_analysis.analysis_id}")
        if dest_dir.exists():
            self._handle_destination_conflict(dest_dir, config.conflict_policy)

        # Only pass collection_uuids for endpoints that need data_access consent;
        # pass session_required_domains for domain-restricted endpoints (e.g. OLCF).
        _uuid, _base, needs_data_access, session_domain = _get_endpoint_uuids(config.system)
        consent_uuids = [spec.endpoints.source_uuid] if needs_data_access else []
        session_domains = [session_domain] if session_domain else None
        manager = GlobusTransferManager(
            collection_uuids=consent_uuids,
            session_required_domains=session_domains,
        )
        task_id = manager.transfer(spec, exclude_dirs=config.exclude_patterns)

        if config.wait_for_transfer:
            manager.wait(task_id, timeout_minutes=config.timeout_minutes)

        return task_id

    # Conforms to hhemt.bundle._protocol.BundleableAnalysis
    # via duck typing (Protocol is structural; no registration needed).
    def bundle_report_data(
        self,
        output_path: "Path | None" = None,
        container_defs: "list[Path] | None" = None,
    ) -> "Path":
        """Emit a portable render bundle for local renderer iteration.

        Opt-in only and NEVER invoked from ``analysis.run()`` or
        ``submit_workflow()``. The bundle is a self-contained zip including
        every source path the report's figures declared, harvested from the
        ``source_paths_relative`` field of each ``*.manifest.json`` sidecar under
        ``plots/``, with any ``add_channel`` source refs as a secondary channel.
        The plot rules write the sidecars when they render the figures, and ``render_report()`` writes none.
        The zip also carries the configs with relative paths,
        the Snakefile, and the HPC-baseline analysis_report.html, the HTML report
        only with no zip, under bundle_baseline/.

        Parameters
        ----------
        output_path : Path or None
            Target path for the bundle zip. Defaults to
            ``{analysis_dir}/render_bundle/{analysis_id}_{git_sha}_{render_sha}_v{schema}.zip``,
            where ``render_sha`` hashes the rendered figures.
        container_defs : list of Path, or None
            One Apptainer ``.def`` per distinct architecture to carry. Required
            and repeatable for a container-mode analysis. The config names ONE recipe per
            container reference and is unable to express a multi-architecture SET. Ignored
            for a native analysis.

        Returns
        -------
        Path
            Path to the emitted bundle zip.

        Raises
        ------
        FileNotFoundError
            If no ``*.manifest.json`` sidecar exists under ``plots/``, i.e. the
            workflow's plot rules have not run on this analysis.
        """
        from hhemt.bundle import emit_bundle

        return emit_bundle(self, output_path, container_defs=container_defs)

    def reprex_bundle(
        self,
        output_path: "Path | None" = None,
        container_defs: "list[Path] | None" = None,
    ) -> "Path":
        """Emit a reprex-ready Workflow-Run-Crate bundle and return the extracted
        directory root.

        Peer to ``bundle_report_data()`` and opt-in only, never invoked from
        ``run()`` or ``submit_workflow()``. ``emit_bundle`` already carries the reprex
        runnable-template set and upgrades the crate to a Workflow-Run Crate, so the
        facade emits the bundle and extracts the zip to a sibling directory so the
        round-trip consumes a directory root directly, as in
        ``Bundle.from_directory(...).reprex(...)``. No check at emit time refuses a
        bundle that carries producer-specific information. ``Bundle.reprex()`` scans for that information
        on the consume side and reports the findings without failing.

        Parameters
        ----------
        output_path : Path or None
            Target path for the bundle zip, as in ``bundle_report_data()``. The
            default is under ``{analysis_dir}/render_bundle/``. The zip is extracted
            to a sibling directory with the same stem.
        container_defs : list of Path, or None
            One Apptainer ``.def`` per distinct architecture to carry. Required
            and repeatable for a container-mode analysis. The config names ONE recipe per
            container reference and is unable to express a multi-architecture SET. Ignored
            for a native analysis.

        Returns
        -------
        Path
            Path to the extracted reprex-bundle directory.
        """
        from hhemt.bundle import emit_bundle
        from hhemt.bundle._reprex import extract_reprex_bundle

        return extract_reprex_bundle(emit_bundle(self, output_path, container_defs=container_defs))

    def publish(
        self,
        target: "Literal['hydroshare', 'zenodo']",
        *,
        override_dataset_license: (
            "Literal['CC0-1.0', 'CC-BY-4.0', 'CC-BY-SA-4.0', 'CC-BY-NC-4.0', "
            "'CC-BY-NC-SA-4.0', 'CC-BY-ND-4.0', 'CC-BY-NC-ND-4.0'] | None"
        ) = None,
        software_doi: "str | None" = None,
        creators: "list[dict] | None" = None,
    ) -> dict:
        """Deposit this analysis to a DOI-minting repository.

        Opt-in only and NEVER invoked from ``analysis.run()`` or ``submit_workflow()``, mirroring
        ``bundle_report_data()`` and ``transfer_results()``. Requires the analysis to have consolidated.
        Both ro-crate-metadata.json and analysis_datatree.zarr must be present. The license is read from
        the emitted crate sidecar. Publishing never re-stamps that archived license. Before
        anything is deposited, publish compares the config license against the crate license, by record,
        and raises PublishError when they differ. The check runs
        before any override is read. The config license comes from dataset_license or from the details
        file that dataset_license_file names. Re-emit the crate with
        ``reprocess(start_with='consolidate', regenerate_existing=True)``, then publish again.
        override_dataset_license, when given, is a second assertion of the SPDX license you
        expect, compared against the crate only after the config check has passed. A
        mismatch raises PublishError. Returns ``{"target","data_doi","software_doi","record_url"}``.
        For target='hydroshare' data_doi is None and the dict also carries "manual_step".
        The creators argument is the list of creator dicts the deposit credits. Without creators,
        a Zenodo deposit is credited to the organization. The HydroShare target ignores the
        argument and warns when a caller supplies creators.
        """
        from hhemt.publishing import publish_analysis

        return publish_analysis(
            self,
            target=target,
            override_dataset_license=override_dataset_license,
            software_doi=software_doi,
            creators=creators,
        )

    def publish_reprex_bundle(
        self,
        target: "Literal['hydroshare', 'zenodo']",
        *,
        exclude_config: "Path | None" = None,
        override_dataset_license: (
            "Literal['CC0-1.0', 'CC-BY-4.0', 'CC-BY-SA-4.0', 'CC-BY-NC-4.0', "
            "'CC-BY-NC-SA-4.0', 'CC-BY-ND-4.0', 'CC-BY-NC-ND-4.0'] | None"
        ) = None,
        software_doi: "str | None" = None,
        creators: "list[dict] | None" = None,
        container_defs: "list[Path] | None" = None,
    ) -> dict:
        """Deposit the runnable reprex bundle to a DOI-minting repository.

        The method is the emit half of the DOI round-trip whose consume half is
        ``TRITON_SWMM_experiment.from_doi``. Where ``publish()`` deposits the
        ``analysis_dir`` data set under a citation-and-reuse DOI that offers no reconstitution path,
        the method deposits the reprex bundle. Only that bundle's crate carries a
        ``mainEntity`` ComputationalWorkflow, and only that bundle has a
        ``reconstitute_runnable_config`` path.

        Opt-in only. The method is never invoked from ``run()`` or ``submit_workflow()``.

        The bundle is deposited as the zip ``emit_bundle`` wrote and never via
        ``reprex_bundle()``. The method returns the extracted directory. Re-zipping the directory would
        produce a nested root that the ingest side's ``Bundle.from_directory`` rejects.

        Parameters
        ----------
        exclude_config : Path or None
            Path to an operator-authored exclude-config YAML. Omit the file and the deposited
            bundle is self-contained, so every config-declared input is carried and a
            consumer can run the bundle from scratch. Supply the file and the named inputs are carried
            by reference instead, as an ``input_deposit`` block plus a URL-bearing crate
            ``File`` part. See ``hhemt bundle --list-excludable`` for the menu. Note
            the ordering constraint. The excluded input must already have a durable
            record.
        container_defs : list of Path, or None
            One Apptainer ``.def`` per distinct architecture in the experiment matrix,
            threaded to ``emit_bundle`` so a container-mode analysis can be deposited.
            The container branch fails closed without them. Omit for a native-mode
            bundle.
        """
        from hhemt.bundle import emit_bundle
        from hhemt.publishing import publish_analysis

        bundle_zip = emit_bundle(self, exclude_config=exclude_config, container_defs=container_defs)
        return publish_analysis(
            self,
            target=target,
            deposit_source=bundle_zip,
            override_dataset_license=override_dataset_license,
            software_doi=software_doi,
            creators=creators,
        )

    def eda(
        self,
        *,
        override_eda_config: "Path | None" = None,
        notebook_filename: "str | None" = None,
    ) -> "EdaReportResult":
        """Run the in-process EDA loop of calc -> plots -> doc.

        A LIGHTER non-Snakemake facade. Resolves the EDA config from
        ``override_eda_config`` when given, else ``cfg_analysis.eda``, runs the
        calc members, renders the EDA
        plots under plots/eda/, and assembles eda_report/eda_report.html. Returns
        an EdaReportResult. Run ``eda()`` BEFORE ``bundle_report_data()`` for bundle carriage,
        so the EDA plots' declared eda/<plot_id>.zarr sources are harvested into
        the bundle, because the plots emit under plots/eda/ and declare the zarr as a
        source. Bundling before ``eda()`` silently omits EDA content.
        """
        from hhemt.config.eda import eda_config
        from hhemt.config.loaders import yaml_to_model
        from hhemt.eda import (
            EdaReportResult,
            check_cross_hardware_magnitude,
            check_cross_sim_identity,
            check_rank_sensitivity,
            check_raw_byte_identity,
            check_resume_sensitivity,
            render_eda_plots,
        )
        from hhemt.eda._html_export import export_eda_html
        from hhemt.eda._local_surface import emit_eda_local_surface
        from hhemt.eda._notebook import emit_eda_notebook

        eda_cfg = (
            yaml_to_model(override_eda_config, eda_config) if override_eda_config is not None else self.cfg_analysis.eda
        )
        root = Path(self.analysis_paths.analysis_dir)
        # Run all EDA calc members, accumulating verdicts + produced plot-kinds. Each
        # member writes eda/{plot_id}.zarr on a non-skipped run; a skipped member writes
        # nothing (artifact_path None). cross-sim's produced-signal maps to the
        # config_diff_maps renderer key (the one non-1:1 member->kind pairing).
        _eda_results = [
            ("config_diff_maps", check_cross_sim_identity(self)),
            ("eda_rank_sensitivity", check_rank_sensitivity(self, cfg_analysis=self.cfg_analysis, eda_cfg=eda_cfg)),
            (
                "eda_resume_sensitivity",
                check_resume_sensitivity(self, cfg_analysis=self.cfg_analysis, eda_cfg=eda_cfg),
            ),
            (
                "eda_cross_hardware_magnitude",
                check_cross_hardware_magnitude(self, cfg_analysis=self.cfg_analysis, eda_cfg=eda_cfg),
            ),
        ]
        # Bit-for-bit (b4b) producer: ONE calc, ONE backing zarr (raw_byte_identity — the
        # per-family cross-config raw byte-identity figure over the primary's OWN subs,
        # applicable on both the clean and resume primaries). There is deliberately no
        # within-primary clean-vs-resume figure: a primary carries one arm, so such a figure
        # was always degraded. The clean-vs-resume comparison lives on the combine surface
        # (cross_experiment_intercomparison).
        _raw_b4b = check_raw_byte_identity(self, cfg_analysis=self.cfg_analysis, eda_cfg=eda_cfg)
        _eda_results += [
            ("raw_byte_identity", _raw_b4b),
        ]
        verdicts = [r.verdict for _kind, r in _eda_results if r.verdict is not None]
        _produced_kinds = {kind for kind, r in _eda_results if (not r.skipped and r.artifact_path is not None)}
        # load_eda_context reads the fixed-name
        # cfg_analysis.yaml / cfg_system.yaml at `root`; the LIVE analysis_dir does NOT
        # carry them by construction (only a staging dir does, via emit_relative_config_pair,
        # which the bundle emit and the data deposit's _deposit_set both call).
        # Materialize them here so the loader's
        # fixed-name contract holds for the live root too (without this, the notebook's
        # first executed cell `load_eda_context(root)` raises FileNotFoundError).
        import yaml as _yaml

        (root / "cfg_analysis.yaml").write_text(_yaml.safe_dump(self.cfg_analysis.model_dump(mode="json")))
        (root / "cfg_system.yaml").write_text(_yaml.safe_dump(self._system.cfg_system.model_dump(mode="json")))
        # Emit the source-independent eda_local/ package skeleton at root.
        emit_eda_local_surface(root)
        # Render ONLY the enabled plots whose calc member produced an artifact, so a
        # renderer never opens a non-existent eda zarr for a skipped member, and a
        # produced figure is never suppressed because a SIBLING member skipped.
        plot_paths = (
            []
            if not _produced_kinds
            else render_eda_plots(root, cfg_analysis=self.cfg_analysis, eda_cfg=eda_cfg, only_kinds=_produced_kinds)
        )
        notebook_path = emit_eda_notebook(
            root,
            cfg_analysis=self.cfg_analysis,
            eda_cfg=eda_cfg,
            is_bundle=False,
            notebook_filename=notebook_filename,
        )
        # The HTML is a best-effort nbconvert export of the notebook (the source
        # of truth); a kernel/exec failure degrades to None, never fails the loop.
        report_path = export_eda_html(notebook_path, root=root)
        # The persisted validation read-model (validation_report.json) is first written by
        # export_scenario_status, strictly BEFORE any eda() invocation — so
        # check_eda_calc_ran is baked as a FAILURE on every primary
        # whose reporting set enumerates EDA figures. Re-persist here, because the EDA
        # verdicts written above postdate that first write. Non-fatal: a persist
        # failure must never fail the EDA loop.
        # SCOPE: this re-runs validate_analysis WHOLE-TREE and re-stamps the parent DU
        # sentinels, so every check's verdict — not only "EDA calc ran" — is recomputed at
        # eda() time and the report's Errors-and-Warnings section is sourced from this
        # moment rather than from consolidation.
        try:
            from hhemt.analysis_validation import persist_validation_report

            persist_validation_report(self)
        except Exception as _e:  # pragma: no cover - defensive, mirrors consolidate_workflow
            print(f"[eda] validation_report.json re-persist failed (non-fatal): {_e}", flush=True)
        # The re-persist above rewrote the read-model that the Errors-and-Warnings figure
        # transcribes, AFTER the report DAG has exited -- eda() runs in-process rather
        # than as a Snakemake workflow, so no rule is left to notice. That
        # leaves plots/errors_and_warnings/validation_report.html strictly OLDER than
        # validation_report.json, which bundle/_emit.py::_assert_report_not_older_than_read_model
        # refuses by design (fae1492). Re-render the ONE figure here so the facade leaves a
        # self-consistent tree, which is what fae1492's subject line ("re-render after eda()")
        # already promised and what its body did not deliver.
        #
        # render_report() is NOT the remedy and must not be substituted: it invokes
        # `snakemake --report`, a post-execution render that re-executes no rule
        # (analysis.py's render_report docstring, and its own comment "nothing between this
        # line and the render can change them"). Measured 2026-08-16 on a clean fixture root:
        # inserting render_report() between eda() and bundle_report_data() left the delta at
        # 112s and the guard still fired.
        #
        # Gated on the figure ALREADY EXISTING, deliberately. The guard treats an absent
        # figure as a skip, so rendering into absence closes no gap; and eda() is not a
        # report-producing facade, so creating a report figure the DAG never emitted would
        # put an undeclared artifact under plots/. No mtime comparison is needed: the
        # re-persist immediately precedes, so the read-model is newer by construction and a
        # freshness test here would have an unreachable false arm. The path derivation and
        # renderer call live once, in errors_and_warnings.rerender_errors_and_warnings_figure,
        # shared with bundle emission (DR-6).
        try:
            from hhemt.report_renderers.errors_and_warnings import (
                rerender_errors_and_warnings_figure,
            )

            rerender_errors_and_warnings_figure(self)
        except Exception as _e:  # pragma: no cover - defensive, mirrors the persist above
            print(f"[eda] errors-and-warnings re-render failed (non-fatal): {_e}", flush=True)
        return EdaReportResult(
            report_path=report_path,
            notebook_path=notebook_path,
            plot_paths=plot_paths,
            verdicts=verdicts,
        )

    def static_plots(
        self,
        *,
        static_config_ids: "list[str] | None" = None,
        execution_mode: "Literal['auto','local','slurm']" = "auto",
        override_static_plot_configs: "list[Path] | None" = None,
        verbose: bool = True,
        dry_run: bool = False,
    ) -> dict:
        """Generate publication static figures, one Snakemake rule per static-plot ID,
        distributed via the existing executor. Adjacent to ``run()``, ``reprocess()``,
        ``bundle_report_data()``, and ``eda()``.

        ``override_static_plot_configs`` is override-prefixed, and the default None reads
        ``cfg_analysis.static_plot_configs``. The parameter is the resolved config list, threaded
        DOWN to the workflow builder so a passed override is honored and no facade
        drift arises. ``static_config_ids`` optionally restricts the render to the named
        subset. ``stamp_new_target`` first stamps the analysis directory at the
        current ``LAYOUT_VERSION`` when the directory carries no layout record, and refuses a
        record stating a different version. The ``static_plots/`` output dir itself
        is created lazily on first render.
        """
        from hhemt.version_migration import LAYOUT_VERSION
        from hhemt.version_migration.state import stamp_new_target

        resolved = (
            override_static_plot_configs
            if override_static_plot_configs is not None
            else self.cfg_analysis.static_plot_configs
        )
        if not resolved:
            from .exceptions import ConfigurationError

            raise ConfigurationError(
                field="static_plot_configs",
                message=(
                    "static_plots() requires >=1 static-plot config; "
                    "cfg_analysis.static_plot_configs is empty and no override was passed."
                ),
                config_path=self.analysis_config_yaml,
            )
        stamp_new_target(self.analysis_paths.analysis_dir, LAYOUT_VERSION)
        return self._workflow_builder.submit_static_plots_workflow(
            resolved_static_plot_configs=resolved,
            static_config_ids=static_config_ids,
            execution_mode=execution_mode,
            dry_run=dry_run,
            verbose=verbose,
        )

    def promote_eda_plot(self, plot_id: str, *, target: str, **kwargs):
        """Promote an EDA plot into a standard static-plot config OR a named reporting set.

        Thin facade over eda/_promote.py. ``target="static_plot"`` emits a
        ``StaticPlotBaseConfig`` YAML keyed on the plot-ID, with the kwargs ``output_path`` and
        ``caption``. ``target="reporting_set"`` records the plot-ID's promotion intent
        against a named ``ReportingSet``, with the kwarg ``set_name``. Promotion is an intentional
        per-plot caller action -- promotion is NOT folded into ``eda()`` and is NOT exposed on Bundle.
        """
        from hhemt.eda._promote import (
            promote_eda_plot_to_static_config,
            register_eda_plot_in_reporting_set,
        )

        if target == "static_plot":
            return promote_eda_plot_to_static_config(plot_id, **kwargs)
        if target == "reporting_set":
            return register_eda_plot_in_reporting_set(plot_id, **kwargs)
        raise ValueError(f"target must be 'static_plot' or 'reporting_set', got {target!r}.")

    @staticmethod
    def _handle_destination_conflict(
        dest_dir: Path,
        policy: str,
    ) -> None:
        """Handle an existing destination directory before transfer.

        Args:
            dest_dir: The local destination directory that already exists.
            policy: One of ``"prompt"``, ``"archive"``, ``"clear"``.

        Raises:
            ConfigurationError: If *policy* is ``"prompt"`` and stdin is
                not a TTY.
        """
        import shutil
        import sys

        from hhemt.exceptions import ConfigurationError

        if policy == "archive":
            import datetime

            suffix = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            archive_dir = dest_dir.parent / "archived"
            archive_dir.mkdir(parents=True, exist_ok=True)
            archived = archive_dir / f"{dest_dir.name}_{suffix}"
            print(
                f"[Transfer] Archiving existing destination → {archived}",
                flush=True,
            )
            shutil.move(str(dest_dir), str(archived))

        elif policy == "clear":
            print(
                f"[Transfer] Clearing existing destination: {dest_dir}",
                flush=True,
            )
            # EXEMPT-DU: outside-analysis-tree
            shutil.rmtree(dest_dir)

        elif policy == "prompt":
            if not sys.stdin.isatty():
                raise ConfigurationError(
                    field="conflict_policy",
                    message=(
                        "conflict_policy='prompt' requires an interactive terminal. "
                        "Use 'archive' or 'clear' for non-interactive contexts."
                    ),
                )
            print(
                f"\n[Transfer] Destination already exists: {dest_dir}",
                flush=True,
            )
            print("  (a) Archive to archived/ subfolder", flush=True)
            print("  (c) Clear and overwrite", flush=True)
            print("  (s) Skip — proceed with sync_level transfer", flush=True)
            choice = input("  Choice [a/c/s]: ").strip().lower()
            if choice == "a":
                TRITONSWMM_analysis._handle_destination_conflict(dest_dir, "archive")
            elif choice == "c":
                TRITONSWMM_analysis._handle_destination_conflict(dest_dir, "clear")
            # "s" or anything else: skip, let Globus handle via sync_level

    def _print_all_yaml_defined_input_files(self):
        print_json_file_tree(self._dict_of_exp_and_sys_config())

    def _dict_of_exp_and_sys_config(self):
        dic_exp = self._system.cfg_system.model_dump()
        dic_sys = self.cfg_analysis.model_dump()
        return dic_exp | dic_sys

    def _dict_of_all_sim_files(self, event_iloc):
        dic_syspaths = self._system.sys_paths.as_dict()
        dic_analysis_paths = self.analysis_paths.as_dict()
        scen = TRITONSWMM_scenario(event_iloc, self)
        dic_sim_paths = scen.scen_paths.as_dict()
        dic_all_paths = dic_syspaths | dic_analysis_paths | dic_sim_paths
        return dic_all_paths

    def _print_all_sim_files(self, event_iloc):
        dic_all_paths = self._dict_of_all_sim_files(event_iloc)
        print_json_file_tree(dic_all_paths)

    def _retrieve_weather_indexer_using_integer_index(
        self,
        event_iloc,
    ):
        row = self.df_sims.loc[event_iloc, self.cfg_analysis.weather_event_indices]
        weather_event_indexers = row.to_dict()
        return weather_event_indexers

    @property
    def _scenarios_not_created(self):
        """
        Get list of scenarios that have not been created successfully.

        Returns
        -------
        list of str
            Paths to scenario directories where creation is incomplete
        """
        if self.cfg_analysis.toggle_sensitivity_analysis:
            return self.sensitivity.scenarios_not_created
        scens_not_created = []
        for event_iloc in self.df_sims.index:
            if self._event_is_removed(event_iloc):
                continue  # a removed scenario was created, run, processed and cleared by precondition (D24 (e))
            scen = TRITONSWMM_scenario(event_iloc, self)
            scen.log.refresh()
            if scen.log.scenario_creation_complete.get() is not True:
                scens_not_created.append(str(scen.log.logfile.parent))
        return scens_not_created

    @property
    def _scenarios_not_run(self):
        """
        Get list of scenarios that have not been run successfully.

        Returns
        -------
        list of str
            Paths to scenario directories where simulation is incomplete
        """
        if self.cfg_analysis.toggle_sensitivity_analysis:
            return self.sensitivity.scenarios_not_run
        # The completion check reads the ONE run plan (ADR-4, DR-12): every listed adapter is
        # planned for every scenario, so the plan's key list is what each scenario owes.
        enabled_models = list(run_plan(self).adapter_keys)
        scens_not_run = []
        for event_iloc in self.df_sims.index:
            if self._event_is_removed(event_iloc):
                continue  # a removed scenario was created, run, processed and cleared by precondition (D24 (e))
            scen = TRITONSWMM_scenario(event_iloc, self)
            # Check if all enabled models completed for this scenario
            all_models_completed = all(scen.model_run_completed(model_type) for model_type in enabled_models)
            if not all_models_completed:
                scens_not_run.append(str(scen.log.logfile.parent))
        return scens_not_run

    def _classify_incomplete_sim_failures(self) -> dict[str, str]:
        """Scan model logs for all incomplete simulations and classify each failure.

        Reads the analysis-level model log for each incomplete simulation and
        searches for known SLURM failure markers. Works for both
        ``"1_job_many_srun_tasks"`` and ``"batch_job"`` execution methods —
        the SLURM cancellation marker appears in the model log in both cases.

        Returns
        -------
        dict[str, str]
            Maps scenario identifier to failure class. The key is
            ``"{event_iloc}"`` on a regular analysis and
            ``"member-{member_id}_evt-{event_id}"`` on a sensitivity primary:

            - ``"timeout"`` — log contains ``DUE TO TIME LIMIT``
            - ``"unclassified"`` — log exists but no known failure marker found
            - ``"no_log"`` — model log file does not exist
        """
        if self.cfg_analysis.toggle_sensitivity_analysis:
            return self.sensitivity.classify_incomplete_sim_failures()

        results: dict[str, str] = {}
        enabled_models = list(run_plan(self).adapter_keys)
        for event_iloc in self.df_sims.index:
            if self._event_is_removed(event_iloc):
                continue  # a removed scenario was created, run, processed and cleared by precondition (D24 (e))
            scen = TRITONSWMM_scenario(event_iloc, self)
            for model_type in enabled_models:
                if not scen.model_run_completed(model_type):
                    key = f"{event_iloc}"
                    results[key] = scen.run._classify_model_log_failure(model_type)
        return results

    @property
    def _is_timeout_only_failure(self) -> bool:
        """True iff all incomplete simulations have timeout-classified failures.

        Returns False if there are no incomplete sims (all done), or if any
        incomplete sim has an unclassified or no_log failure.
        """
        failures = self._classify_incomplete_sim_failures()
        if not failures:
            return False
        return all(v == "timeout" for v in failures.values())

    @property
    def _all_scenarios_created(self):
        if self.cfg_analysis.toggle_sensitivity_analysis:
            return self.sensitivity.all_scenarios_created
        for event_iloc in self.df_sims.index:
            if self._event_is_removed(event_iloc):
                continue  # a removed scenario was created, run, processed and cleared by precondition (D24 (e))
            scen = TRITONSWMM_scenario(event_iloc, self)
            scen.log.refresh()
            if not bool(scen.log.scenario_creation_complete.get()):
                return False
        return True

    @property
    def _all_sims_run(self):
        if self.cfg_analysis.toggle_sensitivity_analysis:
            return self.sensitivity.all_sims_run
        enabled_models = list(run_plan(self).adapter_keys)
        for event_iloc in self.df_sims.index:
            if self._event_is_removed(event_iloc):
                continue  # a removed scenario was created, run, processed and cleared by precondition (D24 (e))
            scen = TRITONSWMM_scenario(event_iloc, self)
            if not all(scen.model_run_completed(m) for m in enabled_models):
                return False
        return True

    @property
    def _all_TRITONSWMM_performance_timeseries_processed(self):
        if self.cfg_analysis.toggle_sensitivity_analysis:
            return self.sensitivity.all_TRITONSWMM_performance_timeseries_processed
        return len(self._TRITONSWMM_performance_time_series_not_processed) == 0

    @property
    def _TRITONSWMM_performance_time_series_not_processed(self):
        if self.cfg_analysis.toggle_sensitivity_analysis:
            return self.sensitivity.TRITONSWMM_performance_time_series_not_processed
        scens_not_processed = []
        for event_iloc in self.df_sims.index:
            if self._event_is_removed(event_iloc):
                continue  # a removed scenario was created, run, processed and cleared by precondition (D24 (e))
            scen = TRITONSWMM_scenario(event_iloc, self)
            # Read the per-model-type logs. Each model type of a scenario has its own
            # log file, so concurrent model runs of one scenario never write the same
            # log; the same holds for the sibling rollups below.
            perf_ok = True
            for key in self._get_enabled_model_types():
                if registry.descriptor(key).performance_summary_path is not None:
                    log = scen.get_log(key)
                    perf_ok = perf_ok and bool(
                        log.performance_timeseries_written and log.performance_timeseries_written.get()
                    )
            if not perf_ok:
                scens_not_processed.append(str(scen.scen_paths.sim_folder))
        return scens_not_processed

    @property
    def _all_SWMM_timeseries_processed(self):
        if self.cfg_analysis.toggle_sensitivity_analysis:
            return self.sensitivity.all_SWMM_timeseries_processed
        return len(self._SWMM_time_series_not_processed) == 0

    @property
    def _TRITON_time_series_not_processed(self):
        if self.cfg_analysis.toggle_sensitivity_analysis:
            return self.sensitivity.TRITON_time_series_not_processed
        scens_not_processed = []
        for event_iloc in self.df_sims.index:
            if self._event_is_removed(event_iloc):
                continue  # a removed scenario was created, run, processed and cleared by precondition (D24 (e))
            scen = TRITONSWMM_scenario(event_iloc, self)
            triton_ok = True
            for key in self._get_enabled_model_types():
                if _triton_family.writes_triton_outputs(key):
                    log = scen.get_log(key)
                    triton_ok = triton_ok and (
                        log.TRITON_timeseries_written and bool(log.TRITON_timeseries_written.get())
                    )
            if not triton_ok:
                scens_not_processed.append(str(scen.scen_paths.sim_folder))
        return scens_not_processed

    @property
    def _SWMM_time_series_not_processed(self):
        if self.cfg_analysis.toggle_sensitivity_analysis:
            return self.sensitivity.SWMM_time_series_not_processed
        scens_not_processed = []
        for event_iloc in self.df_sims.index:
            if self._event_is_removed(event_iloc):
                continue  # a removed scenario was created, run, processed and cleared by precondition (D24 (e))
            scen = TRITONSWMM_scenario(event_iloc, self)
            swmm_ok = True
            for key in self._get_enabled_model_types():
                if _swmm_family.writes_swmm_outputs(key):
                    log = scen.get_log(key)
                    node_ok = log.SWMM_node_timeseries_written and bool(log.SWMM_node_timeseries_written.get())
                    link_ok = log.SWMM_link_timeseries_written and bool(log.SWMM_link_timeseries_written.get())
                    swmm_ok = swmm_ok and (node_ok and link_ok)
            if not swmm_ok:
                scens_not_processed.append(str(scen.scen_paths.sim_folder))
        return scens_not_processed

    @property
    def _all_TRITON_timeseries_processed(self):
        if self.cfg_analysis.toggle_sensitivity_analysis:
            return self.sensitivity.all_TRITON_timeseries_processed
        return len(self._TRITON_time_series_not_processed) == 0

    @property
    def _all_raw_TRITON_outputs_cleared(self) -> bool:
        """Computed on read from primitive per-model raw_TRITON_outputs_cleared flags."""
        if self.cfg_analysis.toggle_sensitivity_analysis:
            return self.sensitivity.all_raw_TRITON_outputs_cleared
        enabled_models = list(run_plan(self).adapter_keys)
        for event_iloc in self.df_sims.index:
            if self._event_is_removed(event_iloc):
                continue  # a removed scenario was created, run, processed and cleared by precondition (D24 (e))
            scen = TRITONSWMM_scenario(event_iloc, self)
            for model_type in enabled_models:
                # The adapter that READS a TRITON model is the one whose log records clearing
                # its raw outputs; the question is the descriptor's, not a list of names (DR-3).
                if _triton_family.writes_triton_outputs(model_type):
                    ml = scen.get_log(model_type)
                    if not bool(ml.raw_TRITON_outputs_cleared and ml.raw_TRITON_outputs_cleared.get()):
                        return False
        return True

    @property
    def _all_raw_SWMM_outputs_cleared(self) -> bool:
        """Computed on read from primitive per-model raw_SWMM_outputs_cleared flags."""
        if self.cfg_analysis.toggle_sensitivity_analysis:
            return self.sensitivity.all_raw_SWMM_outputs_cleared
        enabled_models = list(run_plan(self).adapter_keys)
        for event_iloc in self.df_sims.index:
            if self._event_is_removed(event_iloc):
                continue  # a removed scenario was created, run, processed and cleared by precondition (D24 (e))
            scen = TRITONSWMM_scenario(event_iloc, self)
            for model_type in enabled_models:
                if _swmm_family.writes_swmm_outputs(model_type):
                    ml = scen.get_log(model_type)
                    if not bool(ml.raw_SWMM_outputs_cleared and ml.raw_SWMM_outputs_cleared.get()):
                        return False
        return True

    def _update_log(self):
        """Reload this analysis's log from disk.

        Historically this recomputed and PERSISTED seven `all_*` rollup flags.
        Those rollups are pure derived state (a function of primitive
        per-scenario / per-model flags) and are now computed on read via the
        `_all_*` properties above (e.g. `_all_sims_run`) — so this method no longer authors any rollup
        write. Persisting derived state created an observer-recompute-write path
        that clobbered owner-authored primitives (e.g.
        `datatree_consolidation_complete`) under concurrency; removing the
        persistence removes the clobber vector. Retained as a thin refresh
        wrapper for call-site compatibility; primitives are still persisted by
        their own `.set()` calls at their owner sites.
        """
        self._refresh_log()
        return

    def retrieve_prepare_scenario_launchers(
        self,
        overwrite_scenario_if_already_set_up: bool = False,
        rerun_swmm_hydro_if_outputs_exist: bool = False,
        verbose: bool = False,
    ):
        """
        Create subprocess-based launchers for scenario preparation.

        Each launcher runs scenario preparation in an isolated subprocess to avoid
        PySwmm's MultiSimulationError when preparing multiple scenarios concurrently.

        Parameters
        ----------
        overwrite_scenario_if_already_set_up : bool
            If True, overwrite existing scenarios
        rerun_swmm_hydro_if_outputs_exist : bool
            If True, rerun SWMM hydrology model even if outputs exist
        verbose : bool
            If True, print progress messages

        Returns
        -------
        list
            List of launcher functions that execute scenario preparation in subprocesses
        """
        prepare_scenario_launchers = []
        for event_iloc in self.df_sims.index:
            scen = TRITONSWMM_scenario(event_iloc, self)

            # Create a subprocess-based launcher
            launcher = scen._create_subprocess_prepare_scenario_launcher(
                overwrite_scenario_if_already_set_up=overwrite_scenario_if_already_set_up,
                rerun_swmm_hydro_if_outputs_exist=rerun_swmm_hydro_if_outputs_exist,
                verbose=verbose,
            )
            prepare_scenario_launchers.append(launcher)

        return prepare_scenario_launchers

    def retrieve_scenario_timeseries_processing_launchers(
        self,
        which: Literal["TRITON", "SWMM", "both"] = "both",
        *,
        override_clear_raw: ClearRawValue | None = None,
        verbose: bool = False,
        compression_level: int = 5,
    ):
        """
        Create subprocess-based launchers for scenario timeseries processing.

        Each launcher runs timeseries processing in an isolated subprocess to avoid
        potential conflicts when processing multiple scenarios' outputs concurrently.

        Parameters
        ----------
        which : Literal["TRITON", "SWMM", "both"]
            The outputs to process, one of TRITON, SWMM, or both
        override_clear_raw : ClearRawValue | None
            Overrides ``cfg_analysis.clear_raw`` at runtime. The default ``None``
            reads from the YAML config, and a concrete value overrides for this run.
        verbose : bool
            If True, print progress messages
        compression_level : int
            Compression level from 0 to 9 for output files

        Returns
        -------
        list
            List of launcher functions that execute timeseries processing in subprocesses
        """
        scenario_timeseries_processing_launchers = []
        for event_iloc in self.df_sims.index:
            proc = self._retrieve_sim_run_processing_object(event_iloc=event_iloc)

            # Create a subprocess-based launcher
            launcher = proc._create_subprocess_timeseries_processing_launcher(
                which=which,
                override_clear_raw=override_clear_raw,
                verbose=verbose,
                compression_level=compression_level,
            )
            scenario_timeseries_processing_launchers.append(launcher)

        return scenario_timeseries_processing_launchers

    def _calculate_effective_max_parallel(
        self,
        min_memory_per_function_MiB: int | None = 1024,
        max_concurrent: int | None = None,
        verbose: bool = False,
    ) -> int:
        """
        Calculate the effective maximum parallelism based on CPU, GPU, memory, and SLURM constraints.

        This method delegates to ResourceManager for resource allocation calculations.

        Parameters
        ----------
        min_memory_per_function_MiB : int | None
            Minimum memory required per function (MiB).
            If provided, concurrency is reduced to avoid oversubscription.
        max_concurrent : int | None
            CPU-based upper bound on parallelism (e.g., based on cores/threads per task).
            If None, defaults to physical CPU count - 1 (or SLURM allocation if in SLURM).
        verbose : bool
            Print progress messages.

        Returns
        -------
        int
            The effective maximum number of parallel tasks.
        """
        return self._resource_manager.calculate_effective_max_parallel(
            min_memory_per_function_MiB=min_memory_per_function_MiB,
            max_concurrent=max_concurrent,
            verbose=verbose,
        )

    def run_python_functions_concurrently(
        self,
        function_launchers: list[Callable[[], None]],
        min_memory_per_function_MiB: int | None = 1024,
        max_parallel: int | None = None,
        verbose: bool = True,
    ) -> list[int]:
        """
        Run Python functions concurrently, limiting parallelism by CPU and memory.

        Parameters
        ----------
        function_launchers : List[Callable[[], None]]
            Functions to execute concurrently.
        max_parallel : int | None
            Upper bound on parallelism, defaulting to CPU count.
        min_memory_per_function_MiB : int | None
            Minimum memory required per function, in MiB.
            If provided, concurrency is reduced to avoid oversubscription.
        verbose : bool
            Print progress messages.

        Returns
        -------
        List[int]
            Indices of functions that completed successfully.
        """

        effective_max_parallel = self._calculate_effective_max_parallel(
            min_memory_per_function_MiB=min_memory_per_function_MiB,
            max_concurrent=max_parallel,
            verbose=verbose,
        )

        if verbose:
            print(
                f"Running {len(function_launchers)} functions (max parallel = {effective_max_parallel})",
                flush=True,
            )

        results: list[int] = []
        batch_start = time.time()  # Reference point for all tasks

        def wrapper(idx: int, launcher: Callable[[], None]):
            """Run one launcher and return its index, printing its timing when verbose."""
            task_start = time.time()
            launcher()
            task_end = time.time()

            duration = task_end - task_start
            completed_at = task_end - batch_start

            if verbose:
                print(
                    f"Function {idx}: duration={duration:.2f}s, completed_at={completed_at:.2f}s",
                    flush=True,
                )
            return idx

        # ----------------------------
        # Execute
        # ----------------------------
        with ThreadPoolExecutor(max_workers=effective_max_parallel) as executor:
            futures = {executor.submit(wrapper, idx, launcher): idx for idx, launcher in enumerate(function_launchers)}

            for future in as_completed(futures):
                idx = futures[future]
                try:
                    results.append(future.result())
                except Exception as e:
                    if verbose:
                        print(f"Function {idx} failed with error: {e}", flush=True)

        self._update_log()
        return results

    def run_prepare_scenarios_serially(
        self,
        overwrite_scenario_if_already_set_up: bool = False,
        rerun_swmm_hydro_if_outputs_exist: bool = False,
        verbose: bool = False,
    ):
        """
        Prepare all scenarios sequentially.

        Executes scenario preparation for all scenarios in serial order, updating
        logs after each scenario completes.

        Parameters
        ----------
        overwrite_scenario_if_already_set_up : bool, optional
            If True, overwrite existing scenarios. The default is False.
        rerun_swmm_hydro_if_outputs_exist : bool, optional
            If True, rerun SWMM hydrology model even if outputs exist. The default is False.
        verbose : bool, optional
            If True, print progress messages. The default is False.

        Raises
        ------
        RuntimeError
            If any scenario's ``scenario_creation_complete`` is not True after all
            launchers ran because the prepare subprocess failed. The message names each
            such scenario directory and the collected subprocess return codes.
        """
        prepare_scenario_launchers = self.retrieve_prepare_scenario_launchers(
            overwrite_scenario_if_already_set_up=overwrite_scenario_if_already_set_up,
            rerun_swmm_hydro_if_outputs_exist=rerun_swmm_hydro_if_outputs_exist,
            verbose=verbose,
        )
        return_codes: list[int | None] = []
        for launcher in prepare_scenario_launchers:
            return_codes.append(launcher())
            self._update_log()  # update logs
        self._update_log()
        if self._all_scenarios_created is not True:
            not_created = self._scenarios_not_created
            raise RuntimeError(
                "Preparation failed for the following scenarios "
                f"(prepare subprocess return codes {return_codes}):\n\t" + "\n\t".join(not_created)
            )
        return

    def prepare_launch_inputs(self, model_type: str, *, verbose: bool = False) -> bool:
        """Prepare every scenario's launch stage 0 and record the prepared files, without starting a solver.

        An adapter that defines no ``launch_input_names`` records no launch inputs and is refused before any file
        changes. The analysis directory is then stamped. The stamp refuses a tree that must be migrated first, also
        before any file changes. Builds the case as a run does, with the system inputs first and then every
        scenario's inputs.
        Runs launch stage 0 of every non-removed scenario through ``hhemt.run_simulation.run_launch_stages`` with
        ``stop_after_stage=0``, so the stage assembly, the image, and the wrapping are the ones a solve uses.
        Writes ``launch_inputs_prepared.json`` at the analysis level. The record holds ``model_type`` and a
        ``scenarios`` mapping keyed by scenario id. Each entry holds ``scenario``, a ``verdict`` that is
        ``COMPLETE``, ``INCOMPLETE``, or ``FAILED``, and ``files``, a mapping from a path relative to the scenario
        sim folder to the sha256 that the preparation recorded for that file. A scenario with no record has an empty
        ``files`` mapping.

        The stage-0 verdict is the adapter's ``judge_completion(run, 0)`` after the call. A scenario whose
        stage 0 is not COMPLETE makes the method raise ``ProcessingError`` naming the scenario ids, after the
        record is written. The method never sets ``simulation_completed``, emits no runner flag, and performs no
        incomplete-run accounting. An already COMPLETE stage 0 is not re-run.

        Returns
        -------
        bool
            ``True`` when every scenario's stage 0 is COMPLETE.
        """
        import json

        from hhemt.adapters.launch_inputs import read_record
        from hhemt.exceptions import ProcessingError
        from hhemt.run_simulation import run_launch_stages

        adapter = registry.get(model_type)
        refuse = getattr(adapter, "refuse_prepare_launch_inputs", None)
        if refuse is not None:
            refuse()
        if adapter_base.launch_input_names_of(adapter) is None:
            raise ConfigurationError(
                field="analysis.prepare_launch_inputs",
                message=(
                    f"adapter {model_type!r} has no preparation stage that records launch inputs, so it refuses "
                    "the prepare-launch-inputs operation"
                ),
            )

        from hhemt.version_migration.constants import LAYOUT_VERSION
        from hhemt.version_migration.state import stamp_new_target

        stamp_new_target(self.analysis_paths.analysis_dir, LAYOUT_VERSION)

        self._system.process_system_level_inputs(overwrite_outputs_if_already_created=False, verbose=verbose)
        self.run_prepare_scenarios_serially(verbose=verbose)

        def prepared_files(run, scenario) -> dict[str, str]:
            folder = adapter.output_dir(run)
            if folder is None:
                return {}
            base = Path(scenario.scen_paths.sim_folder)
            return {
                (Path(folder) / name).relative_to(base).as_posix(): digest
                for name, digest in (read_record(folder) or {}).items()
            }

        scenarios: dict[str, dict] = {}
        for event_iloc in self.df_sims.index:
            if self._event_is_removed(event_iloc):
                continue
            scenario = TRITONSWMM_scenario(event_iloc, self)
            run = scenario.run
            run_launch_stages(
                run,
                model_type,
                wait=lambda proc, _logfile, _stage_index: (proc.wait(), False),
                stop_after_stage=0,
                verbose=verbose,
            )
            verdict = adapter.judge_completion(run, 0)
            scenarios[scenario.event_id] = {
                "scenario": scenario.event_id,
                "verdict": verdict.name,
                "files": prepared_files(run, scenario),
            }

        record_path = Path(self.analysis_paths.analysis_dir) / "launch_inputs_prepared.json"
        record_path.parent.mkdir(parents=True, exist_ok=True)
        record_path.write_text(
            json.dumps({"model_type": model_type, "scenarios": scenarios}, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        incomplete = sorted(
            scenario_id
            for scenario_id, record in scenarios.items()
            if record["verdict"] != adapter_base.CompletionVerdict.COMPLETE.name
        )
        if incomplete:
            raise ProcessingError(
                "prepare launch inputs",
                record_path,
                f"launch stage 0 (prepare) was not COMPLETE for scenario(s): {', '.join(incomplete)}",
            )
        return True

    def print_logfile_for_scenario(self, event_iloc):
        """Print one scenario's PREPARATION log to stdout, for interactive triage.

        Parameters
        ----------
        event_iloc : int
            Positional index of the event in ``df_sims``, and never an ``event_id``.

        Notes
        -----
        The method prints the scenario-level log. The log tracks scenario PREPARATION
        only, covering `.inp` creation, TRITON config copy, and boundary conditions.
        Per-model-type simulation and processing state lives in a separate
        model log. Reach that state with ``scenario.get_log(model_type)`` instead.
        Looking here for ``simulation_completed`` or a processing field will
        not find the field.
        """
        scen = TRITONSWMM_scenario(event_iloc, self)
        scen.log.print()

    def _get_enabled_model_types(self) -> list[str]:
        """
        Return the enabled model types: the analysis's adapter list, the one derivation.

        Returns
        -------
        list[str]
            The adapter keys this analysis lists, in the order the list states.
        """
        if getattr(self.cfg_analysis, "is_experiment_member", False):
            return list(run_plan(self).adapter_keys)
        return ordered_adapter_keys(self.cfg_analysis)

    def _retrieve_snakemake_allocations(
        self,
    ) -> tuple[dict[str, dict[str, int]], str | None]:
        """Retrieve parsed per-model Snakemake allocations.

        Routing is strict and context-aware:
        - regular analysis: parse `run_<model>` rules from this analysis Snakefile
        - sensitivity member: parse `simulation_{key}_member_{member}_evt_{event}` rules from the
          parent/primary sensitivity Snakefile and select this member id

        Raises
        ------
        FileNotFoundError
            If the workflow Snakefile does not exist.
        SnakefileParsingError
            If allocations cannot be parsed from the Snakefile.
        """
        enabled_models = self._get_enabled_model_types()

        if self.cfg_analysis.toggle_sensitivity_analysis:
            snakefile_path = self.analysis_paths.analysis_dir / "Snakefile"
            expected_member_ids = sorted(self.sensitivity.members.keys())
            member_allocations = parse_sensitivity_analysis_workflow_model_allocations(
                snakefile_path=snakefile_path,
                expected_analysis_ids=expected_member_ids,
                strict=False,
            )
            allocations = {
                model_type: alloc.copy() for model_type in enabled_models for alloc in member_allocations.values()
            }
            return allocations, None

        snakefile_path = self.analysis_paths.analysis_dir / "Snakefile"
        try:
            allocations = parse_regular_workflow_model_allocations(
                snakefile_path=snakefile_path,
                enabled_model_types=enabled_models,
            )
        except SnakefileParsingError as exc:
            # Regular analysis whose run_* rule was replaced by a wait rule (the sim was
            # already in flight when the workflow was regenerated) or is otherwise absent:
            # tolerate rather than crash the consolidate/report cascade. Empty allocations →
            # NaN allocation rows annotated below, matching the sensitivity branch.
            return {}, str(exc)

        return allocations, None

    def _run_sim(
        self,
        event_iloc: int,
        pickup_where_leftoff,
        process_outputs_after_sim_completion: bool,
        which: Literal["TRITON", "SWMM", "both"],
        compression_level: int,
        *,
        override_clear_raw: ClearRawValue | None = None,
        verbose=False,
        model_type: str = "tritonswmm",
    ):
        """
        Run a single simulation for the specified scenario.

        Executes the TRITON-SWMM simulation for a specific weather event scenario,
        optionally processing outputs after completion.

        Parameters
        ----------
        event_iloc : int
            Integer index of the scenario in df_sims
        pickup_where_leftoff : bool
            If True, resume simulation from last checkpoint
        process_outputs_after_sim_completion : bool
            If True, process timeseries outputs after simulation completes
        which : Literal["TRITON", "SWMM", "both"]
            The outputs to process (only used if process_outputs_after_sim_completion=True)
        compression_level : int
            Compression level for output files, 0-9
        override_clear_raw : ClearRawValue | None
            Runtime override for ``cfg_analysis.clear_raw`` (None reads from YAML).
        verbose : bool, optional
            If True, print progress messages (default: False)
        model_type : Literal["triton", "tritonswmm", "swmm"], optional
            Model type to run (default: "tritonswmm")

        Raises
        ------
        ValueError
            If scenario creation is incomplete or TRITONSWMM is not compiled
        """
        scen = TRITONSWMM_scenario(event_iloc, self)

        if not scen.log.scenario_creation_complete.get():
            print("Log file:", flush=True)
            print(scen.log.print())
            raise ValueError("scenario_creation_complete must be 'success'")
        valid_types = registry.keys()
        if model_type not in valid_types:
            raise ValueError(f"model_type must be one of {valid_types}, got {model_type}")

        self._verify_model_compiled_or_skip_in_container(model_type, scen)
        run = self._retrieve_sim_runs(event_iloc)
        if verbose:
            print("run instance instantiated", flush=True)

        self.analysis_paths.simlog_directory.mkdir(parents=True, exist_ok=True)
        # Use the subprocess launcher pattern, as retrieve_scenario_timeseries_processing_launchers does
        launcher, finalize_sim = run._create_subprocess_sim_run_launcher(
            pickup_where_leftoff=pickup_where_leftoff,
            verbose=verbose,
            model_type=model_type,
        )
        # Launch the simulation (non-blocking)
        proc, start_time, sim_logfile, lf = launcher()
        # Wait for simulation to complete and update simlog
        finalize_sim(proc, start_time, sim_logfile, lf)

        if process_outputs_after_sim_completion and run._scenario.model_run_completed(model_type):
            # Which outputs a completed run produced is the adapter's declared capability, not a
            # key comparison: a coupled adapter produces both sets, a drainage-only adapter the
            # SWMM set, a surface-only adapter the TRITON set (DR-4).
            declared = registry.descriptor(model_type)
            if declared.is_coupled:
                outputs_to_process = which
            elif declared.accepts_input(adapter_base.ScenarioInput.SWMM_NETWORK):
                outputs_to_process = "SWMM"
            else:
                outputs_to_process = "TRITON"
            self.process_sim_timeseries(
                event_iloc,
                outputs_to_process,
                override_clear_raw=override_clear_raw,
                verbose=verbose,
                compression_level=compression_level,
            )
        return

    def _verify_model_compiled_or_skip_in_container(self, model_type, scen) -> None:
        """Native mode: raise ValueError if `model_type`'s backend is not compiled.
        Container mode: no-op.

        Mirrors setup_workflow.py's container compile-skip and scenario.py's
        `_verify_native_build_or_skip_in_container`. In container mode the sim runs
        `apptainer exec {sif} {exe_in_sif}` (run_simulation.py), so no native build
        is required and demanding one here would wrongly fail a valid container run.

        The per-model half is the adapter's: whether ITS build is present is what its
        provision act answers, so this module names no key. The scenario log is printed
        before the act's refusal is re-raised, which is what the inline branches did.

        Note: `_run_sim` is the LOCAL in-process launcher, called only by
        run_sims_in_sequence (which a sensitivity primary's run_all_sims calls per
        member), NOT the `batch_job` Snakefile path — that path dispatches
        run_simulation_runner.py. This gate is a correctness gate for that in-process
        path in container mode.
        """
        if self.cfg_analysis.execution_environment == "container":
            return
        try:
            registry.get(model_type).provision(self._system)
        except ValueError:
            print("Log file:", flush=True)
            print(scen.log.print())
            raise

    def process_sim_timeseries(
        self,
        event_iloc,
        which: Literal["TRITON", "SWMM", "both"] = "both",
        *,
        override_clear_raw: ClearRawValue | None = None,
        verbose: bool = False,
        compression_level: int = 5,
    ):
        """
        Process and write timeseries outputs for a single simulation.

        Converts raw TRITON and/or SWMM outputs into processed timeseries files,
        optionally clearing raw outputs after processing.

        Parameters
        ----------
        event_iloc : int
            Integer index of the scenario in df_sims
        which : Literal["TRITON", "SWMM", "both"], optional
            The outputs to process. The default is "both".
        override_clear_raw : ClearRawValue | None, optional
            Overrides ``cfg_analysis.clear_raw`` at runtime. The default ``None``
            reads the YAML, and a concrete value overrides for this invocation.
        verbose : bool, optional
            If True, print progress messages. The default is False.
        compression_level : int, optional
            Compression level from 0 to 9 for output files. The default is 5.
        """
        proc = self._retrieve_sim_run_processing_object(event_iloc=event_iloc)
        proc.write_timeseries_outputs(
            which=which,
            override_clear_raw=override_clear_raw,
            verbose=verbose,
            compression_level=compression_level,
        )
        proc.write_summary_outputs(
            which=which,
            verbose=verbose,
            compression_level=compression_level,
        )

    def _process_all_sim_timeseries_serially(
        self,
        which: Literal["TRITON", "SWMM", "both"] = "both",
        *,
        override_clear_raw: ClearRawValue | None = None,
        verbose: bool = False,
        compression_level: int = 5,
    ):
        for event_iloc in self.df_sims.index:
            self.process_sim_timeseries(
                event_iloc=event_iloc,
                which=which,
                override_clear_raw=override_clear_raw,
                verbose=verbose,
                compression_level=compression_level,
            )
        self._update_log()
        return

    def _consolidate_analysis_outputs(
        self,
        *,
        verbose: bool = False,
        compression_level: int = 5,
    ):
        self.process.consolidate_to_datatree(
            verbose=verbose,
            compression_level=compression_level,
            df_status=self._df_status_for_consolidation(),
        )
        return

    def _df_status_for_consolidation(self):
        """The live ``df_status`` table the consolidation captures into a removed scenario's record, else None.

        The status rows a record holds come from the live table, not a minimal reconstruction (D24 (f)). A
        regular analysis joins the parsed Snakefile's allocations, which a tree that never wrote one (or whose
        Snakefile no longer parses) cannot give; that one failure, ``FileNotFoundError``, falls back to None with a
        warning and the record then carries the minimal rows. Any other error propagates.
        """
        try:
            return self.df_status
        except FileNotFoundError as exc:
            import logging

            logging.getLogger(__name__).warning(
                "df_status unavailable for the removal record (%s); removed scenarios keep minimal status rows", exc
            )
            return None

    def _event_is_removed(self, event_iloc) -> bool:
        """True iff the event's analysis-level record is ``pending`` or ``done`` (directory removed). Path-only."""
        from hhemt.scenario import compute_event_id_slug
        from hhemt.scenario_records import event_is_removed

        return event_is_removed(
            self.analysis_paths.analysis_dir,
            compute_event_id_slug(self._retrieve_weather_indexer_using_integer_index(event_iloc)),
        )

    def _retrieve_sim_runs(self, event_iloc):
        scen = TRITONSWMM_scenario(event_iloc, self)
        run = scen.run
        self._sim_run_objects[event_iloc] = run
        return run

    def _retrieve_sim_run_processing_object(self, event_iloc):
        run = self._retrieve_sim_runs(event_iloc)
        proc = TRITONSWMM_sim_post_processing(run)
        self._sim_run_processing_objects[event_iloc] = proc
        return proc

    def _create_launchable_sims(
        self,
        pickup_where_leftoff: bool = False,
        verbose: bool = False,
    ):
        """
        Create launcher functions for all simulations.

        Uses the consolidated _create_subprocess_sim_run_launcher pattern
        which handles the complete simulation lifecycle including simlog updates.

        The execution method (local, batch_job, or 1_job_many_srun_tasks) is
        determined by self.cfg_analysis.multi_sim_run_method.

        Parameters
        ----------
        pickup_where_leftoff : bool
            If True, resume simulations from last checkpoint
        verbose : bool
            If True, print progress messages

        Returns
        -------
        list
            List of launcher functions
        """
        launch_and_finalize_functions_tuples = []
        enabled_model_types = self._get_enabled_model_types()
        scenario_locks = {event_iloc: threading.Lock() for event_iloc in self.df_sims.index}

        for event_iloc in self.df_sims.index:
            run = self._retrieve_sim_runs(event_iloc)
            lock = scenario_locks[event_iloc]
            for model_type in enabled_model_types:
                launch_and_finalize_functions_tuple = run._create_subprocess_sim_run_launcher(
                    pickup_where_leftoff=pickup_where_leftoff,
                    verbose=verbose,
                    model_type=model_type,
                )
                if launch_and_finalize_functions_tuple is None:
                    continue
                launcher, finalize_sim = launch_and_finalize_functions_tuple

                def locked_launcher(
                    _launcher=launcher,
                    _lock=lock,
                ):
                    """Take this scenario's lock, then launch.

                    The lock is released here only if the launch raises; otherwise
                    ``locked_finalize`` releases it once the run is finalized, so two
                    models of one scenario never run at the same time.
                    """
                    _lock.acquire()
                    try:
                        return _launcher()
                    except Exception:
                        _lock.release()
                        raise

                def locked_finalize(
                    proc,
                    start_time,
                    sim_logfile,
                    lf,
                    _finalize=finalize_sim,
                    _lock=lock,
                ):
                    """Finalize the run, then always release the lock ``locked_launcher`` took."""
                    try:
                        _finalize(proc, start_time, sim_logfile, lf)
                    finally:
                        _lock.release()

                launch_and_finalize_functions_tuples.append((locked_launcher, locked_finalize))

        return launch_and_finalize_functions_tuples

    def run_simulations_concurrently(
        self,
        launch_functions: list[tuple],
        max_concurrent: int | None = None,
        verbose: bool = True,
    ):
        """
        Run simulations concurrently using the configured execution strategy.

        Automatically selects the appropriate executor based on cfg_analysis.multi_sim_run_method:
        - "1_job_many_srun_tasks" uses SlurmExecutor for HPC execution
        - "local" uses LocalConcurrentExecutor for parallel local execution
        - Other values use SerialExecutor for sequential execution

        Parameters
        ----------
        launch_functions : list[tuple]
            List of tuples of launcher and finalize_sim from ``_create_subprocess_sim_run_launcher()``
        max_concurrent : Optional[int]
            Maximum number of concurrent simulations
        verbose : bool
            If True, print progress messages

        Returns
        -------
        list
            List of simulation statuses
        """
        return self._execution_strategy.execute_simulations(launch_functions, max_concurrent, verbose)

    def run_sims_in_sequence(
        self,
        pickup_where_leftoff,
        process_outputs_after_sim_completion: bool = False,
        which: Literal["TRITON", "SWMM", "both"] = "both",
        compression_level: int = 5,
        *,
        override_clear_raw: ClearRawValue | None = None,
        verbose=False,
    ):
        """
        Run every enabled model of every scenario, one at a time, in this process.

        Parameters
        ----------
        pickup_where_leftoff : bool
            If True, resume each simulation from the latest checkpoint.
        process_outputs_after_sim_completion : bool, optional
            If True, process each completed simulation's outputs with
            ``process_sim_timeseries``. The default is False.
        which : Literal["TRITON", "SWMM", "both"], optional
            The outputs to process, used only when processing. The default is "both".
        compression_level : int, optional
            Compression level from 0 to 9 for processed output files. The default is 5.
        override_clear_raw : ClearRawValue | None, optional
            Overrides ``cfg_analysis.clear_raw`` at runtime. ``None`` reads the config.
        verbose : bool, optional
            If True, print progress messages. The default is False.
        """
        if verbose:
            print("Running all sims in series...", flush=True)
        enabled_model_types = self._get_enabled_model_types()
        for event_iloc in self.df_sims.index:
            for model_type in enabled_model_types:
                if verbose:
                    print(
                        f"Running sim {event_iloc} ({model_type}) and pickup_where_leftoff = {pickup_where_leftoff}",
                        flush=True,
                    )
                self._run_sim(
                    event_iloc=event_iloc,
                    pickup_where_leftoff=pickup_where_leftoff,
                    verbose=verbose,
                    process_outputs_after_sim_completion=process_outputs_after_sim_completion,
                    which=which,
                    override_clear_raw=override_clear_raw,
                    compression_level=compression_level,
                    model_type=model_type,  # type: ignore
                )
        self._update_log()

    # ---- SIF identity accessor for a partition. __init__'s image check is the one exception:
    # it calls derive_identity directly with the ensemble partition. ----
    def _sif_identity_for(self, partition: str):
        """The recomputed SifIdentity for ``partition``. A wheel driver (no 40-hex sha) raises
        ConfigurationError here — container mode requires a git-checkout driver, because the
        identity is derived from the running toolkit's commit sha."""
        from hhemt.sif.identity import derive_identity
        from hhemt.validation import running_identity

        return derive_identity(self.cfg_hpc_system, self._system.cfg_system, partition, running_identity().sha)

    def _build_sifs_prestep(
        self, *, no_wait: bool, force: bool, sif_build_config_path: "Path | None"
    ) -> "WorkflowResult":
        """Plan, reconcile and write the SIF build DAG, then host it in THIS mode's detached
        driver — the tmux script under batch_job, a setsid chain otherwise — and return a
        RECEIPT. Never blocks a login shell. Under batch_job it returns None and the caller
        continues into submit_workflow, whose tmux script carries the chain. A receipt means
        'chain launched', never 'images built': the chain's log is the verdict."""
        from hhemt.config.loaders import yaml_to_model
        from hhemt.config.sif_build import sif_build_config
        from hhemt.exceptions import ConfigurationError
        from hhemt.orchestration import WorkflowResult
        from hhemt.sif.driver import detach, driver_command
        from hhemt.sif.plan import ExperimentInputs, plan_sif_set
        from hhemt.sif.snakefile_generator import reconcile_sif_root, write_sif_snakefile
        from hhemt.validation import running_identity

        if sif_build_config_path is None:
            raise ConfigurationError(
                field="override_sif_build_config",
                message=(
                    "run(build_sifs=True) requires override_sif_build_config=<sif_build_config yaml> "
                    "(build venue + resources)."
                ),
            )
        cfg = yaml_to_model(Path(sif_build_config_path), sif_build_config)
        exp = ExperimentInputs(
            self.cfg_analysis.analysis_id, self._system.cfg_system, self.cfg_analysis, self.cfg_hpc_system, None
        )
        plan = plan_sif_set(
            [exp],
            sif_root=cfg.sif_root,
            running_sha=running_identity().sha,
            recipes_dir=cfg.recipes_dir,
            toolkit_root=cfg.toolkit_root,
            force=force,
        )
        reconcile_sif_root(
            cfg.sif_root,
            walltime_min=cfg.walltime_min,
            force_keys=set(plan.entries) if force else set(),
            planned_keys=set(plan.entries),
        )
        snakefile = write_sif_snakefile(plan, sif_root=cfg.sif_root, build_host=self.cfg_hpc_system, sif_build_cfg=cfg)
        keys = set(plan.entries) - plan.already_built
        recheck = [
            f"{sys.executable} -m hhemt.sif.preflight --system-config {self._system.system_config_yaml} "
            f"--analysis-config {self.analysis_config_yaml} --hpc-system-config {self.hpc_system_config_yaml}"
        ]
        if self.cfg_analysis.multi_sim_run_method == "batch_job":
            self._workflow_builder.sif_prestep = (snakefile, keys, recheck, no_wait)
            return None  # the caller continues into submit_workflow; the tmux script carries the chain
        chain = [driver_command(snakefile, cfg.sif_root, keys)] + recheck
        if not no_wait:
            chain.append(
                f"hhemt run --system-config {self._system.system_config_yaml} "
                f"--analysis-config {self.analysis_config_yaml} "
                f"--hpc-system-config {self.hpc_system_config_yaml}"
            )
        pid = detach(chain, log=Path(cfg.sif_root) / "_build" / "chain.log")
        return WorkflowResult(
            success=True,
            mode="detached-build-chain",
            snakefile_path=snakefile,
            job_id=str(pid),
            message=f"SIF build chain detached (pid {pid}); log: {Path(cfg.sif_root) / '_build' / 'chain.log'}. "
            "This is a launch RECEIPT, not an execution verdict (Gotcha 69): read the log.",
        )

    def _inflow_check_models(self) -> list:
        """Every distinct SWMM model a SWMM run of this invocation will read, as ``(label, text)`` pairs, and no other.

        A system's hydraulics role (derived from ``SWMM_model``) is read when its coupled model is on, and its
        full role when its standalone SWMM model is on. A sensitivity analysis reads the systems of
        ``self.sensitivity.unique_system_targets`` rather than the primary's alone, because a ``system.*``
        overlay column can switch either model on, or name another model, for one row; the primary's models
        are included exactly when some target resolves to the primary system.
        """
        from .scenario import swmm_role_inp

        models: list = []
        # The base enumerated this check's systems with `_systems_run_by`, and it stays that way: the
        # enumeration is what makes a sensitivity member's own overlaid template reach the check, and
        # the role text is rendered against the analysis config the run was launched with.
        for system in _systems_run_by(self):
            cfg = system.cfg_system
            for key in ordered_adapter_keys(self.cfg_analysis):
                declared = registry.descriptor(key)
                if model_enabled(system, key) and declared.accepts_input(adapter_base.ScenarioInput.SWMM_NETWORK):
                    for role in declared.translated_swmm_sections:
                        models.append((Path(cfg.SWMM_model), swmm_role_inp(cfg, role, self.cfg_analysis)))
        distinct: list = []
        for label, text in models:
            if not any(label == lab and text == tx for lab, tx in distinct):
                distinct.append((label, text))
        return distinct

    def _refuse_undefined_inflow_nodes(self) -> None:
        """Refuse, before any job is submitted, a SWMM template whose inflow lines name an undefined node.

        SWMM stops on such a line inside the job, after it has waited in the queue; refusing at
        submission costs nothing. Scenario preparation can itself run as a cluster job, which is
        why the check runs here rather than there.
        """
        from .scenario import undefined_inflow_nodes

        for label, text in self._inflow_check_models():
            undefined = undefined_inflow_nodes(text)
            if undefined:
                raise ConfigurationError(
                    field="SWMM_model",
                    message=(
                        f"SWMM model {label} has inflow lines naming node(s) that no "
                        f"[JUNCTIONS], [OUTFALLS], [STORAGE] or [DIVIDERS] line defines: {undefined}. "
                        "SWMM would stop on this line with ERROR 209 (undefined object); SWMM's "
                        "report labels this section [INFLOW]."
                    ),
                    config_path=label,
                )

    def _refuse_invalid_coupling_declaration(self) -> None:
        """Refuse, before any job is submitted, a coupled system whose coupling declaration is invalid.

        Two refusals, checked per coupled system in this order: the one-node-per-DEM-cell option under a
        declared mode, where the option would silently remove declared nodes; and a
        coupling-node file whose names are undefined, repeated, uncoordinated, absent or not
        junctions. The solver repeats the file checks at startup, but only after the job has
        queued. Runs before the empty-candidate and grid checks, so an empty file is refused
        here and named as an empty file.
        """
        from .scenario import coupling_node_file_problems

        for cfg in _coupled_system_configs(self):
            mode = cfg.swmm_coupling_mode
            if mode != "legacy" and self.cfg_analysis.one_coupled_inflow_node_per_dem_cell:
                raise ConfigurationError(
                    field="swmm_coupling_mode",
                    message=(
                        f"system_config.swmm_coupling_mode is '{mode}' and "
                        "analysis_config.one_coupled_inflow_node_per_dem_cell is on. The one-per-cell "
                        "option applies only to swmm_coupling_mode: legacy; under a declared mode the "
                        "declaration is the coupled set. Turn the option off, or set swmm_coupling_mode: "
                        "legacy."
                    ),
                    config_path=getattr(self, "analysis_config_yaml", None),
                )
            causes = coupling_node_file_problems(cfg, self.cfg_analysis)
            if causes:
                path = cfg.swmm_coupling_nodes_file
                raise ConfigurationError(
                    field="swmm_coupling_nodes_file",
                    message=" ".join(
                        f"Coupling-node file {path} (system_config.swmm_coupling_nodes_file): {cause.rstrip('.')}."
                        for cause in causes
                    ),
                    config_path=Path(path),
                )

    def _refuse_coupling_the_triton_build_would_not_read(self) -> None:
        """Refuse, before any job is submitted, a coupled run whose TRITON build would couple other nodes.

        A TRITON build that does not read ``swmm_coupling_nodes`` ignores the toolkit's list and
        couples the nodes its own ``[INFLOWS]`` read names (``scenario.keyless_inflows_read``).
        Judged per coupled system on its template: the candidate junctions the list would carry,
        against that read, as multisets (``scenario.require_triton_couples_the_listed_nodes``).
        In container mode the commit judged is ``TRITONSWMM_branch_key``, which the image
        preflight holds the image's recorded commit to. A template naming a placeholder node
        (a ``$`` in the name) is left to scenario preparation, which judges the filled file.
        """
        from .scenario import (
            coupling_candidate_junction_coordinates,
            keyless_inflows_read,
            require_triton_couples_the_listed_nodes,
            swmm_role_inp,
        )

        environment = self.cfg_analysis.execution_environment
        for cfg in _coupled_system_configs(self):
            template = swmm_role_inp(cfg, "hydraulics", self.cfg_analysis)
            listed = [name for name, _x, _y in coupling_candidate_junction_coordinates(cfg, self.cfg_analysis)]
            if any("$" in n for n in listed) or any("$" in n for n in keyless_inflows_read(template)):
                continue
            require_triton_couples_the_listed_nodes(
                listed,
                template,
                one_per_cell=bool(self.cfg_analysis.one_coupled_inflow_node_per_dem_cell),
                execution_environment=environment,
                software_directory=cfg.TRITONSWMM_software_directory,
                branch_key=cfg.TRITONSWMM_branch_key,
                recorded_sha=cfg.TRITONSWMM_branch_key if environment == "container" else None,
            )

    def _refuse_unlicensed_adapters(self) -> None:
        """Refuse, before any side effect, an enabled adapter whose license declaration the run cannot honor."""
        from .validation import ValidationResult, _validate_adapter_licenses

        license_result = ValidationResult(context="solver licenses")
        _validate_adapter_licenses(self._system.cfg_system, self.cfg_analysis, license_result, self.cfg_hpc_system)
        license_result.raise_if_invalid()

    def _refuse_manhole_table_mismatch(self) -> None:
        """Refuse, before any job is submitted, a manhole table that does not fit the coupling nodes.

        Judged for every ``(analysis config, coupled system)`` pair the run executes
        (``_analysis_system_pairs_run_by``) that sets ``manhole_table``, each judged on its own: members that share a
        system differ in what the candidate set and the relaxation read. Each is judged against the candidate junctions
        the system's coupling declaration names, by ``scenario.require_valid_manhole_table``, the rule
        scenario preparation applies to the nodes it writes. A template naming a placeholder node (a ``$``
        in the name) is left to preparation, which judges the filled file, because a placeholder is a
        candidate whose filled name is unknown. Under the coupling mode that takes every inflow node of the model,
        with ``one_coupled_inflow_node_per_dem_cell``, the candidates are a superset of the written set, so only
        the rules the superset decides are applied here: the table's own form and the rows that name no
        candidate. The missing-row rule is left to preparation.
        """
        from .scenario import (
            ManholeTableContext,
            coupling_candidate_junction_coordinates,
            keyless_inflows_read,
            require_valid_manhole_table,
            swmm_role_inp,
        )
        from .swmm_utils import crown_rim_outfalls

        for cfg_analysis, system in _analysis_system_pairs_run_by(self):
            cfg = system.cfg_system
            table = cfg_analysis.manhole_table
            if table is None or not any(
                model_enabled(system, key) and registry.descriptor(key).is_coupled for key in registry.keys()
            ):
                continue
            template = swmm_role_inp(cfg, "hydraulics", cfg_analysis)
            listed = [name for name, _x, _y in coupling_candidate_junction_coordinates(cfg, cfg_analysis)]
            if any("$" in n for n in listed) or any("$" in n for n in keyless_inflows_read(template)):
                continue
            superset = cfg.swmm_coupling_mode == "legacy" and bool(cfg_analysis.one_coupled_inflow_node_per_dem_cell)
            require_valid_manhole_table(
                table,
                listed,
                cfg_analysis.manhole_table_fill_with_constants or superset,
                ManholeTableContext(
                    table=Path(table),
                    model=str(cfg.SWMM_model),
                    diameter_constant=cfg_analysis.manhole_diameter,
                    loss_constant=cfg_analysis.manhole_loss_coefficient,
                    crown_rim_nodes=crown_rim_outfalls(cfg_analysis),
                ),
            )

    def _refuse_coupled_system_with_no_coupling_candidate(self) -> None:
        """Refuse, before any job is submitted, a coupled system that declares no coupling node.

        Such a run would exchange no water between SWMM and the surface and still finish with
        a success marker. Runs after the declaration check, which already refuses an empty
        coupling-node file, so only the ``all_junctions`` and ``legacy`` causes reach here.
        """
        from .scenario import coupling_candidates

        causes = {
            "all_junctions": "it has no junction with a [COORDINATES] row",
            "legacy": (
                "no [INFLOWS] line with constituent FLOW names a node, and system_config.swmm_coupling_mode is 'legacy'"
            ),
        }
        for cfg in _coupled_system_configs(self):
            mode = cfg.swmm_coupling_mode
            if mode not in causes or coupling_candidates(cfg, cfg_analysis=self.cfg_analysis):
                continue
            template = Path(cfg.SWMM_model)
            raise ConfigurationError(
                field="swmm_coupling_mode",
                message=(
                    f"SWMM model {template} declares no coupling node: {causes[mode]}. For a "
                    "surface-only run, drop tritonswmm from adapter_keys and run the TRITON-only "
                    "model (list triton)."
                ),
                config_path=template,
            )

    def bind_surface_record(self, system_record: Path, overwrite_system_inputs: bool) -> Path | None:
        """Bind a copy of the system's surface provenance record to this analysis.

        Called where the analysis takes up the prepared surface, beside the TRITON-family input writes. The copy
        ``{analysis_dir}/surface_record.json`` carries the sha256 of the record in the sidecar
        ``surface_record.json.sha256``. An existing copy with a sidecar is rewritten only when the analysis
        re-binds, as ``overwrite_system_inputs`` requests. A system that prepares a new surface afterwards leaves
        this analysis citing the surface the analysis took up, and an analysis set up after that cites the new
        surface. Returns the copy's path, or ``None`` when the system holds no record to bind. Then the method
        writes no file and keeps any copy the analysis already holds.
        """
        import hashlib

        from hhemt.bundle._path_policy import SURFACE_RECORD_FILENAME, SURFACE_RECORD_SHA256_FILENAME

        system_record = Path(system_record)
        if not system_record.exists():
            return None
        analysis_dir = Path(self.analysis_paths.analysis_dir)
        copy = analysis_dir / SURFACE_RECORD_FILENAME
        sidecar = analysis_dir / SURFACE_RECORD_SHA256_FILENAME
        if copy.exists() and sidecar.exists() and not overwrite_system_inputs:
            return copy
        payload = system_record.read_bytes()
        analysis_dir.mkdir(parents=True, exist_ok=True)
        # Each file is written whole under a temporary name and moved over its target, so a reader never sees a
        # half-written copy; the checksum file goes last, so a copy without one is re-bound on the next call.
        for target, content in (
            (copy, payload),
            (sidecar, hashlib.sha256(payload).hexdigest().encode() + b"\n"),
        ):
            temporary = target.with_name(f".{target.name}.tmp")
            temporary.write_bytes(content)
            temporary.replace(target)
        return copy

    def _refuse_coupling_nodes_outside_triton_grid(self, overwrite_system_inputs: bool) -> None:
        """Refuse, before any job is submitted, a coupling candidate the TRITON grid does not contain.

        TRITON-SWMM stops at startup on such a node, after the job has queued. The grid is the
        one setup will use, by setup's own rule: the processed DEM's header when that file
        exists, passes its integrity check and ``overwrite_system_inputs`` is False; otherwise
        the header of the DEM setup will write, built in memory. Only candidate junctions with
        a ``[COORDINATES]`` row are judged, because no other candidate is ever written to the
        coupling list. Under ``legacy`` with the one-per-cell option on, a junction the ranking
        would drop is refused too: the exact written set needs the per-cell grouping that runs
        at preparation, and the node does lie outside the grid.
        """
        from .adapters._triton_family import read_triton_grid_header, triton_grid_header
        from .exceptions import ProcessingError
        from .scenario import coupling_candidate_junction_coordinates, nodes_outside_triton_grid
        from .surface.runner import prepare_in_memory
        from .system import _assert_dem_integrity

        for system in _systems_run_by(self):
            cfg = system.cfg_system
            if not any(model_enabled(system, key) and registry.descriptor(key).is_coupled for key in registry.keys()):
                continue
            nodes = coupling_candidate_junction_coordinates(cfg, self.cfg_analysis)
            if not nodes:
                continue
            header = None
            dem_processed = Path(system.sys_paths.dem_processed)
            if dem_processed.exists() and not overwrite_system_inputs:
                try:
                    _assert_dem_integrity(dem_processed)
                    header = read_triton_grid_header(dem_processed)
                except ProcessingError:
                    header = None
            if header is None:
                header = triton_grid_header(prepare_in_memory(cfg))
            outside = nodes_outside_triton_grid(nodes, header)
            if not outside:
                continue
            xll, yll, cell = header["xllcorner"], header["yllcorner"], header["cellsize"]
            template = Path(cfg.SWMM_model)
            listed = "; ".join(f"{name} ({x}, {y})" for name, x, y in outside)
            field = "swmm_coupling_nodes_file" if cfg.swmm_coupling_mode == "list" else "swmm_coupling_mode"
            raise ConfigurationError(
                field=field,
                message=(
                    f"SWMM model {template}: {len(outside)} coupling node(s) lie outside the TRITON grid "
                    f"(x {xll} to {xll + header['ncols'] * cell}, y {yll} to {yll + header['nrows'] * cell}): "
                    f"{listed}. TRITON-SWMM would stop on each at startup "
                    f'("Node_swmm {outside[0][0]} is out of bounds"). List only the nodes inside the domain in a '
                    "coupling-node file (system_config.swmm_coupling_mode: list, with swmm_coupling_nodes_file)."
                ),
                config_path=template,
            )

    def _refuse_coupling_nodes_in_covered_cells(self, overwrite_system_inputs: bool) -> None:
        """Refuse, before any job is submitted, a listed coupling node whose target cell a footprint covers.

        Applies where the analysis configures a footprint treatment and a coupled adapter runs on a system whose
        ``swmm_coupling_mode`` is ``list``: every node of ``swmm_coupling_nodes_file`` is placed in the TRITON cell
        the grid predicate gives it, and a cell whose footprint fraction is at or above the analysis's own
        threshold is covered. Raising or removing the surface there would put the exchange node inside a building.
        The fraction raster is the one setup will use: the published file unless ``overwrite_system_inputs``,
        otherwise one built in a discarded temporary directory.
        """
        from .adapters._triton_family import nodes_in_covered_cells, triton_grid_header
        from .scenario import coupling_candidate_junction_coordinates
        from .validation import provisional_footprint_fraction

        treatment = self.cfg_analysis.footprint_treatment
        if treatment is None:
            return
        for system in _systems_run_by(self):
            cfg = system.cfg_system
            if cfg.surface_preparation.footprints is None or cfg.swmm_coupling_mode != "list":
                continue
            if not any(model_enabled(system, key) and registry.descriptor(key).is_coupled for key in registry.keys()):
                continue
            nodes = coupling_candidate_junction_coordinates(cfg, self.cfg_analysis)
            if not nodes:
                continue
            fraction = provisional_footprint_fraction(cfg, reuse=not overwrite_system_inputs)
            covered = nodes_in_covered_cells(
                nodes, triton_grid_header(fraction), fraction.values >= treatment.area_fraction_threshold
            )
            if not covered:
                continue
            listed = "; ".join(f"{name} ({x}, {y})" for name, x, y in covered)
            raise ConfigurationError(
                field="swmm_coupling_nodes_file",
                message=(
                    f"{len(covered)} coupling node(s) of {cfg.swmm_coupling_nodes_file} lie in a TRITON cell the "
                    f"building footprints cover at area_fraction_threshold {treatment.area_fraction_threshold:g}: "
                    f"{listed}. Move each node out of a covered cell, or raise the analysis's "
                    "area_fraction_threshold above the cell's footprint fraction."
                ),
                config_path=Path(cfg.SWMM_model),
            )

    def run(
        self,
        from_scratch: bool = False,
        dry_run: bool = False,
        execution_mode: Literal["auto", "local", "slurm"] = "auto",
        verbose: bool = True,
        wait_for_job_completion: bool | None = None,
        override_clear_raw: ClearRawValue | None = None,
        override_force_rerun: ForceRerunValue | None = None,
        override_hpc_total_nodes: int | None = None,
        override_hpc_restart_times_simulate: int | None = None,
        override_hpc_restart_times_other: int | None = None,
        override_pickup_where_leftoff: bool | None = None,
        override_clean_restart_member_ids: list[str] | None = None,
        override_wipe_nonempty: bool = False,
        override_live_driver: str | None = None,
        debug: bool = False,
        transfer_config: "PostRunTransferConfig | None" = None,
        report_config: "Path | None" = None,
        override_brand_theme: "Path | None" = None,
        override_report_formats: list[Literal["html", "zip"]] | None = None,
        cleanup_orphans: bool = False,
        cleanup_stale_metadata: bool = True,
        prune_settled_markers: bool = True,
        extra_sbatch_args: list[str] | None = None,
        snakemake_diagnostics: SnakemakeDiagnostics | None = None,
        build_sifs: bool = False,
        build_sifs_no_wait: bool = False,
        force_sif_rebuild: bool = False,
        override_sif_build_config: "Path | None" = None,
    ) -> "WorkflowResult":
        """
        High-level orchestration method for running TRITON-SWMM workflows.

        Parameters
        ----------
        from_scratch : bool
            If True, delete all analysis artifacts and start fresh.
            If False, the default, resume from last completed checkpoint.
        dry_run : bool
            If True, only validate the workflow.
        execution_mode : Literal["auto", "local", "slurm"]
            Where to execute. The default ``"auto"`` resolves the locus from
            ``multi_sim_run_method`` -- local for a ``local`` config and SLURM for
            ``batch_job`` or ``1_job_many_srun_tasks`` -- and never from SLURM environment
            variables. ``"local"`` and ``"slurm"`` override the resolution.
        verbose : bool
            If True, print progress messages.
        override_clear_raw : ClearRawValue | None
            Overrides ``cfg_analysis.clear_raw`` at runtime. The default ``None``
            reads the YAML. Pass ``"none"``, ``"all"``, or a list of model types,
            such as ``["tritonswmm", "swmm"]``, to override for this invocation.
            Every ``override_``-prefixed parameter here follows that rule. ``None``
            reads the config, and a concrete value overrides the config for this call.
        wait_for_job_completion : bool | None
            If True, block until the SLURM job finishes. Mainly for tests.
        override_hpc_total_nodes : int | None
            Overrides `hpc_total_nodes` in the SBATCH script without mutating
            the config. Valid only with `multi_sim_run_method="1_job_many_srun_tasks"`.
        debug : bool
            Run in debug mode. Today the flag has one effect. When a coupled simulation
            starts from the beginning, as a clean start and no resume from a checkpoint,
            the toolkit writes ``swmm_snapshot_keep_previous=1`` into the base cfg, asking the
            solver to keep the snapshot files of the previous run and skip their removal. Without
            the flag the line is removed. A solver build without support for the key ignores the line.
            Named ``debug`` and not ``override_debug`` because the parameter bridges no config field.
        transfer_config : PostRunTransferConfig | None
            If provided, automatically transfer results to the local machine
            after successful completion. Requires ``wait_for_job_completion=True``.
        cleanup_orphans : bool, default False
            When True, deletes orphan member artifacts, namely member dirs,
            status flags, and sensitivity_datatree.zarr groups, detected when a
            ``member_id`` is removed from the sensitivity CSV/XLSX. Opt-in because
            the blast radius is irrecoverable, with member data deleted.
        cleanup_stale_metadata : bool, default True
            When True, the default, subprocess-invokes ``snakemake --cleanup-metadata``
            against orphaned ``.snakemake/metadata/`` records left by past
            rule-output renames, such as the report figures' ``.png``/``.svg`` →
            ``.html`` flip. When False, skips the cleanup. The first invocation
            after a rename may then rebuild every plot once. Asymmetric with the
            ``cleanup_orphans`` default of False
            because the blast radius of metadata-cleanup is bounded to records and never reaches
            data, so auto-applying is safe.
            Under ``dry_run`` the cleanup is not invoked. The candidate paths are
            reported and no file is deleted.
        prune_settled_markers : bool, default True
            When True, the default, the method prunes the settled ``_status/_completed`` markers and the
            ``_status/_failed`` markers. A marker is settled when the sibling
            ``_status/_submitted/{token}.json`` is absent, and the marker is pure accumulation the
            reconcile will never re-read. Opt-out, mirroring
            ``cleanup_stale_metadata``. The blast radius is bounded to inert
            settled markers, so auto-applying is safe and bounds unbounded marker
            growth over long resumable campaigns.
        extra_sbatch_args : list[str] | None
            Optional list of additional SBATCH directive strings, such as
            ``["--qos=debug"]`` to route the job to the debug queue, to
            append to the generated ``run_workflow_1job.sh`` script. Each list
            element is emitted as one ``#SBATCH <element>`` line, after every
            other source of ``#SBATCH`` directives in the script. The sources are the
            always-emitted directives derived from config fields AND the directives in the
            ``cfg_analysis.additional_SBATCH_params`` config list. The derived directives are
            ``--job-name``, ``--partition`` from
            ``cfg_analysis.hpc_ensemble_partition``, ``--account`` from
            ``hpc_system_config.default_account``, ``--nodes`` from
            ``cfg_analysis.hpc_total_nodes`` with the
            ``override_hpc_total_nodes`` runtime kwarg taking precedence, ``--exclusive``,
            ``--gres`` from the ensemble partition's ``gpus_per_node`` and
            ``gpu_hardware`` in ``hpc_system_config``, ``--time`` from
            ``cfg_analysis.hpc_total_job_duration_min``, ``--output``,
            and ``--error``.

            **Override behavior.** Any flag in ``extra_sbatch_args`` that
            matches a flag emitted earlier in the script, whether that earlier
            directive came from a config field such as ``hpc_ensemble_partition``,
            ``hpc_total_nodes``, or ``hpc_total_job_duration_min``, from the account fields or the
            partition GPU fields of ``hpc_system_config``, or
            from the ``cfg_analysis.additional_SBATCH_params`` list, WILL
            OVERRIDE the config-derived value via SLURM's last-directive-wins
            parser semantics. When such an override is detected, an
            informational ``[extra_sbatch_args] OVERRIDE: ...`` message is
            printed naming the flag, the origin of the original value,
            such as ``cfg_analysis.hpc_ensemble_partition``, and the new
            runtime value, so a reader can confirm the override took effect
            as intended.

            Valid only with ``multi_sim_run_method="1_job_many_srun_tasks"``.
            Raises ``ConfigurationError`` otherwise, as a fail-fast guard
            preventing the caller from believing the kwarg controls the
            experiment when the kwarg would silently no-op in another mode.
        override_force_rerun, override_hpc_restart_times_simulate, override_hpc_restart_times_other
            Follow the override rule above for ``force_rerun``,
            ``hpc_restart_times_simulate`` and ``hpc_restart_times_other``. A force
            is resolved and the flags and log records of the force are deleted on the login
            node before Snakemake plans the DAG.
        override_pickup_where_leftoff : bool | None
            ``None`` takes resume-on-retry from the mode, off when
            ``from_scratch``. True keeps within-run hotstart resume on a fresh
            wipe, and a resume experiment needs the resume.
        override_clean_restart_member_ids : list[str] | None
            Members to wipe before the run. The wipe covers the runtime children and primary
            completion flags of each member, so only the members restart from step 0. Not applied on a
            dry run.
        override_wipe_nonempty : bool, default False
            With ``from_scratch``, permit wiping an analysis directory that holds
            work. Without the flag such a wipe is refused.
        override_live_driver : str | None
            The ``driver_id`` of an orchestrator sentinel the operator has
            determined is dead. Only that sentinel is reclaimed and any other live
            driver still refuses.
        report_config : Path | None
            A report config YAML that replaces ``cfg_analysis.report`` for this
            run.
        override_brand_theme : Path | None
            A brand-theme YAML that replaces ``cfg_analysis.brand_theme``.
        override_report_formats : list of "html" / "zip", or None
            Report formats the workflow renders, passed to ``submit_workflow``. The default ``None``
            reads ``report.interactive.report_html_mode``, and a list overrides the setting.
        snakemake_diagnostics : SnakemakeDiagnostics | None
            Extra Snakemake diagnostic flags for the submission.
        build_sifs, build_sifs_no_wait, force_sif_rebuild, override_sif_build_config
            ``build_sifs`` first builds the container images in this mode's
            detached driver, except on a dry run, and requires
            ``override_sif_build_config``. ``build_sifs_no_wait`` stops the chain
            after the build and skips re-invoking ``hhemt run``.
            ``force_sif_rebuild`` rebuilds images that already exist.

        Returns
        -------
        WorkflowResult
            Structured result object with success status and execution details.

        Examples
        --------
        Resume, the default:

        ```python
        result = analysis.run()
        ```

        Fresh start:

        ```python
        result = analysis.run(from_scratch=True)
        ```

        Dry-run validation:

        ```python
        result = analysis.run(dry_run=True, verbose=True)
        ```

        Auto-transfer after completion:

        ```python
        from hhemt.config.globus import PostRunTransferConfig

        result = analysis.run(
            wait_for_job_completion=True,
            transfer_config=PostRunTransferConfig(
                destination_root=r"D:\\Dropbox\\results",
                system="frontier",
            ),
        )
        ```

        See Also
        --------
        submit_workflow : Lower-level workflow submission
        transfer_results : Standalone transfer method
        """
        import time

        from .config.loaders import load_brand_theme, yaml_to_model
        from .config.report import (
            report_config as ReportConfigModel,
        )
        from .config.report import (
            validate_active_reporting_set,
        )
        from .exceptions import ConfigurationError
        from .orchestration import WorkflowResult, translate_mode, translate_phases
        from .report_renderers._reporting_sets import renderer_active

        self._refuse_unlicensed_adapters()

        # DR-11: fetch each descriptor-keyed source and fill its omitted references, then (DR-3) fetch the PROJ
        # grids every source's vertical transformation needs, in the submitting process and before any workflow
        # is written; a source whose vertical CRS is the system's needs none. The fill precedes the grid fetch
        # because a descriptor entry names its vertical CRS only after it.
        from .surface.ingest import prefetch_surface_inputs
        from .surface.vertical import prefetch_grids

        for _system in _systems_run_by(self):
            prefetch_surface_inputs(_system.cfg_system)
            prefetch_grids(_system.cfg_system)

        self._refuse_undefined_inflow_nodes()
        self._refuse_invalid_coupling_declaration()
        self._refuse_coupled_system_with_no_coupling_candidate()
        self._refuse_coupling_nodes_outside_triton_grid(
            overwrite_system_inputs=translate_mode("fresh" if from_scratch else "resume")["overwrite_system_inputs"]
        )
        self._refuse_coupling_nodes_in_covered_cells(
            overwrite_system_inputs=translate_mode("fresh" if from_scratch else "resume")["overwrite_system_inputs"]
        )
        self._refuse_coupling_the_triton_build_would_not_read()
        self._refuse_manhole_table_mismatch()

        # _test/ deletion offer: if a leftover smoke-test subtree from a
        # prior analysis.test() exists, offer to delete it before the real run.
        # _test/ is excluded from the analysis _du.json, so
        # size it directly via du_sentinels._walk_root_bytes rather than via
        # self.disk_utilization_bytes. Mirrors the Globus-conflict prompt's
        # sys.stdin.isatty() non-TTY guard; adds a 15 s select-based
        # auto-'no' so an unattended run is never blocked. `select`/`sys` and
        # `du_sentinels` are imported at module top.
        test_dir = self.analysis_paths.analysis_dir / "_test"
        if test_dir.exists():
            size_bytes, _walk_errors = du_sentinels._walk_root_bytes(test_dir)
            size_mb = size_bytes / (1024 * 1024)
            if not sys.stdin.isatty():
                print(
                    f"[test] Existing _test/ ({size_mb:.1f} MB) left in place (non-interactive stdin — not prompting).",
                    flush=True,
                )
            else:
                print(
                    f"[test] An existing _test/ smoke-test subtree ({size_mb:.1f} MB) "
                    f"was found at {test_dir}. Delete it? [y/N] (auto-'no' in 15s): ",
                    end="",
                    flush=True,
                )
                ready, _, _ = select.select([sys.stdin], [], [], 15)
                answer = sys.stdin.readline().strip().lower() if ready else "n"
                if answer in ("y", "yes"):
                    du_sentinels.delete_and_account(
                        [test_dir], scope_dir=self.analysis_paths.analysis_dir, scope="analysis"
                    )
                    print(f"[test] Deleted {test_dir}.", flush=True)
                else:
                    print("[test] Keeping _test/.", flush=True)

        # Pre-run report_config resolution (2-step, fail-fast).
        # Resolution order:
        #   (a) explicit `report_config=` argument → load and use
        #   (b) self.cfg_analysis.report (guaranteed non-None: it is a required
        #       Pydantic field; loading a cfg_analysis.yaml without `report:`
        #       raises ValidationError before this code is reached)
        # No DEFAULT_REPORT_CONFIG fallback — the field is required.
        if report_config is not None:
            report_config = Path(report_config)
            try:
                cfg_report = yaml_to_model(report_config, ReportConfigModel)
            except Exception as e:
                raise ConfigurationError(
                    field="report_config",
                    message=f"Failed to load/validate {report_config}: {e}",
                    config_path=report_config,
                ) from e
        else:
            cfg_report = self.cfg_analysis.report
        # The workflow generator writes this config beside the Snakefile and passes that file to
        # the render and plot rules; each builds its own analysis from cfg_analysis.yaml. None
        # when no report_config was given: the Snakefile then carries no --report-config flag.
        self._run_entry_report_cfg = cfg_report if report_config is not None else None

        member_csv = self.cfg_analysis.sensitivity_analysis if self.cfg_analysis.toggle_sensitivity_analysis else None
        # The sweep's varied-axis set, from the two single-source properties that
        # already canonicalize overlay columns to config field names (including the
        # hpc.partition alias). Re-deriving this from the CSV inside config/report.py
        # would be a second implementation of that classification.
        _varied_axes: frozenset[str] = frozenset()
        if self.cfg_analysis.toggle_sensitivity_analysis:
            _varied_axes = frozenset(self.sensitivity.analysis_independent_vars) | frozenset(
                self.sensitivity.system_independent_vars
            )
        self._active_reporting_set = validate_active_reporting_set(
            cfg_report,
            is_sensitivity=self.cfg_analysis.toggle_sensitivity_analysis,
            sensitivity_csv_path=member_csv,
            varied_axes=_varied_axes,
        )
        # Display name only. The write-only _active_reporting_set_name attribute is
        # gone (zero readers in src/ and tests/); this local is what the
        # static_backend='matplotlib' message below interpolates.
        _resolved_set_name = self._active_reporting_set.name
        self._cfg_report = cfg_report
        # The composite per-scenario page is plotly-only by construction: it
        # composes the `go.Figure` builder seams, which exist only on each
        # per-sim renderer's plotly branch, and render_scrollable_report is
        # pio.to_html end to end. Reject at run() entry rather than falling back
        # to the legacy two-figure layout -- a silent fallback would leave the
        # operator believing they had the page they configured. Sited here,
        # beside validate_active_reporting_set, for the same reason that
        # validator lives at run() entry rather than in a Pydantic field
        # validator: a field-time reach into the registry creates a
        # config.report -> report_renderers._reporting_sets -> config.report
        # import cycle. Publication static plots are unaffected -- static_cfg
        # FORCES the matplotlib branch and routes through
        # static_snakefile_generator with report_kwargs=None, a path this guard
        # does not reach.
        if (
            getattr(getattr(cfg_report, "interactive", None), "static_backend", "plotly") == "matplotlib"
            and any(sel.builder_key == "per_sim" for sel in self._active_reporting_set.renderer_selection)
            and renderer_active("per_sim", getattr(cfg_report, "disabled_renderers", None))
        ):
            raise ConfigurationError(
                field="report.interactive.static_backend",
                message=(
                    "static_backend='matplotlib' is not supported with the composite "
                    "per-scenario results page (reporting_set="
                    f"{_resolved_set_name!r}). The page composes interactive Plotly "
                    "figures and has no matplotlib branch. Set "
                    "report.interactive.static_backend='plotly', or disable the page "
                    "with report.disabled_renderers: ['per_sim'] to keep a "
                    "matplotlib report without per-simulation results."
                ),
                config_path=None,
            )

        # Non-blocking invalidating-fix registry emission at run()-entry.
        # Prints a console warning for any registered calculation-invalidating fix
        # that affects the scopes this analysis's outputs are stamped with, reflecting the
        # CURRENT registry even when the persisted validation_report.json is stale.
        # NEVER raises: a warning must not be able to stop a run; the durable report
        # surface is check_invalidating_fixes in validate_analysis. Graceful-absent: an
        # absent registry or an unstamped/unconsolidated tree prints nothing.
        try:
            from .recompute import match_registry_against_stamps

            _fix_matches = match_registry_against_stamps(self)
            if _fix_matches:
                print(
                    f"[hhemt] WARNING: {len(_fix_matches)} registered "
                    "calculation-invalidating fix(es) affect this analysis:",
                    flush=True,
                )
                for _m in _fix_matches:
                    _action = _m.recommended_action.value if _m.recommended_action else "-"
                    print(
                        f"  - {_m.commit_id} ({_m.severity}) -> recommended: {_action} [scope {_m.affected_scope}]",
                        flush=True,
                    )
                print(
                    "  Run `check-invalidating-fixes` for details; this is non-blocking.",
                    flush=True,
                )
        except Exception:
            pass  # load-time emission is strictly non-blocking — never crash run()

        # DR-12: a change of the adapter list since this analysis last ran is printed before
        # launch, so an edited selection reaches the operator before submission rather than
        # through a status report afterwards. It also records the list this run launches with.
        # The ONE failure this guards is the record file: a read-only or full analysis tree must
        # not turn a listing aid into a refused launch. Everything else -- an unregistered key
        # that run_plan refuses, a bug in the sentence -- propagates, because preflight is where
        # those are reported and a silent swallow would hide them.
        try:
            report_adapter_list_change(self.analysis_paths.analysis_dir, list(run_plan(self).adapter_keys))
        except OSError:
            pass

        # Pre-run brand-theme resolution (3-step, fail-fast): override_brand_theme, then
        # cfg_analysis.brand_theme, then DEFAULT_BRAND_THEME.
        from .config.brand_theme import DEFAULT_BRAND_THEME
        from .config.brand_theme import brand_theme as BrandThemeModel

        if override_brand_theme is not None:
            override_brand_theme = Path(override_brand_theme)
            try:
                resolved_theme = yaml_to_model(override_brand_theme, BrandThemeModel)
            except Exception as e:
                raise ConfigurationError(
                    field="brand_theme",
                    message=f"Failed to load/validate {override_brand_theme}: {e}",
                    config_path=override_brand_theme,
                ) from e
        elif self.cfg_analysis.brand_theme is not None:
            resolved_theme = load_brand_theme(self.cfg_analysis.brand_theme)
        else:
            resolved_theme = DEFAULT_BRAND_THEME
        self._brand_theme = resolved_theme

        # Source the HTML-table brand-derived defaults from the resolved theme via a
        # model_validate overlay, NOT setattr: setattr bypasses the model's validators, so
        # an overlaid value would never be checked. Semantic pass/fail + th/body text
        # colors stay frozen.
        _t = self._brand_theme
        _table_overlay = {
            "primary_color": _t.primary_color,
            "cell_border_color": _t.neutral_medium,
            "row_alt_bg_color": _t.neutral_light,
            "row_hover_bg_color": _t.accent_color,
            "affordance_color": _t.affordance_color,
        }
        self._cfg_report = type(self._cfg_report).model_validate(
            {
                **self._cfg_report.model_dump(),
                "errors_and_warnings": {
                    **self._cfg_report.errors_and_warnings.model_dump(),
                    **_table_overlay,
                },
                "scenario_status_appendix": {
                    **self._cfg_report.scenario_status_appendix.model_dump(),
                    **_table_overlay,
                },
            }
        )

        # Pre-run transfer validation — fail fast before submitting the workflow
        if transfer_config is not None:
            transfer_config.to_transfer_spec(
                analysis_dir=self.analysis_paths.analysis_dir,
                analysis_id=self.cfg_analysis.analysis_id,
            )

        # --build-sifs hosts the build DAG in this mode's detached driver BEFORE anything
        # else runs; a non-tmux mode RETURNS the chain receipt here (the chain re-invokes `hhemt run`).
        if build_sifs and not dry_run:
            _receipt = self._build_sifs_prestep(
                no_wait=build_sifs_no_wait, force=force_sif_rebuild, sif_build_config_path=override_sif_build_config
            )
            if _receipt is not None:
                return _receipt

        start_time = time.time()

        if from_scratch and not dry_run:
            # Refuse a fresh start that would destroy existing work. This site is the
            # run path's full-tree delete -- a DIFFERENT door onto the same room as
            # analysis.delete(), which has carried a confirm + --yes + --override-in-flight
            # for as long as it has existed while this one carried nothing. The predicate
            # is NOT _pre_delete_guards': that refuses on IN-FLIGHT work, and the
            # 2026-08-29 incident destroyed a COMPLETED sim that had no live sentinel
            # precisely because it was finished. See wipe_guard.py for why c_run_*.flag
            # is the primary probe and why a datatree test alone is insufficient.
            assert_wipe_is_deliberate(
                self.analysis_paths.analysis_dir,
                override_wipe_nonempty=override_wipe_nonempty,
            )
            # remove analysis folder. Use the DERIVED analysis_paths.analysis_dir
            # (never None) — NOT the raw cfg_analysis.analysis_dir Optional field,
            # which defaults None and made fast_rmtree(None) crash here. Every
            # other analysis_dir reference in this module already uses the derived
            # path; this site was the lone holdout.
            # EXEMPT-DU: full-analysis-root-wipe
            fast_rmtree(self.analysis_paths.analysis_dir)

        if override_clean_restart_member_ids and not dry_run:
            self._clean_restart_wipe([str(v) for v in override_clean_restart_member_ids])

        # Orphan detection gate. Sensitivity-only: a regular analysis has no equivalent
        # gate here.
        if (
            not from_scratch
            and self.cfg_analysis.toggle_sensitivity_analysis
            and not self.cfg_analysis.is_experiment_member
        ):
            from hhemt.exceptions import ConfigurationError as _CfgErr

            _dirs = self.sensitivity.find_orphan_member_dirs()
            _flags = self.sensitivity.find_orphan_status_flags()
            _groups = self.sensitivity.find_orphan_datatree_groups()
            _fingerprints = self.sensitivity.find_orphan_input_fingerprints()
            _has_orphans = bool(_dirs or _flags or _groups or _fingerprints)
            if _has_orphans and not cleanup_orphans:
                # The printed remedy has to RUN as pasted, which means naming every option
                # `cleanup-orphans` declares as REQUIRED and only those: `--system-config`
                # and `--analysis-config` are required, while `--hpc-system-config` is
                # optional, so it is emitted only when this analysis was actually built
                # from one. Emitting it unconditionally would print
                # "--hpc-system-config None" for every analysis without an HPC config,
                # which exits at typer's parser instead of rebuilding the analysis that
                # raised. The three attributes are the constructor arguments of this very
                # analysis (`analysis.py`, `system.py`), so the command reconstructs the
                # same analysis the CLI builds at `cli.py`'s `cleanup-orphans` body.
                _hpc_system_config_arg = (
                    f"--hpc-system-config {self.hpc_system_config_yaml} "
                    if self.hpc_system_config_yaml is not None
                    else ""
                )
                raise _CfgErr(
                    field="cleanup_orphans",
                    message=(
                        "Detected orphan member artifacts on disk that are "
                        "absent from the current sensitivity CSV: "
                        f"{len(_dirs)} member dir(s), "
                        f"{len(_flags)} _status flag(s), "
                        f"{len(_groups)} datatree group(s), "
                        f"{len(_fingerprints)} input-fingerprint(s). "
                        "Re-invoke analysis.run(cleanup_orphans=True) to delete them, "
                        f"or run `hhemt cleanup-orphans --system-config {self._system.system_config_yaml} "
                        f"--analysis-config {self.analysis_config_yaml} "
                        f"{_hpc_system_config_arg}"
                        "--apply --force` from the CLI."
                    ),
                    config_path=str(self.analysis_config_yaml),
                )
            if _has_orphans and cleanup_orphans:
                self.sensitivity.cleanup_all_orphans(
                    dry_run=dry_run,
                    force=True,
                    verbose=verbose,
                )

        # Stale-metadata cleanup gate — analysis-level, not sensitivity-specific.
        # Asymmetric with
        # cleanup_orphans default: cleanup_stale_metadata defaults to True
        # because metadata-cleanup blast radius is bounded to .snakemake/metadata/
        # records — no data is deleted; worst-case auto-apply result is a one-shot
        # full plot rebuild, the same one the stale records would otherwise cause.
        # Precondition for the subprocess invocation: `snakemake
        # --cleanup-metadata` requires BOTH a Snakefile in the working
        # directory (to interpret path arguments) AND a
        # `.snakemake/metadata/` directory (the records to clean). The
        # Snakefile is generated by `submit_workflow()` later in this
        # method, so at this gate site it exists only on resumed analyses
        # (the use case cleanup_stale_metadata targets — fresh analyses
        # have no stale metadata to clean).
        self._run_stale_metadata_cleanup_gate(
            cleanup_stale_metadata=cleanup_stale_metadata,
            from_scratch=from_scratch,
            dry_run=dry_run,
            verbose=verbose,
        )

        # Prune settled _status/_completed and _status/_failed markers (opt-out).
        # A settled marker is inert (its _submitted/ sibling is gone, so the
        # reconcile will never re-read it); pruning bounds unbounded marker
        # accumulation over long resumable campaigns. Independent of the reconcile
        # second-pass — settled markers are by definition not in-flight.
        self._run_settled_marker_prune_gate(
            prune_settled_markers=prune_settled_markers, dry_run=dry_run, verbose=verbose
        )

        # Stamp _version.json at LAYOUT_VERSION on first materialization (a lazy
        # stamp: written by the first run or submit, not at construction). Idempotent
        # under concurrent writers.
        from hhemt.version_migration import LAYOUT_VERSION
        from hhemt.version_migration.state import stamp_new_target

        stamp_new_target(self.analysis_paths.analysis_dir, LAYOUT_VERSION)

        # Translate user-friendly parameters to workflow parameters
        # from_scratch's fast_rmtree(analysis_dir) above is the fresh mechanism for the
        # per-analysis tier; the "fresh" mode params additionally force a re-derive of the
        # SHARED system tier (DEM/Manning's in system_directory/) via overwrite_system_inputs.
        # The other four mode flags are moot post-wipe (no scenarios/checkpoints survive).
        mode_params = translate_mode("fresh" if from_scratch else "resume")
        phase_params = translate_phases(None)  # TODO - hardcoded while troubleshooting

        # Select which OUTPUTS to process (TRITON / SWMM / both) from the enabled models.

        enabled_models = self._get_enabled_model_types()
        swmm_used = any(_swmm_family.writes_swmm_outputs(key) for key in enabled_models)
        triton_used = any(_triton_family.writes_triton_outputs(key) for key in enabled_models)
        if swmm_used and triton_used:
            which = "both"
        elif swmm_used and not triton_used:
            which = "SWMM"
        else:
            which = "TRITON"

        # Determine execution mode
        # THE rule lives in orchestration.resolve_execution_locus and is stated
        # ONCE. This site used to BE the single resolver and said so; it was one
        # of seven, three of which were verbatim copies of each other. Everything
        # that comment carried -- the in_slurm prohibition (8249167f), why
        # in_slurm must not become config-only, and the 690cd765 warning that a
        # comment is not a gate -- now lives in that function's docstring, which
        # is where a reader looking for the rule will land.
        exec_mode = resolve_execution_locus(execution_mode, self.cfg_analysis.multi_sim_run_method)

        if wait_for_job_completion is None:
            wait_for_job_completion = exec_mode != "slurm"

        # Build complete parameter dict for submit_workflow
        workflow_params = {
            **mode_params,
            **phase_params,
            "mode": exec_mode,
            "which": which,
            "override_clear_raw": override_clear_raw,
            "override_force_rerun": override_force_rerun,
            "compression_level": 5,
            "wait_for_completion": wait_for_job_completion,
            "dry_run": dry_run,
            "verbose": verbose,
            "override_hpc_total_nodes": override_hpc_total_nodes,
            "override_hpc_restart_times_simulate": override_hpc_restart_times_simulate,
            "override_hpc_restart_times_other": override_hpc_restart_times_other,
            "override_report_formats": override_report_formats,
            "extra_sbatch_args": extra_sbatch_args,
            "snakemake_diagnostics": snakemake_diagnostics,
            "override_live_driver": override_live_driver,
            "debug": debug,
        }
        # override_pickup_where_leftoff decouples resume-on-retry from the mode:
        # translate_mode("fresh") (from_scratch=True) sets pickup_where_leftoff=False,
        # but a resume EXPERIMENT wants a fresh wipe AND within-run hotstart-resume (the
        # wipe is once at run-start, before any checkpoint exists; pickup governs the
        # Snakemake-retry behavior AFTER checkpoints are written). None = use the
        # mode-derived value (no behavior change for existing callers).
        if override_pickup_where_leftoff is not None:
            workflow_params["pickup_where_leftoff"] = override_pickup_where_leftoff

        if verbose:
            print("Submitting workflow with args:")
            print(workflow_params)

        # Call underlying submit_workflow
        result_dict = self.submit_workflow(**workflow_params)

        # Calculate execution time
        elapsed = time.time() - start_time

        # Determine which phases were completed based on parameters
        phases_completed = []
        if workflow_params["process_system_level_inputs"] or workflow_params["run_setup_phase"]:
            phases_completed.append("setup")
        if workflow_params["prepare_scenarios"]:
            phases_completed.append("prepare")
        if workflow_params["prepare_scenarios"]:  # Simulate always runs if scenarios prepared
            phases_completed.append("simulate")
        if workflow_params["process_timeseries"]:
            phases_completed.append("process")
        if workflow_params["process_timeseries"]:  # Consolidate happens after processing
            phases_completed.append("consolidate")

        # Get event list (all events in analysis)
        events_processed = list(self.df_sims.index)

        # Post-completion auto-transfer
        if transfer_config is not None and wait_for_job_completion and result_dict.get("success", False):
            if verbose:
                print("[Transfer] Workflow succeeded — initiating Globus transfer...", flush=True)
            self.transfer_results(transfer_config)

        # Build WorkflowResult
        return WorkflowResult(
            success=result_dict.get("success", False),
            mode=result_dict.get("mode", exec_mode),
            execution_time=(elapsed if result_dict.get("success") and exec_mode == "local" else None),
            phases_completed=phases_completed if result_dict.get("success") else [],
            events_processed=events_processed if result_dict.get("success") else [],
            snakefile_path=result_dict.get("snakefile_path"),
            job_id=result_dict.get("job_id"),
            message=result_dict.get("message", ""),
            partial_failures=result_dict.get("partial_failures", []),
            retried_to_success=result_dict.get("retried_to_success", []),
        )

    # ---- analysis.test(): end-to-end smoke test on a strict _test/ subset ----

    def test(
        self,
        *,
        n_reporting_timesteps: int = cnst.TEST_N_REPORTING_TSTEPS_PER_SIM,
        reporting_timestep_s: int = cnst.TEST_TRITON_REPORTING_TIMESTEP_S,
        execution_mode: Literal["auto", "local", "slurm"] = "auto",
        verbose: bool = True,
        wait_for_job_completion: bool | None = None,
        dry_run: bool = False,
    ) -> "TestResult":
        """Run a strict, least-demanding subset of THIS analysis end-to-end.

        Builds one minimum-device representative per unique
        group of enabled-adapter selection x compilation-backend x partition x compute-config
        present in the analysis, materializes each under
        ``{analysis_dir}/_test/``, truncates the inputs to ~``n_reporting_timesteps``
        reporting frames, and runs the full run->process->consolidate->report
        path. In native mode the solver must already be built, because the emitted setup rule
        asserts that every enabled model has a successful build and never performs a build.
        A strict subset of the analysis the configs define -- no sweeps,
        no synthetic substitution.

        Notes
        -----
        The method is a public smoke-test entry point and no pytest-collected
        test function. The default collection of pytest, ``python_functions = test*``,
        collects only module-level functions and ``Test``-prefixed class methods, so
        this instance method on ``TRITONSWMM_analysis`` is never collected as a test.
        Invoke the method directly, as ``analysis.test()``, or through the synthetic smoke in
        ``test_synth_analysis_test_end_to_end.py``.
        """
        reps = self._select_test_representatives()
        # Truncation happens INSIDE _build_test_analyses: the sliced-weather path
        # + reporting interval are carried THROUGH the model_validate overlay dict so
        # the on-disk _test YAML the runner subprocess reloads (prepare_scenario_runner.main
        # reads its --analysis-config, which TRITONSWMM_analysis loads via load_analysis_config)
        # points at the short weather. An in-memory
        # setattr would be discarded at that reload. Scenario-prep
        # regenerates the SWMM .inp window from the sliced weather automatically
        # (swmm_utils._swmm_fill_values), so no separate .inp-edit pass is needed.
        test_subs = self._build_test_analyses(
            reps,
            n_reporting_timesteps=n_reporting_timesteps,
            reporting_timestep_s=reporting_timestep_s,
        )
        results: list = []
        # reps and test_subs are index-aligned: _build_test_analyses appends
        # one sub per rep in `representatives` order.
        for rep, sub in zip(reps, test_subs, strict=True):
            wf_result = sub.run(
                from_scratch=True,
                execution_mode=execution_mode,
                verbose=verbose,
                wait_for_job_completion=wait_for_job_completion,
                dry_run=dry_run,
            )  # full run->process->consolidate->report
            results.append(
                TestSubResult(
                    representative=rep,
                    analysis_id=sub.cfg_analysis.analysis_id,
                    analysis=sub,
                    workflow_result=wf_result,
                    binary_provenance=_capture_binary_provenance(sub),
                )
            )
        return TestResult(
            representatives=reps,
            members=results,
            root=self.analysis_paths.analysis_dir / "_test",
        )

    def _select_test_representatives(self) -> "list[TestRepresentative]":
        """Group candidate runs by
        (enabled-adapter selection, compilation-backend, partition, compute-config) and pick the
        minimum-device row per group (compute-config is a KEY, so every unique config
        is represented; device count only breaks ties). Branches on
        ``toggle_sensitivity_analysis``, because the ``sensitivity`` attribute exists
        only on a sensitivity analysis: a sensitivity primary
        enumerates its already-built ``self.sensitivity.members`` (each a
        fully-validated TRITONSWMM_analysis), a plain analysis is its own single
        candidate."""
        sensitivity = getattr(self, "sensitivity", None)
        if self.cfg_analysis.toggle_sensitivity_analysis and sensitivity is not None:
            candidates: list = list(sensitivity.members.values())
        else:
            candidates = [self]

        def _group_key(a: "TRITONSWMM_analysis") -> tuple:
            cfg_a = a.cfg_analysis
            partition = cfg_a.hpc_ensemble_partition
            backend = None
            if cfg_a.n_gpus and a.cfg_hpc_system is not None:
                # resolve_gpu_target returns (gpu_hardware, gpu_compilation_backend)
                # (config/hpc_system.py::resolve_gpu_target) -- unpack hardware-first, matching
                # _build_unique_system_targets.
                _hardware, backend = resolve_gpu_target(a.cfg_hpc_system, partition)
            model_selection = enabled_keys(cfg_a)
            compute_config = (
                cfg_a.run_mode,
                cfg_a.n_mpi_procs,
                cfg_a.n_omp_threads,
                cfg_a.n_gpus,
                cfg_a.n_nodes,
            )
            return (model_selection, backend, partition, compute_config)

        def _device_demand(a: "TRITONSWMM_analysis") -> tuple:
            # Ascending (n_nodes, n_gpus, n_mpi_procs, n_omp_threads), then the
            # least-demanding non-keyed axis (DEM resolution). None coalesces to 0
            # so the sort key never compares None against an int.
            cfg_a = a.cfg_analysis
            return (
                cfg_a.n_nodes or 0,
                cfg_a.n_gpus or 0,
                cfg_a.n_mpi_procs or 0,
                cfg_a.n_omp_threads or 0,
                getattr(a._system.cfg_system, "target_dem_resolution", 0.0) or 0.0,
            )

        groups: dict[tuple, list] = {}
        for candidate in candidates:
            groups.setdefault(_group_key(candidate), []).append(candidate)

        reps: list[TestRepresentative] = []
        for key, members in groups.items():
            best = min(members, key=_device_demand)
            reps.append(
                TestRepresentative(
                    key=key,
                    source_analysis=best,
                    partition=best.cfg_analysis.hpc_ensemble_partition,
                )
            )
        return reps

    def _build_test_analyses(
        self,
        representatives: "list[TestRepresentative]",
        *,
        n_reporting_timesteps: int,
        reporting_timestep_s: int,
    ) -> "list[TRITONSWMM_analysis]":
        """Materialize one TRITONSWMM_analysis per representative under
        ``{analysis_dir}/_test/``, reusing the overlay recipe of
        ``TRITONSWMM_sensitivity_analysis._create_members``: ``model_validate`` (never
        ``model_copy``), atomic YAML write, ``is_experiment_member=True``,
        ``toggle_sensitivity_analysis=False``. Unlike ``_create_members``, which sets
        those fields by attribute after validation, this method carries them through
        the overlay dict so the model validators see them.

        Truncation: the real weather is sliced to its first ``n_reporting_timesteps``
        frames (+1 endpoint) along the configured time dimension, and the SHORT
        weather path + ``TRITON_reporting_timestep_s`` are carried THROUGH the
        ``model_validate`` overlay dict -- so the on-disk _test YAML that the
        prepare-scenario runner reloads points at the short weather (an
        in-memory setattr would be silently discarded at that reload).
        Scenario-prep regenerates the SWMM .inp window from the sliced weather
        (``swmm_utils._swmm_fill_values``), so no .inp-edit pass is needed.
        ``analysis_dir`` and ``experiment_cfg_yaml`` are ALSO carried through the overlay:
        ``analysis_config.validate_analysis_requirements`` requires both when
        ``is_experiment_member`` is True,
        and ``analysis_dir`` is what keeps every test artifact under ``_test/`` (without
        it ``__init__`` derives ``system_directory/{analysis_id}``)."""
        import xarray as xr

        test_root = self.analysis_paths.analysis_dir / "_test"
        test_root.mkdir(parents=True, exist_ok=True)
        subs: list = []
        for i, rep in enumerate(representatives):
            group_id = f"group_{i}"
            sub_dir = test_root / group_id
            sub_dir.mkdir(parents=True, exist_ok=True)
            base_cfg = rep.source_analysis.cfg_analysis
            # --- slice the real weather to the first N reporting frames (+endpoint) ---
            time_dim = base_cfg.weather_time_series_timestep_dimension_name
            # FORCING-READ: test-subset-slice
            with xr.open_dataset(base_cfg.weather_timeseries, engine="h5netcdf") as wx:
                wx_short = wx.isel({time_dim: slice(0, n_reporting_timesteps + 1)}).load()
            # Write the sliced weather to the _test/ root (sibling of the group dirs), NOT
            # inside sub_dir: the sub runs with from_scratch=True (test(), below) which
            # fast_rmtree's sub_dir (the sub's analysis_dir, _test/group_{i}/), so a weather file
            # written inside it would be deleted before prepare_scenario reads it
            # (FileNotFoundError on _test_weather.nc). The _test/ root survives the wipe;
            # the {group_id}-suffixed name keeps multiple groups from colliding.
            short_weather = test_root / f"_test_weather_{group_id}.nc"
            wx_short.to_netcdf(short_weather, engine="h5netcdf")
            # The reference sub is toggle_sensitivity_analysis=False (line below),
            # so it is definitionally NOT a sensitivity analysis. base_cfg is a
            # member cfg that inherited the primary's report block wholesale
            # (report.reporting_set + report.sensitivity benchmarking block). Left
            # un-scoped, at the reference sub's run() entry validate_active_reporting_set
            # -> config.report.validate_sensitivity_independent_vars raises
            # ConfigurationError ("report_config.sensitivity is set but the analysis is
            # not a sensitivity analysis") whenever the primary's reporting_set names a
            # benchmarking-validator set ("benchmarking" / "compute_sensitivity"),
            # because the reference's member_csv resolves to None (run() sets member_csv only
            # for a sensitivity analysis). Scope
            # the report block to the non-sensitivity default: null the benchmarking
            # sensitivity: sub-block (report_config.sensitivity is Optional and is
            # "ignored for main analyses" per its field description)
            # and reset reporting_set to the "default" sentinel, which resolves to the
            # standard non-sensitivity set at the sub's run()-entry so the reference
            # renders the standard report instead of selecting benchmarking renderers
            # with no members. Every other report field (interactive / per_sim /
            # brand_theme / ...) is inherited unchanged. This is a config fix at the
            # SOURCE, not a validator carve-out: the sensitivity-config<->sensitivity-
            # analysis guard stays fully intact for genuine (mis)configured analyses.
            scoped_report = {
                **base_cfg.report.model_dump(),
                "sensitivity": None,
                "reporting_set": "default",
            }
            overlay = {
                "analysis_id": f"{self.cfg_analysis.analysis_id}_test_{group_id}",
                "toggle_sensitivity_analysis": False,
                "is_experiment_member": True,  # cfg field, NOT a constructor kwarg
                "analysis_dir": str(sub_dir),  # keeps all artifacts under _test/
                "experiment_cfg_yaml": str(self.analysis_config_yaml),
                "weather_timeseries": str(short_weather),  # short weather survives the YAML reload
                # The declared event windows belong to the FULL-length weather. The sliced weather has its own short
                # axis, so the windows are unset and each event's window is that axis's exact endpoints; an inherited
                # window would never equal the short axis and the scenario weather writer would refuse every event.
                # The two window column-name fields are read only with the csv and stay as they are.
                "weather_event_windows_csv": None,
                "TRITON_reporting_timestep_s": reporting_timestep_s,
                "report": scoped_report,
            }
            cfg_a = analysis_config.model_validate({**base_cfg.model_dump(), **overlay})
            # The sub runs with from_scratch=True (test(), below), which fast_rmtree's
            # the sub's analysis_dir, which IS sub_dir (_test/group_{i}/). Writing the
            # config INSIDE sub_dir would self-delete it before the setup runner reads it
            # ("Analysis config not found"). Write it to the _test/ root (sibling of the
            # group dirs) so the wipe cannot reach it; the sub's analysis_dir stays
            # sub_dir via the overlay. (analysis_id is group-unique, so no collision.)
            sub_yaml = self._atomic_write_analysis_yaml(cfg_a, test_root)
            # TRITONSWMM_analysis.__init__ has NO is_experiment_member param; is_experiment_member
            # is a cfg field, set in the overlay above (_create_members likewise sets it on
            # the cfg, not the constructor). is_main_orchestrator=False -- a _test/
            # sub is not a main orchestrator. The representative's own _system carries
            # the right model toggles / resolved target hardware.
            sub = TRITONSWMM_analysis(
                sub_yaml,
                system=rep.source_analysis._system,
                hpc_system_config_yaml=self.hpc_system_config_yaml,
                is_main_orchestrator=False,
            )
            subs.append(sub)
        return subs

    def _atomic_write_analysis_yaml(self, cfg_a: "analysis_config", sub_dir: Path) -> Path:
        """Atomically write a member overlay config to ``{sub_dir}/{id}.yaml``
        via a PID-keyed temp file + ``Path.replace`` (POSIX-atomic on one
        filesystem), so a concurrent reader never catches a truncated file.

        Duplicates, deliberately, the temp+replace overlay-YAML write in
        ``TRITONSWMM_sensitivity_analysis._create_members``. That module is
        layout-relevant (listed in ``_layout_relevant_files.yaml``), so extracting the
        write into one shared helper there would trip the layout-version CI check and
        need a version bump or an allowlist entry. The two already differ: the member
        write keys its temp file on a uuid4, because member configs are written from
        several compute nodes and PIDs repeat across nodes, while this one keys on the
        PID, which is safe because only the driver process writes ``_test/`` configs."""
        cfg_yaml = sub_dir / f"{cfg_a.analysis_id}.yaml"
        _tmp = cfg_yaml.with_suffix(cfg_yaml.suffix + f".{os.getpid()}.tmp")
        _tmp.write_text(yaml.safe_dump(cfg_a.model_dump(mode="json"), sort_keys=False))
        _tmp.replace(cfg_yaml)
        return cfg_yaml

    def _report_format(self, format: "Literal['html','zip'] | None") -> "Literal['html','zip']":
        """The format ``render_report`` renders: ``format`` when named, else ``report_html_mode`` over ``plots/``."""
        if format is None:
            from .config.report import report_figure_bytes, resolve_report_format

            _cfg_report = getattr(self, "_cfg_report", None) or self.cfg_analysis.report
            format = resolve_report_format(
                _cfg_report.interactive.report_html_mode, report_figure_bytes(self.analysis_paths.analysis_dir)
            )
        return format

    def render_report(
        self,
        format: "Literal['html','zip'] | None" = None,
        *,
        reprocess: bool = False,
        declare_stale_plots: bool = False,
    ) -> "Path":
        """Render the report from already-completed workflow outputs.

        Idempotent. Invokes ``snakemake --report`` against the existing Snakefile
        without re-executing any rules. Requires the workflow to have completed,
        so the ``report()`` outputs exist, and the Snakefile to be on disk.

        Parameters
        ----------
        format : Literal["html", "zip"] or None, default None
            Output format. ``None`` reads ``report.interactive.report_html_mode``:
            ``"html"`` and ``"zip"`` select the format named, and ``"auto"`` adds up the bytes
            of the figure files under ``plots/`` and renders ``"html"`` below 15 MB, the
            ``config.report.AUTO_HTML_MAX_BYTES`` threshold, and ``"zip"`` otherwise. An explicit value
            overrides the setting. ``"html"`` produces a single self-contained
            ``analysis_report.html`` with all figures inlined as base64.
            ``"zip"`` produces ``analysis_report.zip`` containing the
            unbundled report tree. Both receive the same React-bundle
            post-process surgery. The surgery of the zip is applied to the report page
            inside the archive.
        reprocess : bool, default False
            When ``True``, render against ``Snakefile.reprocess``, the filtered
            reprocess DAG, in place of the production ``Snakefile``, so the
            ``snakemake --report`` step only expects the figures the reprocess
            DAG built. Keyword-only and set by the reprocess ``render_report`` rule
            shell. Default ``False`` keeps the production render path
            byte-identical.
        declare_stale_plots : bool, default False
            The method first runs the build-match gate,
            ``provenance.assert_plots_match_running_build``. The gate raises
            ``StalePlotsError`` when the figures were rendered by a different
            build than the one running. ``True`` prints the mismatch in place of
            raising and renders anyway. No record keeps the mismatch.

        Returns
        -------
        Path
            Path to the rendered ``analysis_report.{format}``.
        """
        import subprocess
        import sys

        # Build-match gate. Safe at the TOP because this method executes NO
        # rules: `snakemake --report` is a post-execution render, and when this runs as the
        # DAG's `rule render_report` every plot rule is already a completed input. So the
        # figures inspected here are exactly the figures the report will transcribe, and
        # nothing between this line and the render can change them. A `--force-render`
        # rebuild happens in run()/_apply_force_rerun, a different method, strictly earlier.
        from hhemt.provenance import assert_plots_match_running_build
        from hhemt.utils import report_rule_figure_stems

        from .exceptions import WorkflowError
        from .workflow import _assert_snakefile_package_current

        assert_plots_match_running_build(
            self.analysis_paths.analysis_dir,
            declare_stale_plots=declare_stale_plots,
            report_rule_stems=report_rule_figure_stems(self, for_reprocess=reprocess),
        )

        snakefile_name = "Snakefile.reprocess" if reprocess else "Snakefile"
        snakefile = self.analysis_paths.analysis_dir / snakefile_name
        _assert_snakefile_package_current(snakefile)
        _chose_format_here = format is None
        format = TRITONSWMM_analysis._report_format(self, format)
        out = self.analysis_paths.analysis_dir / f"analysis_report.{format}"
        css_path = self.analysis_paths.analysis_dir / "report" / "report.css"
        # Brand-theme resolution. The dominant render path is
        # render_report_runner.main() → a FRESH TRITONSWMM_analysis(..., is_main_
        # orchestrator=False) that never had run() called, so self._brand_theme
        # (set only in run()) does NOT exist on it. Resolve once here via
        # getattr-fallback and serve BOTH the CSS emit below and the navbar
        # surgery later.
        from .config.brand_theme import DEFAULT_BRAND_THEME
        from .config.loaders import load_brand_theme
        from .workflow import _brand_theme_css_map

        _theme = getattr(self, "_brand_theme", None)
        if _theme is None:
            _theme = (
                load_brand_theme(self.cfg_analysis.brand_theme)
                if self.cfg_analysis.brand_theme is not None
                else DEFAULT_BRAND_THEME
            )
        # Re-emit report artifacts (report.css + workflow_description template)
        # from package resources so render_report picks up edits made to the
        # source-tree report_templates/ since the analysis was last run.
        _emit_report_artifacts(
            self.analysis_paths.analysis_dir,
            brand_theme=_brand_theme_css_map(_theme),
        )
        # --cores 1 is required by Snakemake's CLI even though --report is a
        # post-execution render that does not execute rules.
        cmd = [
            sys.executable,
            "-m",
            "snakemake",
            "--snakefile",
            str(snakefile),
            "--directory",
            str(self.analysis_paths.analysis_dir),
            "--report",
            str(out),
            "--report-stylesheet",
            str(css_path),
            "--cores",
            "1",
        ]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            tail = "\n".join((result.stdout + "\n" + result.stderr).splitlines()[-50:])
            raise WorkflowError(
                phase="render_report",
                return_code=result.returncode,
                stderr=f"snakemake --report exit {result.returncode}; last 50 lines:\n{tail}",
            )
        # Apply the React-bundle post-process surgery (navbar text, sidebar category
        # order, and the member/event card labels resolved below are the inputs; the
        # full step list is in apply_post_process_surgery's docstring).
        # Both formats need the surgery:
        #  - HTML: edit the single rendered file in place.
        #  - Zip: extract, edit `analysis_report/report.html` inside, re-zip.
        # Without surgery in zip mode, the eye-icon-hiding CSS in report.css
        # leaves figure tables with no clickable affordance (the JS click
        # delegate that makes rows clickable lives only in the surgery).
        from .report_renderers._react_surgery import (
            apply_post_process_surgery,
            apply_post_process_surgery_to_zip,
        )

        # Navbar upper-left brand text: brand_theme.upper_left_text,
        # defaulting to analysis_id when None. _theme is resolved above.
        _navbar = _theme.upper_left_text or self.cfg_analysis.analysis_id
        # Resolve the active set's category_order. The block that used to live here was
        # byte-identical to the one in sensitivity_analysis.py, and it is extracted so
        # a change to how the order is narrowed is one repair rather than two copies that must be proven to
        # still agree. The shared helper lives outside both twins because they already
        # form an import cycle (sensitivity_analysis imports hhemt.analysis at module
        # level and analysis imports TRITONSWMM_sensitivity_analysis back).
        from .render_category_order import resolve_render_path_category_order

        _category_order = resolve_render_path_category_order(self)
        # Resolve member_id card names to derived compute-config labels, and event ids to
        # their sidebar labels. Threaded to
        # BOTH branches -- the html and the zip carry the same card names, and
        # resolving one alone would ship a divergence between two delivered artifacts.
        from .report_plot_ids import event_sidebar_labels_from_status, member_labels_from_status

        _member_labels = member_labels_from_status(self.analysis_paths.analysis_dir)
        _event_labels = event_sidebar_labels_from_status(self.analysis_paths.analysis_dir)
        if format == "html":
            out.write_text(
                apply_post_process_surgery(
                    out.read_text(),
                    navbar_text=_navbar,
                    category_order=_category_order,
                    member_labels=_member_labels,
                    event_labels=_event_labels,
                )
            )
        else:
            apply_post_process_surgery_to_zip(
                out,
                navbar_text=_navbar,
                category_order=_category_order,
                member_labels=_member_labels,
                event_labels=_event_labels,
            )
        from hhemt.provenance import stamp_report_stage

        # The record of the settings this render used: the run-entry config when the render got one
        # (in this process, or through --report-config), else the analysis config's section.
        # Both are the settings as given: run() overlays brand colors onto its own copy
        # (_cfg_report), and the record keeps the unmodified config so every consumer compares
        # like with like.
        _given = getattr(self, "_run_entry_report_cfg", None)
        stamp_report_stage(
            self.analysis_paths.analysis_dir,
            out,
            _given if _given is not None else self.cfg_analysis.report,
            "run_entry" if _given is not None else "analysis_config",
        )
        if _chose_format_here:
            # The generated workflow's render rule declares this file as its output, and a
            # direct call that chose the format records the choice for the same reader.
            (out.parent / REPORT_FORMAT_MARKER).write_text(f"{format}\n")
        if format != "html":
            return out
        out_html = out
        # Snap-confined browsers (Ubuntu Firefox snap) cannot read files under
        # ~/.cache/. If the rendered report lands there, surface a one-line
        # workaround so the user does not hit "Access to the file was denied".
        try:
            if "/.cache/" in str(out_html):
                print(
                    f"[render_report] {out_html}\n"
                    f"[render_report] Note: snap-confined browsers cannot read ~/.cache; "
                    f"copy to ~/Downloads to view: cp {out_html} ~/Downloads/",
                    flush=True,
                )
        except Exception:
            pass
        return out_html

    @property
    def n_scenarios(self):
        """Number of distinct scenarios this analysis defines.

        A scenario is one weather event within one member. The count is
        the number of simulated events times the number of sensitivity rows,
        with 1 row when ``toggle_sensitivity_analysis`` is False.

        The property counts scenarios and NOT simulations. One scenario produces one
        simulation per enabled model type. Use ``n_sims`` for the number of
        model runs the workflow will actually dispatch.
        """
        sensitivity_scenario = 1
        if self.cfg_analysis.toggle_sensitivity_analysis:
            sens = self.sensitivity
            sensitivity_scenario = len(sens.df_setup)

        n_total = len(self.df_sims) * sensitivity_scenario
        return n_total

    @property
    def n_sims(self):
        """Number of individual model runs this analysis will dispatch.

        ``n_scenarios`` multiplied by the number of adapter keys the analysis lists, so
        listing a second model doubles this without changing the scenario count.

        Use this figure when sizing an allocation.
        """
        sensitivity_scenario = 1
        if self.cfg_analysis.toggle_sensitivity_analysis:
            sens = self.sensitivity
            sensitivity_scenario = len(sens.df_setup)

        n_total = len(self.df_sims) * len(self._get_enabled_model_types()) * sensitivity_scenario
        return n_total

    def _split_incomplete_scenarios(self) -> tuple[list[str], list[str]]:
        """Split the scenarios with an unfinished model run into FAILED and PENDING.

        A scenario is incomplete when any enabled model has not completed -- the same
        test, over the same scenarios, that the not-run list in ``get_workflow_status``
        applies. It counts as PENDING when NONE of its unfinished models wrote a model
        log, because a run that never started writes none; it counts as FAILED when at
        least one did. On a sensitivity primary the scenarios of every member are split.

        Returns ``(failed, pending)``, each a list of scenario directory paths in the
        same form as the not-run list.

        Not established: a run killed before it wrote its first log line is
        indistinguishable from one never started, and so counts as pending.
        """
        if self.cfg_analysis.toggle_sensitivity_analysis:
            analyses = list(self.sensitivity.members.values())
        else:
            analyses = [self]
        failed: list[str] = []
        pending: list[str] = []
        for analysis in analyses:
            planned_models = list(run_plan(analysis).adapter_keys)
            for event_iloc in analysis.df_sims.index:
                if analysis._event_is_removed(event_iloc):
                    continue  # a removed scenario was created, run, processed and cleared by precondition (D24 (e))
                scen = TRITONSWMM_scenario(event_iloc, analysis)
                unfinished = [m for m in planned_models if not scen.model_run_completed(m)]
                if not unfinished:
                    continue
                classes = [scen.run._classify_model_log_failure(m) for m in unfinished]
                target = pending if all(c == "no_log" for c in classes) else failed
                target.append(str(scen.log.logfile.parent))
        return failed, pending

    def _container_solver_detail(self) -> str:
        """The container-mode stand-in for the compile line: name the image that carries the solver.

        In container mode the setup rules skip both compiles because the SIF carries the
        binary, so a "compiled" label would report a step that never ran. Naming the image
        instead reports the thing that is actually true. Never raises, on either an identity
        that cannot be derived or a container-mode config that declares no container block
        (preflight REPORTS the missing block rather than making it impossible, and nothing
        validates before a status read): a status property that raises on a partial config is
        worse than one that names where it looked.
        """
        from hhemt.config.hpc_system import resolve_container_spec

        cspec = resolve_container_spec(self.cfg_hpc_system)
        try:
            from hhemt.sif.identity import resolve_sif

            partition = self.cfg_analysis.hpc_ensemble_partition
            sif = resolve_sif(cspec.sif_root, self._sif_identity_for(partition))
        except Exception:  # noqa: BLE001 -- status must tolerate an underivable identity
            root = getattr(cspec, "sif_root", None)
            where = f"under {root}" if root else "named by this cluster's container settings"
            return f"✓ solver in the container image {where} (no in-workflow compile)"
        return f"✓ solver in the container image {sif.name} (no in-workflow compile)"

    def get_workflow_status(self) -> "WorkflowStatus":
        """Generate workflow status report.

        Inspects logs and outputs to determine completion state of each phase,
        providing actionable recommendations for the execution mode to use.

        Returns
        -------
        WorkflowStatus
            Structured status report with phase details and recommendations

        Examples
        --------
        Check status before running:

        ```python
        status = analysis.get_workflow_status()
        print(status)
        if not status.simulation.complete:
            print(f"{len(status.simulation.failed_items)} scenarios incomplete")
        ```

        Use recommended mode:

        ```python
        status = analysis.get_workflow_status()
        result = analysis.run(from_scratch=status.recommended_mode == "fresh")
        ```

        Notes
        -----
        The method changes no workflow state and writes no log, flag, or output.
        The method does create missing per-scenario directories, because each
        ``TRITONSWMM_scenario`` that the method constructs creates them. The method provides
        transparency into workflow progress to help callers make informed
        decisions about execution modes.

        See Also
        --------
        run : High-level workflow execution method
        """
        from .orchestration import PhaseStatus, WorkflowStatus

        # Check setup phase
        system_log = self._system.log
        dem_done = system_log.dem_processed.get()
        mannings_done = self._system.cfg_system.toggle_use_constant_mannings or system_log.mannings_processed.get()
        # NOT APPLICABLE in container mode: setup_workflow.py skips both compiles because
        # the SIF carries the binary, so this field's only writer (system.py, inside
        # _compile_backend) is never reached and its value is not evidence about the build.
        # The canonical statement of "an absent build artifact is not evidence of failure"
        # lives at the PRODUCER, src/hhemt/system.py::compilation_cpu_successful (its
        # ABSTENTION CHECK comment); this is a citation, not a restatement. NATIVE-mode
        # None handling (a cleaned-up build tree is byte-identical to a never-built one)
        # is an OPEN developer policy choice and is deliberately left byte-unchanged here.
        if self.cfg_analysis.execution_environment == "container":
            compiled = True
            compiled_detail = self._container_solver_detail()
        else:
            compiled = system_log.compilation_tritonswmm_cpu_successful.get()
            compiled_detail = f"{'✓' if compiled else '✗'} TRITON-SWMM compiled"

        setup_complete = dem_done and mannings_done and compiled
        setup_progress = 1.0 if setup_complete else 0.5 if (dem_done or compiled) else 0.0
        setup_details = {
            "dem": f"{'✓' if dem_done else '✗'} DEM processed",
            "mannings": f"{'✓' if mannings_done else '✗'} Manning's processed",
            "compiled": compiled_detail,
        }

        setup_phase = PhaseStatus(
            name="setup",
            complete=setup_complete,
            progress=setup_progress,
            details=setup_details,
        )

        # Check scenario preparation
        all_prepared = self._all_scenarios_created
        not_prepared = self._scenarios_not_created

        n_total = self.n_scenarios

        n_prepared = n_total - len(not_prepared)

        prep_phase = PhaseStatus(
            name="preparation",
            complete=all_prepared,
            progress=n_prepared / n_total if n_total > 0 else 0.0,
            details={"scenarios": f"{'✓' if all_prepared else '⚠'} {n_prepared}/{n_total} scenarios created"},
            failed_items=[str(p) for p in not_prepared],
        )

        # Check simulations. Counted per SCENARIO, not per model run: a scenario counts
        # as run only when every enabled model completed.
        all_run = self._all_sims_run
        not_run = self._scenarios_not_run
        n_run = n_total - len(not_run)

        sim_phase = PhaseStatus(
            name="simulation",
            complete=all_run,
            progress=n_run / n_total if n_total > 0 else 0.0,
            details={"sims": f"{'✓' if all_run else '⚠'} {n_run}/{n_total} scenarios with every model run completed"},
            failed_items=[str(p) for p in not_run],
        )

        # Check processing
        enabled_models = self._get_enabled_model_types()
        triton_enabled = any(_triton_family.writes_triton_outputs(key) for key in enabled_models)
        swmm_enabled = any(_swmm_family.writes_swmm_outputs(key) for key in enabled_models)

        triton_missing = len(self._TRITON_time_series_not_processed) if triton_enabled else 0
        swmm_missing = len(self._SWMM_time_series_not_processed) if swmm_enabled else 0

        triton_total = n_total if triton_enabled else 0
        swmm_total = n_total if swmm_enabled else 0

        triton_processed = max(triton_total - triton_missing, 0)
        swmm_processed = max(swmm_total - swmm_missing, 0)

        processed_total = triton_processed + swmm_processed
        total_needed = triton_total + swmm_total
        proc_progress = processed_total / total_needed if total_needed else 0.0

        triton_proc_complete = triton_missing == 0 if triton_enabled else True
        swmm_proc_complete = swmm_missing == 0 if swmm_enabled else True
        proc_complete = triton_proc_complete and swmm_proc_complete

        proc_phase = PhaseStatus(
            name="processing",
            complete=proc_complete,
            progress=proc_progress,
            details={
                _triton_family.STATUS_KEY: (
                    f"{'✓' if triton_proc_complete else '✗'} TRITON outputs processed: "
                    f"{triton_processed}/{triton_total}"
                    if triton_enabled
                    else "✓ TRITON outputs processed: n/a"
                ),
                _swmm_family.STATUS_KEY: (
                    f"{'✓' if swmm_proc_complete else '✗'} SWMM outputs processed: {swmm_processed}/{swmm_total}"
                    if swmm_enabled
                    else "✓ SWMM outputs processed: n/a"
                ),
            },
        )

        # Check consolidation by its log marker:
        # `datatree_consolidation_complete` is the single canonical signal
        # for "consolidation has completed." No per-mode flat summary zarrs are
        # produced, so there is no other artifact to check instead.
        summaries_exist = (
            hasattr(self.log, "datatree_consolidation_complete")
            and self.log.datatree_consolidation_complete.get() is True
        )

        consol_details = {
            "datatree": (
                f"{'✓' if summaries_exist else '✗'} analysis_datatree.zarr "
                f"({'present' if summaries_exist else 'not yet built'})"
            )
        }

        consol_phase = PhaseStatus(
            name="consolidation",
            complete=summaries_exist,
            progress=1.0 if summaries_exist else 0.0,
            details=consol_details,
        )

        # Determine current phase and recommendation -- a pure function of the five
        # booleans (extracted so it is unit-testable fixture-free; see _recommendation_ladder).
        current, rec_mode, rec_text = _recommendation_ladder(
            setup_complete=setup_complete,
            all_prepared=all_prepared,
            all_run=all_run,
            proc_complete=proc_complete,
            summaries_exist=summaries_exist,
            n_not_prepared=len(not_prepared),
            n_not_run=len(not_run),
        )

        failed_scenarios, pending_scenarios = self._split_incomplete_scenarios()

        return WorkflowStatus(
            analysis_id=self.cfg_analysis.analysis_id,
            analysis_dir=self.analysis_paths.analysis_dir,
            setup=setup_phase,
            preparation=prep_phase,
            simulation=sim_phase,
            processing=proc_phase,
            consolidation=consol_phase,
            total_simulations=n_total,
            simulations_completed=n_run,
            simulations_failed=len(failed_scenarios),
            simulations_pending=len(pending_scenarios),
            current_phase=current,
            recommended_mode=rec_mode,
            recommendation=rec_text,
        )

    def submit_workflow(
        self,
        mode: Literal["local", "slurm", "auto"] = "auto",
        process_system_level_inputs: bool = False,
        overwrite_system_inputs: bool = False,
        run_setup_phase: bool = True,
        recompile_if_already_done_successfully: bool = False,
        prepare_scenarios: bool = True,
        overwrite_scenario_if_already_set_up: bool = False,
        rerun_swmm_hydro_if_outputs_exist: bool = False,
        process_timeseries: bool = True,
        which: Literal["TRITON", "SWMM", "both"] = "both",
        override_clear_raw: ClearRawValue | None = None,
        override_force_rerun: ForceRerunValue | None = None,
        compression_level: int = 5,
        pickup_where_leftoff: bool = False,
        debug: bool = False,
        wait_for_completion: bool = False,  # relevant for slurm jobs only
        dry_run: bool = False,
        verbose: bool = True,
        override_hpc_total_nodes: int | None = None,
        override_hpc_restart_times_simulate: int | None = None,
        override_hpc_restart_times_other: int | None = None,
        override_report_formats: list[str] | None = None,
        extra_sbatch_args: list[str] | None = None,
        snakemake_diagnostics: SnakemakeDiagnostics | None = None,
        override_live_driver: str | None = None,
    ) -> dict:
        """
        Submit workflow using Snakemake.

        The config's ``multi_sim_run_method`` chooses the execution path.
        ``1_job_many_srun_tasks`` submits a single SLURM job with multiple srun tasks
        inside, ``batch_job`` runs Snakemake in a tmux session that submits one SLURM job
        per rule, and ``local`` runs Snakemake locally or, with an explicit
        ``mode="slurm"``, through the SLURM executor. See ``mode``.

        Delegates to the sensitivity analysis's ``submit_workflow`` when
        ``toggle_sensitivity_analysis`` is True, and to ``SnakemakeWorkflowBuilder``
        otherwise.

        Parameters
        ----------
        mode : Literal["local", "slurm", "auto"]
            Execution mode, read only for a ``multi_sim_run_method="local"`` config.
            ``"auto"`` resolves from the config, never from SLURM environment
            variables. An explicit ``"local"`` or ``"slurm"`` passes through.
        process_system_level_inputs : bool
            If True, process system-level inputs for the DEM and Mannings in the setup phase
        overwrite_system_inputs : bool
            If True, overwrite existing system input files
        run_setup_phase : bool
            Compiles no solver, because no emitted setup rule carries a ``--compile-*`` flag, so
            the rule asserts the solver tier and avoids building the solver. In container
            mode the rule performs no such check, because the SIF carries the binary.
            The effect of the parameter
            depends on the path this facade dispatches to. On a non-sensitivity analysis the parameter and
            ``process_system_level_inputs`` together decide whether the setup rule
            invokes ``python -m hhemt.setup_workflow`` or only touches the completion
            flag. With ``toggle_sensitivity_analysis`` True the parameter is inert on the generated
            workflow, and the setup rule of the workflow is emitted per target regardless. On both paths
            ``run()`` lists ``"setup"`` in the ``phases_completed`` roll-up when this or
            ``process_system_level_inputs`` is True.
        recompile_if_already_done_successfully : bool
            Forwarded to the generated setup rule's ``hhemt.setup_workflow``
            invocation as ``--recompile-if-already-done``, where the flag has no reachable
            consumer. Each pass-down of that module to ``TRITONSWMM_system``
            sits behind an ``args.compile_*`` gate that no emitted rule sets. The
            parameter itself is NOT dead.
            ``TRITONSWMM_system.compile_TRITON_SWMM`` / ``compile_TRITON_only`` /
            ``compile_SWMM`` each read the parameter, but only when called directly, never
            through this workflow.
        prepare_scenarios : bool
            If True, each simulation prepares the scenario before running
        overwrite_scenario_if_already_set_up : bool
            If True, overwrite existing scenarios
        rerun_swmm_hydro_if_outputs_exist : bool
            If True, rerun SWMM hydrology model even if outputs exist
        process_timeseries : bool
            If True, process timeseries outputs after each simulation
        which : Literal["TRITON", "SWMM", "both"]
            The outputs to process, used only if process_timeseries=True
        override_clear_raw : ClearRawValue | None
            Overrides ``cfg_analysis.clear_raw`` at runtime. The default ``None``
            reads from YAML. Concrete values follow the override-prefix convention.
        compression_level : int
            Compression level from 0 to 9 for output files
        pickup_where_leftoff : bool
            If True, resume simulations from last checkpoint
        debug : bool
            The run's ``--debug`` flag, threaded to the workflow builder. The builder emits
            ``--debug`` on every run-simulation rule shell. Today the flag has one effect. A coupled
            clean start keeps the snapshot files of the previous run and skips their removal.
        wait_for_completion : bool
            If True, wait for workflow completion, relevant for slurm jobs only
        dry_run : bool
            If True, only perform a dry run and return that result
        verbose : bool
            If True, print progress messages
        override_hpc_total_nodes : int | None
            If set, overrides `hpc_total_nodes` in the generated SBATCH script without
            mutating the config. Valid only with `multi_sim_run_method="1_job_many_srun_tasks"`.
        override_force_rerun, override_hpc_restart_times_simulate, override_hpc_restart_times_other
            As documented on ``run()``. The method passes them through.
        override_report_formats, extra_sbatch_args, snakemake_diagnostics, override_live_driver
            As documented on ``run()``. The method passes them through.

        Returns
        -------
        dict
            Status dictionary with keys:
            - ``success`` as bool, set when the workflow succeeded
            - ``mode`` as str, the mode that the builder that ran returns, such as "local",
              "slurm", "batch_job", "single_job", or "tmux"
            - ``snakefile_path`` as Path, the path to the generated Snakefile
            - ``job_id`` as str or None, the job ID for slurm mode only
            - ``message`` as str, the status message
        """
        self._refuse_undefined_inflow_nodes()
        self._refuse_invalid_coupling_declaration()
        self._refuse_coupled_system_with_no_coupling_candidate()
        self._refuse_coupling_nodes_outside_triton_grid(overwrite_system_inputs=overwrite_system_inputs)
        self._refuse_coupling_nodes_in_covered_cells(overwrite_system_inputs=overwrite_system_inputs)
        self._refuse_coupling_the_triton_build_would_not_read()
        self._refuse_manhole_table_mismatch()

        # Login-node preflight: refuse any analysis path a compute node cannot see.
        # Refuse BEFORE anything is stamped, written or
        # deleted: under a slurm locus every rule reads these paths from a compute
        # node, and a node-local one costs the whole allocation. `mode` here is the
        # RESOLVED locus when run() delegated (analysis.py resolves it and passes it
        # as `mode`), and "auto" when a caller reached this facade directly.
        assert_configs_visible_cross_node(
            self._system.cfg_system,
            self.cfg_analysis,
            {
                "--system-config": self._system.system_config_yaml,
                "--analysis-config": self.analysis_config_yaml,
                "--hpc-system-config": self.hpc_system_config_yaml,
            },
            mode=mode,
        )

        # Stamp _version.json at LAYOUT_VERSION on first materialization (a lazy
        # stamp: written by the first run or submit, not at construction). Idempotent
        # under concurrent writers.
        from hhemt.version_migration import LAYOUT_VERSION
        from hhemt.version_migration.state import stamp_new_target

        stamp_new_target(self.analysis_paths.analysis_dir, LAYOUT_VERSION)

        # Surface the zero-progress-resume foot-gun
        # before launch. Fires only when actually resuming in an
        # HPC mode with a per-sim walltime set; run() reaches here via delegation,
        # so this single site covers both run() and direct submit_workflow() callers.
        self._warn_resume_zero_progress(pickup_where_leftoff)

        # Driver-start orchestrator-liveness claim, which the reprocess concurrency
        # gate reads. _acquire_submit_driver_claim gates and claims in one step: it
        # refuses when another live driver already holds the analysis (a second run()
        # stacking on a live one clobbered the Snakefile when this path only wrote),
        # writes this driver's sentinel, and returns its driver_id.
        #
        # It returns None on a DRY RUN and writes nothing. A dry run submits nothing
        # and produces no zarr, and its sentinel would never be enriched with a job id
        # or tmux session, so the gate would hold it as UNKNOWN until the mtime-age
        # fail-safe (_max_plausible_job_lifetime_min) expired, blocking reprocess on a
        # rehearsal that never ran. A None _driver_id means "this frame owns no
        # sentinel", which the removal and enrichment below honour.
        #
        # Skipped on a sensitivity analysis: run() delegates below to
        # self.sensitivity.submit_workflow, which owns the primary-keyed claim on this
        # same analysis_dir. A claim taken here would run first, so that later claim
        # would find this frame's live sentinel and refuse the run.
        # Stale Snakemake locks from a killed driver would stop the lock check inside the
        # builder with "stdin is not a TTY (batch submission)". Unlock them here, and only
        # while no live driver holds the directory. This runs BEFORE the claim below: the
        # claim writes this driver's own sentinel, which the gate would read as a live driver.
        self._unlock_stale_snakemake_locks_when_no_driver_is_live(
            dry_run=dry_run, verbose=verbose, override_live_driver=override_live_driver
        )

        _driver_id = None
        _eff_mode = self.cfg_analysis.multi_sim_run_method
        if not self.cfg_analysis.toggle_sensitivity_analysis:
            _driver_id = self._workflow_builder._acquire_submit_driver_claim(
                self.analysis_paths.analysis_dir,
                workflow_submission_mode=_eff_mode,
                dry_run=dry_run,
                override_live_driver=override_live_driver,
            )

        try:
            # Force-rerun pre-delete, a login-node step: resolve, validate and delete BEFORE
            # Snakemake plans the DAG, so the mtime-input triggers cascade the re-fire.
            # `dry_run=dry_run` is threaded rather than used to skip the call, unlike
            # `reprocess`'s `if not dry_run:` wrapper: this path has no
            # `_invalidate_downstream_flags`, so skipping the whole call would leave a
            # simulate/process/consolidate-floor dry run with nothing invalidated and an empty
            # "nothing to do" DAG -- a preview of nothing. So the flag deletion still runs on
            # a dry run, while the destructive members -- the render-stage figure deletion,
            # the processing-log clear and the chapter-set deletion -- each skip themselves
            # at their own site.
            # Build-stamp reconciliation MUST precede the pre-delete: it can replace the
            # force-rerun value, and _apply_force_rerun is what acts on it.
            override_force_rerun = self._reconcile_build_stamp_force(
                override_force_rerun, dry_run=dry_run, override_clear_raw=override_clear_raw, for_reprocess=False
            )
            override_force_rerun = self._reconcile_report_settings_force(
                override_force_rerun,
                settings_cfg=getattr(self, "_run_entry_report_cfg", None) or self.cfg_analysis.report,
                dry_run=dry_run,
            )
            if not self.cfg_analysis.toggle_sensitivity_analysis:
                self._apply_force_rerun(
                    override_force_rerun,
                    dry_run=dry_run,
                    override_clear_raw=override_clear_raw,
                    for_reprocess=False,
                )

            # Fold the six kept override_* kwargs into one carrier at this facade
            # boundary; the builder and sensitivity layers take only the carrier.
            from .orchestration import RunOverrides

            overrides = RunOverrides(
                live_driver=override_live_driver,
                clear_raw=override_clear_raw,
                force_rerun=override_force_rerun,
                hpc_total_nodes=override_hpc_total_nodes,
                hpc_restart_times_simulate=override_hpc_restart_times_simulate,
                hpc_restart_times_other=override_hpc_restart_times_other,
            )

            if self.cfg_analysis.toggle_sensitivity_analysis:
                result = self.sensitivity.submit_workflow(
                    mode=mode,
                    process_system_level_inputs=process_system_level_inputs,
                    overwrite_system_inputs=overwrite_system_inputs,
                    run_setup_phase=run_setup_phase,
                    recompile_if_already_done_successfully=recompile_if_already_done_successfully,
                    prepare_scenarios=prepare_scenarios,
                    overwrite_scenario_if_already_set_up=overwrite_scenario_if_already_set_up,
                    rerun_swmm_hydro_if_outputs_exist=rerun_swmm_hydro_if_outputs_exist,
                    process_timeseries=process_timeseries,
                    which=which,
                    compression_level=compression_level,
                    pickup_where_leftoff=pickup_where_leftoff,
                    debug=debug,
                    wait_for_completion=wait_for_completion,
                    dry_run=dry_run,
                    verbose=verbose,
                    overrides=overrides,
                    override_report_formats=override_report_formats,
                    extra_sbatch_args=extra_sbatch_args,
                    snakemake_diagnostics=snakemake_diagnostics,
                )
            else:
                # NOTE: override_force_rerun is NOT threaded into the inner builder
                # — the pre-delete already happened at this layer
                # (self._apply_force_rerun above) and the builder's
                # submit_workflow does not need a runtime force-rerun parameter.
                if pickup_where_leftoff:
                    # Scenario-set-change invalidation (multi_sim resume). The toolkit
                    # uses --rerun-triggers mtime only (workflow.py), so a present
                    # e_consolidate_complete.flag short-circuits the missing-intermediate
                    # demand for an ADDED scenario's prepare->run->process->consolidate
                    # chain (the per-sim plot rules, enumerated over the full SIM_IDS,
                    # would then fire and crash reading the un-prepared hydraulics.inp).
                    # Mirror the sensitivity path's scenario-set-change invalidation:
                    # when the config event-id set differs from the on-disk prepared set,
                    # delete the analysis-level consolidate flag so consolidate re-demands
                    # its full SIM_IDS input expand, and delete orphan per-event flags for
                    # events no longer in the config.
                    self._invalidate_consolidate_flag_on_scenario_set_change()
                result = self._workflow_builder.submit_workflow(
                    mode=mode,
                    process_system_level_inputs=process_system_level_inputs,
                    overwrite_system_inputs=overwrite_system_inputs,
                    run_setup_phase=run_setup_phase,
                    recompile_if_already_done_successfully=recompile_if_already_done_successfully,
                    prepare_scenarios=prepare_scenarios,
                    overwrite_scenario_if_already_set_up=overwrite_scenario_if_already_set_up,
                    rerun_swmm_hydro_if_outputs_exist=rerun_swmm_hydro_if_outputs_exist,
                    process_timeseries=process_timeseries,
                    which=which,
                    compression_level=compression_level,
                    pickup_where_leftoff=pickup_where_leftoff,
                    debug=debug,
                    wait_for_completion=wait_for_completion,
                    dry_run=dry_run,
                    verbose=verbose,
                    overrides=overrides,
                    override_report_formats=override_report_formats,
                    extra_sbatch_args=extra_sbatch_args,
                    snakemake_diagnostics=snakemake_diagnostics,
                )

            if dry_run and result.get("success"):
                snakemake_logfile = result.get("snakemake_logfile")
                if snakemake_logfile is not None:
                    report_path = generate_dry_run_report_markdown(
                        snakemake_logfile=Path(snakemake_logfile),
                        analysis_dir=self.analysis_paths.analysis_dir,
                        verbose=verbose,
                    )
                    result["dry_run_report_markdown"] = report_path
        finally:
            # Blocking-local drivers (this Python process WAS the driver and the
            # builder call blocked to completion) remove the sentinel on return;
            # detached drivers leave a durable sentinel reclaimed by the gate's
            # liveness probes. Only the local arm removes here.
            if _driver_id is not None and _eff_mode == "local":
                _osent.remove_orchestrator_sentinel(self.analysis_paths.analysis_dir, _driver_id)

        # Detached drivers: enrich (persist, do not remove) with the driver's
        # slurm_jobid (single-job) / tmux_session_name (batch_job) so the gate's
        # sacct/tmux arms can probe it. Skipped for sensitivity runs (_driver_id
        # is None — the sensitivity-primary submit owns its own sentinel).
        if _driver_id is not None and _eff_mode != "local" and isinstance(result, dict):
            _osent.enrich_orchestrator_sentinel(
                self.analysis_paths.analysis_dir,
                driver_id=_driver_id,
                slurm_jobid=result.get("job_id"),
                tmux_session_name=result.get("session_name"),
            )

        return result

    def reprocess(
        self,
        start_with: "Literal['process','consolidate','render']" = "consolidate",
        execution_mode: "Literal['auto','local','slurm']" = "auto",
        which: "Literal['TRITON','SWMM','both']" = "both",
        *,
        regenerate_existing: bool = False,
        delete_via_slurm: bool | None = None,
        override_clear_raw: ClearRawValue | None = "none",
        override_force_rerun: ForceRerunValue | None = None,
        verbose: bool = True,
        dry_run: bool = False,
        prune_settled_markers: bool = True,
        override_report_formats: list[Literal["html", "zip"]] | None = None,
    ) -> dict:
        """Re-run downstream stages against existing sim outputs.

        Re-runs processing / consolidation / plotting / report rendering
        without re-running the simulation rules. Runs the submission
        reconciliation guard against ``_status/_submitted/`` before
        submitting, so a parallel live sim driver is never double-submitted.
        Emits a scope-limited Snakefile at
        ``{analysis_dir}/Snakefile.reprocess`` and runs that Snakefile against the shared
        ``.snakemake/`` with ``--nolock``. The ``_status/_orchestrator/``
        liveness gate, and not the Snakemake lock, prevents collision with a live
        orchestration driver.

        Parameters
        ----------
        start_with
            Stage to re-fire from. ``"consolidate"`` is the common case. With
            ``regenerate_existing=False``, the default, the consolidated zarr
            is left in place and consolidation stays inert. The report is
            re-rendered against the existing zarr. Pass
            ``regenerate_existing=True`` to delete the consolidate flag and
            the zarr and rebuild them. The rebuild also re-emits
            ``ro-crate-metadata.json``. A sensitivity-toggled analysis
            dispatches to ``TRITONSWMM_sensitivity_analysis.reprocess``,
            whose ``start_with`` entry describes the flag handling of that class.
        execution_mode
            The default ``"auto"`` resolves the locus from ``multi_sim_run_method``, never
            from SLURM environment variables. ``"local"`` and ``"slurm"`` force the mode.
        which
            One of ``"both"``, ``"TRITON"``, or ``"SWMM"``, with ``"both"`` as the default. The value passes through
            to ``rule consolidate``'s ``--which`` flag.
        regenerate_existing
            **Default False.** When False, reprocess regenerates ONLY report +
            plot artifacts against the EXISTING consolidated zarr, with no zarr
            deletion and no DU restamp walk. When True, the destructive
            delete-and-rebuild runs. A plain reprocess-only toggle that is NOT
            ``override_``-prefixed, because the toggle bridges no config field and is meaningless on
            ``run()``. Matches the ``prune_settled_markers`` plain-bool
            precedent.
        delete_via_slurm
            **The default None auto-resolves.** The opt-in deletion routes through
            the SLURM ``analysis.delete()`` architecture iff
            ``multi_sim_run_method`` is an HPC mode, ``batch_job`` or
            ``1_job_many_srun_tasks``. ``local`` routes to the in-process ``fast_rmtree``.
            Pass ``True`` or ``False`` to force. The CLI exposes
            ``--delete-via-slurm/--no-delete-via-slurm``.
        override_clear_raw
            **Hard-default "none"** to preserve historic ``reprocess`` semantics,
            so reprocess never auto-clears unless the caller explicitly opts in.
            Pass ``None`` to read ``cfg_analysis.clear_raw``. Pass ``"all"``,
            ``"none"``, or a list of model types to override. When the resolved
            value is anything other than ``"none"``, both guards must pass.
            The first guard requires the ``c_run_*`` flag of every enabled sim to exist,
            so no never-started sim passes. The second guard requires that no ``_status/_submitted/`` sentinel
            be present, so neither an in-flight sim nor a just-died sim passes. Both exist because
            clearing raw outputs deletes the checkpoint and per-checkpoint
            performance files a sim that may still resume needs.
        verbose
            If True, print progress messages.
        dry_run
            If True, runs ``snakemake --dry-run`` only.
        prune_settled_markers
            When True, the default, the method prunes the settled ``_status/_completed`` markers and the
            ``_status/_failed`` markers whose ``_submitted/`` sibling is
            gone, at the primary ``_status/`` level before submitting. Opt-out.
            Mirrors ``run()``. Inert hygiene, and the step leaves reconcile
            correctness unchanged.

        Returns
        -------
        dict
            Status dictionary from
            :meth:`SnakemakeWorkflowBuilder.submit_reprocess_workflow`.

        Raises
        ------
        ConfigurationError
            When the resolved ``clear_raw`` would clear and either guard fails.
        """
        # Login-node preflight of config visibility, reprocess entry. FIRST statement by necessity:
        # reprocess DESTROYS before it submits (flags and report artifacts on every
        # invocation; the consolidated zarr under regenerate_existing), so a refusal
        # below this point would refuse to rebuild a report it had already deleted --
        # the same failure that hoisted the orchestrator-liveness claim. This facade
        # spells the locus parameter `execution_mode`; submit_workflow spells it `mode`.
        assert_configs_visible_cross_node(
            self._system.cfg_system,
            self.cfg_analysis,
            {
                "--system-config": self._system.system_config_yaml,
                "--analysis-config": self.analysis_config_yaml,
                "--hpc-system-config": self.hpc_system_config_yaml,
            },
            mode=execution_mode,
        )
        resolved_clear_raw = override_clear_raw if override_clear_raw is not None else self.cfg_analysis.clear_raw
        # True iff the resolved value would trigger any cleanup for any model.
        would_clear = resolved_clear_raw != "none"
        # Lazy-stamp _version.json at LAYOUT_VERSION (mirroring
        # run() and submit_workflow). Idempotent under concurrent writers and
        # at a matching version. It does NOT relabel and it does NOT guess:
        # mode="fresh" raises LayoutVersionError on BOTH of its refusal arms --
        # a record stating a DIFFERENT version (current=that version), and an
        # ABSENT record over a tree carrying migratable content (current=-1),
        # which is the arm a legacy unstamped analysis hits. Only a tree with
        # no record AND no migratable content is stamped here. Migrating is an
        # explicit operator act and no execution facade may perform one as a
        # side effect. Sited above every destructive step below so a refusal
        # cannot land after an artifact has already been deleted.
        from hhemt.version_migration import LAYOUT_VERSION
        from hhemt.version_migration.state import stamp_new_target

        from .exceptions import ConfigurationError

        # A re-process renders with the analysis config's report settings, so forget any
        # an earlier run() in this process left on the object, before anything reads them.
        self._reset_run_report_settings()

        stamp_new_target(self.analysis_paths.analysis_dir, LAYOUT_VERSION)

        # Prune settled _status markers (opt-out) — inert hygiene, mirrors run().
        self._run_settled_marker_prune_gate(
            prune_settled_markers=prune_settled_markers, dry_run=dry_run, verbose=verbose
        )

        # Dispatch to the sensitivity-primary reprocess path for sensitivity-toggled
        # analyses. The non-sensitivity reprocess generator emits a `rule consolidate`
        # that consumes from `analysis_dir/sims/`, which for sensitivity layouts does
        # not exist — sims live under `members/member_*/sims/`. The sensitivity-primary
        # generator (SensitivityAnalysisWorkflowBuilder.generate_reprocess_master_snakefile_content)
        # emits per-member consolidate rules + a experiment_consolidation rule that consume
        # from the correct paths. Pattern mirrors this class's sensitivity-dispatching
        # status properties (e.g. _scenarios_not_created) and the bundle CLI's own
        # toggle_sensitivity_analysis dispatch (bundle_command in cli.py).
        if self.cfg_analysis.toggle_sensitivity_analysis:
            if would_clear:
                raise ConfigurationError(
                    field="override_clear_raw",
                    message=(
                        "TRITONSWMM_analysis.reprocess does not support clearing raw outputs "
                        "for sensitivity-toggled analyses (resolved clear_raw="
                        f"{resolved_clear_raw!r}). The sensitivity-primary reprocess "
                        "path deliberately omits the clear-raw gate (see "
                        "TRITONSWMM_sensitivity_analysis.reprocess docstring). Invoke "
                        "self.sensitivity.reprocess(...) directly with explicit member_ids if "
                        "raw-output clearing is required."
                    ),
                    config_path=str(self.analysis_config_yaml),
                )
            # Primary-level in-flight guard — refuse processed-output
            # deletion while live workers may be re-writing the primary analysis's
            # processed dirs. Mirrors the non-sensitivity guard below. It reads the
            # primary's _status/_submitted/ only, not each member's; refusing on primary
            # presence is the conservative choice.)
            if start_with == "process" and regenerate_existing and not dry_run:
                submitted_dir = self.analysis_paths.analysis_dir / "_status" / "_submitted"
                if submitted_dir.exists() and any(submitted_dir.glob("*.json")):
                    raise ConfigurationError(
                        field="regenerate_existing",
                        message=(
                            "reprocess refuses processed-output deletion "
                            "(start_with='process', regenerate_existing=True) while "
                            "_submitted/ sentinels are present in the sensitivity primary "
                            "_status/ — simulations may still be in flight or recently "
                            "died and could be re-writing the same processed/ directories. "
                            "Run the reconciliation guard or `scancel` outstanding jobs first."
                        ),
                        config_path=str(self.analysis_config_yaml),
                    )
            return self.sensitivity.reprocess(
                start_with=start_with,
                execution_mode=execution_mode,
                which=which,
                regenerate_existing=regenerate_existing,
                delete_via_slurm=delete_via_slurm,
                override_force_rerun=override_force_rerun,
                verbose=verbose,
                dry_run=dry_run,
                override_report_formats=override_report_formats,
            )

        if would_clear:
            # Guard (a): every enabled sim must have a c_run_* flag.
            if not self._all_sim_flags_present():
                raise ConfigurationError(
                    field="override_clear_raw",
                    message=(
                        "reprocess refuses raw-output clearing while c_run_* flags are absent "
                        f"(resolved clear_raw={resolved_clear_raw!r}; some sims have not completed). "
                        "Raw outputs are cleared only after every simulation has completed."
                    ),
                    config_path=str(self.analysis_config_yaml),
                )
            # Guard (b): no in-flight or unreconciled _submitted/ sentinel.
            submitted_dir = self.analysis_paths.analysis_dir / "_status" / "_submitted"
            if submitted_dir.exists() and any(submitted_dir.glob("*.json")):
                raise ConfigurationError(
                    field="override_clear_raw",
                    message=(
                        "reprocess refuses raw-output clearing while _submitted/ sentinels are present "
                        f"(resolved clear_raw={resolved_clear_raw!r}; simulations may still be in flight "
                        "or recently died). Run the Phase-1 reconciliation guard or `scancel` outstanding "
                        "jobs first."
                    ),
                    config_path=str(self.analysis_config_yaml),
                )

        # Orchestrator-liveness CLAIM — hoisted ahead of every destructive step
        # below. Until 2026-08-16 the gate lived inside
        # submit_reprocess_workflow (workflow.py), i.e. AFTER
        # _invalidate_downstream_flags had already unlinked
        # analysis_report.{html,zip} and the report-feeding plots, so a REFUSED
        # reprocess destroyed the artifact it was refusing to rebuild
        # (measured on the UVA benchmarking_cpu_uva experiment: report deleted, then
        # rc=1). Gate and self-sentinel write are one step: hoisting the
        # read-only gate alone would leave the refusal reachable after
        # destruction whenever another driver appears in the (minutes-long)
        # window before the builder's own claim. Returns None on dry_run, in
        # which case the builder gates as before. Placed AFTER the sensitivity
        # dispatch above so exactly one frame claims per invocation.
        _reprocess_claim = self._workflow_builder._acquire_reprocess_driver_claim(dry_run=dry_run)

        # Reprocess overrides 1_job_many_srun_tasks → batch_job at submission
        # time. 1_job_many_srun_tasks reserves an exclusive multi-node SLURM
        # allocation that the downstream-only reprocess does not need, and the
        # method cannot decouple driver-cancel from job-cancel. The override is local — the analysis's
        # original cfg_analysis.multi_sim_run_method is not mutated.
        effective_method: str | None = None
        if self.cfg_analysis.multi_sim_run_method == "1_job_many_srun_tasks":
            effective_method = "batch_job"
            if verbose:
                print(
                    "[reprocess] NOTE: 1_job_many_srun_tasks reprocess overridden to "
                    "batch_job (per-rule sbatch). The original analysis_config is unchanged.",
                    flush=True,
                )

        # Opt-in processed-output deletion (rebuild-from-raw). Refuse while
        # live sim workers may be re-writing the same processed/ dir — mirrors
        # the clear-raw in-flight guard (Guard (b) above). reprocess
        # coexists with live workers generally, but DELETING the artifact a live
        # worker is writing is unsafe.
        if start_with == "process" and regenerate_existing and not dry_run:
            submitted_dir = self.analysis_paths.analysis_dir / "_status" / "_submitted"
            if submitted_dir.exists() and any(submitted_dir.glob("*.json")):
                raise ConfigurationError(
                    field="regenerate_existing",
                    message=(
                        "reprocess refuses processed-output deletion "
                        "(start_with='process', regenerate_existing=True) while "
                        "_submitted/ sentinels are present — simulations may still be "
                        "in flight or recently died and could be re-writing the same "
                        "processed/ directories. Run the reconciliation guard or "
                        "`scancel` outstanding jobs first."
                    ),
                    config_path=str(self.analysis_config_yaml),
                )

        # Delete routing — computed ONCE; shared by both deletion sites. None
        # auto-resolves to slurm-offload on HPC modes.
        _hpc = self.cfg_analysis.multi_sim_run_method in ("batch_job", "1_job_many_srun_tasks")
        _resolved_delete_via_slurm = _hpc if delete_via_slurm is None else delete_via_slurm
        # An explicit execution_mode="local" from the caller must not be silently
        # overridden by the config's multi_sim_run_method — parity with the
        # sensitivity twin (TRITONSWMM_sensitivity_analysis.reprocess, landed 2026-07-20).
        # Both paths are reached by the SAME `hhemt reprocess` CLI invocation via
        # the toggle_sensitivity_analysis dispatch above, so a divergence
        # here is user-visible. execution_mode="auto" preserves the prior routing.
        route_delete_via_slurm = (
            regenerate_existing and _resolved_delete_via_slurm and not dry_run and _hpc and execution_mode != "local"
        )
        # Divergence self-heal — fires on the process path REGARDLESS of
        # regenerate_existing. Reconciles d_process flag + per-model
        # processing_log against on-disk summary presence: where a flag survives
        # but the enabled-model summary set is absent (as an earlier
        # regenerate_existing=True run can leave it), unlink the flag + clear the
        # log so the reprocess generator's emit gate (`start_with == "process" and not
        # d_process_path.exists()`) re-emits the process rule and
        # _already_written, which reads that log rather than the file, lets it
        # write. No-op when every enabled summary is present (healthy analysis).
        if start_with == "process":
            _removed_events = self._removed_event_ids()
            if _removed_events:
                self._refuse_process_stage_of_removed(_removed_events, field="start_with")
        if start_with == "process" and not dry_run:
            _reconciled = self._reconcile_stale_process_flags_against_summaries()
            self._assert_reprocess_rebuild_sources_present(_reconciled)
        if route_delete_via_slurm:
            # ONE scoped reprocess-delete workflow handles BOTH the consolidated
            # zarr(s) AND (start_with=='process') the per-scenario processed/ dirs.
            # The result was previously DISCARDED, so a delete workflow that failed
            # (or ran zero rules) was indistinguishable from success. That is not
            # merely unreported: consolidate_to_datatree early-returns when its reuse
            # terms hold — among them the zarr .exists(), log.datatree_consolidation_complete
            # is True and the inputs fingerprint matches — and the delete
            # runner never clears that log field — so a surviving zarr is silently
            # re-published as if rebuilt. regenerate_existing invalidates by DELETION;
            # if the deletion did not happen the flag is a lie. Parity with the
            # sensitivity twin (TRITONSWMM_sensitivity_analysis.reprocess, landed 2026-07-20).
            _del_result = self._workflow_builder.submit_reprocess_delete_workflow(
                start_with=start_with,
                override_in_flight=False,
            )
            if not _del_result.get("success", False):
                from hhemt.exceptions import WorkflowError

                raise WorkflowError(
                    phase="reprocess-delete",
                    return_code=_del_result.get("returncode", -1),
                    stderr=(
                        "regenerate_existing=True requested a scoped reprocess-delete "
                        "workflow, but it did not complete successfully. The consolidated "
                        "tree was NOT invalidated, so continuing would silently "
                        "re-consolidate stale artifacts. See "
                        f"{_del_result.get('snakemake_logfile')} for the workflow-level log. "
                        "Per-rule stderr for each failed delete job is written to "
                        "{analysis_dir}/logs/delete_reprocess/<rule>.log — this capture is "
                        "executor-independent and is present whether the rules ran locally "
                        "or on SLURM. Re-run with delete_via_slurm=False to delete "
                        "in-process instead."
                    ),
                )
        # Invalidate from start_with onward — deletes the upstream flag/artifact
        # that triggers Snakemake's mtime-driven re-fire: it deletes flags and
        # relies on the generator's baked overwrite.
        # On dry_run, the flag deletion and the report-shell unlink
        # (analysis_report.html, analysis_report.zip) still happen: they are the
        # cheap, rerun-recreated triggers that make the --dry-run DAG meaningful.
        # The consolidated-zarr deletion, the DU accounting and every figure
        # deletion are skipped, because a dry run must not destroy what it
        # previews. Pinned in part: the figures and the report shell by
        # tests/test_reprocess_rebuild_invalidation.py::
        # test_a_dry_run_reprocess_spares_every_figure_and_still_drops_the_report_shell,
        # and the DU accounting by tests/test_du_dry_run_gate.py; no test pins the zarr or flag halves.
        self._invalidate_downstream_flags(
            start_with,
            regenerate_existing=regenerate_existing,
            dry_run=dry_run,
            skip_destructive_delete=route_delete_via_slurm,
        )

        # Force-rerun pre-delete (login-node responsibility). Resolve +
        # validate + delete BEFORE Snakemake plans the reprocess DAG. Skipped on dry_run —
        # it deletes flags and clears per-scenario processing-log records,
        # both filesystem mutations that the dry-run no-destructive-mutation
        # contract forbids.
        if not dry_run:
            # Same reconciliation as the submit_workflow site. `dry_run=False` is correct
            # and not a shortcut: this statement is already inside `if not dry_run:`.
            # The reprocess Snakefile's generator reads the config's clear-raw alone, so
            # for_reprocess=True makes the stems follow it and no override is passed.
            override_force_rerun = self._reconcile_build_stamp_force(
                override_force_rerun, dry_run=False, override_clear_raw=None, for_reprocess=True
            )
            override_force_rerun = self._reconcile_report_settings_force(override_force_rerun, dry_run=False)
            self._apply_force_rerun(override_force_rerun, override_clear_raw=None, for_reprocess=True)

        # Processed-output deletion. The per-model PROCESSING-LOG
        # clear (what makes _already_written return False) is CHEAP
        # (per-scenario JSON rewrites, no GPFS tree walk) and MUST run on
        # both routes: the SLURM runner deletes processed/ but never clears
        # log_{model_type}.json, so without this the rebuilt process rule
        # would emit but _already_written would skip every _export_* write.
        # The HEAVY processed/+zarr fast_rmtree stays SLURM-routed.
        if route_delete_via_slurm:
            # SLURM deleted the artifacts; clear only the per-model log here.
            if start_with == "process" and regenerate_existing and not dry_run:
                from hhemt.workflow import ResolvedForceRerunSpec

                self._invalidate_processing_log_for_force_rerun(
                    ResolvedForceRerunSpec(
                        scope="all", tokens=(), stage="simulate", models=tuple(self._get_enabled_model_types())
                    )
                )
        else:
            self._delete_processed_outputs_for_reprocess(
                start_with, regenerate_existing=regenerate_existing, dry_run=dry_run
            )

        # Delegate to the workflow builder. The submit method writes the
        # reprocess Snakefile and orchestrates the snakemake invocation with
        # `--snakefile Snakefile.reprocess --rerun-triggers mtime --nolock`
        # against the shared analysis_dir/.snakemake/; the
        # _status/_orchestrator/ liveness gate is the concurrency authority.
        result = self._workflow_builder.submit_reprocess_workflow(
            start_with=start_with,
            execution_mode=execution_mode,
            multi_sim_run_method_override=effective_method,
            claimed_driver_id=_reprocess_claim,
            dry_run=dry_run,
            verbose=verbose,
            override_report_formats=override_report_formats,
        )
        return result

    def delete(
        self,
        override_in_flight: bool = False,
        *,
        override_multi_sim_run_method: Literal["local", "batch_job", "1_job_many_srun_tasks"] | None = None,
    ) -> None:
        """Distributed Snakemake workflow that deletes the entire analysis_dir.

        Refuses by default when ``_status/_submitted/*.json`` sentinels
        indicate live SLURM jobs. Pass ``override_in_flight=True`` to bypass
        the guard.

        Mirrors the dispatch pattern that ``reprocess`` uses. Sensitivity-toggled
        analyses dispatch to
        ``TRITONSWMM_sensitivity_analysis.delete``.

        ``override_multi_sim_run_method``, when given, replaces the configured
        ``multi_sim_run_method`` for this delete's submission only. If any expected
        per-rule completion sentinel is missing after the workflow, the directory is
        preserved for debugging and never removed.
        """
        if self.cfg_analysis.toggle_sensitivity_analysis:
            return self.sensitivity.delete(
                override_in_flight=override_in_flight,
                override_multi_sim_run_method=override_multi_sim_run_method,
            )

        analysis_dir = self.analysis_paths.analysis_dir

        # 1. Clear any stale sentinels from a prior failed delete attempt.
        # Without this, the post-check at step 3 could falsely pass on a
        # half-completed previous delete and fast_rmtree a partially-deleted
        # tree.
        stale_dir = analysis_dir / "_status" / "_deleting"
        if stale_dir.exists():
            # EXEMPT-DU: status-dir-cleanup
            fast_rmtree(stale_dir)

        # 2. Submit the distributed delete workflow. The workflow builder's
        # _pre_delete_guards (live-sentinel refusal + scoped lock-check) runs
        # inside submit_delete_workflow; orchestrator does not invoke it
        # directly.
        self._workflow_builder.submit_delete_workflow(
            override_in_flight=override_in_flight,
            override_multi_sim_run_method=override_multi_sim_run_method,
        )

        # 3. Verify all expected sentinels present; remove analysis_dir atomically.
        expected = self._enumerate_expected_delete_sentinels()
        deleting_dir = analysis_dir / "_status" / "_deleting"
        actual = set(deleting_dir.glob("*.flag")) if deleting_dir.exists() else set()
        missing = expected - actual
        if missing:
            print(
                f"[delete] {len(missing)} per-rule sentinels missing — preserving analysis_dir for debugging.",
                flush=True,
            )
            print(f"[delete] missing: {sorted(p.name for p in missing)}", flush=True)
            return
        print(
            f"[delete] all {len(expected)} per-rule sentinels present — removing analysis_dir.",
            flush=True,
        )
        # EXEMPT-DU: full-analysis-root-wipe
        fast_rmtree(analysis_dir)

    def _enumerate_expected_delete_sentinels(self) -> set[Path]:
        """Compute the set of ``_status/_deleting/*.flag`` paths the delete
        workflow will produce on full success.

        One per scenario for regular analyses (sensitivity-primary analyses
        delegate to :meth:`TRITONSWMM_sensitivity_analysis._enumerate_expected_delete_sentinels`
        before reaching this method); plus one for the consolidation rule.
        """
        from hhemt.scenario import compute_event_id_slug

        delete_dir = self.analysis_paths.analysis_dir / "_status" / "_deleting"
        expected = {delete_dir / "analysis_consolidation.flag"}
        for i in range(len(self.df_sims)):
            event_id = compute_event_id_slug(self._retrieve_weather_indexer_using_integer_index(i))
            expected.add(delete_dir / f"scenario_evt-{event_id}.flag")
        return expected

    def _all_sim_flags_present(self) -> bool:
        """True iff every planned sim's completion flag exists.

        Used as the *flag-presence* component of the ``override_clear_raw``
        guard; the sentinel-presence component (in-flight detection) is
        checked separately at the :meth:`reprocess` call site.

        Enumeration contract
        --------------------
        The pairs come from the ONE run plan (ADR-4, DR-12) and the flag name from
        :meth:`RunPlan.all_sim_flags`, so this guard spells neither. It asks for every
        adapter of the plan over EVERY scenario the analysis holds, removed scenarios
        included: a removed scenario keeps its flag on disk until consolidation finishes
        the removal, and this guard refusing on a missing one is the base reading D24 (g)
        states.

        For a sensitivity primary analysis: returns False without enumerating
        the members' flags, so the guard refuses rather than admits a false
        positive. ``reprocess`` refuses raw-output clearing on a sensitivity
        analysis before it would reach this method.

        Returns True only if every expected flag exists. Missing → False.
        Does NOT consult ``_submitted/`` sentinels; that signal is the
        in-flight guard layered on top of this method at the
        :meth:`reprocess` call site.
        """
        # Non-sensitivity path only; this method does not enumerate member flags (sensitivity
        # paths are handled by TRITONSWMM_sensitivity_analysis.reprocess).
        if getattr(self.cfg_analysis, "toggle_sensitivity_analysis", False):
            # Conservatively return False on a sensitivity primary so the guard
            # short-circuits rather than admitting a false-positive.
            return False

        plan = run_plan(self)
        if not plan.adapter_keys:
            return False  # No models enabled — nothing to attest.

        analysis_dir = self.analysis_paths.analysis_dir
        return all((analysis_dir / flag).exists() for flag in plan.all_sim_flags())

    def _invalidate_downstream_flags(
        self,
        start_with: str,
        *,
        regenerate_existing: bool = False,
        dry_run: bool = False,
        skip_destructive_delete: bool = False,
    ) -> None:
        """Delete ``_status`` flags / artifacts from ``start_with`` onward.

        When ``regenerate_existing`` is False (default), the process/consolidate
        arms PRESERVE the consolidate flag AND the consolidated zarr (completion
        is signalled by flag + log, not ``.exists()``, which a corrupt store also
        passes), and re-fire ONLY
        the report + plot rules by deleting their artifacts — so the GPFS DU
        restamp walk never runs. When True, the legacy destructive rebuild path
        runs (delete consolidate flag + zarr). The report always regenerates.
        Never deletes ``c_run_*`` (sim) flags.
        """

        analysis_dir = self.analysis_paths.analysis_dir
        sd = analysis_dir / "_status"

        def _delete_report_and_plot_artifacts() -> None:
            """Re-fire render_report + plot rules by deleting their outputs.

            Under --rerun-triggers mtime, an absent output is the only reliable
            re-fire trigger (INPUT/CODE triggers are off). Deletes the report
            shell and the report-feeding plot artifacts.
            """
            report_html = analysis_dir / "analysis_report.html"
            report_zip = analysis_dir / "analysis_report.zip"
            report_marker = analysis_dir / REPORT_FORMAT_MARKER
            plots_dir = analysis_dir / "plots"
            # ONE accounting call for the report shell + every ELIGIBLE plot
            # artifact. The tool measures what it deletes and adjusts this scope's sentinel
            # once. On the regenerate arms the summary branches of analysis_datatree.zarr are deleted
            # through the same tool BEFORE this call, and the two decrements cannot overlap: the tool
            # counts a path only when it deletes it, and each path is deleted exactly once.
            #
            # The plots half comes from the ONE selector, utils.select_regenerable_figures,
            # which supplies the guard this site never had: the unregenerable-subtree skip.
            # Its absence here is why the DEFAULT reprocess used to destroy the plots/eda/
            # figures no active report rule writes, which nothing rebuilds; the
            # report_rule_stems passed below keep deleting the plots/eda/ figures a report
            # rule does rebuild. An unfiltered rglob over plots/ is the defect, not a shortcut.
            _targets = [report_html, report_zip, report_marker]
            if not dry_run:
                # On a dry run, plots survive. ALL figures stay inside this guard, not only
                # the unregenerable subtrees: re-rendering them is expensive (a measured
                # 63-minute serial render), nothing on a dry-run path regenerates them, and
                # deleting them adds nothing to a dry-run preview at a render floor.
                from hhemt.utils import report_rule_figure_stems

                _targets += select_regenerable_figures(
                    analysis_dir, plots_dir, report_rule_stems=report_rule_figure_stems(self, for_reprocess=True)
                )
            # The report shell stays OUTSIDE the guard -- deleting it is the mtime trigger
            # that puts the render in the dry-run DAG -- while the DU sentinel is never
            # written on a dry run. delete_and_account_unless_dry_run is the single
            # expression of that combination.
            du_sentinels.delete_and_account_unless_dry_run(
                _targets, scope_dir=analysis_dir, scope="analysis", dry_run=dry_run
            )

        if start_with == "process":
            if regenerate_existing:
                for f in sd.glob("d_process_*"):
                    # EXEMPT-DU: status-flag
                    f.unlink(missing_ok=True)
                # EXEMPT-DU: status-flag
                (sd / "e_consolidate_complete.flag").unlink(missing_ok=True)
                if not dry_run and not skip_destructive_delete:
                    _zarr = self.analysis_paths.analysis_datatree_zarr
                    if _zarr is not None and _zarr.exists():
                        # The `summary` branches only, stamp first: the `timeseries` branches are append-only
                        # and, with the clearing switch on, the only copy of the series.
                        from hhemt.delete_reprocess_zarr_runner import delete_summary_branches

                        delete_summary_branches(_zarr, analysis_dir)
            _delete_report_and_plot_artifacts()
        elif start_with == "consolidate":
            if regenerate_existing:
                # EXEMPT-DU: status-flag
                (sd / "e_consolidate_complete.flag").unlink(missing_ok=True)
                if not dry_run and not skip_destructive_delete:
                    _zarr = self.analysis_paths.analysis_datatree_zarr
                    if _zarr is not None and _zarr.exists():
                        # The `summary` branches only, stamp first: the `timeseries` branches are append-only
                        # and, with the clearing switch on, the only copy of the series.
                        from hhemt.delete_reprocess_zarr_runner import delete_summary_branches

                        delete_summary_branches(_zarr, analysis_dir)
            # regenerate_existing=False: leave consolidate flag AND zarr intact
            # (the flag IS the completion signal); only report+plots re-fire.
            _delete_report_and_plot_artifacts()
        elif start_with == "render":
            # Unchanged: render arm deletes report artifacts only, never the zarr
            # (plots intentionally left in place — render is the surgical
            # "report shell only" path).
            report_html = analysis_dir / "analysis_report.html"
            report_zip = analysis_dir / "analysis_report.zip"
            report_marker = analysis_dir / REPORT_FORMAT_MARKER
            du_sentinels.delete_and_account_unless_dry_run(
                [report_html, report_zip, report_marker], scope_dir=analysis_dir, scope="analysis", dry_run=dry_run
            )
        else:
            raise ValueError(f"start_with must be one of 'process', 'consolidate', 'render'; got {start_with!r}")

    def _delete_processed_outputs_for_reprocess(
        self, start_with: str, *, regenerate_existing: bool, dry_run: bool = False
    ) -> None:
        """Delete per-scenario PROCESSED outputs for an opt-in rebuild-from-raw.

        Invoked from ``reprocess`` ONLY when ``start_with == "process"`` AND
        ``regenerate_existing`` is True. Distinct from ``override_force_rerun``
        (which OVERWRITES processed zarrs in place by clearing the log so
        ``_already_written`` returns False, but never deletes the artifact /
        frees disk). This DELETES so a rebuild-from-raw starts clean, with no
        earlier output left beside the rebuilt one, and frees the disk the old
        outputs held (one motivating case: zarrs suspected of carrying a bugged
        simulation-duration calculation). Reuses ``_invalidate_processing_log_for_force_rerun`` for
        the log half.

        Everything under each scenario's ``processed/`` is deleted except the per-node inflow capture of the SWMM
        hydrology model. The capture is written when the scenario is prepared, and the hydrology output it can be
        rebuilt from is removed by the default reclaim, so the rebuild keeps it and the hydrology consolidation
        still has its source.
        """
        if not (start_with == "process" and regenerate_existing):
            return
        from hhemt.scenario import TRITONSWMM_scenario
        from hhemt.swmm_runoff_modeling import processed_outputs_to_delete
        from hhemt.workflow import ResolvedForceRerunSpec

        # 1) Clear per-scenario per-model processing_log.outputs so the runner's
        #    _already_written gate returns False and write paths re-execute.
        #    Scope "all" — a process-stage reprocess rebuilds every scenario.
        if dry_run:
            # MOVED ABOVE THE LOG CLEAR. This return previously sat BELOW it, so a dry run
            # rewrote every per-scenario per-model log, reset both raw-cleared markers, and
            # mkdir-swept every scenario before returning with this comment attached. The
            # guard was positioned for step 2 (the `processed/` fast_rmtree) and silently
            # did not cover step 1.
            return  # dry-run performs no destructive filesystem mutation
        self._invalidate_processing_log_for_force_rerun(
            ResolvedForceRerunSpec(
                scope="all", tokens=(), stage="simulate", models=tuple(self._get_enabled_model_types())
            )
        )

        # 2) Delete the per-scenario PROCESSED artifacts on disk. ALL processed
        #    outputs (summaries + timeseries, every model family) live under one
        #    directory: sims/{event_id}/processed/ (wired in TRITONSWMM_scenario.__init__).
        #    The raw out_triton/out_tritonswmm/out_swmm binaries are SIBLINGS under
        #    sim_folder (same constructor, as ``ScenarioPaths.out_triton`` etc.), NOT under processed/, so deleting
        #    processed/ preserves the rebuild source. Single-dir deletion is
        #    drift-proof (no ScenarioPaths attr-name maintenance) and is the granularity
        #    the SLURM-offloaded delete workflow uses. ONE child is kept: the per-node
        #    inflow capture of the SWMM hydrology model. It is written when the scenario is
        #    prepared, and the SWMM hydrology output it can be rebuilt from is removed by the
        #    default reclaim, so deleting it here would leave the hydrology consolidation
        #    with no source.
        for event_iloc in range(len(self.df_sims)):
            scen = TRITONSWMM_scenario(event_iloc, self)
            doomed = processed_outputs_to_delete(scen.scen_paths.sim_folder)
            if doomed:
                du_sentinels.delete_and_account(doomed, scope_dir=scen.scen_paths.sim_folder, scope="scenario")
        # The consolidated zarr is deleted by _invalidate_downstream_flags'
        # regenerate_existing=True process-arm — no duplicate deletion here.

    def _validate_force_rerun_targets(self, resolved_force_rerun) -> None:
        """Validate that requested member ids (the ``sa_id`` key) / ``event_iloc`` values exist.

        A hard error at API entry: unknown values raise ``ConfigurationError``
        before any filesystem touch, rather than being skipped silently.
        """
        from .exceptions import ConfigurationError

        # The value now arrives as a ForceRerunSpec (the field is pinned to it and its
        # mode="before" coercion accepts every legacy form). Take the SUBJECT axis here so
        # the body below is unchanged: `next(iter(...))` then reads a dict whose keys are
        # still mutually exclusive by construction. A `stage` key in that same dict would
        # make the read insertion-order-dependent and silently validate nothing.
        resolved_force_rerun = getattr(resolved_force_rerun, "subject", resolved_force_rerun)

        if resolved_force_rerun in ("all", "none"):
            return
        if not isinstance(resolved_force_rerun, dict):
            raise ValueError(f"Unexpected force_rerun shape: {resolved_force_rerun!r}")
        key = next(iter(resolved_force_rerun))
        # Cross-check against toggle_sensitivity_analysis — mirrors the cfg-load
        # validator in config/analysis.py but applies to the override path too.
        if key == "sa_id" and not self.cfg_analysis.toggle_sensitivity_analysis:
            raise ConfigurationError(
                field="override_force_rerun",
                message=("override_force_rerun.sa_id requires toggle_sensitivity_analysis=True"),
            )
        if key == "event_iloc" and self.cfg_analysis.toggle_sensitivity_analysis:
            raise ConfigurationError(
                field="override_force_rerun",
                message=(
                    "override_force_rerun.event_iloc requires toggle_sensitivity_analysis=False; "
                    "sensitivity-toggled analyses must use override_force_rerun.sa_id instead"
                ),
            )
        requested = set(map(str, resolved_force_rerun[key]))
        if key == "sa_id":
            known = set(self.sensitivity.df_setup.index.astype(str))
        else:  # event_iloc
            known = set(map(str, self.df_sims.index))
        unknown = requested - known
        if unknown:
            raise ConfigurationError(
                field="override_force_rerun",
                message=(
                    f"override_force_rerun.{key} contains unknown values: "
                    f"{sorted(unknown)}. Known {key} values: {sorted(known)}."
                ),
            )

    def _build_force_rerun_spec(self, resolved_force_rerun):
        """Resolve a ``ForceRerunValue`` into a ``ResolvedForceRerunSpec``.

        For the ``event_iloc`` scope, resolves event_iloc integers to event_id
        slugs via ``compute_event_id_slug`` (V0001's stable event-slug
        invariant); the builder helper consumes only slugs/member_ids.
        """
        from hhemt.scenario import compute_event_id_slug
        from hhemt.workflow import ResolvedForceRerunSpec

        # STRICT, no getattr-with-default on either axis. The caller (_apply_force_rerun)
        # coerces to ForceRerunSpec immediately above, so both attributes are present by
        # construction; an uncoerced future caller must RAISE rather than silently floor at
        # "simulate" (a force asked for at a later stage would re-run the solver). Read the stage BEFORE
        # rebinding the name below — the subject read discards the object carrying it.
        _stage = resolved_force_rerun.stage
        # READ BEFORE REBINDING, for the identical reason the comment above gives for
        # `stage`: the subject read discards the object carrying it. Resolved to a concrete
        # tuple HERE -- the SINGLE resolution point -- so the three consumers receive the
        # model set and never re-derive "all enabled". `_get_enabled_model_types` is the
        # tree's existing single source for that set.
        _models = resolved_force_rerun.models
        _enabled = tuple(self._get_enabled_model_types())
        if _models is None:
            _models = _enabled
        else:
            _unknown = [m for m in _models if m not in _enabled]
            if _unknown:
                raise ConfigurationError(
                    field="override_force_rerun",
                    message=(
                        f"override_force_rerun.models names model type(s) not enabled for "
                        f"this analysis: {sorted(_unknown)}. Enabled: {sorted(_enabled)}."
                    ),
                )
            _models = tuple(_models)
        resolved_force_rerun = resolved_force_rerun.subject

        if resolved_force_rerun == "all":
            return ResolvedForceRerunSpec(scope="all", tokens=(), stage=_stage, models=_models)
        if resolved_force_rerun == "none":
            return ResolvedForceRerunSpec(scope="none", tokens=(), stage=_stage, models=_models)
        assert isinstance(resolved_force_rerun, dict)
        key = next(iter(resolved_force_rerun))
        values = resolved_force_rerun[key]
        if key == "sa_id":
            return ResolvedForceRerunSpec(
                scope="member", tokens=tuple(str(v) for v in values), stage=_stage, models=_models
            )
        # event_iloc → event_id slug per V0001 stable slug invariant.
        slugs = tuple(
            compute_event_id_slug(self._retrieve_weather_indexer_using_integer_index(int(iloc))) for iloc in values
        )
        return ResolvedForceRerunSpec(scope="event", tokens=slugs, stage=_stage, models=_models)

    def _clean_restart_wipe(self, member_ids: list[str]) -> None:
        """Targeted clean-restart wipe for a resume-sweep recovery: remove ONLY the
        named member dirs (sim outputs incl. the coupled exchange-replay
        side-file, per-model logs incl. ``n_resumes``, and per-sub status) and
        delete their primary per-member completion flags, so a subsequent
        ``run(from_scratch=False)`` re-fires ONLY those subs fresh from
        ``checkpoint_id=0`` (``n_resumes`` reset -> the deterministic-kill schedule
        re-arms) while every other sub's flags survive and skip.

        "Scoped from_scratch" for a resumable multi-allocation sweep where a hard
        kill truncated a sub's coupled exchange-replay side-file — TRITON detects
        the side-file/checkpoint mismatch and directs a clean restart.
        Each deletion goes through ``du_sentinels.delete_and_account``, which removes
        the path and adjusts the owning scope's DU sentinel (so no ``# EXEMPT-DU`` is
        needed). Invoked from ``run()`` under the
        ``override_clean_restart_member_ids`` gate.
        """
        from hhemt.workflow import ResolvedForceRerunSpec

        restart_ids = [str(v) for v in member_ids]
        from hhemt.run_simulation import model_log_family, model_logs_matching

        for member in restart_ids:
            sub_dir = self.analysis_paths.analysis_dir / "members" / f"member_{member}"
            if not sub_dir.exists():
                continue
            # PRESERVE the setup-generated per-sub config `member_{member}.yaml` — it is written
            # by sensitivity_analysis._create_members at PRIMARY __init__ (before this
            # wipe fires) and read by the prepare runner via --analysis-config. Remove ONLY
            # the RUNTIME children: sims/ (per-scenario inputs, the coupled exchange-replay
            # side-file, the config_NNNN.cfg checkpoints, and the per-model logs carrying
            # n_resumes), log.json, and any analysis_datatree.zarr/plots/_status/_du.json a
            # completed sub carries — so the DAG re-fires this sub fresh from checkpoint_id=0
            # (n_resumes reset) WITHOUT re-firing the shared per-target setup rule. A whole-
            # dir fast_rmtree(sub_dir) would delete member_{member}.yaml, and because the surviving
            # a_setup_target_N_complete.flag makes snakemake skip setup, nothing regenerates
            # it -> prepare aborts "[ERROR] Analysis config not found". Mirrors
            # _build_test_analyses, which writes each sub's config outside the directory its
            # run wipes. du_sentinels.delete_and_account handles both files and dirs
            # and adjusts the member scope's DU sentinel per child.
            config_name = f"member_{member}.yaml"
            for child in sorted(sub_dir.iterdir()):
                if child.name == config_name:
                    continue
                du_sentinels.delete_and_account([child], scope_dir=sub_dir, scope="member")
            # The sub's analysis-level model runtime logs do NOT live under sub_dir --
            # model_logfile_for routes them to the PRIMARY's logs/sims/ so all sims of a
            # sensitivity sweep share one directory. Leaving them behind reproduces, at member
            # granularity, exactly the stale-evidence skip that motivated the
            # model_logfile_for fix: model_run_completed's raw-marker fallback would find a
            # prior campaign's "Simulation ends" and skip the sim this method just cleared
            # the outputs for. So each member log goes with its whole family (model_log_family):
            # a ledger surviving its log would be counted or read as the RE-RUN's evidence, and a
            # surviving attempt log or stage record would carry the old numbering into it.
            # Best-effort: a missing file is the normal case on a first restart.
            _simlogs = self.analysis_paths.simlog_directory
            _log_targets: list[Path] = []
            for _log in model_logs_matching(_simlogs, f"model_*_member_{member}_evt*"):
                _log_targets += model_log_family(_log)
            # These bytes ARE DU-counted (`logs/sims` is an analysis-scope own dir). ONE
            # accounting call for the whole set, at the ANALYSIS scope that owns
            # `logs/`; the member sentinel is unaffected because the logs are not under it.
            du_sentinels.delete_and_account(_log_targets, scope_dir=self.analysis_paths.analysis_dir, scope="analysis")
        self._workflow_builder._delete_flags_for_force_rerun(
            ResolvedForceRerunSpec(
                scope="member",
                tokens=tuple(restart_ids),
                stage="simulate",
                models=tuple(self._get_enabled_model_types()),
            )
        )

    #: The attributes ``run()`` sets from its report arguments. A re-process renders with the
    #: analysis config's report settings, so each is set back to None before any
    #: Snakefile is generated; every reader falls back to ``cfg_analysis.report`` on None.
    _RUN_REPORT_ATTRIBUTES = ("_run_entry_report_cfg", "_active_reporting_set", "_cfg_report", "_brand_theme")

    def _reset_run_report_settings(self) -> None:
        """Forget the report settings an earlier ``run()`` in this process left on the object.

        Resets the four attributes on this analysis and, for a sweep, on its wrapper
        (``self.sensitivity``; the wrapper's ``experiment`` is this analysis).
        """
        holders = [self]
        wrapper = getattr(self, "sensitivity", None)
        if wrapper is not None:
            holders.append(wrapper)
            experiment = getattr(wrapper, "experiment", None)
            if experiment is not None and experiment is not self:
                holders.append(experiment)
        for holder in holders:
            for name in self._RUN_REPORT_ATTRIBUTES:
                setattr(holder, name, None)

    def _reconcile_report_settings_force(self, override_force_rerun, *, settings_cfg=None, dry_run: bool = False):
        """Escalate the force-rerun STAGE to 'render' when this invocation's report settings
        differ from the settings the existing report was rendered with.

        The record is ``report_settings_sha256`` in ``report_manifest.json``, written by the
        render. ``settings_cfg`` is the report config this invocation renders with (the
        run-entry config for a run that was given one, else the analysis config's section);
        a re-process passes the analysis config's. With no record, or on a dry run, nothing
        changes. Callers MUST use the return value.
        """
        import logging

        from hhemt.config.analysis import ForceRerunSpec
        from hhemt.provenance import read_report_settings_record, report_settings_sha256

        if dry_run:
            return override_force_rerun
        record = read_report_settings_record(self.analysis_paths.analysis_dir)
        if record is None:
            return override_force_rerun
        mine = report_settings_sha256(settings_cfg if settings_cfg is not None else self.cfg_analysis.report)
        if record["report_settings_sha256"] == mine:
            return override_force_rerun
        _resolved = override_force_rerun if override_force_rerun is not None else self.cfg_analysis.force_rerun
        if not isinstance(_resolved, ForceRerunSpec):
            _resolved = ForceRerunSpec.model_validate(_resolved)
        _escalating = _resolved.stage == "render" or _resolved.subject == "none"
        _disposition = (
            "escalating force_rerun to (subject=all, stage=render) so the figures and the report are re-rendered"
            if _escalating
            else f"NOT escalating -- the caller already forced stage={_resolved.stage!r}, a stronger floor"
        )
        logging.getLogger(__name__).warning(
            "report settings mismatch: the existing report was rendered with settings %s (source %s) and this "
            "invocation renders with %s -- %s.",
            str(record["report_settings_sha256"])[:12],
            record["report_settings_source"],
            mine[:12],
            _disposition,
        )
        if _escalating:
            return ForceRerunSpec(subject="all", stage="render")
        return override_force_rerun

    def _reconcile_build_stamp_force(
        self,
        override_force_rerun,
        *,
        dry_run: bool = False,
        override_clear_raw: ClearRawValue | None = None,
        for_reprocess: bool = False,
    ):
        """Escalate the force-rerun STAGE to 'render' when the figure tier was built by
        a different toolkit build than the one now running. Returns the (possibly
        replaced) force-rerun value; callers MUST use the return value.

        WHY THIS EXISTS. `provenance.assert_plots_match_running_build` asserts that every
        figure sidecar carries the running build's sha, and NOTHING in the toolkit
        maintained that invariant: `collect_plot_stamps` had exactly one consumer -- the
        guard that raises. The fixture layer DOES detect the toolkit-source move
        (`hhemt.cache.keys.builder_provenance` stamps `toolkit_src_digest` -- a SHA-256 over
        the working-tree bytes of `src/hhemt/` -- and `hhemt.cache.markers.marker_state`
        returns "stale"), but its remedy is `run(from_scratch=False)`, a RESUME -- and the
        toolkit source digest is not a Snakemake rerun trigger, so every plot rule whose output
        already exists is skipped and the sidecars keep the old sha through a rebuild that
        reports success. Measured 2026-08-25 on the local workstation fixture cache: both completion
        markers carried `toolkit_sha=20176303ebb1` while 10/10 `synth_multi_sim` sidecars
        still carried the earlier `b62cc6d0ae86`.

        WHERE IT IS CALLED, AND WHY BOTH. The reuse decision is the only place the
        invariant can be established. There are exactly TWO force-rerun pre-delete sites in
        this class -- `submit_workflow` and `reprocess` -- and `reprocess` does NOT route
        through `submit_workflow`. Both call this. Wiring only the first leaves the
        reprocess DAG's `rule render_report` raising `StalePlotsError` from inside a
        Snakemake subprocess, which surfaces as an opaque "Snakemake reprocess failed".

        BOUNDED BY CONSTRUCTION. `_FLOOR_FLAG_PREFIXES["render"]` is empty, so no completion
        flag is deleted; and `_apply_force_rerun` gates
        `_invalidate_processing_log_for_force_rerun` on `stage in ("simulate","process")`,
        so a render floor cannot re-arm clear-raw or re-run processing. Blast radius is
        exactly the figure tier, and `_delete_flags_for_force_rerun`'s render branch already
        spares the `plots/eda/` figures no active report rule writes (those come from the
        non-Snakemake in-process `eda()` facade, and nothing rebuilds them); a `plots/eda/`
        figure a report rule writes is deleted and rebuilt with the rest of the figure tier.
        Measured cost on the synth multi_sim fixture: the
        eight plot rules total 56 s against 378 s for the whole pipeline, paid once per sha
        move rather than once per test.

        NOT SILENT, AND THE MESSAGE MATCHES THE ACTION. A self-healing guard cannot detect
        the mis-resolution it repairs, so EVERY detected mismatch logs at WARNING -- including
        the branch that declines to act, because the mismatch is a fact about the tree either
        way. The log is emitted AFTER the disposition is decided and names the disposition
        actually taken; it never asserts an escalation that did not happen. The guard in
        `render_report` stays UNCHANGED as the fail-closed backstop for paths that bypass both
        call sites (`Bundle.regenerate_report`, `CombinedBundle.regenerate_report`, a direct
        `render_report()`).

        ``override_clear_raw`` and ``for_reprocess`` are forwarded to
        ``utils.report_rule_figure_stems`` so the stamp comparison counts the ``plots/eda/``
        figures of the Snakefile the caller is about to run: its clear-raw value, or the
        config's alone when that Snakefile is the reprocess one. Both callers run before
        their Snakefile is written, so a submit caller that passes no override is resolved
        to the config value here; the production record describes the previous run and
        is for ``render_report``, which holds nothing else.
        """
        import logging  # function-local, matching this module's idiom

        from hhemt.config.analysis import ForceRerunSpec
        from hhemt.provenance import collect_plot_stamps, producing_stamp

        if dry_run:
            # A dry run previews the DAG and must not destroy the deliverable it is
            # previewing -- the same argument that gates the figure deletion inside
            # _delete_flags_for_force_rerun, which carries its own `and not dry_run`.
            #
            # KNOWN, DELIBERATE SILENCE: returning here is BEFORE the stamp read, so a
            # dry run emits no mismatch warning at all. An operator previewing a run on a
            # stale tree therefore gets no signal from this reconciler -- they get it from
            # the guard, but only later, at the real render. Moving the stamp read above
            # this return would fix that for the cost of one rglob over `plots/` on every
            # preview, and is a defensible revision; it is NOT done here because a preview
            # that warned about a mismatch it would not act on is the same
            # message-exceeds-action shape this method was just corrected for.
            return override_force_rerun

        from hhemt.utils import report_rule_figure_stems

        _keys, _n = collect_plot_stamps(
            self.analysis_paths.analysis_dir,
            report_rule_stems=report_rule_figure_stems(
                self,
                override_clear_raw=clear_raw_for_next_snakefile(self, override_clear_raw, for_reprocess),
                for_reprocess=for_reprocess,
            ),
        )
        _run = producing_stamp()
        _mine = (
            str(_run.get("hhemt_sha") or "").strip(),
            str(_run.get("hhemt_dirty") or "unknown"),
        )
        # Reconcile ONLY on a positive mismatch. `_n == 0` (nothing rendered yet) and
        # `not _keys` (figures predate the capture site) are NOT mismatches this can repair
        # by deleting -- there is nothing to delete -- and `not _mine[0]` means the running
        # build is unidentifiable, in which case forcing a re-render would restamp figures
        # with an empty sha. All three fall through to the guard, which reports them
        # accurately at render time.
        if not (_keys and _mine[0] and _keys != {_mine}):
            return override_force_rerun

        _resolved = override_force_rerun if override_force_rerun is not None else self.cfg_analysis.force_rerun
        if not isinstance(_resolved, ForceRerunSpec):
            _resolved = ForceRerunSpec.model_validate(_resolved)
        # A render floor is the WEAKEST floor, so an existing simulate/process/consolidate
        # force must NOT be relaxed to it. Escalate the SUBJECT to "all" only when the stage
        # actually moves to render: a subject-scoped render is rejected by
        # ForceRerunSpec._reject_subject_scoped_render, so a VALID stage=render spec is
        # already subject="all" and this is a no-op rather than a widening.
        _escalating = _resolved.stage == "render" or _resolved.subject == "none"
        # DECIDE, THEN LOG. The mismatch is worth recording on BOTH branches -- it is a fact
        # about the tree either way, and a reader chasing a stale-figure report wants to see
        # it even when this call took no action. But the message must name the disposition
        # ACTUALLY taken: an unconditional "escalating ..." emitted before the branch would
        # assert an action the non-escalating path does not perform, which is the same
        # class of defect as the "rebuild" that reports success while rebuilding nothing --
        # the very failure this reconciler exists to close. One log line per mismatch, so a
        # grep yields one event per call rather than a pair to correlate.
        if _escalating:
            _disposition = (
                "escalating force_rerun to (subject=all, stage=render) so the figure tier "
                "is rebuilt by the running code -- this is the remedy StalePlotsError "
                "itself prescribes and would otherwise refuse at render time"
            )
        else:
            _disposition = (
                f"NOT escalating -- the caller already forced stage={_resolved.stage!r}, a "
                "stronger floor this must not relax to a render floor. That floor's cascade "
                "re-fires the plot rules through their consolidate-flag input; if it does "
                "not, assert_plots_match_running_build still refuses at render time, so "
                "declining here never weakens the fail-closed backstop"
            )
        logging.getLogger(__name__).warning(
            "build-stamp mismatch: %d figure sidecar(s) carry %s but this build is %s -- %s.",
            _n,
            sorted(f"{s[:12]}(dirty={d})" for s, d in _keys),
            _mine[0][:12],
            _disposition,
        )
        if _escalating:
            return ForceRerunSpec(subject="all", stage="render")
        return override_force_rerun

    def _apply_force_rerun(
        self,
        override_force_rerun,
        *,
        dry_run: bool = False,
        override_clear_raw: ClearRawValue | None = None,
        for_reprocess: bool = False,
    ) -> None:
        """Resolve, validate and apply the force-rerun override on the login node.

        Called from ``submit_workflow`` (which ``run`` reaches by delegation) and from
        ``reprocess`` on a regular analysis, and from the sensitivity analysis's submit
        and reprocess paths for a sweep. It runs BEFORE Snakemake plans the DAG, so the
        mtime-input triggers see what it deleted and re-fire the dependent rules.

        What it invalidates depends on the resolved stage:

        1. Always: ``_delete_flags_for_force_rerun(spec)`` removes the
           ``_status/*.flag`` markers the spec selects, so Snakemake re-plans those
           rules.
        2. At a ``simulate`` or ``process`` floor only:
           ``_invalidate_processing_log_for_force_rerun(spec)`` clears each matching
           per-scenario per-model ``processing_log.outputs`` record, so the runner's
           ``_already_written`` gate returns False and the write paths really re-run
           (flags alone would produce fresh flags over stale outputs); at ``simulate``
           it also arms the force-rerun marker. Then
           ``_delete_chapter_sets_for_force_rerun(spec)`` removes the chapter sets the
           resume decision reads.

        On a dry run the flag deletion still happens, because it is what makes the
        dry-run DAG preview non-empty; the render-stage figure deletion, the log clear
        and the chapter-set deletion each skip themselves at their own site.

        ``override_clear_raw`` and ``for_reprocess`` reach only the render-stage figure
        deletion, which must delete exactly the ``plots/eda/`` figures the Snakefile about
        to run has rules for (see ``utils.report_rule_figure_stems``). A submit caller
        passes its ``override_clear_raw`` (``None`` when the run has none, which resolves
        to the config here); a reprocess caller passes ``for_reprocess=True``.
        """
        resolved = override_force_rerun if override_force_rerun is not None else self.cfg_analysis.force_rerun
        # SINGLE COERCION BOUNDARY. Pydantic's mode="before" coercion fires on the
        # force_rerun config FIELD when a config is loaded and, since the field sets
        # validate_default=True, on its default too. It never fires on the
        # `override_force_rerun` argument, which is not a field value, so a raw str/dict
        # arrives here from both the CLI (json.loads) and the programmatic API.
        # This is the one point BOTH consumers funnel through
        # (analysis.submit_workflow and sensitivity_analysis's primary delegation), and it
        # already owns validate + resolve — so coercing anywhere else leaves one path raw.
        #
        # ORDER IS LOAD-BEARING: this MUST precede _validate_force_rerun_targets. That
        # function's own getattr(..., "subject", ...) is a no-op on a dict, so a raw
        # two-axis {"subject": ..., "stage": ...} falls through to next(iter(...)) ->
        # "subject" and set(map(str, "all")) -> {'a','l'}. Coercing after it leaves the
        # CLI's json.loads dict — the ONLY form --override-force-rerun produces — broken.
        from hhemt.config.analysis import ForceRerunSpec

        from .exceptions import ConfigurationError

        if not isinstance(resolved, ForceRerunSpec):
            # Re-raised as ConfigurationError because the spec's _validate_subject_shape
            # and _reject_subject_scoped_render now fire BEFORE the analysis-side
            # validator. cli.py maps ConfigurationError -> typer.Exit(2) at each of its handlers and
            # has no ValidationError handler, so a bare pydantic error would escape every
            # except clause and crash at exit 1 — turning a documented config error into
            # an unhandled traceback. Pydantic's message is preserved as the payload.
            try:
                resolved = ForceRerunSpec.model_validate(resolved)
            except Exception as exc:  # pydantic ValidationError, and any coercion failure
                raise ConfigurationError(
                    field="override_force_rerun",
                    message=f"could not be parsed as a force-rerun spec: {exc}",
                ) from exc
        self._validate_force_rerun_targets(resolved)
        spec = self._build_force_rerun_spec(resolved)
        # Removed scenarios (analysis-level record pending or done, D24 (e)) have no raw output to re-process:
        # a process-stage force naming one refuses, and a run-stage force re-opens it from scratch.
        _sens = getattr(self, "sensitivity", None)
        if _sens is not None and hasattr(_sens, "_refuse_force_on_recorded_members"):
            _sens._refuse_force_on_recorded_members(spec)
        _removed_in_scope = self._removed_events_in_force_scope(spec)
        if _removed_in_scope and spec.stage == "process":
            self._refuse_process_stage_of_removed(_removed_in_scope, field="override_force_rerun")
        if _removed_in_scope and spec.stage == "simulate":
            self._supersede_removed_events(_removed_in_scope, dry_run=dry_run)
        if spec.stage == "process":
            # Before any flag or log is touched: a forced re-process of a scenario whose summary stores were cleared
            # rebuilds them from the raw output, and refusing afterwards would leave its flag deleted for nothing.
            self._assert_reprocess_rebuild_sources_present(
                self._cleared_summary_pairs_for_force(spec), field="override_force_rerun"
            )
        # `dry_run` reaches the render-stage FIGURE deletion inside this helper, which is the
        # one member of the pre-delete family that removes rendered content nothing on a
        # dry-run path regenerates. The FLAG deletion is deliberately NOT gated: at a
        # simulate/process/consolidate floor it is the sole signal that makes the dry-run DAG
        # preview non-empty, which is the same reason the completion-flag unlinks stay
        # outside `reprocess`'s dry-run guard.
        self._workflow_builder._delete_flags_for_force_rerun(
            spec,
            dry_run=dry_run,
            override_clear_raw=clear_raw_for_next_snakefile(self, override_clear_raw, for_reprocess),
            for_reprocess=for_reprocess,
        )
        # STAGE-GATED. _invalidate_processing_log_for_force_rerun clears
        # processing_log.outputs AND resets both raw_*_outputs_cleared markers, so calling
        # it under a consolidate/render floor re-arms the clear-raw step and re-runs
        # processing — the exact harm _FLOOR_FLAG_PREFIXES' comment says a render floor
        # must never cause. The flag floor closed the flag route; this closes the log route.
        # `dry_run` is threaded, NOT used to skip the call, so the guard lives at the
        # destructive site and holds for every caller. Two callers of that helper were
        # measured ungated on a dry run -- this one and
        # `_delete_processed_outputs_for_reprocess` -- and in both cases a call-site guard
        # is what left the second one open. The clear costs ZERO dry-run preview yield: no
        # Snakefile generator reads `processing_log` and no per-model log JSON is ever a
        # rule input/output, so the planner cannot see it; its only readers are the runner
        # subprocess's `_already_written` gate, consolidation, and status rollups, none of
        # which a dry run reaches. The argument that keeps FLAG deletion outside the
        # guard therefore does not transfer -- that argument turns on the planner reading
        # the deleted thing.
        if spec.stage in ("simulate", "process"):
            # The force is the ONE caller that may arm the force-rerun marker, and only at the
            # simulate floor -- a process floor re-runs processing, never the solver.
            self._invalidate_processing_log_for_force_rerun(
                spec, dry_run=dry_run, set_force_marker=(spec.stage == "simulate")
            )
            # The chapter set is a PROCESS-stage artifact and gates the RESUME decision
            # the way processing_log gates _already_written, so the same act must reach
            # it. Without this, a force-rerun clears the log, leaves the previous run's
            # flagged chapters, and covered_timesteps then covers every timestep -- the
            # loop body never runs and the merge REPUBLISHES the previous run's data
            # under a fresh unified flag. dry_run is THREADED, not used to skip the
            # call: the guard lives at the destructive site, per this method's own
            # comment on the layer above.
            self._delete_chapter_sets_for_force_rerun(spec, dry_run=dry_run)

    def _removed_event_ids(self) -> list[str]:
        """Event ids of this analysis whose analysis-level record is ``pending`` or ``done`` (D24 (e)). Path-only."""
        from hhemt.scenario import compute_event_id_slug
        from hhemt.scenario_records import event_is_removed

        out = []
        for i in range(len(self.df_sims)):
            evt = compute_event_id_slug(self._retrieve_weather_indexer_using_integer_index(i))
            if event_is_removed(self.analysis_paths.analysis_dir, evt):
                out.append(evt)
        return out

    def _removed_events_in_force_scope(self, spec) -> list[str]:
        """The removed events a resolved force spec names: scope ``all`` every one, ``event`` its tokens."""
        if spec.scope == "none":
            return []
        removed = self._removed_event_ids()
        if spec.scope == "all":
            return removed
        if spec.scope == "event":
            return [e for e in removed if e in set(spec.tokens)]
        return []

    def _refuse_process_stage_of_removed(self, event_ids: list[str], *, field: str) -> None:
        """Refuse a process-stage reprocess or force of removed scenarios: no raw output exists (D24 (h))."""
        from .exceptions import ConfigurationError

        raise ConfigurationError(
            field=field,
            message=(
                f"cannot re-process removed scenario(s) {sorted(event_ids)!r}: their directories were removed after "
                "the results were verified into the analysis tree, so no raw output exists. Re-run those events from "
                "scratch (a run-stage override_force_rerun), or use a new analysis with one of the clearing, "
                "clear_raw or remove_after_processing switches off."
            ),
        )

    def _supersede_removed_events(self, event_ids: list[str], *, dry_run: bool) -> None:
        """Re-open removed events for a run-stage force: delete their flags FIRST, then set the record ``superseded``.

        A kill between the two leaves the record ``done`` and a force to re-issue; the opposite order would leave
        ``superseded`` with every flag present and no directory, which plans nothing (D24 (g)). A dry run changes
        nothing, since the supersede is not reproduced by the planner's preview.
        """
        from hhemt.scenario_records import supersede_scenario_record

        if dry_run:
            return
        status_dir = self.analysis_paths.analysis_dir / "_status"
        for evt in event_ids:
            for prefix in ("b_prepare_", "c_run_", "d_process_", "f_consolidate_scenario_"):
                for flag in status_dir.glob(f"{prefix}*evt-{evt}_complete.flag*"):
                    flag.unlink(missing_ok=True)  # EXEMPT-DU: status-flag
        self._clear_consolidate_completion_signals(status_dir)
        for evt in event_ids:
            supersede_scenario_record(self.analysis_paths.analysis_dir, evt)

    def _clear_consolidate_completion_signals(self, status_dir: Path) -> None:
        """Clear BOTH analysis-level consolidate completion signals, together.

        V0018 established that the ``e_consolidate_*`` FLAG and the log field
        ``datatree_consolidation_complete`` are ONE signal carried on two media, and
        that clearing either alone leaves the consolidate gate shut;
        ``tests/test_version_migration_V0018.py`` asserts exactly that on the
        migration path. The scenario-set-change invalidator below cleared only the
        flag, so ``consolidate_to_datatree``'s ``_log_complete`` conjunct still read
        True, the four-term reuse conjunction still held, and an ADDED scenario never
        reached the consolidated store while every Snakemake rule reported success.

        The log clear is REDUNDANT under the widened consolidation fingerprint, which
        now hashes the scenario-id set and therefore mismatches on any set change and
        forces the rebuild on its own. It is retained as defence-in-depth: the
        fingerprint closes the input-change route, this closes the
        explicit-invalidation route, and the two fail independently. Do NOT remove it
        as dead code on the strength of the fingerprint alone.

        The two carriers are cleared in ONE definition so that a future caller cannot
        clear one and forget the other. That generalization failure -- not merely its
        instance at the caller below -- is what this method exists to close.
        """
        (status_dir / "e_consolidate_complete.flag").unlink(missing_ok=True)  # EXEMPT-DU: status-flag
        (status_dir / "e_consolidate_complete.flag.json").unlink(missing_ok=True)  # EXEMPT-DU: status-flag
        if hasattr(self.log, "datatree_consolidation_complete"):
            self.log.datatree_consolidation_complete.set(False)

    def _invalidate_consolidate_flag_on_scenario_set_change(self) -> None:
        """Clear BOTH consolidate completion signals (and orphan per-event flags)
        when the multi_sim scenario set changed since the last prepared run.

        Under the toolkit's --rerun-triggers mtime profile, a present
        e_consolidate_complete.flag prevents Snakemake from re-demanding an ADDED
        scenario's upstream chain (missing-intermediate is treated as a consumed temp).
        Deleting it forces consolidate to re-evaluate its expand(...) over the new
        SIM_IDS, pulling in the added scenario's prepare/run/process rules. Orphan
        per-event flags for removed events are deleted so their stale chain is not
        re-consolidated. No-op when the set is unchanged.
        """
        from hhemt.scenario import compute_event_id_slug

        status_dir = self.analysis_paths.analysis_dir / "_status"
        if not status_dir.exists():
            return
        # Current config event-id set (same enumeration the Snakefile SIM_IDS uses).
        n_sims = len(self.df_sims)
        config_event_ids = {
            compute_event_id_slug(self._retrieve_weather_indexer_using_integer_index(i)) for i in range(n_sims)
        }
        # On-disk prepared event-id set (from b_prepare flags).
        prepared_event_ids = {
            p.name[len("b_prepare_evt-") : -len("_complete.flag")]
            for p in status_dir.glob("b_prepare_evt-*_complete.flag")
        }
        if config_event_ids == prepared_event_ids:
            return  # set unchanged — no invalidation needed
        # Set changed: drop the analysis-level consolidate flag so the added chain is
        # re-demanded; drop orphan per-event flags for removed events.
        self._clear_consolidate_completion_signals(status_dir)
        removed = prepared_event_ids - config_event_ids
        for ev in removed:
            for stem in (
                f"b_prepare_evt-{ev}_complete",
                f"f_consolidate_scenario_evt-{ev}_complete",
            ):
                (status_dir / f"{stem}.flag").unlink(missing_ok=True)  # EXEMPT-DU: status-flag
                (status_dir / f"{stem}.flag.json").unlink(missing_ok=True)  # EXEMPT-DU: status-flag
            for model_type in registry.keys():
                for phase in ("c_run", "d_process"):
                    stem = f"{phase}_{model_type}_evt-{ev}_complete"
                    (status_dir / f"{stem}.flag").unlink(missing_ok=True)  # EXEMPT-DU: status-flag
                    (status_dir / f"{stem}.flag.json").unlink(missing_ok=True)  # EXEMPT-DU: status-flag

    def _reconcile_stale_process_flags_against_summaries(
        self, *, member_id: str | None = None, primary_dir: Path | None = None
    ) -> set[tuple[str, str]]:
        """Self-heal the reprocess divergence state.

        For each (event_id, model_type) in THIS analysis whose ``d_process``
        completion flag exists but whose consolidate-consumed summary outputs
        are absent on disk, delete the flag AND clear the per-model
        ``processing_log.outputs`` so:

        1. the reprocess generator's emit gate in ``workflow.py``
           (``start_with=='process' and not d_process_path.exists()``) re-emits
           the process rule, and
        2. the runner's ``_already_written`` gate
           (``process_simulation.py::TRITONSWMM_sim_post_processing._already_written``,
           keyed on ``processing_log.outputs[...].success`` — NOT ``.exists()``)
           returns False so ``_export_*`` actually re-writes.

        Fires UNCONDITIONALLY on the process path regardless of
        ``regenerate_existing``. Existence-keyed: no-op for any
        (evt, model) whose enabled summary set is fully present, so it is a
        provable no-op on a healthy analysis and cannot delete a present output.

        Works for both non-sensitivity analyses and members (each member
        is a full Analysis instance with its own directory). For a member the
        sensitivity primary passes the BARE ``member_id`` AND ``master_dir`` (the
        primary analysis_dir, whose ``_status/`` holds the per-member flags); both
        are required because a member's own ``analysis_id`` is the prefixed
        ``member_{bare}`` and its own ``analysis_dir`` is ``members/member_{bare}/``
        (both set in ``TRITONSWMM_sensitivity_analysis._create_members``) — neither
        matches the gate's bare-``member_id`` flag under the primary ``_status/``
        (``constants.process_timeseries_flag_per_member``). Non-sensitivity
        callers pass neither (flags live in this analysis's own ``_status/``).
        The summary set is never narrowed.

        Returns
        -------
        set[tuple[str, str]]
            The (event_id, model_type) pairs reconciled (flag+log cleared).
            Empty on a healthy analysis.
        """
        # Flag-name helpers live in constants, NOT workflow. There is a per-member
        # helper (process_timeseries_flag_per_member) but NO non-member variant — the
        # non-sensitivity d_process flag is spelled inline in workflow.py's process rule as
        # "_status/d_process_{model_type}_evt-{event_id}_complete.flag".
        from hhemt.constants import (
            STATUS_DIR_NAME,
            process_timeseries_flag_per_member,
        )
        from hhemt.scenario import (
            TRITONSWMM_scenario,
            compute_event_id_slug,
        )
        from hhemt.summary_paths import _SUMMARY_ATTRS_BY_MODEL, parse_summary_clearing_record
        from hhemt.workflow import ResolvedForceRerunSpec

        def _summary_absent(scen, model_type: str) -> bool:
            # A model whose log records its summary stores as cleared holds its summaries in the consolidated tree,
            # so their absence from the scenario is not a divergence and the flag must stay.
            record_field = getattr(scen.get_log(model_type), "consolidated_summaries_cleared", None)
            if parse_summary_clearing_record(None if record_field is None else record_field.get()) is not None:
                return False
            for attr in _SUMMARY_ATTRS_BY_MODEL.get(model_type, ()):
                p = getattr(scen.scen_paths, attr, None)
                if p is None:
                    continue
                if not p.exists():
                    return True
            return False

        # members: member_id (BARE) and primary_dir (the PRIMARY analysis_dir,
        # whose _status/ holds the per-member flags) are threaded from the sensitivity
        # primary loop. A member's OWN analysis_dir is members/member_{bare}/, which
        # does NOT hold the per-member flags, and its cfg_analysis.analysis_id is the
        # PREFIXED "member_{bare}" (both set in _create_members) — deriving the flag
        # path from either would miss (wrong dir and/or doubled "member-member_" token),
        # silently breaking the rebuild. None/None => non-sensitivity: flags live
        # in THIS analysis's own _status/.
        assert (member_id is None) == (primary_dir is None), (
            "member_id and primary_dir must be passed together (sensitivity) or both omitted (non-sensitivity)"
        )
        is_sub = member_id is not None

        reconciled: set[tuple[str, str]] = set()
        reconciled_event_ids: set[str] = set()
        from hhemt.scenario_records import event_is_removed

        for event_iloc in range(len(self.df_sims)):
            evt = compute_event_id_slug(self._retrieve_weather_indexer_using_integer_index(event_iloc))
            # A removed scenario (analysis-level record pending or done, D24 (e)) has its summaries in the tree
            # and no directory: reading its summary paths would report every model divergent and delete the flags
            # of a scenario that must plan nothing. Skipped before the handle is built.
            if event_is_removed(self.analysis_paths.analysis_dir, evt):
                continue
            scen = TRITONSWMM_scenario(event_iloc, self)
            for model_type in scen.run.model_types_enabled:
                # Flag name shape MUST match the generator gate's token shape
                # (constants.process_timeseries_flag_per_member for members; the non-member flag for
                # non-sensitivity) so the unlink hits exactly the flag the gate
                # checks.
                if is_sub:
                    # per-member flags live under the PRIMARY analysis_dir's _status/
                    # (NOT the sub's own). process_timeseries_flag_per_member returns
                    # a "_status/"-prefixed rel path keyed by the BARE member_id, so
                    # the base must be primary_dir.
                    # Narrow the Optionals for the type checker; the pre-loop
                    # assert guarantees member_id and primary_dir are set together on
                    # the member path (is_sub is True iff member_id is not None).
                    assert member_id is not None and primary_dir is not None
                    flag_rel = process_timeseries_flag_per_member(model_type, member_id, evt)
                    flag_path = primary_dir / flag_rel
                else:
                    # No non-member helper exists; mirror workflow.py's inline spelling.
                    # Non-sensitivity flags live in this analysis's own _status/.
                    flag_rel = f"{STATUS_DIR_NAME}/d_process_{model_type}_evt-{evt}_complete.flag"
                    flag_path = self.analysis_paths.analysis_dir / flag_rel
                if not flag_path.exists():
                    continue  # gate already open for this pair — nothing to heal
                if not _summary_absent(scen, model_type):
                    continue  # summary present — healthy, no-op
                # Divergence: flag present, summary absent → heal.
                # EXEMPT-DU: status-flag
                flag_path.unlink(missing_ok=True)
                reconciled.add((evt, model_type))
                reconciled_event_ids.add(evt)

        if reconciled_event_ids:
            # Clear per-model processing_log for the reconciled events so
            # _already_written returns False on the re-emitted rule. Reuse the
            # event-scoped force-rerun log invalidator (cheap per-scenario JSON
            # rewrites; no GPFS tree walk).
            self._invalidate_processing_log_for_force_rerun(
                ResolvedForceRerunSpec(
                    scope="event",
                    tokens=tuple(reconciled_event_ids),
                    stage="simulate",
                    models=tuple(self._get_enabled_model_types()),
                )
            )
        return reconciled

    def _cleared_summary_pairs_for_force(self, spec: "ResolvedForceRerunSpec") -> set[tuple[str, str]]:
        """The (event_id, model_type) pairs ``spec`` names whose model log records the summary stores as cleared.

        Read path-only from ``sims/{event_id}/log_{model}.json``. A sensitivity primary owns no scenario of its own,
        so under ``all`` and under a member-scoped spec the pairs come from the members' ``sims`` directories
        (``members/member_{id}/sims``) and carry the member in the event label, ``member_{id}/{event_id}``.
        """
        from hhemt.scenario import compute_event_id_slug
        from hhemt.summary_paths import summary_clearing_record

        wanted = set(spec.tokens)
        pairs: set[tuple[str, str]] = set()
        members_dir = Path(self.analysis_paths.analysis_dir) / "members"
        if spec.scope == "member" or (spec.scope == "all" and members_dir.is_dir()):
            for member_dir in sorted(p for p in members_dir.glob("member_*") if p.is_dir()):
                if spec.scope == "member" and member_dir.name.removeprefix("member_") not in wanted:
                    continue
                for sim in sorted(p for p in (member_dir / "sims").glob("*") if p.is_dir()):
                    for model_type in spec.models:
                        if summary_clearing_record(sim, model_type) is not None:
                            pairs.add((f"{member_dir.name}/{sim.name}", model_type))
        if spec.scope not in ("all", "event"):
            return pairs
        sims = Path(self.analysis_paths.simulation_directory)
        for event_iloc in range(len(self.df_sims)):
            evt = compute_event_id_slug(self._retrieve_weather_indexer_using_integer_index(event_iloc))
            if spec.scope == "event" and evt not in wanted:
                continue
            for model_type in spec.models:
                if summary_clearing_record(sims / evt, model_type) is not None:
                    pairs.add((evt, model_type))
        return pairs

    def _assert_reprocess_rebuild_sources_present(
        self, reconciled: set[tuple[str, str]], *, field: str = "start_with"
    ) -> None:
        """Fail fast — for each (event_id, model_type) the process-path
        self-heal just reconciled (summary absent → flag+log cleared so the rule
        re-emits), verify the RAW rebuild source the summary aggregation actually
        consumes is present: for triton/tritonswmm the top-level raw dir
        (out_triton / out_tritonswmm with its H/QX/QY/MH binaries) AND the
        per-checkpoint ``out_{model}/performance`` subdir (a clear_raw'd-then-
        reprocess can strip ``performance/`` while leaving the top-level dir
        non-empty); for swmm the swmm_full_out_file. If a consumed source is gone,
        the re-emitted process rule would re-fail deep inside a SLURM job with an
        opaque FileNotFoundError; raise a clear login-node ConfigurationError
        instead. No-op when `reconciled` is empty (the healthy-analysis case).

        The pairs are also those a forced process-stage re-run names whose model log records the summary stores as
        cleared (`_cleared_summary_pairs_for_force`): such a scenario holds its only summary in the consolidated tree,
        and rebuilding the per-scenario store needs the same raw source."""
        if not reconciled:
            return
        from hhemt.exceptions import ConfigurationError
        from hhemt.scenario import TRITONSWMM_scenario, compute_event_id_slug

        def _raw_source_present(scen, model_type: str) -> bool:
            """Whether this adapter's consumed raw rebuild source remains on disk."""
            declared = registry.descriptor(model_type)
            if declared.raw_binary_attr is not None:
                binary = getattr(scen.scen_paths, declared.raw_binary_attr, None)
                return binary is not None and binary.exists()
            if declared.performance_summary_path is not None:
                raw = getattr(scen.scen_paths, declared.output_dir, None)
                if raw is None or not raw.exists() or not any(raw.iterdir()):
                    return False
                performance = raw / "performance"
                return performance.exists() and any(performance.iterdir())
            return False

        missing_sources: list[str] = []
        for member_event, model_type in sorted(p for p in reconciled if "/" in p[0]):
            member, evt = member_event.split("/", 1)
            sim = Path(self.analysis_paths.analysis_dir) / "members" / member / "sims" / evt
            declared = registry.descriptor(model_type)
            raw = sim / declared.output_dir
            if declared.raw_binary_name is not None:
                present = (raw / declared.raw_binary_name).exists()
            else:
                present = (raw / "performance").is_dir() and any((raw / "performance").iterdir())
            if not present:
                missing_sources.append(f"{model_type}@{member_event}")
        for event_iloc in range(len(self.df_sims)):
            scen = TRITONSWMM_scenario(event_iloc, self)
            evt = compute_event_id_slug(self._retrieve_weather_indexer_using_integer_index(event_iloc))
            for model_type in scen.run.model_types_enabled:
                if (evt, model_type) not in reconciled:
                    continue
                if not _raw_source_present(scen, model_type):
                    missing_sources.append(f"{model_type}@evt-{evt}")
        if missing_sources:
            raise ConfigurationError(
                field=field,
                message=(
                    "reprocess(start_with='process') cannot rebuild missing summaries "
                    f"for {sorted(missing_sources)} — the raw simulation output "
                    "(out_triton/out_tritonswmm/out_swmm) is also absent, so there is "
                    "no rebuild source. Re-run the simulations for these scenarios "
                    "before reprocessing, or restore the raw outputs."
                ),
                config_path=str(self.analysis_config_yaml),
            )

    def _invalidate_processing_log_for_force_rerun(
        self, spec: "ResolvedForceRerunSpec", *, dry_run: bool = False, set_force_marker: bool = False
    ) -> None:
        """Invalidate per-scenario log ``processing_log.outputs`` entries
        that match the force-rerun spec.

        Flag deletion triggers Snakemake to re-plan the DAG, but the runner
        subprocess's ``process_simulation.py::_already_written`` gate
        consults each per-model log's ``processing_log.outputs`` dict, NOT
        the flag files. Without log-record invalidation, the re-fired rule
        subprocess executes ``write_timeseries_outputs(...)`` but every
        internal ``_export_*`` early-returns on ``_already_written``
        because the log still records ``success=True`` from the prior run
        — net result is fresh flags but stale zarrs. This helper closes
        that gap: for each scope matched by ``spec``, it clears the
        corresponding per-model log files' ``processing_log.outputs`` (so
        the next runner pass writes the outputs fresh) and resets the
        ``raw_*_outputs_cleared`` markers so the clear-raw step re-runs.

        For the ``"all"`` scope: invalidates every scenario's per-model
        log. For ``"member"`` scope: dispatches via
        ``sensitivity._invalidate_processing_log_for_member_ids``. For
        ``"event"`` scope: invalidates only the scenarios whose
        ``event_id`` slug matches the tokens.

        On-disk side effect: the per-scenario log JSON file
        (``log_tritonswmm.json`` / ``log_triton.json`` / ``log_swmm.json``)
        is rewritten with ``processing_log.outputs = {}``. No zarr/nc
        artifact is touched — the runner's ``_write_output`` path
        overwrites the existing zarr on re-execution.
        """
        if spec.scope == "none":
            return
        if dry_run:
            # A dry run previews the DAG and mutates nothing. This helper rewrites every
            # matched per-model log JSON AND, via its `TRITONSWMM_scenario(...)` loop,
            # mkdir-sweeps `processed/`, `swmm/` and the enabled models' `out_*` directories
            # for every scenario (TRITONSWMM_scenario.__init__) -- two mutation classes,
            # neither of them visible to the Snakemake planner.
            return

        if spec.scope == "member":
            # Sensitivity dispatch — members own their scenarios.
            self.sensitivity._invalidate_processing_log_for_member_ids(spec.tokens, set_force_marker=set_force_marker)
            return

        if spec.scope == "all":
            target_event_ids = set(self._all_event_id_slugs())
        elif spec.scope == "event":
            target_event_ids = set(spec.tokens)
        else:
            raise ValueError(f"Unrecognized spec.scope: {spec.scope!r}")

        for event_iloc in range(len(self.df_sims)):
            scen = TRITONSWMM_scenario(event_iloc, self)
            if scen.event_id not in target_event_ids:
                continue
            for model_type in scen.run.model_types_enabled:
                # MODEL AXIS. Same shape as the event guard two lines above: a model the
                # force did not name keeps its processing_log records and its
                # raw-outputs-cleared markers untouched. Without this the force would
                # preserve a correct model type's FLAGS while silently resetting its LOG -- a
                # half-scoped invalidation of exactly the class this axis exists to remove.
                if model_type not in spec.models:
                    continue
                model_log = scen.get_log(model_type)
                # Clear the processing_log dict and persist.
                model_log.processing_log.outputs.clear()
                # FORCE-RERUN MARKER (force_rerun_pending), SET HERE and nowhere else. The completion
                # short-circuit in
                # prepare_simulation_command reads a record set DISJOINT from everything this
                # method clears (simulation_completed + the per-model-type terminal artifacts + the
                # "Simulation ends" fallback), so without this write a stage="simulate" force
                # re-fires the sim rule, runs no solver, re-emits a green c_run flag, and the
                # processing rule re-crashes on the same raw. KEYED ON AN EXPLICIT OPT-IN, NOT
                # ON spec.stage: this method is reused by three process-stage paths that build
                # a spec with a literal stage="simulate" (the regenerate-existing reprocess at
                # two sites and the stale-flag reconcile), and a stage-keyed set would make a
                # REPROCESS re-run every solver. Only _apply_force_rerun passes True, and only
                # for the simulate floor. The scope, model and dry-run guards above bound
                # WHICH logs this line reaches.
                if set_force_marker:
                    model_log.force_rerun_pending.set(True)
                # Also reset raw-outputs-cleared markers so the next
                # processing pass re-runs the clear_raw step on top of
                # the re-written outputs.
                if model_log.raw_TRITON_outputs_cleared is not None:
                    model_log.raw_TRITON_outputs_cleared.set(False)
                if model_log.raw_SWMM_outputs_cleared is not None:
                    model_log.raw_SWMM_outputs_cleared.set(False)
                model_log.write()

    def _delete_chapter_sets_for_force_rerun(self, spec, *, dry_run: bool = False) -> None:
        """THIRD invalidation layer: delete per-chapter stores and the unified flag.

        Force-rerun is otherwise TWO-layer because `_already_written` gates on the
        per-model processing_log rather than on `.exists()`, so a single-layer
        invalidator produces fresh flags over stale outputs. The chapter set is a
        THIRD artifact class reached by the SAME act, and it needs the same treatment
        for the same reason: `covered_timesteps` gates the resume on the chapter set,
        so clearing the log while leaving the chapters produces a run whose resume
        predicate already covers every timestep -- the loop body never executes and
        the merge REPUBLISHES the previous run's data under a fresh unified flag. A
        silent no-op regenerate, which is the same failure SHAPE the log layer
        prevents one layer up.

        NOT NEEDED on the `regenerate_existing` reprocess path:
        `_delete_processed_outputs_for_reprocess` already fast_rmtree's the whole
        `sims/{event_id}/processed/` directory, and both artifacts are siblings of the
        store inside it. Adding a second deletion there would be a second place to
        keep in sync.

        Deletes by GLOB rather than by reconstructing store stems: `*.chapters` and
        `*.done` under `processed/` are these artifacts and nothing else, so the
        helper does not depend on the summary-path stem convention and cannot drift
        from it.

        dry_run returns early, mirroring the log layer. The reprocess dry-run contract
        forbids destructive mutation, and a chapter set is the most EXPENSIVE artifact
        in the tree to recreate -- it is the accumulated work a resume exists to keep.
        """
        if spec.scope == "none":
            return
        if dry_run:
            return  # dry run performs no destructive filesystem mutation

        from hhemt.scenario import TRITONSWMM_scenario
        from hhemt.workflow import ResolvedForceRerunSpec

        if spec.scope == "member":
            # members are full Analysis instances and own their own
            # scenarios, so each recurses with an "all" spec. Inlined rather than
            # dispatched through a sensitivity-class method, because no such method
            # exists and the loop is five lines.
            sensitivity = getattr(self, "sensitivity", None)  # exists only on a sensitivity analysis
            if sensitivity is None:
                raise RuntimeError("force_rerun scope='member' on an analysis with no sensitivity attribute")
            # THREADS `models`, not the default. This RE-DERIVES a spec from an existing
            # one -- it already threads `stage=spec.stage` deliberately -- so taking "all
            # enabled" for the models here would widen a two-model-type force back to three inside
            # every member, silently, one function away from the guard above. DISCRIMINATOR
            # for a future construction site: any site passing `stage=spec.stage` rather
            # than a literal is threading and must thread `models` too.
            all_spec = ResolvedForceRerunSpec(scope="all", tokens=(), stage=spec.stage, models=spec.models)
            for member_id in spec.tokens:
                member = sensitivity.members.get(member_id)
                if member is None:
                    raise RuntimeError(f"force_rerun member_id {member_id!r} is not in the members dict")
                member._delete_chapter_sets_for_force_rerun(all_spec, dry_run=dry_run)
            return

        if spec.scope == "all":
            target_event_ids = set(self._all_event_id_slugs())
        elif spec.scope == "event":
            target_event_ids = set(spec.tokens)
        else:
            raise ValueError(f"Unrecognized spec.scope: {spec.scope!r}")

        for event_iloc in range(len(self.df_sims)):
            scen = TRITONSWMM_scenario(event_iloc, self)
            if scen.event_id not in target_event_ids:
                continue
            # No `processed.exists()` guard: TRITONSWMM_scenario's constructor mkdirs
            # `processed/` and it ran one line above, so the guard would
            # be dead code reading as a safety check.
            processed = scen.scen_paths.sim_folder / "processed"
            for artifact in sorted(processed.glob("*.chapters")) + sorted(processed.glob("*.done")):
                du_sentinels.delete_and_account([artifact], scope_dir=scen.scen_paths.sim_folder, scope="scenario")

    def _all_event_id_slugs(self) -> list[str]:
        """Helper: enumerate every scenario's event_id slug for ``"all"`` scope.

        Uses the same V0001 stable-slug derivation as ``_build_force_rerun_spec``
        — Analysis has no scenarios attribute, so
        slugs are computed from df_sims index via
        ``compute_event_id_slug(self._retrieve_weather_indexer_using_integer_index(i))``.
        """
        from hhemt.scenario import compute_event_id_slug

        return [
            compute_event_id_slug(self._retrieve_weather_indexer_using_integer_index(i))
            for i in range(len(self.df_sims))
        ]

    @property
    def _tritonswmm_performance_analysis_summary_created(self):
        return bool(self.log.tritonswmm_performance_analysis_summary_created.get())

    @property
    def _tritonswmm_triton_analysis_summary_created(self):
        return bool(self.log.tritonswmm_triton_analysis_summary_created.get())

    @property
    def _tritonswmm_node_analysis_summary_created(self):
        return bool(self.log.tritonswmm_node_analysis_summary_created.get())

    @property
    def _tritonswmm_link_analysis_summary_created(self):
        return bool(self.log.tritonswmm_link_analysis_summary_created.get())

    @property
    def _triton_only_analysis_summary_created(self):
        return bool(self.log.triton_only_analysis_summary_created.get())

    @property
    def _swmm_only_node_analysis_summary_created(self):
        return bool(self.log.swmm_only_node_analysis_summary_created.get())

    @property
    def _swmm_only_link_analysis_summary_created(self):
        return bool(self.log.swmm_only_link_analysis_summary_created.get())

    def _status_scenario_directory(self, event_iloc) -> str:
        """The scenario directory a status row names, without touching a removed scenario's log.

        A removed scenario (record pending or done) answers with the path its captured status rows carry,
        ``{simulation_directory}/{event_id}``: its log is gone and the scenario object cannot be built without
        re-creating its directories. A live scenario is read through its log as before.
        """
        from hhemt.scenario import compute_event_id_slug

        evt = compute_event_id_slug(self._retrieve_weather_indexer_using_integer_index(event_iloc))
        if self._event_is_removed(event_iloc):
            return str(self.analysis_paths.simulation_directory / evt)
        scen = TRITONSWMM_scenario(event_iloc, self)
        scen.log.refresh()
        return str(scen.log.logfile.parent)

    @property
    def _df_snakemake_allocations(self) -> pd.DataFrame:
        enabled_models = self._get_enabled_model_types()

        if self.cfg_analysis.toggle_sensitivity_analysis:
            snakefile_path = self.analysis_paths.analysis_dir / "Snakefile"
            expected_member_ids = sorted(self.sensitivity.members.keys())
            member_allocations = parse_sensitivity_analysis_workflow_model_allocations(
                snakefile_path=snakefile_path,
                expected_analysis_ids=expected_member_ids,
                strict=False,
            )
            rows: list[dict] = []
            for member_id, analysis in self.sensitivity.members.items():
                if member_id not in member_allocations:
                    # member set up on disk but absent from the Snakefile's
                    # simulation_{key}_member_* rules (expected: its sim rule was replaced by a
                    # wait rule, filtered out by reprocess, or it was added mid-study). Emit no
                    # allocation rows here; df_status's left-merge leaves NaN allocation
                    # columns which df_status annotates with the parse-error string.
                    continue
                alloc = member_allocations[member_id]
                for event_iloc in analysis.df_sims.index:
                    scenario_dir = analysis._status_scenario_directory(event_iloc)
                    for model_type in enabled_models:
                        row = {
                            "event_iloc": event_iloc,
                            "model_type": model_type,
                            "scenario_directory": scenario_dir,
                            "snakemake_allocation_parse_error": None,
                        }
                        row.update(alloc)
                        rows.append(row)
            return pd.DataFrame(rows)

        model_allocations, parse_error = self._retrieve_snakemake_allocations()
        rows = []
        for event_iloc in self.df_sims.index:
            scenario_dir = self._status_scenario_directory(event_iloc)

            for model_type in enabled_models:
                row = {
                    "event_iloc": event_iloc,
                    "model_type": model_type,
                    "scenario_directory": scenario_dir,
                    "snakemake_allocation_parse_error": parse_error,
                }

                if model_type not in model_allocations:
                    # parse_error already set on the row above; leave allocation
                    # columns absent (NaN after DataFrame construction) so the
                    # regular branch is tolerant.
                    rows.append(row)
                    continue

                alloc = model_allocations[model_type]
                row.update(alloc)
                rows.append(row)
        return pd.DataFrame(rows)

    def _get_performance_summary_row(
        self,
        event_iloc: int,
        model_type: str,
    ) -> dict[str, float | str | None]:
        """
        Extract per-category timing totals from the performance summary dataset for one scenario.

        Returns a dict keyed by ``perf_<VarName>`` for all variables in PERF_VARS.
        Values are ``None`` for SWMM rows (no TRITON performance dataset), for
        TRITON/TRITONSWMM rows where the performance summary has not been written yet,
        and -- per ``_perf_row_from_dataset`` -- for any PERF_VARS name the producing
        solver did not emit for this member.

        Parameters
        ----------
        event_iloc : int
            The event index for the scenario.
        model_type : Literal["triton", "tritonswmm", "swmm"]
            The model type for this row.

        Returns
        -------
        dict[str, float | str | None]
            Keyed by ``perf_<VarName>`` for each variable in PERF_VARS, plus
            ``perf_column_set_across_allocations`` carrying this member's column-set
            verdict (``None`` when the member predates the coordinate).
        """
        # The column-set cell joins `null_row` so EVERY row carries the key -- a SWMM row
        # and a not-yet-processed row have no finding to report, and omitting the key here
        # would let pandas synthesize the column from the rows that DO carry it, making its
        # presence depend on which members happen to be processed.
        null_row: dict[str, float | str | None] = {f"perf_{v}": None for v in PERF_VARS}
        null_row[PERF_COLUMN_SET_COORD] = None

        declared = registry.descriptor(model_type)
        if declared.performance_summary_path is None:
            return null_row

        # Gate on log flag — performance summary only written when processing completes
        scen = TRITONSWMM_scenario(event_iloc, self)
        model_log = scen.get_log(model_type)
        if model_log.performance_summary_written is None:
            return null_row
        if model_log.performance_summary_written.get() is not True:
            return null_row

        proc = self._retrieve_sim_run_processing_object(event_iloc)
        store = getattr(proc.scen_paths, declared.performance_summary_path)
        ds = None
        if not Path(store).exists():
            # A kept scenario directory whose per-scenario summary stores were cleared after the verified copy into
            # the consolidated tree: the row is read from the tree through the clearing record, exactly as a removed
            # scenario's is read from its analysis-level record. A store absent WITHOUT a record is a genuine fault
            # and falls through to the opening reader, which raises naming the path.
            from hhemt.summary_paths import summary_clearing_record

            if summary_clearing_record(Path(proc.scen_paths.sim_folder), model_type) is not None:
                ds = self.process._retrieve_combined_output(
                    declared.performance_summary_mode, event_ilocs=[int(event_iloc)]
                )
        if ds is None:
            ds = getattr(proc, declared.performance_summary_reader)
        return {**_perf_row_from_dataset(ds), **_column_set_cell(ds)}

    @staticmethod
    def _reorder_df_status_columns(df: pd.DataFrame) -> pd.DataFrame:
        """
        Reorder df_status columns into a canonical reader-friendly layout.

        Groups: identity/status → every unlisted column (weather/setup, sensitivity
        params, ledger/queue/attempt/disk columns) → performance breakdown →
        expected resources → actual resources → snakemake alloc.

        Any columns present in the DataFrame but not in the canonical list are
        appended at the end so no data is silently dropped.

        Parameters
        ----------
        df : pd.DataFrame
            The raw df_status DataFrame.

        Returns
        -------
        pd.DataFrame
            DataFrame with columns in canonical order.
        """
        # `member_id` is the post-rename identity column the sensitivity primary emits
        # (sensitivity_analysis.py sets it FIRST). Naming the retired "sa_id" here did
        # not DROP it -- non-canonical columns are appended -- but it demoted the most
        # important identity column on a sensitivity run into the dynamic block, so
        # scenario_status.csv stopped leading with it.
        fixed_identity = [
            "member_id",
            "sub_analysis_iloc",
            "event_iloc",
            "model_type",
            "scenario_setup",
            "run_completed",
            "n_resumes",
            "resume_reporting_tsteps",
            "scenario_directory",
        ]
        # The column-set verdict is APPENDED to the perf group rather than left to fall
        # through to `dynamic_cols`, which places unlisted columns between identity and
        # performance -- the slot reserved for weather/setup and sensitivity params. It is
        # metadata ABOUT the perf columns, so it belongs beside them and after them, not
        # among the experiment's independent variables.
        fixed_perf = [f"perf_{v}" for v in PERF_VARS_ORDERED] + [PERF_COLUMN_SET_COORD]
        fixed_resources = [
            "run_mode",
            "n_mpi_procs",
            "n_omp_threads",
            "n_gpus",
            "n_nodes",
            "backend_used",
        ]
        fixed_actual = [
            "actual_nTasks",
            "actual_omp_threads",
            "actual_gpus",
            "actual_total_gpus",  # NOT measured: TRITON log.out "Total GPUs" == MPI size (kept for CSV/golden parity)
            "actual_distinct_gpus",  # MEASURED in-step by hhemt.gpu_bind_guard (None = not measured)
            # pass|short_step|shared_device|not_evaluated|watchdog_bind_error|*_by_signature|None
            "gpu_binding_verdict",
            "actual_gpu_backend",
            "actual_build_type",
            "actual_cpu",
            "actual_gpu",
        ]
        fixed_snakemake = [
            "snakemake_allocated_nTasks",
            "snakemake_allocated_omp_threads",
            "snakemake_allocated_total_cpus",
            "snakemake_allocation_parse_error",
        ]
        all_fixed = fixed_identity + fixed_perf + fixed_resources + fixed_actual + fixed_snakemake
        # Every column not in a fixed group lands here, between identity and
        # performance: the weather/setup and sensitivity params, and also the
        # wall-clock ledger, queue, attempt and disk-utilization columns.
        dynamic_cols = [c for c in df.columns if c not in all_fixed]
        ordered = [c for c in fixed_identity if c in df.columns]
        ordered += dynamic_cols
        ordered += [c for c in fixed_perf if c in df.columns]
        ordered += [c for c in fixed_resources if c in df.columns]
        ordered += [c for c in fixed_actual if c in df.columns]
        ordered += [c for c in fixed_snakemake if c in df.columns]
        # Append any unexpected columns that slipped through
        ordered += [c for c in df.columns if c not in ordered]
        return df[ordered]

    @property
    def disk_utilization_bytes(self) -> int | None:
        """Return the analysis-level DU sentinel value, or None if absent."""
        from hhemt.du_sentinels import read_du_sentinel

        payload = read_du_sentinel(self.analysis_paths.analysis_dir / "_status" / "_du.json")
        if payload is None or "disk_utilization_bytes" not in payload:
            return None
        return int(payload["disk_utilization_bytes"])

    @property
    def df_status(self):
        """
        Get status DataFrame for all scenarios in the analysis.

        Returns
        -------
        pd.DataFrame
            Long-format status table with one row per ``(event_iloc, model_type)`` pair,
            or per ``(member, event_iloc, model_type)`` triple on a sensitivity primary,
            including scenario setup status, model run completion status,
            parsed Snakemake allocated resources, and actual runtime details
            where available from model logs and reports. A member analysis
            returns the rows without the Snakemake allocation columns.
        """
        if self.cfg_analysis.toggle_sensitivity_analysis:
            df_status = self.sensitivity.df_status
            df_status_joined = df_status.merge(
                self._df_snakemake_allocations,
                on=["model_type", "scenario_directory", "event_iloc"],
                how="left",
            )
            allocation_columns = [
                col
                for col in df_status_joined.columns
                if col.startswith("snakemake_") and col != "snakemake_allocation_parse_error"
            ]
            if allocation_columns:
                missing_mask = df_status_joined[allocation_columns].isna().any(axis=1)
                if missing_mask.any():
                    # Un-run members: present in sensitivity.df_status (full XLSX
                    # definition) but absent from the parsed Snakefile's simulation_{key}_member_*
                    # rules (expected: a sim rule replaced by a wait rule, reprocess
                    # filtering, or XLSX rows added mid-study). Surface them instead of
                    # raising, so a partly complete sweep still reports: annotate the
                    # parse-error column, leave allocation columns NaN.
                    if "snakemake_allocation_parse_error" not in df_status_joined.columns:
                        df_status_joined["snakemake_allocation_parse_error"] = None
                    df_status_joined.loc[missing_mask, "snakemake_allocation_parse_error"] = (
                        "no simulation_{key}_member_* rule in Snakefile — member not run"
                    )
            return self._reorder_df_status_columns(df_status_joined)

        enabled_models = self._get_enabled_model_types()

        rows: list[dict] = []
        for event_iloc in self.df_sims.index:
            rows.extend(self._df_status_rows_for_event(event_iloc, enabled_models))

        df_status = pd.DataFrame(rows)
        if self.cfg_analysis.is_experiment_member:
            return self._reorder_df_status_columns(df_status)
        else:
            df_status_joined = df_status.merge(
                self._df_snakemake_allocations,
                on=["model_type", "scenario_directory", "event_iloc"],
                how="left",
            )
            allocation_columns = [
                col
                for col in df_status_joined.columns
                if col.startswith("snakemake_") and col != "snakemake_allocation_parse_error"
            ]
            if allocation_columns:
                missing_mask = df_status_joined[allocation_columns].isna().any(axis=1)
                if missing_mask.any():
                    # Regular analysis whose run_* rule was replaced by a wait rule
                    # (the sim was in flight) or is otherwise absent: surface it instead
                    # of raising, symmetric with the sensitivity branch.
                    if "snakemake_allocation_parse_error" not in df_status_joined.columns:
                        df_status_joined["snakemake_allocation_parse_error"] = None
                    df_status_joined.loc[missing_mask, "snakemake_allocation_parse_error"] = (
                        "no run_* rule in Snakefile — model not run"
                    )
            return self._reorder_df_status_columns(df_status_joined)

    def _df_status_rows_for_event(self, event_iloc, enabled_models) -> list[dict]:
        """The ``df_status`` rows of one event, one per enabled model.

        A removed scenario (analysis-level record pending or done, D24 (e)) answers from its record: the rows
        captured before the directory was removed (``captured["df_status_rows"]``), else a minimal row built from the
        recorded completion verdict and disk-use bytes, so ``scenario_status.csv`` never carries a blank row. A live
        scenario is read from its directory as before.
        """
        from hhemt.scenario import compute_event_id_slug
        from hhemt.scenario_records import event_is_removed, read_scenario_record

        evt = compute_event_id_slug(self._retrieve_weather_indexer_using_integer_index(event_iloc))
        if event_is_removed(self.analysis_paths.analysis_dir, evt):
            from hhemt.scenario_records import df_status_rows_from_record

            record = read_scenario_record(self.analysis_paths.analysis_dir, evt) or {}
            return df_status_rows_from_record(
                record,
                self.df_sims.loc[event_iloc].to_dict(),
                event_iloc,
                enabled_models,
                str(self.analysis_paths.simulation_directory / evt),
            )
        rows: list[dict] = []
        scen = TRITONSWMM_scenario(event_iloc, self)
        scen.log.refresh()
        scenario_setup = scen.log.scenario_creation_complete.get() is True
        scenario_dir = str(scen.log.logfile.parent)
        scenario_du = scen.disk_utilization_bytes

        weather_row = self.df_sims.loc[event_iloc].to_dict()

        for model_type in enabled_models:
            row = dict(weather_row)
            row["event_iloc"] = event_iloc
            row["model_type"] = model_type
            row["scenario_setup"] = scenario_setup
            row["run_completed"] = scen.model_run_completed(model_type)
            row["n_resumes"] = scen.get_log(model_type).n_resumes.get() or 0
            # Surface the realized per-attempt resume reporting-steps as a first-class
            # df_status column → scenario_status.csv → data-tree, so the experiment that
            # compares a resumed sim bit-for-bit against a clean one at the same timestep
            # is answerable from the data. A log without the field gives an empty list.
            row["resume_reporting_tsteps"] = scen.get_log(model_type).resume_reporting_tsteps.get() or []
            # Durable per-attempt wall total (None -> fall back to the perf-summary
            # total; a resumed sim's perf total under-counts, see run_simulation_runner ledger).
            from hhemt.run_simulation import model_logfile_for, read_walltime_ledger_total_s

            row["wall_clock_ledger_s"] = read_walltime_ledger_total_s(model_logfile_for(self, event_iloc, model_type))
            # SLURM queue time from the SAME append-only ledger. Three columns,
            # because one number cannot answer both questions the report asks. The
            # efficiency table has one ROW PER SLURM JOB and a resumed sim occupies
            # several, so the per-jobid map lets each row show ITS OWN wait while the
            # total answers "how long did this sim wait, end to end". Coverage is
            # carried because a bare total cannot distinguish "summed 5 of 5" from
            # "summed 2 of 5" -- a tree that resumed across the toolkit version that began
            # recording queue time is exactly that case, and it must read as partial rather
            # than complete. None (not 0.0) under 1_job_many_srun_tasks and on trees
            # written before that version.
            import json as _json_q

            from hhemt.run_simulation import read_queue_ledger_seconds

            _q_total, _q_cov, _q_by_jobid = read_queue_ledger_seconds(model_logfile_for(self, event_iloc, model_type))
            row["queue_seconds_total"] = _q_total
            row["queue_seconds_coverage"] = _q_cov
            row["queue_seconds_by_jobid"] = _json_q.dumps(_q_by_jobid) if _q_by_jobid else ""
            # Resume labelling. The efficiency table has one row per SLURM job STEP and a
            # resumed sim's attempts ARE those steps (measured: 28 sims x n_resumes 3 ->
            # 18 allocations x 4 steps + 10 x 5 = the 122 sim rows), so the step id is the
            # attempt discriminator and the allocation id is not. Emitted as a JSON map
            # keyed `{jobid}.{step}` so the renderer joins it against the CSV's own
            # `JobID` column with no ordering assumption. Empty dict -> "" so a tree
            # written before this ledger existed carries an absent value rather than a
            # misleading `{}`.
            from hhemt.run_simulation import read_attempt_index_by_jobstep

            _attempts = read_attempt_index_by_jobstep(model_logfile_for(self, event_iloc, model_type))
            row["attempt_by_jobstep"] = _json_q.dumps(_attempts) if _attempts else ""
            row["scenario_directory"] = scenario_dir
            row["disk_utilization_bytes"] = scenario_du

            # The adapter owns expected resources and interpretation of its solver's log.
            reader = registry.descriptor(model_type).resource_reader
            if reader is not None:
                row.update(reader(self, scen, event_iloc, model_type))

            # Performance breakdown from processed summary dataset
            row.update(self._get_performance_summary_row(event_iloc, model_type))

            rows.append(row)
        return rows

    def _selective_cancel(
        self,
        *,
        rule_classes: tuple[str, ...],
        session_name: str,
        verbose: bool,
        driver_already_gone: bool = False,
    ) -> dict:
        """Step 1b of cancel(): scancel the SIM class — running AND pending — then kill the driver.

        _status/_submitted/ is worker-written at process START, so it cannot
        see a PENDING sim: on 2026-09-12, 678 of them started AFTER the driver was killed and
        wrote 15-31 GB each with no processing behind them. The set is therefore the union of
        (i) _submitted/ ids and (ii) every sim token the executor was OBSERVED to submit (tmux
        orchestrator log, parse_tmux_submissions) that is still PD/R/CG under this run's
        uuid(s). A multisim token whose c_run flag already exists is SKIPPED: its sim is done
        and, under analysis_config.process_in_sim_rule, the same job is now RECLAIMING —
        cancelling it would cost the reclaim. scancel runs BEFORE tmux kill-session on purpose:
        once the driver is dead nothing else will cancel a pending sim. SIGHUP (kill-session) is
        kept: SIGTERM would route through Snakemake's cancel_jobs() and take processing with it.
        Returns a dict with keys "success", "session_canceled", "workers_canceled",
        "jobs_were_running", "message", "session_name", "errors" and "cancelled" (the
        (token, jobid) pairs scancelled); unlike cancel()'s other returns it carries no
        "analysis_id".

        A raise from either external call is RECORDED rather than propagated: it lands in
        "errors", "success" becomes False, "session_canceled" is False when the kill did not
        run, and "jobs_were_running" is None when the scancel could not answer -- because a
        scancel that never ran established nothing about the jobs it was given. Neither
        call's failure is read as evidence about the other.

        The LIVENESS query is a third non-answer source, and it is reported WITHOUT touching
        "jobs_were_running". `_squeue_live_jobids` returns None when it cannot answer, and on
        that state part (ii) of the set is ABSTAINED -- the observed sims are not widened
        against an empty live set, which would report the same cancelled set as an answering
        query that found nothing live. The withheld tokens are named in "errors" and the same
        sentence reaches "message"; "jobs_were_running" keeps reporting only what was
        actually scancelled, because that is a fact this function did establish.
        """
        import json as _json

        from hhemt.workflow import _squeue_live_jobids, parse_tmux_submissions

        _status = self.analysis_paths.analysis_dir / "_status"
        _sub = _status / "_submitted"
        _matched: list[tuple[str, str]] = []
        for _p in sorted(_sub.glob("*.json")) if _sub.is_dir() else []:
            _tok = _p.stem
            if not any(_tok.startswith(pfx) for pfx in rule_classes):
                continue
            try:
                _jid = _json.loads(_p.read_text()).get("slurm_jobid")
            except Exception:
                _jid = None
            if _jid:
                _matched.append((_tok, str(_jid)))
        _observed: dict[str, str] = {}
        try:
            _logs = sorted(
                self.analysis_paths.analysis_log_directory.glob("tmux_session_*.log"),
                key=lambda p: p.stat().st_mtime,
            )
        except OSError:
            _logs = []
        for _lp in _logs:
            try:
                _observed.update(parse_tmux_submissions(_lp.read_text(errors="replace")))
            except OSError:
                continue
        # The liveness query answers THREE states, and the third one is NOT an answer:
        # `_squeue_live_jobids` returns None when squeue is absent, fails, times out, or when
        # there is no run uuid to ask about, and its docstring binds every caller to read that
        # as NOT-KNOWN -- "the caller treats None as NOT-KNOWN (mtime tier governs), never as
        # 'nothing live'". `or set()` here collapsed the third state onto an ANSWER, so on the
        # unanswerable path every tmux-log-observed sim was filtered out by `_jid not in _live`
        # and the whole observed set was dropped: queued sims missed, and the count reported
        # accurately as zero. ABSTAIN instead -- the widening IS the observed set intersected
        # with an answer, so with no answer there is no widening to perform -- and report the
        # abstention below rather than substituting an empty answer for it. The `_submitted/`
        # matches are untouched either way: workers write those at process START, and they
        # never depended on this query.
        _live = _squeue_live_jobids(self._workflow_builder._tmux_slurm_run_uuids())
        _seen = {j for _, j in _matched}
        _skipped_reclaiming = 0
        # Observed sim tokens the abstention withheld, reported only when the abstention
        # actually withheld something. With none the selection is IDENTICAL on both states and
        # nothing was dropped, so asserting an incomplete selection there would be a fresh
        # non-answer of its own (a "did not complete" for a query that had nothing to
        # contribute); with at least one, the two outcomes are exactly what must not be
        # conflated. A token whose sim already COMPLETED is resolved by its flag alone -- no
        # squeue involved -- so the abstention withheld nothing there and it is not counted.
        _withheld: list[str] = []
        for _tok, _jid in _observed.items():
            if not any(_tok.startswith(pfx) for pfx in rule_classes) or _jid in _seen:
                continue
            _sim_done_with_flag = _tok.startswith("run_") and (_status / f"c_{_tok}_complete.flag").exists()
            if _live is None:
                if not _sim_done_with_flag:
                    _withheld.append(_tok)
                continue
            if _jid not in _live:
                continue
            if _sim_done_with_flag:
                _skipped_reclaiming += 1  # sim done; processing (reclaim) in flight
                continue
            _matched.append((_tok, _jid))
            _seen.add(_jid)
        # Both calls below are ACTIONS, and a raise from either is a NON-ANSWER: it says
        # neither that the jobs were cancelled nor that they were not. Each failure is
        # recorded and reported instead of escaping into workflow.py's broad handler, which
        # would discard this function's whole mapping -- the counts, the skipped-reclaiming
        # tally, the driver clause -- and leave the operator a generic message.
        _errors: list[str] = []
        if _withheld:
            # The abstention reaches BOTH report channels, and it is a NON-ANSWER rather than
            # a failure of the calls below, so it reads differently from them: the cancel ran
            # and its selection may be incomplete, which is not the same as "cancelled
            # nothing". `success` follows False because this function's own contract is that
            # a non-answer is never a completed cancel.
            _errors.append(
                f"squeue could not be queried, so {len(_withheld)} SLURM-observed sim token(s) "
                f"were NOT considered (e.g. {_withheld[0]}); the cancelled set is the "
                f"_status/_submitted/ selection alone, so any of them still queued is left running"
            )
        _scancel_err: str | None = None
        if _matched:
            _, _scancel_err = _run_no_raise(
                ["scancel", *[j for _, j in _matched]],
                what=f"scancel of {len(_matched)} job(s) matching {list(rule_classes)}",
                capture_output=True,
            )
            if _scancel_err:
                _errors.append(_scancel_err)
        _, _kill_err = _run_no_raise(
            ["tmux", "kill-session", "-t", session_name],
            what=f"tmux kill-session of '{session_name}'",
            capture_output=True,
        )
        if _kill_err:
            _errors.append(_kill_err)
        if verbose:
            # The driver clause is STATE-DEPENDENT, because "driver session killed" is false
            # when the session was already gone and this print is the only transcript an
            # operator reads at the console. Deliberately NOT neutralised into a sentence
            # true of both states: on the ALIVE path the kill really happened and the
            # operator needs to see it, and a both-states sentence would stop saying so.
            # A FAILED kill is a third state for the same reason: asserting either outcome
            # would report something this call did not produce.
            if _kill_err is not None:
                _driver_clause = "driver session kill FAILED (recorded in errors)"
            elif driver_already_gone:
                _driver_clause = "driver session was ALREADY gone, so this killed no session"
            else:
                _driver_clause = "driver session killed AFTER scancel"
            _scancel_clause = f"; scancel FAILED for {len(_matched)} selected job(s)" if _scancel_err else ""
            # The console carries the same claim as the mapping (an operator reads the console,
            # a consumer reads the mapping, and a defect surviving in either channel is the same
            # defect one reader over), so the widening clause states what ACTUALLY happened:
            # "tmux-log∩squeue live" is false when the query could not answer.
            _widening_clause = (
                "tmux-log∩squeue live"
                if _live is not None
                else f"tmux-log NOT widened: squeue could not answer, {len(_withheld)} observed token(s) withheld"
            )
            print(
                f"[Cancel] Selective cancel: {len(_matched)} job(s) matching {list(rule_classes)} "
                f"({len(_seen)} distinct jobids: _submitted/ + {_widening_clause}; "
                f"{_skipped_reclaiming} skipped as sim-done/reclaiming); {_driver_clause}; "
                f"other jobs left running{_scancel_clause}.",
                flush=True,
            )
        return {
            "success": not _errors,
            "session_canceled": _kill_err is None,
            "workers_canceled": bool(_matched) and _scancel_err is None,
            # None is the contract's "not determined" (see cancel()'s jobs_were_running
            # docstring): a scancel that could not run established nothing about the jobs it
            # was handed, so False here would report a determined absence of cancellations.
            "jobs_were_running": (bool(_matched) if _scancel_err is None else None),
            "message": (
                f"Cancelled {len(_matched)} job(s) matching {list(rule_classes)}; "
                f"processing jobs left running; driver session killed."
                if not _errors
                else f"Selective cancel did not complete: {'; '.join(_errors)}"
            ),
            "session_name": session_name,
            "errors": _errors,
            # EMPTY when the scancel could not run: this key is documented as "the (token,
            # jobid) pairs SCANCELLED" and its one consumer (_wait_for_tmux_session_completion) reads a
            # non-empty list as "Cancelled N simulation job(s)". Handing it the SELECTED
            # set on the failure path would state a cancellation that never happened --
            # the same non-answer-as-positive-finding this helper exists to remove, at the
            # one field the caller actually branches on.
            "cancelled": _matched if _scancel_err is None else [],
        }

    def cancel(
        self,
        verbose: bool = True,
        wait_timeout: int = 120,
        debug: bool = False,
        *,
        rule_classes: tuple[str, ...] | None = None,
    ) -> dict:
        """
        Cancel ongoing tmux workflow for this analysis.

        The method has a default branch and a selective branch. By default,
        with ``rule_classes=None``, the method sends SIGINT to the Snakemake
        process running in the tmux session. The SIGINT triggers the built-in
        ``cancel_jobs()`` of Snakemake to cancel ALL worker jobs. With ``rule_classes`` set the method sends NO
        SIGINT. The method scancels only the running AND pending jobs whose rule token starts with one of the
        prefixes, then kills the tmux session, deliberately
        leaving other jobs, such as post-sim processing, running. See ``_selective_cancel``.

        The method uses persistent log data to identify the session, so the method works across
        terminal sessions, as in closing the terminal, reopening, reinitializing the analysis, and calling cancel.

        **Key features:**
        - Checks if session is actually running before attempting cancellation, and
          distinguishes a gone session, where the selective arm still cancels the sims, from a
          probe that could not answer. The method reports the probe as unknown and never as completion
        - Default branch sends SIGINT to the Snakemake process for clean cancellation
        - Waits for Snakemake to finish canceling worker jobs
        - Asks SLURM whether any worker job recorded under the driver's run uuids is
          still live, and reports the workers unverified when the check is unable to run
        - Gracefully handles a session that no longer exists

        Parameters
        ----------
        verbose : bool, default=True
            Print progress messages
        wait_timeout : int, default=120
            Maximum seconds to wait for Snakemake process exit
        debug : bool, default=False
            Print detailed per-iteration diagnostics during the wait loop
        rule_classes : tuple of str, or None
            Rule-token prefixes, such as ``("run_", "simulation_")``. When
            given, the selective arm runs instead. No SIGINT is sent. The pending jobs and the
            running jobs of the rule classes are scancelled. The tmux session of the driver
            is killed, and processing jobs are left running.

        Returns
        -------
        dict
            Cancellation status with keys:
            - ``success`` as bool. True when no session is recorded or the recorded session no
              longer exists. On the full cancel, True only when no step recorded an error
              and no worker job was found still live. When no Snakemake PID can be found,
              the method kills the session and reports success True, with the missing PID recorded in
              ``errors``. The selective path returns False when the
              UNKNOWN arm below applies, whenever an external call of the path raised, and when the
              liveness query could not answer and the observed-sim widening was abstained
              from. Each case is a non-answer and not a completed cancel.
            - ``session_canceled`` as bool. On the selective path, False when the
              driver's session was already gone and the call killed no process, and when the
              kill itself raised and the call killed no process either.
            - ``workers_canceled`` as bool. On the full cancel, True only when the worker check
              ran and found no live worker job, and False when the check could not run. On
              the selective path, True when at least one job was scancelled.
            - ``jobs_were_running`` as bool or None. False when no session is recorded. None on the
              full cancel when the recorded session no longer exists, because only the driver's
              session was checked and the workers that the driver submitted were not. On the selective path,
              True when at least one job was scancelled. None when EITHER the session probe or the scancel could not
              answer, because False there would assert a determined absence that neither
              probe nor scancel established.
            - ``message`` as str
            - ``session_name`` as str or None
            - ``analysis_id`` as str, absent on the selective path
            - ``errors`` as list[str] of any errors encountered
            - ``cancelled`` as a list of token and jobid pairs, present on the selective path only

        Examples
        --------
        Cancel from the same session:

        ```python
        result = analysis.submit_workflow(wait_for_completion=False)
        # ... later decide to cancel ...
        cancel_result = analysis.cancel()
        ```

        Cancel from a new terminal session:

        ```python
        analysis = TRITONSWMM_analysis("config.yaml", system)
        cancel_result = analysis.cancel()  # Loads session name from log
        ```
        """
        import datetime
        import subprocess

        if verbose:
            print(
                f"[Cancel] Checking workflow status for analysis '{self.cfg_analysis.analysis_id}'",
                flush=True,
            )

        # Load session info from persistent log
        session_name = self.log.tmux_session_name.get()
        snakemake_pid = self.log.snakemake_pid.get()
        analysis_id = self.cfg_analysis.analysis_id

        # Step 0: Check if tmux session exists
        if not session_name:
            if verbose:
                print(
                    f"[Cancel] No tmux session recorded for analysis '{analysis_id}'",
                    flush=True,
                )
            return {
                "success": True,
                "session_canceled": False,
                "workers_canceled": False,
                "jobs_were_running": False,
                "session_name": None,
                "analysis_id": analysis_id,
                "message": f"No workflow session found for analysis '{analysis_id}'",
                "errors": [],
            }

        # Step 0b: is the driver's tmux session still there? Three answers, not two -- see
        # _probe_state. A non-zero return says the SESSION is gone and says nothing about
        # the sims that session submitted: `_status/_submitted/` is written by the workers
        # and outlives the driver, and a PENDING sim has not written one yet. GONE therefore
        # still dispatches the selective arm below; returning "already completed" on it left
        # the sims running with nothing watching them.
        _session_state, _session_detail = _probe_state(["tmux", "has-session", "-t", session_name])

        if _session_state == _PROBE_UNKNOWN:
            # The probe declined to answer, so neither branch below is available: reporting
            # "already completed" would fabricate an absence, and dispatching the selective
            # arm would act on a session whose existence was never determined. Report the
            # non-answer and claim nothing.
            if verbose:
                print(
                    f"[Cancel] Could not determine whether tmux session '{session_name}' exists ({_session_detail})",
                    flush=True,
                )
            return {
                "success": False,
                "session_canceled": False,
                "workers_canceled": False,
                # NOT False: `False` asserts that nothing was running, and this probe
                # established nothing. `None` is the contract's "not determined".
                "jobs_were_running": None,
                "session_name": session_name,
                "analysis_id": analysis_id,
                "message": (
                    f"Could not determine whether tmux session '{session_name}' is still running "
                    f"({_session_detail}). Nothing was cancelled, so whether any simulation job is "
                    f"queued or running is UNKNOWN, not zero."
                ),
                "errors": [f"tmux has-session probe could not answer: {_session_detail}"],
            }

        if _session_state == _PROBE_GONE:
            if verbose:
                if rule_classes is None:
                    # Same statement as the returned mapping's message: the session is gone,
                    # nothing was cancelled, and the workers it submitted were not checked.
                    print(
                        f"[Cancel] Tmux session '{session_name}' no longer exists; nothing was cancelled, "
                        f"and whether the jobs it submitted are still running was not checked",
                        flush=True,
                    )
                else:
                    # The selective arm runs on this path, so "workflow already completed" is
                    # the one thing this transcript must NOT say: the driver is gone and its
                    # submitted sims are not, which is precisely why they are about to be
                    # cancelled. The mapping already reports it that way; the console must
                    # not contradict it.
                    print(
                        f"[Cancel] Tmux session '{session_name}' no longer exists; the sims it "
                        f"submitted are NOT thereby gone, so the selective cancel still runs",
                        flush=True,
                    )
            if rule_classes is None:
                # The FULL cancel has nothing left to signal, so a gone session is its
                # documented no-op arm. The SELECTIVE arm does not stop here -- it reaches
                # the sim class below, which is why this return is conditional.
                #
                # `jobs_were_running` is None, not False: this arm checked the DRIVER's
                # session and never asked the scheduler about the workers that session
                # submitted, which outlive it (see the comment above), so False would assert
                # an absence that no probe established. The message makes the same statement
                # in words, because the CLI prints this mapping to the reader as it stands.
                return {
                    "success": True,
                    "session_canceled": False,
                    "workers_canceled": False,
                    "jobs_were_running": None,
                    "session_name": session_name,
                    "analysis_id": analysis_id,
                    "message": (
                        f"Tmux session '{session_name}' no longer exists. Nothing was cancelled, "
                        f"and whether any job it submitted is still queued or running was not checked."
                    ),
                    "errors": [],
                }

        # Session exists, proceed with cancellation
        if verbose and _session_state == _PROBE_ALIVE:
            print(
                f"[Cancel] Canceling workflow in tmux session '{session_name}'",
                flush=True,
            )

        errors = []

        # Step 1b: SELECTIVE arm, dispatched BEFORE Step 1's PID resolution below, because
        # this arm never reads the PID and resolving it first made the arm unreachable on
        # the path it exists for (the PID-not-found return inside Step 1 kills the session
        # and cancels no sim). Deliberately NOT reordered back, and deliberately left
        # labelled 1b rather than renumbered: _selective_cancel's docstring names this site
        # as "Step 1b of cancel()".
        #
        # Step 2's SIGINT reaches Snakemake's
        # cancel_jobs(), which cancels EVERY in-flight job -- sims and processing alike
        # -- and cannot be made selective, so a filtered cancel scancels the chosen
        # jobids itself. That is ONE methodology with two branches, not a parallel path.
        #
        # WHY tmux kill-session AFTER, and why its weakness is the point. SIGHUP does
        # NOT reach Snakemake's handler (it registers SIGTERM only), so the executor's
        # scancel path is never invoked -- MEASURED 2026-08-29, three queued jobs
        # survived with their submit times intact. That is exactly what this branch needs:
        # the driver is removed WITHOUT cancelling the processing jobs we deliberately
        # spared. They are independent allocations, they run to completion, and a later
        # run resumes them through the submission sentinels.
        #
        # HOST-LOCALITY is NOT addressed here and is not this mechanism's problem: these
        # tmux calls have no ssh and no-op against a compute-node driver. The DU guard
        # (the free-disk watchdog in the workflow builder's tmux wait loop, which calls
        # this arm when free space falls below its floor) runs WHERE the driver runs,
        # guarding that driver's own disk.
        if rule_classes is not None:
            # Step 1b body lives in _selective_cancel: one methodology, two
            # arms — the SIGINT arm below cancels everything; this arm cancels the sim class
            # (pending + running) and leaves post-sim processing alone.
            _selective_result = self._selective_cancel(
                rule_classes=rule_classes,
                session_name=session_name,
                verbose=verbose,
                driver_already_gone=(_session_state == _PROBE_GONE),
            )
            if _session_state == _PROBE_GONE:
                # _selective_cancel reports "driver session killed", which is untrue on this
                # path: the session was already gone, so its kill-session was a no-op and the
                # scancel is the only action that took effect. Keep the scancel facts and
                # replace the two fields the driver's absence falsifies -- otherwise the
                # operator is told a session was killed by this call when none existed.
                if _selective_result.get("errors"):
                    # The selective arm recorded a failure, so the sentence below must not
                    # claim its sims "were cancelled": that is the same claim the mapping
                    # stopped making one level down, and rewriting the message here would
                    # reinstate it from the outer frame.
                    _gone_message = (
                        f"Driver session '{session_name}' was already gone when the cancel ran, so "
                        f"no session was killed. The selective cancel did NOT complete: "
                        f"{'; '.join(_selective_result['errors'])}"
                    )
                else:
                    _gone_message = (
                        f"Driver session '{session_name}' was already gone when the cancel ran, so "
                        f"no session was killed; "
                        f"{len(_selective_result.get('cancelled') or ())} simulation job(s) matching "
                        f"{list(rule_classes)} were cancelled and processing jobs left running."
                    )
                _selective_result = {
                    **_selective_result,
                    "session_canceled": False,
                    "message": _gone_message,
                }
            return _selective_result

        # Step 1: Get current Snakemake PID (may have changed since submission)
        current_pid = self._workflow_builder._get_snakemake_pid_from_tmux(session_name)
        if current_pid:
            snakemake_pid = current_pid
        elif not snakemake_pid:
            # Could not find PID - try killing session directly
            if verbose:
                print(
                    "[Cancel] WARNING: Could not find Snakemake PID. Killing tmux session directly.",
                    flush=True,
                )
            _, _kill_err = _run_no_raise(
                ["tmux", "kill-session", "-t", session_name],
                what=f"tmux kill-session of '{session_name}'",
                capture_output=True,
            )
            if _kill_err is not None:
                # A raise from the kill is a NON-ANSWER about the session: it is no evidence
                # the session was ended and none that it survived. Both fields below used to
                # assert the kill happened, so they now report what was determined instead.
                errors.append(_kill_err)
                if verbose:
                    print(f"[Cancel]   ✗ {_kill_err}", flush=True)
            self.log.workflow_canceled.set(True)
            self.log.workflow_cancellation_time.set(datetime.datetime.now().isoformat())

            return {
                "success": _kill_err is None,
                "session_canceled": _kill_err is None,
                "workers_canceled": False,  # Unknown
                "jobs_were_running": True,
                "session_name": session_name,
                "analysis_id": analysis_id,
                "message": (
                    "Tmux session killed (PID not found - worker cleanup uncertain)"
                    if _kill_err is None
                    else f"Could not kill tmux session (PID not found): {_kill_err}"
                ),
                "errors": ["Could not find Snakemake PID for clean cancellation", *errors],
            }

        # Step 2: Send SIGINT to Snakemake process
        if verbose:
            print(
                f"[Cancel] Sending SIGINT to Snakemake (PID {snakemake_pid})...",
                flush=True,
            )

        try:
            os.kill(snakemake_pid, signal.SIGINT)
            if verbose:
                print("[Cancel]   ✓ SIGINT sent", flush=True)
        except ProcessLookupError:
            if verbose:
                print(
                    f"[Cancel]   ⚠ Process {snakemake_pid} already exited",
                    flush=True,
                )
        except PermissionError as e:
            error_msg = f"Permission denied sending SIGINT to PID {snakemake_pid}: {e}"
            errors.append(error_msg)
            if verbose:
                print(f"[Cancel]   ✗ {error_msg}", flush=True)

        # Step 3: Wait for Snakemake to finish canceling jobs
        if verbose:
            print(
                f"[Cancel] Waiting for Snakemake to cancel worker jobs (timeout: {wait_timeout}s)...",
                flush=True,
            )

        start_time = time.time()
        process_exited = False
        # Tracked APART from process_exited, because "ps could not run" and "ps ran and said
        # the process is gone" are different findings. Collapsing them let the timeout
        # message below claim a wait that never ran to its end.
        process_exit_unknown = False

        while time.time() - start_time < wait_timeout:
            time.sleep(2)

            # Check if process still exists using ps (works across permission boundaries)
            _ps_check, _ps_err = _run_no_raise(
                ["ps", "-p", str(snakemake_pid)],
                what=f"ps -p {snakemake_pid}",
                capture_output=True,
            )
            elapsed = int(time.time() - start_time)
            if _ps_err is not None:
                # A `ps` that will not run answers NOTHING about the process. Reporting
                # `process_exited` here would turn a cannot-answer into the determined
                # absence this whole contract exists to remove, so the loop stops with the
                # state marked unknown and the failure carried into the returned mapping.
                process_exit_unknown = True
                errors.append(_ps_err)
                if verbose:
                    print(f"[Cancel]   ⚠ {_ps_err}", flush=True)
                break
            if debug:
                print(
                    f"[Cancel]   [debug] ps returncode={_ps_check.returncode} at {elapsed}s",
                    flush=True,
                )
            if _ps_check.returncode != 0:
                process_exited = True
                if verbose:
                    print(
                        "[Cancel]   ✓ Snakemake process exited",
                        flush=True,
                    )
                break

        if not process_exited:
            if process_exit_unknown:
                # The non-answer is already in `errors`; only the operator's next-step line
                # belongs here, because the timeout entry below would be false.
                if verbose:
                    print(
                        "[Cancel]   (Killing tmux session anyway)",
                        flush=True,
                    )
            else:
                error_msg = f"Snakemake process {snakemake_pid} did not exit within {wait_timeout}s"
                errors.append(error_msg)
                if verbose:
                    print(f"[Cancel]   ⚠ {error_msg}", flush=True)
                    print(
                        "[Cancel]   (Killing tmux session anyway)",
                        flush=True,
                    )

        # Step 4: count this driver's worker jobs SLURM still shows as live. They are found
        # by the run uuids the driver recorded (`sacct --name`) over the last two days;
        # when no uuid is recorded or sacct fails, the workers are reported UNVERIFIED --
        # an error, so `success` is False -- rather than canceled.
        if verbose:
            print("[Cancel] Verifying worker jobs are canceled...", flush=True)

        worker_count = 0
        workers_verified = True
        unverified_msg = "Could not verify worker job status"
        try:
            import getpass

            from hhemt.slurm_liveness import _SACCT_DEAD_STATES

            # The SLURM executor names every worker job with the driver's run uuid, never
            # with the analysis id, so the jobs are found by that name. A resumed driver's
            # adopted jobs carry an earlier driver's uuid, so every recorded uuid is asked for.
            run_uuids = self._workflow_builder._tmux_slurm_run_uuids()
            starttime = (datetime.datetime.now() - datetime.timedelta(days=2)).strftime("%Y-%m-%dT%H:00")
            result = None
            if run_uuids:
                result = subprocess.run(
                    [
                        "sacct",
                        "-u",
                        getpass.getuser(),
                        "-X",
                        "--parsable2",
                        "--noheader",
                        "--clusters",
                        "all",
                        "--name",
                        ",".join(run_uuids),
                        "--starttime",
                        starttime,
                        "-o",
                        "JobName,State",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=5,
                )

            if result is not None and result.returncode == 0:
                for line in result.stdout.splitlines():
                    parts = line.split("|")
                    if len(parts) < 2 or not parts[1].split():
                        continue
                    if parts[0] in run_uuids and parts[1].split()[0] not in _SACCT_DEAD_STATES:
                        worker_count += 1

            if result is None or result.returncode != 0:
                workers_verified = False
                errors.append(unverified_msg)
                if verbose:
                    print(f"[Cancel]   ⚠ {unverified_msg}", flush=True)
            elif worker_count > 0:
                error_msg = f"{worker_count} worker jobs still running (Snakemake may not have canceled them)"
                errors.append(error_msg)
                if verbose:
                    print(f"[Cancel]   ⚠ {error_msg}", flush=True)
            elif verbose:
                print("[Cancel]   ✓ All worker jobs canceled", flush=True)

        except Exception as exc:
            # The arm is GENERAL rather than (TimeoutExpired, FileNotFoundError), and it is
            # widened rather than wrapped by a second handler: the conclusion is identical
            # for any raise from these calls -- the workers are UNVERIFIED, never assumed
            # cancelled -- while the narrow tuple let every other exception escape into
            # workflow.py's broad handler, which replaced this whole cancel report with a
            # generic message.
            #
            # `unverified_msg` is appended VERBATIM and stays the SOLE entry, because its
            # exact text is a published contract (tests/test_cancel_worker_check.py asserts
            # this string is in `errors`). The exception's identity is diagnostic rather
            # than part of that contract, so it goes to the console, where no consumer
            # parses it -- appending it to `errors` would edit a published list to carry a
            # detail nobody reads programmatically.
            workers_verified = False
            errors.append(unverified_msg)
            if verbose:
                print(f"[Cancel]   ⚠ {unverified_msg} ({type(exc).__name__}: {exc})", flush=True)

        # Step 5: Kill tmux session
        if verbose:
            print("[Cancel] Cleaning up tmux session...", flush=True)

        _kill_result, _kill_err = _run_no_raise(
            ["tmux", "kill-session", "-t", session_name],
            what=f"tmux kill-session of '{session_name}'",
            capture_output=True,
            text=True,
        )

        if _kill_err is not None:
            # No stderr to read and no returncode to branch on, so the failure IS the
            # finding: recorded in `errors`, which is what turns `success` False below.
            # Claiming "terminated" here would assert a kill that never ran.
            errors.append(_kill_err)
            if verbose:
                print(f"[Cancel]   ✗ {_kill_err}", flush=True)
        elif _kill_result.returncode == 0:
            if verbose:
                print("[Cancel]   ✓ Tmux session terminated", flush=True)
        else:
            error_msg = f"Failed to kill tmux session: {_kill_result.stderr.strip()}"
            errors.append(error_msg)
            if verbose:
                print(f"[Cancel]   ✗ {error_msg}", flush=True)

        # Step 6: Update analysis log
        self.log.workflow_canceled.set(True)
        self.log.workflow_cancellation_time.set(datetime.datetime.now().isoformat())

        success = len(errors) == 0 and worker_count == 0

        if verbose:
            if success:
                print("[Cancel] ✓ Workflow canceled successfully", flush=True)
            else:
                print(
                    "[Cancel] ✗ Cancellation completed with warnings/errors",
                    flush=True,
                )

        return {
            "success": success,
            "session_canceled": True,
            "workers_canceled": workers_verified and worker_count == 0,
            "jobs_were_running": True,
            "session_name": session_name,
            "analysis_id": analysis_id,
            "message": ("Workflow canceled" if success else f"Cancellation issues: {'; '.join(errors)}"),
            "errors": errors,
        }


# %%
# Driver-reachability probe contract: ALIVE / GONE / UNKNOWN.
#
# A yes/no question asked over a bare subprocess has THREE outcomes, and only one of them
# is a negative answer. Collapsing the third onto either of the others converts "the probe
# could not answer" into a positive claim -- in `cancel()` that claim is "the workflow
# already completed" with `jobs_were_running: False`, which is how an unanswerable probe
# came to report a determined absence. The vocabulary is module-level rather than local to
# `cancel()` so that a second probe needing the same answer calls this classification
# instead of minting a copy that drifts against it.
_PROBE_ALIVE = "alive"
_PROBE_GONE = "gone"
_PROBE_UNKNOWN = "unknown"


def _probe_state(argv: list[str]) -> tuple[str, str | None]:
    """Classify a yes/no external probe as ALIVE, GONE or UNKNOWN.

    Returns ``(state, detail)``. ``detail`` is ``None`` for ALIVE and an operator-readable
    reason otherwise: the exception's type and message for UNKNOWN, the exit status or the
    command's stderr for GONE.

    A RAISE IS UNKNOWN AND NEVER GONE, and that is the reason the third state exists. An
    unloaded `tmux` module on an Lmod cluster raises `FileNotFoundError` out of a bare argv
    instead of returning non-zero, so reading a raise as a negative answer reports an
    absence that the probe never established -- an operator sees "nothing was running"
    where the truth is "the question was never answered".

    Deliberately a helper rather than three inline branches: the classification IS the
    contract, so a second probe that needs the same three states calls this instead of
    re-deriving which outcome means what.
    """
    import subprocess

    try:
        proc = subprocess.run(argv, capture_output=True, text=True)
    except Exception as exc:  # UNKNOWN is this contract's third state, not an error to raise
        return _PROBE_UNKNOWN, f"{type(exc).__name__}: {exc}"
    if proc.returncode == 0:
        return _PROBE_ALIVE, None
    return _PROBE_GONE, (getattr(proc, "stderr", "") or "").strip() or f"exit {proc.returncode}"


def _run_no_raise(
    argv: list[str],
    *,
    what: str,
    **run_kwargs: Any,
) -> tuple[Any, str | None]:
    """Run an ACTION whose failure must not escape `cancel()`; return ``(result, error)``.

    ``result`` is the ``subprocess.CompletedProcess`` when the call ran and ``None`` when it
    raised; ``error`` is ``None`` on success and an operator-readable sentence otherwise.
    Both are typed ``Any`` deliberately: this module binds ``subprocess`` FUNCTION-LOCALLY
    (so ``subprocess.CompletedProcess`` is unavailable as a module-scope annotation, and
    without ``from __future__ import annotations`` a quoted one would not resolve either),
    and the callers do no more than read ``returncode``/``stderr`` off a non-``None`` result.

    A RAISE IS A NON-ANSWER, NOT A NEGATIVE RESULT, which is why the failure is RETURNED
    rather than re-raised or swallowed. ``scancel`` and ``tmux kill-session`` are actions: a
    raise from one is no evidence that the job was cancelled and no evidence that it was not,
    so a caller reporting either conclusion from it would be inventing one. The same argument
    governs ``ps``, whose raise says nothing about whether the process exited. Left uncaught,
    such a raise escaped ``cancel()`` into :mod:`hhemt.workflow`'s broad handler, which
    replaced this module's own cancel mapping -- job counts, skipped-reclaiming, the driver
    clause -- with a generic message, so the operator lost the non-answer AND its context.

    ``what`` names the action inside the returned sentence, so the caller's ``errors`` list
    says WHICH of the cancel's calls could not be asked rather than only what was raised.

    Deliberately NOT ``_probe_state``: that helper classifies a YES/NO question as
    ALIVE/GONE/UNKNOWN, and an action has no "gone" reading. Routing an action's failure
    through it would name a state the action never had.
    """
    import subprocess

    try:
        return subprocess.run(argv, **run_kwargs), None
    except Exception as exc:  # a non-answer is this contract's third state, not an error to raise
        return None, f"{what} failed ({type(exc).__name__}: {exc})"


def _recommendation_ladder(
    *,
    setup_complete: bool,
    all_prepared: bool,
    all_run: bool,
    proc_complete: bool,
    summaries_exist: bool,
    n_not_prepared: int = 0,
    n_not_run: int = 0,
) -> tuple[str, RunMode, str]:
    """The workflow-status recommendation ladder, as a PURE function of its five booleans.

    Ordered: upstream incompleteness wins over downstream completion, so an operator holding
    a stale consolidation marker over an unprepared scenario is told to RESUME, not to wipe.
    ``current_phase`` is assigned by exactly one arm and IS the ladder's verdict. Extracted
    from ``TRITONSWMM_analysis.get_workflow_status`` so the ordering is unit-testable with no
    fixture, no compile and no shared cache.
    """
    if not setup_complete:
        return "setup", RunMode.fresh, "Setup incomplete. Use 'fresh' mode to process system inputs."
    if not all_prepared:
        return "preparation", RunMode.resume, f"Use 'resume' to create {n_not_prepared} remaining scenarios."
    if not all_run:
        return "simulation", RunMode.resume, f"Use 'resume' to run the simulations of {n_not_run} incomplete scenarios."
    if not proc_complete:
        return "processing", RunMode.resume, "Use 'resume' to process simulation outputs."
    if not summaries_exist:
        return "consolidation", RunMode.resume, "Use 'resume' to consolidate analysis summaries."
    # 'fresh' is the only actionable mode for a complete analysis (resume has nothing left
    # to do); a caller acts on it as run(from_scratch=status.recommended_mode == "fresh").
    return "complete", RunMode.fresh, "All phases complete. Use 'fresh' to redo the analysis from scratch."
