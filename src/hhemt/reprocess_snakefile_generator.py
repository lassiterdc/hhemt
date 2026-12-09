"""Reprocess-scoped Snakefile generator.

Emits a Snakefile containing only the downstream rules from ``start_with``
onward (``process_*`` / ``consolidate`` / ``plot_*`` / ``export_scenario_status``
/ ``render_report``), reusing the shared rule-emission helpers on
:class:`hhemt.workflow.SnakemakeWorkflowBuilder`.

Per-scenario simulation completion flags (``_status/c_run_*_complete.flag``)
are declared as plain ``input:`` files on downstream rules rather than as
outputs of ``rule run_*`` — so the reprocess driver never attempts a
simulation. ``SIM_IDS`` is filtered at generation time to scenarios whose
``c_run_*`` flag already exists on disk; live or never-started scenarios
are silently excluded.

Distinct from :mod:`hhemt.bundle.snakefile_generator`
(bundle-side, render-only); this is the wider source-side sibling.

Public surface
--------------

``generate_reprocess_snakefile(builder, *, start_with, overwrite=True) -> str``
    Return the reprocess Snakefile body as a string.

``write_reprocess_snakefile(builder, *, start_with, overwrite=True) -> Path``
    Write the Snakefile to ``{analysis_dir}/Snakefile.reprocess`` and return
    the path.

Stage → re-emitted rule families (from the reprocess phase plan):

* ``process``:     ``process_*`` + ``consolidate`` + plot + export + render
* ``consolidate``: ``consolidate`` + plot + export + render
* ``render``:      plot + export + render

For ``start_with="consolidate"``, the rule consolidate's ``input:`` references
the existing ``c_run_*`` sim flags directly rather than chaining through
``d_process_*`` flag outputs — process rules are excluded from the reprocess
Snakefile, so depending on their outputs would fail DAG resolution.

For ``start_with="render"``, no upstream rules are emitted; the render and
plot rules consume their existing inputs from disk and Snakemake's mtime
trigger re-fires only what the caller invalidated (typically the report
artifacts).
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Literal

from hhemt.report_plot_ids import (
    LABEL_GLOBALS_BLOCK,
)
from hhemt.report_plot_ids import (
    plot_output_template as _plot_output_template,
)
from hhemt.workflow import (
    _process_which_for,
    _render_target_plan,
    _resolve_rule_all_extensions,
    _scenario_summaries_present,
    _shape_report_cfg,
)

if TYPE_CHECKING:
    from hhemt.analysis import TRITONSWMM_analysis
    from hhemt.workflow import SnakemakeWorkflowBuilder


START_STAGES = ("process", "consolidate", "render")


def _enabled_models(builder: SnakemakeWorkflowBuilder) -> list[str]:
    """The enabled models: the ONE run plan's adapter keys (ADR-4, DR-12)."""
    from hhemt.run_plan import run_plan

    enabled = list(run_plan(builder.analysis).adapter_keys)
    if not enabled:
        raise ValueError("No adapters listed! List at least one adapter key in the analysis config's adapter_keys.")
    return enabled


def _available_event_ids(
    analysis: TRITONSWMM_analysis,
    *,
    enabled_models: list[str],
    all_event_ids: list[str],
) -> list[str]:
    """Filter ``all_event_ids`` to events whose per-enabled-model summary files exist.

    Per-EVENT summary-existence predicate — the non-sensitivity per-event
    analogue of the sensitivity whole-sub gate. An event is reportable iff
    EVERY enabled model's per-sim summary exists on disk, mirroring
    ``processing_analysis._retrieve_combined_output`` (which raises
    ``FileNotFoundError`` on ANY absent per-mode summary, so the report target
    is only satisfiable when all enabled modes' summaries are present).

    Replaces the prior ``c_run``-flag predicate, which was a STRICTLY WEAKER
    signal (Gotcha 34): a sim can have run (``c_run`` present) with its summary
    absent — e.g. after a ``regenerate_existing`` deletion — which enumerated an
    unsatisfiable per-sim ``report()`` target and made ``render_report`` raise
    ``WorkflowError: File ... marked for report but does not exist``. Events
    missing any enabled model's summary are dropped from the reprocess
    Snakefile's ``SIM_IDS``. Path-only (no ``TRITONSWMM_scenario`` instantiation)
    via the shared ``workflow._scenario_summaries_present`` helper.
    """
    return [event_id for event_id in all_event_ids if _scenario_summaries_present(analysis, event_id, enabled_models)]


def generate_reprocess_snakefile(
    builder: SnakemakeWorkflowBuilder,
    *,
    start_with: Literal["process", "consolidate", "render"],
    override_report_formats: list[str] | None = None,
) -> str:
    """Generate the reprocess Snakefile body as a string.

    Parameters
    ----------
    builder
        The analysis's ``SnakemakeWorkflowBuilder``. Provides config, paths,
        resource builders, and the rule-emission helpers shared with the
        source-side ``generate_snakefile_content``.
    start_with
        Stage to start reprocessing from. Determines which downstream rule
        families are emitted (see module docstring).
    override_report_formats
        Report formats the render rule targets. ``None`` reads
        ``report.interactive.report_html_mode``: ``auto`` targets the format-neutral
        marker file, ``html`` and ``zip`` target that format. A list overrides it.

    Notes
    -----
    Per cleanup-rerun-delete-redesign Phases 3 + 4, the legacy
    rule-shell-level overwrite toggle is retired in favor of
    ``override_force_rerun``-driven flag invalidation
    (``_delete_flags_for_force_rerun``) which also invalidates the matching
    per-scenario log records so the runner's ``_already_written`` crash-
    recovery gate re-fires write paths under force-rerun. Reprocess never
    clears raw outputs — ``override_clear_raw`` is omitted from the emitted
    rule shells (equivalent to passing ``"none"`` at runtime).
    """
    if start_with not in START_STAGES:
        raise ValueError(f"start_with must be one of {START_STAGES!r}; got {start_with!r}")

    from hhemt.scenario import compute_event_id_slug

    cfg_analysis = builder.cfg_analysis
    analysis_dir = builder.analysis_paths.analysis_dir
    log_dir = builder.analysis_paths.analysis_log_directory
    log_dir_str = str(log_dir)
    conda_env_path = str(builder._get_conda_env_path())
    config_args = builder._get_config_args()
    compression_level = 5
    analysis_id_str = str(cfg_analysis.analysis_id)

    # Determine the enabled model set and full event list (mirror
    # generate_snakefile_content's prelude).
    enabled_models = _enabled_models(builder)
    n_sims = len(builder.analysis.df_sims)
    all_event_ids = [
        compute_event_id_slug(builder.analysis._retrieve_weather_indexer_using_integer_index(i)) for i in range(n_sims)
    ]
    iloc_by_event_id = {all_event_ids[i]: i for i in range(n_sims)}

    # Filter to events whose per-enabled-model summary files exist (the predicate
    # consolidation/render require). Reprocess never spawns sims; an event whose
    # summary is absent (c_run-present/summary-absent divergence, Gotcha 34) would
    # enumerate an unsatisfiable per-sim report target, so it is silently excluded.
    available_event_ids = _available_event_ids(
        builder.analysis,
        enabled_models=enabled_models,
        all_event_ids=all_event_ids,
    )
    # REPORT_EVENT_IDS keeps every event with its summaries present, removed events included (the predicate reads
    # the analysis-level record, D23(d)); SIM_IDS drops the removed ones so no per-event rule is planned for them
    # (D24 (g)). A pending record reads as removed and nothing is deleted at generation.
    from hhemt.scenario_records import event_ids_for_plan

    report_event_ids = list(available_event_ids)
    available_event_ids = event_ids_for_plan(builder.analysis_paths.analysis_dir, report_event_ids)

    # Resource blocks (mirror source-side shapes; reprocess uses the same
    # processing/consolidation partitions because the work is identical).
    process_resources = builder._build_resource_block(
        partition=cfg_analysis.hpc_setup_and_analysis_processing_partition,
        runtime_min=120,
        mem_mb=cfg_analysis.hpc_mem_allocation_for_sim_output_processing_mb,
        nodes=1,
        tasks=1,
        cpus_per_task=2,
    )
    # The production site's block (``_consolidate_scenario_resources``), so the restored rule asks for the same
    # allocation it does there.
    consolidate_scenario_resources = builder._consolidate_scenario_resources()
    consolidate_resources = builder._build_resource_block(
        partition=cfg_analysis.hpc_setup_and_analysis_processing_partition,
        runtime_min=30,
        mem_mb=cfg_analysis.hpc_mem_allocation_for_analysis_output_consolidation_mb,
        nodes=1,
        tasks=1,
        cpus_per_task=2,
    )

    # Ensure log dirs exist before any rule fires.
    (analysis_dir / "_status").mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / "sims").mkdir(parents=True, exist_ok=True)

    # Report extension resolution (matches source-side via _resolve_rule_all_extensions).
    static_backend = builder._get_report_cfg_static_backend()
    _ext = _resolve_rule_all_extensions(static_backend)
    _render_plan = _render_target_plan(
        override_report_formats, _shape_report_cfg(builder.analysis).interactive.report_html_mode
    )
    render_targets_in_rule_all = "".join(f",\n        {target}" for target in _render_plan.rule_all_targets)

    # ADR-2 (OE-1 anti-drift): the reprocess rule_all / render_report per-sim
    # input stems derive from the same single-source helper as the rule OUTPUTS,
    # so a future stem-grammar change cannot desync inputs from outputs.
    #
    # ONE composite page per event (renderer_kind "event_page") replaces the two
    # per-figure entries. `_build_plot_rule_block_per_sim` -- the SHARED producer
    # this generator calls below -- emits exactly that one rule, so naming the
    # retired peak_flood_depth / conduit_flow stems here demanded files no rule
    # produced and failed DAG build with MissingInputException. The composite is
    # NON-SENSITIVITY-ONLY: the per-member rules still emit two separate figures.
    _ep_per_sim = _plot_output_template(
        renderer_kind="event_page",
        subdir="plots/per_sim/{event_id}",
        event_id="{event_id}",
    ).replace("__OUTPUT_EXT__", _ext["per_sim_event_page"])

    # Per-plot disable parity with the production generator (workflow.py's
    # `_plot_items`). Built ONCE, in the standard set's renderer order, filtered by
    # report_config.disabled_renderers -- then interpolated into BOTH `rule all`
    # and `render_report` so enumeration and emission cannot drift. This generator
    # has now failed that way three times (Gotcha 37 subs/events, Gotcha 39
    # Snakefile selection, and the stem mismatch above); building the list once is
    # what makes a fourth structurally impossible.
    from hhemt.report_renderers._reporting_sets import renderer_active

    _disabled = builder._resolve_disabled_renderers(builder.analysis)
    _plot_items: list[str] = []
    if renderer_active("system_overview", _disabled):
        _plot_items.append(f'"plots/system_overview{_ext["system_overview"]}"')
    if renderer_active("per_sim", _disabled):
        _plot_items.append(f'expand("{_ep_per_sim}", event_id=REPORT_EVENT_IDS)')
    if renderer_active("per_analysis_summary", _disabled):
        _plot_items.append(f'"plots/per_analysis/summary_table{_ext["per_analysis_summary"]}"')
    if renderer_active("scenario_status_appendix", _disabled):
        _plot_items.append(f'"plots/appendix/scenario_status{_ext["scenario_status_appendix"]}"')
    if renderer_active("errors_and_warnings", _disabled):
        _plot_items.append(f'"plots/errors_and_warnings/validation_report{_ext["errors_and_warnings"]}"')
    if renderer_active("disk_utilization", _disabled):
        _plot_items.append(f'"plots/disk_utilization{_ext["disk_utilization"]}"')
    if renderer_active("metadata", _disabled):
        _plot_items.append(f'"plots/metadata{_ext["metadata"]}"')
    if renderer_active("workflow_performance", _disabled):
        _plot_items.append(f'"plots/workflow_performance{_ext["workflow_performance"]}"')
    _rule_all_plot_block = ",\n        ".join(_plot_items)
    _render_report_input_block = ",\n        ".join([*_plot_items, '"scenario_status.csv"'])

    # Preserve the consolidate scope's precedence: coupled, then surface, then drainage.
    # The scopes come from each descriptor, not the registered key's spelling.
    scopes = [_process_which_for(key) for key in enabled_models]
    which = "both" if "both" in scopes else "TRITON" if "TRITON" in scopes else "SWMM"

    # ---- Preamble (imports + _toolkit_version + config dict + rule all + report) ----
    snakefile_content = f'''# Auto-generated by reprocess_snakefile_generator (start_with={start_with!r})
#
# Reprocess-scoped Snakefile: re-runs downstream stages against existing
# simulation outputs without re-running sims. Per-scenario c_run_*.flag files
# are declared as plain `input:` files (no rule produces them); SIM_IDS is
# filtered to scenarios whose flag already exists on disk.

import os
import glob
import subprocess
from datetime import datetime as _dt
from hhemt.report_renderers._figure_emission import format_sources_rst as _fmt_sources_rst

try:
    # Was importlib.metadata, which returns the static pyproject pin "0.1.0" and so
    # printed the same banner on every report ever generated. Routed through the
    # single ADR-15 minter so the report banner, the zarr coordinate, and the
    # provenance table all state ONE version -- three surfaces disagreeing about
    # which code produced a report is the failure this consolidation prevents.
    from hhemt.provenance import _describe_version
    _toolkit_version = _describe_version()
except Exception:
    _toolkit_version = "unknown"

# Config dict consumed by report_templates/workflow_description.rst.j2
config["analysis_id"] = {analysis_id_str!r}
config["toolkit_version"] = _toolkit_version
config["n_sims"] = {len(report_event_ids)}
config["is_sensitivity"] = False
config["report"] = {{"generated_at": _dt.now().isoformat(timespec="seconds")}}

report: "report/workflow_description.rst"

SIM_IDS = {available_event_ids!r}
REPORT_EVENT_IDS = {report_event_ids!r}
ILOC_BY_EVENT_ID = {iloc_by_event_id!r}
{LABEL_GLOBALS_BLOCK}

rule all:
    input:
        "_status/e_consolidate_complete.flag",
        "scenario_status.csv",
        "workflow_summary.md",
        {_rule_all_plot_block}{render_targets_in_rule_all},

onerror:
    # Reprocess does not re-fire the sim driver, so the only failure modes are
    # downstream-rule failures. The export_scenario_status `onerror` fallback
    # mirrors source-side semantics.
    shell("""
        {builder.python_executable} -m hhemt.export_scenario_status \\
            {config_args} \\
            > {log_dir_str}/export_scenario_status.log 2>&1
    """)
'''

    # ---- Process rules (only when start_with == "process") ----
    if start_with == "process":
        for model_type in enabled_models:
            which_arg = _process_which_for(model_type)
            snakefile_content += builder._build_process_rule_block(
                model_type,
                which_arg=which_arg,
                config_args=config_args,
                log_dir_str=log_dir_str,
                conda_env_path=conda_env_path,
                process_resources=process_resources,
                compression_level=compression_level,
                override_clear_raw="none",  # reprocess never clears raw outputs (force-no regardless of cfg)
            )

    # ---- Consolidate rule (start_with in {"process", "consolidate"}) ----
    if start_with in ("process", "consolidate"):
        # When start_with == "process", consolidate's input chains through the
        # process rule outputs (d_process_*). When start_with == "consolidate",
        # process rules are NOT emitted — consolidate consumes c_run_* sim flags
        # directly to avoid a MissingRuleException at DAG planning.
        if start_with == "process":
            flag_prefix = "d_process"
        else:
            flag_prefix = "c_run"
        # PER-SCENARIO CONSOLIDATE -- the ONLY post-simulation rule-block builder the
        # production multisim generator calls that this one did not. The omission was not
        # a scoping choice and it already cost something before the reclaim work found it:
        # compute_and_write_scope_sentinel(..., scope="scenario") has exactly ONE call site
        # in the tree (consolidate_workflow.py's --event-id arm), reachable only from this
        # rule, so no reprocess has ever re-stamped a per-scenario DU sentinel -- including
        # the regenerate_existing arm, which deletes and rewrites every per-scenario summary.
        #
        # INERT WHERE THE WORK IS DONE. _invalidate_downstream_flags never deletes
        # f_consolidate_scenario_* on any arm, so a scenario a production run already
        # consolidated is satisfied and skipped. The rule fires exactly on the scenarios
        # where the work is genuinely outstanding.
        #
        # WHY flag_prefix IS THREADED. On the consolidate arm the process rules are not
        # emitted, so demanding d_process here would re-open the MissingRuleException the
        # comment above guards against; this rule takes the same prefix the consolidate
        # rule takes. c_run is the weaker flag, but SIM_IDS is filtered by
        # _available_event_ids to events whose per-enabled-model SUMMARIES all exist, and
        # summary existence entails a completed process -- the enumeration supplies the
        # certification the flag does not.
        # The allocation rule a consolidate_scenario job waits for when the series toggle is on, emitted wherever
        # that rule is (it is an input of it).
        writes_series = bool(getattr(cfg_analysis, "toggle_consolidate_timeseries", False))
        if writes_series:
            snakefile_content += builder._build_allocate_timeseries_rule_block(
                enabled_models=enabled_models,
                config_args=config_args,
                log_dir_str=log_dir_str,
                conda_env_path=conda_env_path,
                allocate_resources=builder._allocate_timeseries_resources(),
                compression_level=compression_level,
                flag_prefix=flag_prefix,
            )
        snakefile_content += builder._build_consolidate_scenario_rule_block(
            enabled_models=enabled_models,
            config_args=config_args,
            log_dir_str=log_dir_str,
            conda_env_path=conda_env_path,
            consolidate_scenario_resources=consolidate_scenario_resources,
            compression_level=compression_level,
            flag_prefix=flag_prefix,
            writes_series=writes_series,
        )
        # Analysis-level consolidate now fans in on the per-scenario flags, matching the
        # production generator (workflow.py:3250). This CONVERGES the two rather than
        # diverging them: e_consolidate_complete.flag is ONE output whose metadata records
        # whichever generator last produced it, so today an alternating production/reprocess
        # sequence flips its declared input set on every run and fires the INPUT trigger
        # each time. After this they agree and that churn source is gone.
        # PLAIN string, not an f-string: {event_id} must reach the emitted Snakefile as a
        # wildcard rather than being interpolated here.
        consolidate_input_str = (
            'expand("_status/f_consolidate_scenario_evt-{event_id}_complete.flag", event_id=SIM_IDS)'
        )
        snakefile_content += builder._build_consolidate_rule_block(
            consolidate_input_str=consolidate_input_str,
            which=which,
            config_args=config_args,
            log_dir_str=log_dir_str,
            conda_env_path=conda_env_path,
            consolidate_resources=consolidate_resources,
            compression_level=compression_level,
            allow_incomplete=True,
        )

    # ---- Plot rules (mtime trigger handles re-firing) ----
    # Emission is gated by the SAME `renderer_active` predicate that gated the
    # enumeration above: a site that filters one without the other yields
    # MissingInputException (_reporting_sets.renderer_active docstring). `metadata`
    # is emitted here for the first time -- it was absent from this generator
    # entirely, so a reprocess-rendered report carried no Metadata sidebar page and
    # therefore no SLURM-efficiency / queue-time table.
    if renderer_active("system_overview", _disabled):
        snakefile_content += builder._build_plot_rule_block_system_overview()
    if renderer_active("per_sim", _disabled):
        snakefile_content += builder._build_plot_rule_block_per_sim()
    if renderer_active("per_analysis_summary", _disabled):
        snakefile_content += builder._build_plot_rule_block_per_analysis_summary()
    if renderer_active("scenario_status_appendix", _disabled):
        snakefile_content += builder._build_plot_rule_block_scenario_status_appendix()
    if renderer_active("errors_and_warnings", _disabled):
        snakefile_content += builder._build_plot_rule_block_errors_and_warnings()
    if renderer_active("disk_utilization", _disabled):
        snakefile_content += builder._build_plot_rule_block_disk_utilization()
    if renderer_active("metadata", _disabled):
        snakefile_content += builder._build_plot_rule_block_metadata()
    if renderer_active("workflow_performance", _disabled):
        snakefile_content += builder._build_plot_rule_block_workflow_performance()

    # ---- Export scenario status (always emitted) ----
    snakefile_content += builder._build_export_scenario_status_rule(
        input_flag="_status/e_consolidate_complete.flag",
    )

    # ---- Render report rule (always emitted; mirror source-side shape) ----
    render_resources = builder._build_resource_block(
        partition=cfg_analysis.hpc_setup_and_analysis_processing_partition,
        runtime_min=30,
        mem_mb=2000,
        nodes=1,
        tasks=1,
        cpus_per_task=1,
    )
    snakefile_content += f'''
rule render_report:
    input:
        {_render_report_input_block},
{_render_plan.rule_head(log_dir_str)}
    resources:
{render_resources}
    shell:
        """
        {builder.python_executable} -m hhemt.render_report_runner \\
            {config_args}{builder._report_config_args()} \\
{_render_plan.format_shell_line}            --reprocess \\
            2>&1 | tee {{log}}
        """
'''

    return snakefile_content


def write_reprocess_snakefile(
    builder: SnakemakeWorkflowBuilder,
    *,
    start_with: Literal["process", "consolidate", "render"],
    override_report_formats: list[str] | None = None,
) -> Path:
    """Generate the reprocess Snakefile and write it to ``Snakefile.reprocess``.

    The destination is ``{analysis_dir}/Snakefile.reprocess`` (sibling of the
    normal ``Snakefile`` so the two can coexist). Overwrites any existing
    file at that path.
    """
    from hhemt.workflow import _write_snakefile_atomic

    text = generate_reprocess_snakefile(builder, start_with=start_with, override_report_formats=override_report_formats)
    out = builder.analysis_paths.analysis_dir / "Snakefile.reprocess"
    # Atomic + one-deep archive. Gotcha 39: render_report(reprocess=True) runs
    # `snakemake --report` against THIS file, so a clobber here reaches a
    # rendered report rather than only an operator diagnosis. Function-local
    # import: this module is imported BY workflow.py, so a module-top import
    # would be circular.
    _write_snakefile_atomic(out, text)
    return out
